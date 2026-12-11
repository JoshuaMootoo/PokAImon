"""Train a PPO agent to play Pokemon Blue.

Usage:
    python train.py                          # fresh training run
    python train.py --resume checkpoints/pokemon_blue_ppo_10000000_steps.zip
    python train.py --envs 4                 # override number of parallel environments
    python train.py --no-render              # disable the live view window
    python train.py --reset-each-episode     # old behaviour: every episode restarts from init.state
"""

# PySDL2 warns on stderr that it uses its bundled SDL2; PowerShell shows that
# as a red NativeCommandError.  It's harmless, so hide it.
import warnings
warnings.filterwarnings("ignore", message="Using SDL2 binaries")


import argparse
import json
import os

import cv2
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.utils import set_random_seed

from env import PokemonBlueEnv
from env.maps import map_name
from env.tiles import TileMap

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROM_PATH       = "pokemon_blue.gb"
STATE_PATH     = "init.state"
CHECKPOINT_DIR = "checkpoints"
LOG_DIR        = "logs"

# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------
NUM_ENVS        = 8
TOTAL_TIMESTEPS = 50_000_000
CHECKPOINT_FREQ = 100_000

PPO_KWARGS = dict(
    learning_rate=2.5e-4,
    n_steps=1024,        # larger rollout → better gradient estimates
    batch_size=512,      # matched to larger rollout
    n_epochs=4,
    gamma=0.998,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.02,       # was 0.15: that kept the policy almost uniformly random
                         # (entropy 1.89 of a possible 1.95 after 30M steps), so it never
                         # acted on what it learned.  Exploration now comes from the
                         # novelty and route rewards instead.
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        normalize_images=True,
    ),
)

WINDOW_TITLE = "Pokemon Blue - Training (env 0)"


# ---------------------------------------------------------------------------
# Live view callback
# ---------------------------------------------------------------------------

class LiveViewCallback(BaseCallback):
    """Shows a live Game Boy window from the first training environment."""

    def __init__(self, render_freq: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.render_freq = render_freq  # update display every N callback steps

    def _on_step(self) -> bool:
        if self.n_calls % self.render_freq == 0:
            try:
                # Grab the current frame from env 0 (runs in a subprocess)
                frames = self.training_env.env_method("render", indices=[0])
                if frames and frames[0] is not None:
                    frame = np.array(frames[0])          # (144, 160, 3) RGB
                    bgr   = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    bgr   = cv2.resize(bgr, (480, 432), interpolation=cv2.INTER_NEAREST)
                    cv2.imshow(WINDOW_TITLE, bgr)
                    cv2.waitKey(1)
            except Exception:
                pass  # never crash training due to a display error
        return True

    def _on_training_end(self) -> None:
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Env factory
# ---------------------------------------------------------------------------

def make_env(rank: int, seed: int = 0, continue_on_reset: bool = True,
             tile_obs: bool = True, ui_obs: bool = True,
             battle_obs: bool = True, world_obs: bool = True):
    def _init():
        set_random_seed(seed + rank)
        return PokemonBlueEnv(
            rom_path=ROM_PATH,
            init_state_path=STATE_PATH,
            instance_id=rank,
            max_steps=4096,   # longer episodes — agent needs time to reach Pewter City
            frame_skip=16,    # shorter skip → more responsive battle/menu control
            # Keep playing across episode boundaries instead of jumping back
            # to Pallet Town every 4096 steps.
            continue_on_reset=continue_on_reset,
            tile_obs=tile_obs,
            ui_obs=ui_obs,
            battle_obs=battle_obs,
            world_obs=world_obs,
        )
    return _init


def checkpoint_obs_keys(path: str) -> set:
    """The observation names a checkpoint was trained with, e.g.
    {"screen", "memory_features", "tiles", "ui"}."""
    from stable_baselines3.common.save_util import load_from_zip_file
    data, _, _ = load_from_zip_file(path, load_data=True, device="cpu")
    space = data.get("observation_space")
    return set(getattr(space, "spaces", {}) or {})


def checkpoint_has_tiles(path: str) -> bool:
    """Was this checkpoint trained with the "tiles" observation?"""
    return "tiles" in checkpoint_obs_keys(path)


class TileLogCallback(BaseCallback):
    """Merge every worker's tile log into checkpoints/tile_map.json now and then."""

    def __init__(self, every: int, path: str):
        super().__init__()
        self.every = every
        self.path = path

    def _on_step(self) -> bool:
        if self.n_calls % self.every == 0:
            self.save()
        return True

    def _on_training_end(self) -> None:
        self.save()

    def save(self):
        try:
            merged = TileMap()
            for data in self.training_env.env_method("tile_log_json"):
                merged.merge(TileMap.from_json(data))
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(merged.to_json(map_name), f, indent=1)
            os.replace(tmp, self.path)
            # Area links worker 0 has learned (readable; for checking routes)
            world = self.training_env.env_method("world_map_json", indices=[0])[0]
            world_path = os.path.join(os.path.dirname(self.path), "world_map.json")
            with open(world_path + ".tmp", "w") as f:
                json.dump(world, f, indent=1)
            os.replace(world_path + ".tmp", world_path)
        except Exception as e:
            print(f"Could not save the tile log: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None,
                        help="Checkpoint .zip to resume from.")
    parser.add_argument("--envs", type=int, default=NUM_ENVS,
                        help="Number of parallel environments.")
    parser.add_argument("--no-render", action="store_true",
                        help="Disable the live view window.")
    parser.add_argument("--reset-each-episode", action="store_true",
                        help="Restart every episode from init.state (old behaviour).")
    args = parser.parse_args()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    for path, name in [(ROM_PATH, "ROM"), (STATE_PATH, "initial save state")]:
        if not os.path.exists(path):
            print(f"ERROR: {name} not found at '{path}'.")
            if name == "initial save state":
                print("Run 'python create_save_state.py' first.")
            raise SystemExit(1)

    n_envs = args.envs

    # Checkpoints from before the tile map was added to the observation can
    # still be resumed: the envs are then built without it.
    # Same for the UI state ("ui"): a checkpoint keeps the layout it was
    # trained with.
    tile_obs = ui_obs = battle_obs = world_obs = True
    if args.resume:
        keys = checkpoint_obs_keys(args.resume)
        tile_obs, ui_obs = "tiles" in keys, "ui" in keys
        battle_obs, world_obs = "battle" in keys, "world" in keys
        missing = [name for name, on in (("the tile map", tile_obs),
                                         ("the menu/UI state", ui_obs),
                                         ("move knowledge", battle_obs),
                                         ("the world map / route", world_obs)) if not on]
        if missing:
            print(f"This checkpoint was trained without {' and '.join(missing)} in its "
                  "observation, so it keeps that layout (it is still read and logged).  "
                  "Train from scratch (no --resume) for a model that sees it.")
    print(f"Starting training with {n_envs} parallel environments.")
    print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
    if not args.no_render:
        print(f"Live view window: '{WINDOW_TITLE}' (pass --no-render to disable)\n")

    vec_env = SubprocVecEnv([
        make_env(i, continue_on_reset=not args.reset_each_episode,
                 tile_obs=tile_obs, ui_obs=ui_obs,
                 battle_obs=battle_obs, world_obs=world_obs)
        for i in range(n_envs)
    ])
    vec_env = VecMonitor(vec_env)

    if args.resume:
        print(f"Resuming from: {args.resume}")
        try:
            model = PPO.load(args.resume, env=vec_env, **PPO_KWARGS)
            reset_timesteps = False
            print("Checkpoint loaded successfully.")
        except ValueError as e:
            # Observation space changed (e.g. memory_features expanded from 16→17
            # when the GameGuide was added).  Start fresh rather than crashing.
            print(f"WARNING: Could not load checkpoint — {e}")
            print("Observation space mismatch (guide system added?). Starting fresh.")
            model = PPO(
                policy="MultiInputPolicy",
                env=vec_env,
                tensorboard_log=LOG_DIR,
                verbose=1,
                **PPO_KWARGS,
            )
            reset_timesteps = True
    else:
        model = PPO(
            policy="MultiInputPolicy",
            env=vec_env,
            tensorboard_log=LOG_DIR,
            verbose=1,
            **PPO_KWARGS,
        )
        reset_timesteps = True

    callbacks = [
        CheckpointCallback(
            save_freq=max(CHECKPOINT_FREQ // n_envs, 1),
            save_path=CHECKPOINT_DIR,
            name_prefix="pokemon_blue_ppo",
            verbose=1,
        )
    ]
    callbacks.append(TileLogCallback(max(CHECKPOINT_FREQ // n_envs, 1),
                                     os.path.join(CHECKPOINT_DIR, "tile_map.json")))
    if not args.no_render:
        callbacks.append(LiveViewCallback(render_freq=100))

    print("Monitor training with:")
    print(f"  tensorboard --logdir {LOG_DIR}\n")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=CallbackList(callbacks),
        reset_num_timesteps=reset_timesteps,
    )

    final_path = os.path.join(CHECKPOINT_DIR, "final_model")
    model.save(final_path)
    print(f"\nTraining complete. Final model saved to '{final_path}.zip'.")

    vec_env.close()


if __name__ == "__main__":
    main()
