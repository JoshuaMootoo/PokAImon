"""stream.py — Watch the AI play Pokemon Blue live, with sound, forever.

One window: the game at 4x with its audio, plus a stream-style dashboard
(milestone progress, badges, team, exploration map, the controller inputs the
AI is pressing, and pop-up events like new areas, level ups and catches).

The live run never resets: it autosaves the game and the exploration/milestone
memory to saves/live/ and picks up from there next time.  While train.py runs
in the background, the newest checkpoint is hot-loaded so you watch the AI get
better without the game restarting.

Usage:
    python stream.py                       # resume the live run (or start one)
    python stream.py --fresh               # start a new run from init.state
    python stream.py --speed 2             # 2x game speed (audio gets choppy above 1x)
    python stream.py --model checkpoints/final_model.zip   # pin a model, no hot-reload

Keys: S settings (aspect ratio, sprite set, fullscreen), M mute,
F / F11 fullscreen, Q / Esc save and quit.  Settings live in settings.json.
"""

import argparse
import glob
import os
import time

from stable_baselines3 import PPO

from env import PokemonBlueEnv
from env.pokemon_env import ACTIONS
from viewer.audio import AudioOut
from viewer.overlay import Overlay
from viewer.settings import load_settings

ROM_PATH    = "pokemon_blue.gb"
STATE_PATH  = "init.state"
SAVE_DIR    = os.path.join("saves", "live")
FRAME_SKIP  = 16            # must match make_env() in train.py
GB_FPS      = 59.7275       # Game Boy frame rate


class Quit(Exception):
    pass


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def find_latest_checkpoint():
    """Return (path, step_count) of the highest-step checkpoint, or (None, 0)."""
    files = glob.glob(os.path.join("checkpoints", "pokemon_blue_ppo_*_steps.zip"))
    if not files:
        final = os.path.join("checkpoints", "final_model.zip")
        if os.path.exists(final):
            return final, -1
        return None, 0

    def step_count(path):
        try:
            return int(os.path.basename(path).split("_steps")[0].rsplit("_", 1)[-1])
        except ValueError:
            return 0

    latest = max(files, key=step_count)
    return latest, step_count(latest)


def load_model(path, env):
    model = PPO.load(path, device="cpu")
    want = env.observation_space["memory_features"].shape
    got = model.observation_space["memory_features"].shape
    if got != want:
        raise SystemExit(
            f"Checkpoint {path} expects {got[0]} memory features but the env "
            f"provides {want[0]}. It predates the current observation layout; "
            "train a new model or pass --model with a newer checkpoint."
        )
    return model


def model_label(path, steps):
    if steps > 0:
        if steps >= 1_000_000:
            return f"Model @ {steps / 1_000_000:.1f}M steps"
        return f"Model @ {steps / 1000:.0f}k steps"
    return f"Model: {os.path.splitext(os.path.basename(path))[0]}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Game speed (1 = real Game Boy speed, 0 = unlimited, no audio)")
    parser.add_argument("--model", type=str, default=None,
                        help="Play a specific checkpoint (disables hot-reload)")
    parser.add_argument("--check-interval", type=float, default=30.0,
                        help="Seconds between checks for a newer checkpoint")
    parser.add_argument("--autosave-every", type=int, default=500,
                        help="Autosave every N AI actions (~2 min at 1x speed)")
    parser.add_argument("--save-dir", type=str, default=SAVE_DIR)
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore the existing live save and start from init.state")
    parser.add_argument("--mute", action="store_true")
    parser.add_argument("--greedy", action="store_true",
                        help="Always take the model's top action instead of sampling")
    args = parser.parse_args()

    for path, name in [(ROM_PATH, "ROM"), (STATE_PATH, "initial save state")]:
        if not os.path.exists(path):
            raise SystemExit(f"ERROR: {name} not found at '{path}'.")

    use_audio = args.speed > 0
    env = PokemonBlueEnv(
        rom_path=ROM_PATH,
        init_state_path=STATE_PATH,
        max_steps=None,            # never truncate: the live run just keeps going
        frame_skip=FRAME_SKIP,
        live=True,
        sound=use_audio,
    )
    obs, _ = env.reset()
    if not args.fresh and env.load_progress(args.save_dir):
        print(f"Resumed live run from {args.save_dir} "
              f"({env.total_steps:,} steps, milestone '{env.guide.milestone_name}').")
        obs = env._get_obs()
    else:
        print("Starting a new live run from init.state.")

    overlay = Overlay(env, load_settings())
    audio = AudioOut(env.pyboy.sound.sample_rate) if use_audio else None
    if audio and args.mute:
        audio.toggle_mute()
    overlay.muted = bool(audio and audio.muted)

    frame_time = 1.0 / (GB_FPS * args.speed) if args.speed > 0 else 0.0
    next_frame = time.perf_counter()

    def handle_input():
        cmds = overlay.poll()
        if "quit" in cmds:
            raise Quit
        if "mute" in cmds and audio:
            audio.toggle_mute()
            overlay.muted = audio.muted

    def on_frame():
        nonlocal next_frame
        if audio:
            audio.push(env.pyboy.sound.ndarray)
        overlay.draw_frame()
        handle_input()
        if frame_time:
            next_frame += frame_time
            delay = next_frame - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.25:     # fell far behind (e.g. window dragged): resync
                next_frame = time.perf_counter()

    env.frame_callback = on_frame

    try:
        # Model
        if args.model:
            model_path, model_steps = args.model, -1
        else:
            print("Waiting for a checkpoint from train.py...")
            model_path, model_steps = find_latest_checkpoint()
            while model_path is None:
                overlay.draw_waiting("Waiting for a checkpoint from train.py...")
                handle_input()
                time.sleep(0.2)
                model_path, model_steps = find_latest_checkpoint()
        print(f"Loading: {model_path}")
        model = load_model(model_path, env)
        overlay.set_model(model_label(model_path, model_steps), flash=False)

        last_check = time.time()
        steps_since_save = 0
        print("Playing. Close the window or press Q/Esc to save and quit.")
        while True:
            # Hot-reload newer checkpoints from a training run in the background.
            if not args.model and time.time() - last_check > args.check_interval:
                last_check = time.time()
                new_path, new_steps = find_latest_checkpoint()
                if new_path and (new_path, new_steps) != (model_path, model_steps):
                    print(f"New checkpoint: {new_path}")
                    model = load_model(new_path, env)
                    model_path, model_steps = new_path, new_steps
                    overlay.set_model(model_label(new_path, new_steps), flash=True)

            action, _ = model.predict(obs, deterministic=args.greedy)
            overlay.set_action(ACTIONS[int(action)])
            obs, _reward, _term, _trunc, _info = env.step(int(action))
            overlay.on_step()

            steps_since_save += 1
            if steps_since_save >= args.autosave_every:
                env.save_progress(args.save_dir)
                overlay.last_save = time.time()
                steps_since_save = 0
    except (Quit, KeyboardInterrupt):
        pass
    finally:
        env.save_progress(args.save_dir)
        print(f"Saved live run to {args.save_dir} ({env.total_steps:,} steps).")
        if audio:
            audio.close()
        overlay.close()
        env.close()


if __name__ == "__main__":
    main()
