"""stream.py — Watch the AI play Pokemon Blue live, with sound, while it learns.

One window: the game with its audio, plus a stream-style dashboard
(milestone progress, badges, team, exploration map, the controller inputs the
AI is pressing, learning progress, and pop-ups for new areas, level ups, etc.).

By default the live run learns as it plays: every 512 moves it pauses for a
second, runs a PPO update on what just happened, and carries on with the
improved model.  On its own that is slow (a few thousand moves an hour), so
if train.py is running in the background, any background checkpoint that has
trained on more moves than the live model is adopted, and live learning
continues from there.

The live run never resets: the game, exploration/milestone memory and the
live model are saved to saves/live/ and picked up next time.

Usage:
    python stream.py                       # resume the live run (or start one) and learn
    python stream.py --fresh               # new game from init.state with a fresh model
    python stream.py --watch-only          # just play the newest checkpoint, no learning
    python stream.py --speed 2             # 2x game speed (audio gets choppy above 1x)

Keys: S settings (aspect ratio, sprite set, fullscreen, volume), M mute,
F / F11 fullscreen, Q / Esc save and quit.  Settings live in settings.json.
"""

# PySDL2 warns on stderr that it uses its bundled SDL2; PowerShell shows that
# as a red NativeCommandError.  It's harmless, so hide it.
import warnings
warnings.filterwarnings("ignore", message="Using SDL2 binaries")


import argparse
import glob
import json
import os
import random
import time

import gymnasium
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from env import PokemonBlueEnv
from env.pokemon_env import ACTIONS
from env.ui import SELF_OPENED as SELF_OPENED_MENUS
from train import PPO_KWARGS, checkpoint_obs_keys
from viewer.audio import AudioOut
from env.memory import read_play_time
from viewer.overlay import Overlay, format_duration
from viewer.settings import load_settings

ROM_PATH    = "pokemon_blue.gb"
STATE_PATH  = "init.state"
SAVE_DIR    = os.path.join("saves", "live")
FRAME_SKIP  = 16            # must match make_env() in train.py
GB_FPS      = 59.7275       # Game Boy frame rate

# Live learning: smaller rollouts than train.py so updates come every ~2-3 min.
LIVE_PPO = dict(PPO_KWARGS, n_steps=512, batch_size=128)
LIVE_OVERRIDES = dict(n_steps=512, batch_size=128)

# Random moves used to get unstuck: mostly walking, plus A/B to clear text and menus.
UNSTICK_ACTIONS = [0, 1, 2, 3, 0, 1, 2, 3, 4, 5]
UNSTICK_BURST = 40
YELLOW = (255, 210, 80)


class Quit(Exception):
    pass


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def find_latest_checkpoint():
    """Return (path, step_count) of the highest-step background checkpoint, or (None, 0)."""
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


def match_layout(env, path):
    """Make the env's observation layout match a checkpoint's.  Models trained
    before the tile map or the UI state existed don't get those observations."""
    keys = checkpoint_obs_keys(path)
    env.set_obs_keys(keys)
    if "tiles" not in keys:
        print(f"{path} was trained without the tile map in its observation; "
              "it plays without it (tiles are still logged and shown).")
    if "ui" not in keys:
        print(f"{path} was trained without the menu/UI state in its observation; "
              "it plays without it (the UI state is still shown).")
    if "battle" not in keys or "world" not in keys:
        print(f"{path} was trained without move knowledge / the world route in its "
              "observation; it plays without them.  Start with --fresh for a model that sees them.")


def check_compatible(model, path, env):
    if set(model.observation_space.spaces) != set(env.observation_space.spaces):
        raise SystemExit(f"Checkpoint {path} has observations "
                         f"{sorted(model.observation_space.spaces)} but the env provides "
                         f"{sorted(env.observation_space.spaces)}.")
    want = env.observation_space["memory_features"].shape
    got = model.observation_space["memory_features"].shape
    if got != want:
        raise SystemExit(
            f"Checkpoint {path} expects {got[0]} memory features but the env "
            f"provides {want[0]}. It predates the current observation layout; "
            "train a new model or start with --fresh."
        )


def fmt_steps(steps):
    if steps >= 1_000_000:
        return f"{steps / 1_000_000:.1f}M"
    if steps >= 1000:
        return f"{steps / 1000:.0f}k"
    return str(steps)


# ---------------------------------------------------------------------------
# Live plumbing
# ---------------------------------------------------------------------------

class LiveEnv(gymnasium.Wrapper):
    """Per-step hooks around the live env: dashboard, perf readout, autosave."""

    def __init__(self, env, live):
        super().__init__(env)
        self.live = live

    def step(self, action):
        self.live.before_step(int(action))
        result = self.env.step(action)
        # Show the button actually pressed (the autopilot may have walked)
        self.live.overlay.set_action(ACTIONS[self.env.unwrapped.last_action])
        self.live.after_step()
        return result


class Live:
    """State shared by the frame loop, the env wrapper and the learning callback."""

    def __init__(self, env, overlay, audio, args):
        self.env, self.overlay, self.audio, self.args = env, overlay, audio, args
        self.model = None
        self.frame_time = 1.0 / (GB_FPS * args.speed) if args.speed > 0 else 0.0
        self.next_frame = time.perf_counter()
        self.perf = {"frames": 0, "steps": 0, "since": time.perf_counter()}
        self.last_tick = time.perf_counter()
        self.steps_since_save = 0
        self.random_left = 0
        self.learning = {"updates": 0, "learned": 0, "rewards": []}

    # -- per frame -----------------------------------------------------

    def handle_input(self):
        cmds = self.overlay.poll()
        if "quit" in cmds:
            raise Quit
        if "mute" in cmds and self.audio:
            self.audio.toggle_mute()
            self.overlay.muted = self.audio.muted

    def tick_timer(self):
        """Add real time since the last call to the run timer.  Long gaps
        (PC asleep, debugger) are capped so they don't count as play."""
        now = time.perf_counter()
        self.env.play_seconds += min(now - self.last_tick, 120.0)
        self.last_tick = now

    def on_frame(self):
        self.perf["frames"] += 1
        self.tick_timer()
        if self.audio:
            self.audio.push(self.env.pyboy.sound.ndarray)
        self.overlay.draw_frame()
        self.handle_input()
        if self.frame_time:
            self.next_frame += self.frame_time
            delay = self.next_frame - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.25:     # fell behind (learning update, window drag): resync
                self.next_frame = time.perf_counter()

    # -- per step ------------------------------------------------------

    def next_forced_action(self):
        """Random move while unsticking, else None (let the model decide)."""
        a = self.args
        if self.env.autopilot_ready():
            self.random_left = 0       # following a known route: nothing to unstick
            return None
        if a.stuck_after and self.env.steps_since_new_tile >= a.stuck_after and self.random_left == 0:
            self.random_left = UNSTICK_BURST
            self.overlay.toast("Stuck for a while: trying random moves", (255, 210, 80))
        if self.random_left > 0:
            self.random_left -= 1
            if self.random_left == 0:
                self.env.steps_since_new_tile = 0
            ui = self.env.ui
            if not ui.in_battle and ui.state in SELF_OPENED_MENUS:
                return ACTIONS.index("b")       # close the menu it is stuck in
            if ui.waiting:
                return ACTIONS.index("a")       # clear the text box
            return random.choice(UNSTICK_ACTIONS)
        return None

    def before_step(self, action):
        self.overlay.set_action(ACTIONS[action])

    def after_step(self):
        self.overlay.on_step()
        self.steps_since_save += 1
        if self.steps_since_save >= self.args.autosave_every:
            self.save()
        self.perf["steps"] += 1
        elapsed = time.perf_counter() - self.perf["since"]
        if elapsed >= 30:
            fps = self.perf["frames"] / elapsed
            apm = self.perf["steps"] / elapsed * 60
            self.overlay.perf_text = f"{fps:.0f} fps · {apm:.0f} moves/min"
            print(f"[perf] {fps:.1f} fps, {apm:.0f} moves/min, steps played {self.env.total_steps:,}")
            self.perf.update(frames=0, steps=0, since=time.perf_counter())

    # -- saving --------------------------------------------------------

    def save(self):
        d = self.args.save_dir
        self.env.save_progress(d)
        if self.model is not None and not self.args.watch_only:
            self.model.save(os.path.join(d, "model.zip"))
            with open(os.path.join(d, "learning.json"), "w") as f:
                json.dump(self.learning, f)
        self.overlay.last_save = time.time()
        self.steps_since_save = 0

    def load_learning_stats(self):
        path = os.path.join(self.args.save_dir, "learning.json")
        if os.path.exists(path):
            with open(path) as f:
                self.learning.update(json.load(f))
        self.publish_learning()

    def publish_learning(self, training_now=False):
        self.overlay.learning = dict(self.learning, training_now=training_now,
                                     model_steps=self.model.num_timesteps if self.model else 0)


class LiveLearning(BaseCallback):
    """Hooks into PPO.learn(): unstick moves, update banner, adopting background checkpoints."""

    def __init__(self, live):
        super().__init__()
        self.live = live
        self.last_check = time.time()
        self.adopted = None

    def _on_training_start(self):
        live = self.live
        policy = self.model.policy
        original_forward = policy.forward

        # Unstick moves are injected here (not in the env) so PPO records the
        # move that was really made, with its probability under the policy.
        def forward(obs, deterministic=False):
            actions, values, log_prob = original_forward(obs, deterministic)
            forced = live.next_forced_action()
            if forced is not None:
                actions = actions.clone().fill_(forced)
                _, log_prob, _ = policy.evaluate_actions(obs, actions)
            return actions, values, log_prob

        policy.forward = forward

    def _on_rollout_start(self):
        live = self.live
        live.publish_learning()
        if time.time() - self.last_check < live.args.check_interval:
            return
        self.last_check = time.time()
        path, steps = find_latest_checkpoint()
        if path and path != self.adopted and steps > self.model.num_timesteps:
            try:
                same_layout = (checkpoint_obs_keys(path)
                               == set(live.env.observation_space.spaces))
            except Exception:
                same_layout = False
            if not same_layout:
                # e.g. the live model predates the tile map and train.py's doesn't
                print(f"Not adopting {path}: its observation layout differs from the live model's "
                      "(start with --fresh to switch to the new layout).")
                self.adopted = path
                return
            try:
                self.model.set_parameters(path, device=self.model.device)
            except Exception as e:
                print(f"Could not adopt {path}: {e}")
                self.adopted = path
                return
            self.adopted = path
            self.model.num_timesteps = steps
            live.overlay.set_model(f"Model: {fmt_steps(steps)} moves", flash=True)
            live.overlay.toast("Switched to the newer model from train.py", (79, 209, 255))

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        live = self.live
        rewards = self.model.rollout_buffer.rewards
        live.learning["rewards"] = (live.learning["rewards"] + [float(np.mean(rewards))])[-30:]
        live.learning["updates"] += 1
        live.learning["learned"] += int(rewards.size)
        live.publish_learning(training_now=True)
        live.overlay.draw_frame()          # show the "learning" banner during the update

    def after_update(self):
        live = self.live
        live.publish_learning()
        live.overlay.set_model(f"Model: {fmt_steps(self.model.num_timesteps)} moves", flash=False)


class UpdateDone(BaseCallback):
    """Fires once per rollout start, i.e. right after the previous PPO update."""

    def __init__(self, learning_cb):
        super().__init__()
        self.cb = learning_cb
        self.first = True

    def _on_rollout_start(self):
        if not self.first:
            self.cb.after_update()
            r = self.cb.live.learning["rewards"]
            trend = ""
            if len(r) >= 2:
                trend = f" (avg reward {r[-1]:+.3f}, before {r[-2]:+.3f})"
            self.cb.live.overlay.toast(
                f"Learned from the last {self.model.n_steps} moves{trend}", (91, 227, 125))
        self.first = False

    def _on_step(self):
        return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Game speed (1 = real Game Boy speed, 0 = unlimited, no audio)")
    parser.add_argument("--watch-only", action="store_true",
                        help="Don't learn; just play the newest checkpoint (or --model)")
    parser.add_argument("--model", type=str, default=None,
                        help="Start from this checkpoint instead of the saved live model")
    parser.add_argument("--check-interval", type=float, default=30.0,
                        help="Seconds between checks for a newer train.py checkpoint")
    parser.add_argument("--autosave-every", type=int, default=500,
                        help="Autosave every N moves (~2 min at 1x speed)")
    parser.add_argument("--save-dir", type=str, default=SAVE_DIR)
    parser.add_argument("--fresh", action="store_true",
                        help="Start a new game from init.state (and, when learning, a fresh model)")
    parser.add_argument("--mute", action="store_true")
    parser.add_argument("--greedy", action="store_true",
                        help="Watch-only: always take the model's top move instead of sampling")
    parser.add_argument("--stuck-after", type=int, default=300,
                        help="Moves without reaching a new tile before a burst of random "
                             "moves is tried (0 = never)")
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
        continue_on_reset=True,    # a reset (PPO calls one at start) never reloads init.state
        stuck_reset_tiles=0,
    )
    obs, _ = env.reset()
    start_clock = read_play_time(env.pyboy.memory)    # init.state's in-game clock
    if not args.fresh and env.load_progress(args.save_dir):
        print(f"Resumed live run from {args.save_dir} "
              f"({env.total_steps:,} steps, milestone '{env.guide.milestone_name}').")
        if not env.play_seconds_saved:
            # Save from before the run timer: count the run so far from the
            # in-game clock (the live game runs at real speed).
            env.play_seconds = max(0, read_play_time(env.pyboy.memory) - start_clock)
            print(f"Run timer started from the in-game clock: {format_duration(env.play_seconds)}.")
        obs = env._get_obs()
    else:
        print("Starting a new live run from init.state.")

    overlay = Overlay(env, load_settings())
    audio = AudioOut(env.pyboy.sound.sample_rate) if use_audio else None
    if audio and args.mute:
        audio.toggle_mute()
    overlay.muted = bool(audio and audio.muted)
    overlay.audio = audio
    overlay.apply_volume()

    live = Live(env, overlay, audio, args)
    env.frame_callback = live.on_frame

    try:
        if args.watch_only:
            watch(live, obs)
        else:
            learn(live)
    except (Quit, KeyboardInterrupt):
        pass
    finally:
        live.save()
        print(f"Saved live run to {args.save_dir} ({env.total_steps:,} steps).")
        if audio:
            audio.close()
        overlay.close()
        env.close()


def learn(live):
    args, env, overlay = live.args, live.env, live.overlay
    live_path = os.path.join(args.save_dir, "model.zip")

    if args.model:
        source = args.model
    elif os.path.exists(live_path) and not args.fresh:
        source = live_path
    else:
        source, _steps = find_latest_checkpoint()
        if args.fresh:
            source = None

    if source:
        match_layout(env, source)
    vec_env = DummyVecEnv([lambda: LiveEnv(env, live)])
    if source:
        print(f"Learning live, starting from {source}")
        if not env.tile_obs:
            overlay.toast("This model can't see tile types (trained before they existed)", YELLOW)
        if not env.ui_obs:
            overlay.toast("This model can't see menus (trained before they existed)", YELLOW)
        model = PPO.load(source, env=vec_env, device="auto", **LIVE_OVERRIDES)
        check_compatible(model, source, env)
        if source == live_path:
            live.load_learning_stats()
    else:
        print("Learning live from scratch (no checkpoint yet).")
        model = PPO("MultiInputPolicy", vec_env, device="auto", verbose=0, **LIVE_PPO)
    live.model = model
    live.publish_learning()
    overlay.set_model(f"Model: {fmt_steps(model.num_timesteps)} moves", flash=False)

    cb = LiveLearning(live)
    model.learn(
        total_timesteps=10 ** 12,          # effectively forever; Q / closing the window stops it
        callback=[cb, UpdateDone(cb)],
        reset_num_timesteps=False,
    )


def watch(live, obs):
    """Play a checkpoint without learning (the old behaviour)."""
    args, env, overlay = live.args, live.env, live.overlay
    overlay.learning = None
    if args.model:
        model_path, model_steps = args.model, -1
    else:
        print("Waiting for a checkpoint from train.py...")
        model_path, model_steps = find_latest_checkpoint()
        while model_path is None:
            overlay.draw_waiting("Waiting for a checkpoint from train.py...")
            live.handle_input()
            time.sleep(0.2)
            live.last_tick = time.perf_counter()     # not playing yet: don't count it
            model_path, model_steps = find_latest_checkpoint()
    print(f"Loading: {model_path}")
    match_layout(env, model_path)
    obs = env._get_obs()
    model = PPO.load(model_path, device="cpu")
    check_compatible(model, model_path, env)
    live.model = model
    overlay.set_model(f"Model: {fmt_steps(max(model.num_timesteps, model_steps))} moves", flash=False)

    last_check = time.time()
    while True:
        if not args.model and time.time() - last_check > args.check_interval:
            last_check = time.time()
            new_path, new_steps = find_latest_checkpoint()
            if new_path and (new_path, new_steps) != (model_path, model_steps):
                print(f"New checkpoint: {new_path}")
                match_layout(env, new_path)
                obs = env._get_obs()
                model = PPO.load(new_path, device="cpu")
                check_compatible(model, new_path, env)
                model_path, model_steps = new_path, new_steps
                overlay.set_model(f"Model: {fmt_steps(new_steps)} moves", flash=True)

        action, _ = model.predict(obs, deterministic=args.greedy)
        forced = live.next_forced_action()
        action = int(action) if forced is None else forced
        live.before_step(action)
        obs, _reward, _term, _trunc, _info = env.step(action)
        live.after_step()


if __name__ == "__main__":
    main()
