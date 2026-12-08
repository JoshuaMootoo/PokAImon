"""stream.py — Watch the AI play Pokemon Blue live, with sound, forever.

The game runs in the PyBoy window at real Game Boy speed with audio.  A second
"Dashboard" window shows the HUD (milestone, badges, team, etc.) and the
exploration heatmap.

Unlike training, the live run never resets: it autosaves the game and the
exploration/milestone memory to saves/live/ and picks up from there next time.
While train.py runs in the background, the newest checkpoint is hot-loaded so
you watch the AI get better without the game restarting.

Usage:
    python stream.py                       # resume the live run (or start one)
    python stream.py --fresh               # start a new run from init.state
    python stream.py --speed 2             # 2x game speed (audio gets choppy above 1x)
    python stream.py --model checkpoints/final_model.zip   # pin a model, no hot-reload
    python stream.py --mute

Close the game window, or press Q/Esc in the dashboard, to save and quit.
You can also press keys in the game window to nudge the AI (PyBoy defaults:
arrows, A=a, B=s, Start=Enter).
"""

import argparse
import glob
import os
import time

import cv2
import numpy as np
from stable_baselines3 import PPO

from env import PokemonBlueEnv
from env.maps import map_name
from env.memory import (
    MAP_ID, PLAYER_X, PLAYER_Y, PARTY_COUNT, MONEY_0, POKEDEX_OWNED_START,
    read_badges, is_in_battle, read_party_hp_fraction, read_party_level_sum,
    read_party_pokemon, read_bcd, count_bits,
)
from env.pokemon_env import ACTIONS

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ROM_PATH     = "pokemon_blue.gb"
STATE_PATH   = "init.state"
SAVE_DIR     = os.path.join("saves", "live")
FRAME_SKIP   = 16          # must match make_env() in train.py
DASHBOARD    = "PokAImon - Dashboard"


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


def checkpoint_label(path, steps):
    if steps > 0:
        return f"Model: {steps:,} training steps"
    return f"Model: {os.path.basename(path)}"


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def build_heatmap(all_time_tile_count, current_map_id, player_x, player_y):
    """Build a 340×400 exploration heatmap panel for the current map.

    Uses all-time visit counts (saved with the run, so they survive restarts)
    so the map fills in gradually — a record of everywhere the AI has been.

    Colour scale (INFERNO): black = never/rarely visited → purple → red →
    orange → yellow/white = most visited.
    """
    PANEL_W = 340
    PANEL_H = 400
    MAP_PX   = 300   # pixel size of the heatmap square

    panel = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)

    # Header: map name
    cv2.putText(panel, map_name(current_map_id), (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Filter tiles to current map
    map_tiles = {
        (x, y): c
        for (mid, x, y), c in all_time_tile_count.items()
        if mid == current_map_id
    }

    if not map_tiles:
        cv2.putText(panel, "Waiting for map data...", (30, 185),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 70, 70), 1)
    else:
        xs = [x for x, y in map_tiles]
        ys = [y for x, y in map_tiles]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w = max(max_x - min_x + 1, 1)
        h = max(max_y - min_y + 1, 1)

        # Build count grid and apply log scale (so sparse tiles are visible)
        grid = np.zeros((h, w), dtype=np.float32)
        for (x, y), c in map_tiles.items():
            grid[y - min_y, x - min_x] = c
        grid = np.log1p(grid)

        norm = np.zeros_like(grid, dtype=np.uint8)
        if grid.max() > 0:
            norm = (grid / grid.max() * 255).astype(np.uint8)

        colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

        # Scale to fit MAP_PX square, preserving aspect ratio
        scale = min(MAP_PX / w, MAP_PX / h)
        dw = max(int(w * scale), 1)
        dh = max(int(h * scale), 1)
        scaled = cv2.resize(colored, (dw, dh), interpolation=cv2.INTER_NEAREST)

        # Centre in panel below header
        x_off = (PANEL_W - dw) // 2
        y_off = 30 + (MAP_PX - dh) // 2
        panel[y_off:y_off + dh, x_off:x_off + dw] = scaled

        # White dot for current player position
        if min_x <= player_x <= max_x and min_y <= player_y <= max_y:
            dot_x = int((player_x - min_x) * scale) + x_off
            dot_y = int((player_y - min_y) * scale) + y_off
            dot_r = min(max(2, int(scale * 0.7)), 8)
            cv2.circle(panel, (dot_x, dot_y), dot_r + 1, (0, 0, 0), -1)    # outline
            cv2.circle(panel, (dot_x, dot_y), dot_r,     (255, 255, 255), -1)

    # Footer stats
    total_tiles = len(all_time_tile_count)
    total_maps  = len({mid for mid, x, y in all_time_tile_count})
    fy = MAP_PX + 38
    cv2.putText(panel, f"Tiles explored (all-time): {total_tiles:,}", (8, fy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
    cv2.putText(panel, f"Maps visited: {total_maps}", (8, fy + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)

    # Colourmap legend
    legend = np.linspace(0, 255, PANEL_W - 20, dtype=np.uint8).reshape(1, -1)
    legend_img = cv2.applyColorMap(legend, cv2.COLORMAP_INFERNO)[0]
    panel[fy + 30:fy + 44, 10:PANEL_W - 10] = legend_img
    cv2.putText(panel, "cold", (10, fy + 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
    cv2.putText(panel, "hot", (PANEL_W - 34, fy + 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)

    return panel


def build_hud(env, model_label, model_flash, action_name, last_save):
    """Stats panel shown above the heatmap (340 wide)."""
    mem = env.pyboy.memory
    W, H = 340, 190
    panel = np.zeros((H, W, 3), dtype=np.uint8)

    def line(y, text, color=(200, 200, 200), size=0.45):
        cv2.putText(panel, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1)

    cv2.circle(panel, (14, 16), 6, (0, 0, 220), -1)
    cv2.putText(panel, "LIVE", (26, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(panel, model_label, (70, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 255, 128) if model_flash else (160, 160, 160), 1)

    guide = env.guide
    line(48, f"Milestone {guide.milestone_index}: {guide.milestone_name}", (255, 220, 120))
    line(68, f"Heading for: {map_name(guide.target_map_id)}", (255, 220, 120), 0.42)

    party = mem[PARTY_COUNT]
    lead = read_party_pokemon(mem, 0) if party > 0 else {}
    status = "BATTLE" if is_in_battle(mem) else f"HP {int(read_party_hp_fraction(mem) * 100)}%"
    line(96, f"Badges {read_badges(mem)}/8   Party {party}   Lv sum {read_party_level_sum(mem)}"
             f"   Lead Lv {lead.get('level', 0)}")
    line(116, f"Pokedex {count_bits(mem, POKEDEX_OWNED_START, 19)}/151   "
              f"Money ${read_bcd(mem, MONEY_0, 3):,}   {status}",
         (0, 200, 255) if is_in_battle(mem) else (200, 200, 200))
    line(136, f"Where: {map_name(mem[MAP_ID])} ({mem[PLAYER_X]},{mem[PLAYER_Y]})")
    line(156, f"Steps played: {env.total_steps:,}   Action: {action_name}", (160, 160, 160), 0.42)
    saved = "never" if last_save is None else f"{int(time.time() - last_save)}s ago"
    line(176, f"Autosaved: {saved}   (Q / Esc = save & quit)", (110, 110, 110), 0.38)
    return panel


def show_dashboard(env, model_label, model_flash, action_name, last_save):
    mem = env.pyboy.memory
    hud = build_hud(env, model_label, model_flash, action_name, last_save)
    heat = build_heatmap(env.tile_visit_count, mem[MAP_ID], mem[PLAYER_X], mem[PLAYER_Y])
    cv2.imshow(DASHBOARD, np.vstack([hud, heat]))
    return cv2.waitKey(1) & 0xFF


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Game speed (1 = real Game Boy speed, 0 = unlimited)")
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
    parser.add_argument("--scale", type=int, default=4, help="Game window scale")
    parser.add_argument("--greedy", action="store_true",
                        help="Always take the model's top action instead of sampling")
    args = parser.parse_args()

    for path, name in [(ROM_PATH, "ROM"), (STATE_PATH, "initial save state")]:
        if not os.path.exists(path):
            raise SystemExit(f"ERROR: {name} not found at '{path}'.")

    env = PokemonBlueEnv(
        rom_path=ROM_PATH,
        init_state_path=STATE_PATH,
        max_steps=None,            # never truncate: the live run just keeps going
        frame_skip=FRAME_SKIP,
        window="SDL2",
        window_scale=args.scale,
        emulation_speed=args.speed,
        sound=not args.mute,
    )
    obs, _ = env.reset()
    if not args.fresh and env.load_progress(args.save_dir):
        print(f"Resumed live run from {args.save_dir} "
              f"({env.total_steps:,} steps, milestone '{env.guide.milestone_name}').")
        obs = env._get_obs()
    else:
        print("Starting a new live run from init.state.")

    # Model
    if args.model:
        model_path, model_steps = args.model, -1
    else:
        print("Waiting for a checkpoint from train.py...")
        model_path, model_steps = find_latest_checkpoint()
        while model_path is None:
            env.pyboy.tick(1, True)   # keep the window responsive while waiting
            model_path, model_steps = find_latest_checkpoint()
    print(f"Loading: {model_path}")
    model = load_model(model_path, env)
    label = checkpoint_label(model_path, model_steps)

    cv2.namedWindow(DASHBOARD, cv2.WINDOW_AUTOSIZE)

    last_check = time.time()
    model_flash_until = 0.0
    last_save = None
    steps_since_save = 0
    action_name = "-"

    print("Playing. Close the game window or press Q/Esc in the dashboard to save and quit.")
    try:
        while not env.window_closed:
            # Hot-reload newer checkpoints from a training run in the background.
            if not args.model and time.time() - last_check > args.check_interval:
                last_check = time.time()
                new_path, new_steps = find_latest_checkpoint()
                if new_path and (new_path, new_steps) != (model_path, model_steps):
                    print(f"New checkpoint: {new_path}")
                    model = load_model(new_path, env)
                    model_path, model_steps = new_path, new_steps
                    label = checkpoint_label(new_path, new_steps)
                    model_flash_until = time.time() + 3.0

            action, _ = model.predict(obs, deterministic=args.greedy)
            action_name = ACTIONS[int(action)]
            obs, _reward, _term, _trunc, _info = env.step(int(action))

            steps_since_save += 1
            if steps_since_save >= args.autosave_every:
                env.save_progress(args.save_dir)
                last_save = time.time()
                steps_since_save = 0

            key = show_dashboard(env, label, time.time() < model_flash_until,
                                 action_name, last_save)
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        env.save_progress(args.save_dir)
        print(f"Saved live run to {args.save_dir} ({env.total_steps:,} steps).")
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
