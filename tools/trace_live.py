"""Replay the live run from its last autosave and print every move.

    python tools/trace_live.py [steps] [save_dir]

Loads saves/live (game + maps) and saves/live/model.zip in a separate,
silent emulator (the running stream.py is not touched), plays `steps`
moves the way stream.py does (policy, autopilot, wall swap...), and prints
one line per move: map and square, what the policy chose, what was pressed
and why, the autopilot mode and plan.  Ends with the squares visited most.
"""

# PySDL2 warns on stderr that it uses its bundled SDL2; PowerShell shows that
# as a red NativeCommandError.  It's harmless, so hide it.
import warnings
warnings.filterwarnings("ignore", message="Using SDL2 binaries")

import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO

from env import PokemonBlueEnv
from env.maps import map_name
from env.memory import MAP_ID, PLAYER_X, PLAYER_Y
from env.pokemon_env import ACTIONS
import stream

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
save_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join("saves", "live")
env = PokemonBlueEnv(rom_path="pokemon_blue.gb", init_state_path="init.state", max_steps=None,
                     frame_skip=stream.FRAME_SKIP, live=False, sound=False,
                     continue_on_reset=True, stuck_reset_tiles=0)
env.reset()
if not env.load_progress(save_dir):
    raise SystemExit(f"No live save in {save_dir}")
model_path = os.path.join(save_dir, "model.zip")
stream.match_layout(env, model_path)
model = PPO.load(model_path, device="cpu")
obs = env._get_obs()
mem = env.pyboy.memory
counts = collections.Counter()
print("step  map                     x  y   ui          policy press  mode     plan     to_exit goal")
for i in range(steps):
    act, _ = model.predict(obs, deterministic=False)
    act = int(act)
    m, x, y = mem[MAP_ID], mem[PLAYER_X], mem[PLAYER_Y]
    counts[(m, x, y)] += 1
    obs, r, term, trunc, info = env.step(act)
    nav = env.nav
    flags = []
    if env._bumped:
        flags.append("wall-swap")
    if env._no_pp_pick:
        flags.append("no-pp")
    print(f"{i:4d}  {map_name(m)[:22]:22s} {x:3d} {y:3d}  {env.ui.name[:10]:10s}  "
          f"{ACTIONS[act]:6s} {ACTIONS[env.last_action]:6s} "
          f"{(env.autopilot_mode or 'policy') if env.autopilot_active else 'policy':8s} "
          f"{str(nav.step_dir or nav.explore_dir or nav.talk_action):8s} {nav.steps_to_exit:5d} "
          f"{nav.explore_goal}  cd={env._auto_cooldown} {' '.join(flags)} r={r:+.3f}")
print("\nmost visited squares:")
for (m, x, y), c in counts.most_common(12):
    print(f"   {map_name(m):24s} ({x},{y}) x{c}")
print(f"route: {[map_name(p) for p in env.nav.path]}  target {map_name(env.guide.target_map_id)}")
print(f"milestone: {env.guide.milestone_index} '{env.guide.milestone_name}'  hops={nav.hops}")
m, x, y = mem[MAP_ID], mem[PLAYER_X], mem[PLAYER_Y]
print(f"at {map_name(m)} ({x},{y})  exits={nav.exits}  mode={nav.mode}")
print(f"links: { {map_name(k): v for k, v in nav.graph.links.get(m, {}).items()} }")
print(f"blocked here: {nav._blocked_here(m)}")
from env import tiles as T
npcs = {(nx, ny) for _i, nx, ny in T.npc_sprites(mem)}
print(f"npcs: {sorted(npcs)}")
g = env.tile_map.grid(m)
if g is not None:
    bl = set(nav._blocked_here(m))
    chars = " .#gwL^s%N"
    print("map (@ you, N npc, X blocked, digits = distance field mod 10 where known):")
    for yy in range(g.shape[0]):
        row = ""
        for xx in range(g.shape[1]):
            if (xx, yy) == (x, y): row += "@"
            elif (xx, yy) in bl: row += "X"
            elif (xx, yy) in npcs: row += "N"
            else: row += chars[g[yy, xx]] if g[yy, xx] < len(chars) else "?"
        print("   " + row)
env.close()
