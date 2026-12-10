"""Print why the live run is (or isn't) on autopilot, from saves/live.

    python tools/diagnose_live.py [save_dir]

Loads the last autosave in a separate, silent emulator (the running
stream.py is not touched), plays a few B presses so the navigator settles,
then reports where it is, where the guide wants it to go, the planned route
and which autopilot condition is failing.
"""

# PySDL2 warns on stderr that it uses its bundled SDL2; PowerShell shows that
# as a red NativeCommandError.  It's harmless, so hide it.
import warnings
warnings.filterwarnings("ignore", message="Using SDL2 binaries")

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from env import PokemonBlueEnv
from env import tiles as T
from env.maps import map_name
from env.memory import MAP_ID, PLAYER_X, PLAYER_Y
from env.pokemon_env import ACTIONS

args = [a for a in sys.argv[1:] if not a.startswith("--map=")]
show_maps = [int(a[6:], 0) for a in sys.argv[1:] if a.startswith("--map=")]
save_dir = args[0] if args else os.path.join("saves", "live")
env = PokemonBlueEnv(rom_path="pokemon_blue.gb", init_state_path="init.state", max_steps=None,
                     frame_skip=24, live=False, sound=False, continue_on_reset=True,
                     stuck_reset_tiles=0)
env.reset()
if not env.load_progress(save_dir):
    raise SystemExit(f"No live save in {save_dir}")
for _ in range(8):
    env.step(ACTIONS.index("b"))

mem = env.pyboy.memory
nav = env.nav
m, x, y = mem[MAP_ID], mem[PLAYER_X], mem[PLAYER_Y]
grid = env.tile_map.grid(m)
known = 0.0 if grid is None else float((grid != T.UNKNOWN).mean())
g = env.guide
print(f"steps played      : {env.total_steps:,}")
print(f"map               : {map_name(m)} (id {m}) at x={x} y={y}")
print(f"milestone         : {g.milestone_index} '{g.milestone_name}'")
print(f"guide target      : {map_name(g.target_map_id)} (id {g.target_map_id})")
print(f"route             : {[f'{map_name(p)} ({p})' for p in nav.path]}  hops={nav.hops}")
print(f"route text        : {env.route_text()!r}")
print(f"exits to next map : {nav.exits}")
print(f"step dir / to exit: {nav.step_dir} / {nav.steps_to_exit}")
print(f"abilities         : {sorted(nav.abilities)}")
print(f"area seen         : {known:.0%}  entries={nav.map_entries.get(m, 0)}")
print(f"path all seen     : {nav.path_is_mapped(x, y, grid) if nav.steps_to_exit > 0 else 'n/a'}")
print(f"autopilot move    : {env._autopilot_check()}  (cooldown {env._auto_cooldown})")
print(f"blocked squares   : { {k: v for k, v in nav.blocked.items()} if hasattr(nav, 'blocked') else '-'}")
print(f"dead-end areas    : {sorted(map_name(d) for d in nav.dead_ends)}")
print(f"links from here   : { {map_name(k): v for k, v in nav.graph.links.get(m, {}).items()} }")
print(f"visited areas     : {sorted(map_name(v) for v in nav.graph.visited)}")
print(f"steps w/o new tile: {env.steps_since_new_tile}")
print("routes from other areas to the target (no start square):")
for other in sorted(nav.graph.visited):
    gr = env.tile_map.grid(other)
    seen = 0.0 if gr is None else float((gr != T.UNKNOWN).mean())
    p, h = nav.graph.route(other, g.target_map_id, nav.town, env.tile_map, None,
                           nav.abilities, {}, nav.badges)
    print(f"   {map_name(other):28s} seen {seen:4.0%}  -> {[map_name(q) for q in p[1:]]}  hops={h}")
    print(f"   {'':28s} links {[(map_name(k), v) for k, v in nav.graph.links.get(other, {}).items()]}")
if nav.dist is not None:
    d = nav.dist
    print(f"distance field    : reachable squares={int((d >= 0).sum())}, here={d[y, x] if 0 <= y < d.shape[0] and 0 <= x < d.shape[1] else 'off'}")
if grid is not None:
    chars = {T.UNKNOWN: " "}
    print("map of this area  : (@ = player, digits = tile class, blank = unseen)")
    for yy in range(grid.shape[0]):
        row = "".join("@" if (xx, yy) == (x, y) else chars.get(int(grid[yy, xx]), str(int(grid[yy, xx]) % 10))
                      for xx in range(grid.shape[1]))
        if row.strip():
            print("   " + row)
from env.world import reachable, _reaches
for sm in show_maps:
    gr = env.tile_map.grid(sm)
    print(f"\n== {map_name(sm)} (id {sm}) tiles: .=unseen 1 floor 2 wall 3 grass 4 water 5 ledge 6 warp 7 sign 8 tree")
    if gr is None:
        print("   (no tiles logged)")
        continue
    links = nav.graph.links.get(sm, {})
    for yy in range(gr.shape[0]):
        print("   " + "".join("." if v == T.UNKNOWN else str(int(v)) for v in gr[yy]))
    for frm, exits in links.items():
        start = set()
        from env.world import _exit_squares
        for e in exits:
            start.update(_exit_squares(gr, e))
        seen = reachable(gr, start, nav.abilities, set())
        ok = {map_name(to): any(_reaches(seen, gr, e) for e in ex) for to, ex in links.items() if to != frm}
        print(f"   entering from {map_name(frm)} at {exits}: can reach {ok}")
env.close()
