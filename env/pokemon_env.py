import io
import json
import os
import numpy as np
import cv2
import gymnasium
from gymnasium import spaces
from pyboy import PyBoy
from pyboy.utils import WindowEvent

from .memory import (
    MAP_ID, PLAYER_X, PLAYER_Y,
    PARTY_COUNT, BATTLE_FLAG,
    POKEDEX_OWNED_START, POKEDEX_SEEN_START,
    BADGES, read_badges, is_in_battle,
    read_party_hp_fraction, read_party_level_sum, read_party_xp_total,
    read_party_pokemon, read_bcd, count_bits,
    MONEY_0, PARTY_ADDRS, OFF_SPECIES, OFF_STATUS,
)
from .guide import GameGuide, event_reader
from .maps import map_name
from . import tiles as T
from . import ui as U
from . import battle as B
from . import world as Wd

_ROM_DATA = {}


def _rom_tables(rom_path):
    """Move data and Town Map positions, read from the ROM once per process."""
    if rom_path not in _ROM_DATA:
        with open(rom_path, "rb") as f:
            rom = f.read()
        _ROM_DATA[rom_path] = (B.MoveData(rom), Wd.TownMap(rom))
    return _ROM_DATA[rom_path]

BATTLE_STALL_STEPS = 40    # moves with no HP change before the fight gets help
W_JOY_IGNORE = 0xCD6B     # wJoyIgnore: buttons the game is ignoring (cutscenes)
ACTIONS = ['up', 'down', 'left', 'right', 'a', 'b', 'start']

PRESS = {
    'up':    WindowEvent.PRESS_ARROW_UP,
    'down':  WindowEvent.PRESS_ARROW_DOWN,
    'left':  WindowEvent.PRESS_ARROW_LEFT,
    'right': WindowEvent.PRESS_ARROW_RIGHT,
    'a':     WindowEvent.PRESS_BUTTON_A,
    'b':     WindowEvent.PRESS_BUTTON_B,
    'start': WindowEvent.PRESS_BUTTON_START,
}
RELEASE = {
    'up':    WindowEvent.RELEASE_ARROW_UP,
    'down':  WindowEvent.RELEASE_ARROW_DOWN,
    'left':  WindowEvent.RELEASE_ARROW_LEFT,
    'right': WindowEvent.RELEASE_ARROW_RIGHT,
    'a':     WindowEvent.RELEASE_BUTTON_A,
    'b':     WindowEvent.RELEASE_BUTTON_B,
    'start': WindowEvent.RELEASE_BUTTON_START,
}


class PokemonBlueEnv(gymnasium.Env):
    """Gymnasium environment wrapping PyBoy for Pokemon Blue.

    Observation space:
        "screen"         — (36, 40, 1) uint8 grayscale downscaled Game Boy screen
        "memory_features"— (17,) float32 normalised game-state vector
                           [0-14] game state, [15] guide progress, [16] target map
        "tiles"          — (10, 9, 9) float32 map around the player (tile_obs=True):
                           one plane per tile type (walkable, wall, grass, water,
                           ledge, warp, sign, cut tree, NPC) plus a plane that is
                           1 for squares never stood on and fades with visits.
                           All zeros in battle.  See env/tiles.py.
        "ui"             — (20,) float32 what the game's UI is showing
                           (ui_obs=True): walking / text box / start menu /
                           yes-no / list / party / battle menu / move list /
                           battle text / naming screen / other menu, whether
                           it is waiting for A, the menu cursor's position,
                           whether the highlighted move has PP, both HP bars
                           and how long the state has lasted.  See env/ui.py.
        "battle"         — (74,) float32 what our moves do (battle_obs=True):
                           for each of the 4 moves (and the one under the
                           cursor) its power, damaging or status, type
                           effectiveness against the foe, STAB, PP, accuracy,
                           what a status move does, and which move is best.
                           All zeros outside battle.  See env/battle.py.
        "world"          — (22,) float32 where to go (world_obs=True): which
                           exit of this map leads toward the guide's target,
                           which way to step to reach it, how far it is, how
                           many areas away the target is, the target's
                           direction on the Town Map and what kind of area
                           this is.  See env/world.py.

    Action space:
        Discrete(7): up / down / left / right / a / b / start

    Training vs live play:
        Training (default) runs headless, silent and as fast as possible.
        Live play (live=True, usually with sound=True) ticks one frame at a
        time, rendering and sampling audio every frame, and calls
        frame_callback after each one so a viewer can draw it and pace it.
        max_steps=None means the episode never truncates.

    continue_on_reset:
        When True, reset() keeps playing from the current game state instead
        of reloading the starting save state (the first reset always loads it).
        Episode boundaries then only mark PPO update points, so the game itself
        never "jumps back" to Pallet Town.  If an episode visited fewer than
        stuck_reset_tiles distinct tiles the env is assumed stuck and restarts
        from the save state.
    """

    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        rom_path: str,
        init_state_path: str,
        max_steps: int | None = 2048,
        frame_skip: int = 24,
        screen_size: tuple = (36, 40),   # (height, width)
        render_mode: str = "rgb_array",
        instance_id: int = 0,
        exploration_reward_scale: float = 0.05,
        level_reward_scale: float = 1.0,
        badge_reward: float = 5.0,
        pokedex_reward_scale: float = 0.5,
        run_penalty: float = 0.0,
        battle_step_reward: float = 0.0,
        xp_reward_scale: float = 0.001,
        money_reward_scale: float = 0.0005,
        live: bool = False,
        sound: bool = False,
        continue_on_reset: bool = False,
        stuck_reset_tiles: int = 10,
        tile_obs: bool = True,
        ui_obs: bool = True,
        menu_stuck_penalty: float = 0.005,
        menu_stuck_steps: int = 12,
        battle_obs: bool = True,
        world_obs: bool = True,
        damage_reward_scale: float = 1.0,
        nav_step_reward: float = 0.02,
        nav_map_reward: float = 1.0,
        whiteout_penalty: float = 2.0,
        autopilot: bool = True,
        reveal_reward: float = 0.004,
        reveal_reward_cap: float = 0.04,
        wall_bump_penalty: float = 0.003,
        dead_end_penalty: float = 0.5,
    ):
        super().__init__()

        self.rom_path = rom_path
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.screen_size = screen_size  # (H, W)
        self.render_mode = render_mode
        self.instance_id = instance_id

        self.exploration_reward_scale = exploration_reward_scale
        self.level_reward_scale = level_reward_scale
        self.badge_reward = badge_reward
        self.pokedex_reward_scale = pokedex_reward_scale
        self.run_penalty = run_penalty
        self.battle_step_reward = battle_step_reward
        self.xp_reward_scale = xp_reward_scale
        self.money_reward_scale = money_reward_scale
        self.menu_stuck_penalty = menu_stuck_penalty
        self.menu_stuck_steps = menu_stuck_steps
        self.damage_reward_scale = damage_reward_scale
        self.nav_step_reward = nav_step_reward
        self.nav_map_reward = nav_map_reward
        self.whiteout_penalty = whiteout_penalty
        # Autopilot: on a mapped area with a known way to the next exit, walk
        # the planned route instead of the policy's move (see _autopilot_move).
        self.autopilot = autopilot
        # Curiosity: a little reward for every square seen for the first
        # time (anywhere on screen, not just stood on), so unexplored parts
        # of an area are worth going to look at.
        self.reveal_reward = reveal_reward
        self.reveal_reward_cap = reveal_reward_cap
        self._revealed = 0
        # Walking into a square already known to be a wall is swapped for a
        # useful move and costs a little (see _avoid_known_wall).
        self.wall_bump_penalty = wall_bump_penalty
        # Going into an explored area that leads nowhere new costs this once
        # (on top of the route reward, which refunds on the way out).
        self.dead_end_penalty = dead_end_penalty
        self._prev_dead_ends = set()
        self._bumped = False
        self.wall_swaps = 0
        self.autopilot_active = False
        self.autopilot_mode = None        # "route" / "explore" while driving
        self._battle_stall, self._battle_sig = 0, None
        self.last_action = 0
        self._auto_fail = 0
        self._auto_cooldown = 0
        self._auto_last_pos = None

        # Load initial save state bytes once — avoids filesystem access during rollouts
        with open(init_state_path, "rb") as f:
            self.init_state_bytes = f.read()

        self.live = live
        self.continue_on_reset = continue_on_reset
        self.stuck_reset_tiles = stuck_reset_tiles
        self._has_loaded_state = False
        # Optional hook called after every emulated frame in live mode
        # (draw the frame, queue its audio, pace to real time).  fn() -> None
        self.frame_callback = None
        self.total_steps: int = 0   # steps across all episodes / sessions
        self.whiteouts: int = 0     # times the whole party has fainted (persisted)
        self.play_seconds: float = 0.0  # real time the live run has been playing (persisted)
        self.play_seconds_saved = True  # False when an old save had no timer yet
        self._wiped = False

        # Always headless and unthrottled: a live viewer draws the screen,
        # plays the audio and paces frames itself via frame_callback.
        self.pyboy = PyBoy(rom_path, window="null", sound_emulated=sound)
        self.pyboy.set_emulation_speed(0)
        # Evolution: the game cancels it if B is held during the animation
        # (EvolveMon, pret/pokered engine/movie/evolution.asm, bank 0x1E).
        # Hooks flag when it starts and ends so step() never presses B then.
        self.evolving = False
        self.healing = False              # heading to a Pokemon Center
        self._nav_errors = set()
        self._heal_key, self._heal_center = None, None
        self._evo_b_blocked = False
        self.pyboy.hook_register(0x1E, 0x7DE9, self._evo_hook, True)    # EvolveMon
        self.pyboy.hook_register(0x1E, 0x7E81, self._evo_hook, False)   # .done
        self.pyboy.hook_register(0x1E, 0x7EA9, self._evo_hook, False)   # .evolutionCancelled

        # Spaces
        # memory_features is 17 elements:
        #   [0-14]  game-state scalars (unchanged)
        #   [15]    guide progress  — normalised milestone index from GameGuide
        #   [16]    guide target    — next target map ID / 255.0
        self.tile_obs = tile_obs
        self.ui_obs = ui_obs
        self.battle_obs = battle_obs
        self.set_world_obs(world_obs)
        self.action_space = spaces.Discrete(len(ACTIONS))

        # Guide agent — persists across episodes; tracks game progression
        # milestones and provides observation hints + milestone bonuses.
        self.guide = GameGuide()
        # What moves do (ROM move table + type chart) and where areas are.
        self.move_data, town_map = _rom_tables(rom_path)
        # World graph + route to the guide's target + path to the next exit.
        # Persists across episodes and is saved with the live run.
        self.nav = Wd.Navigator(town_map)
        self.moves = []                    # last read battle moves (dashboard)

        # Episode tracking (initialised properly in reset())
        self.visited_tiles: set = set()
        self.tile_visit_count: dict = {}   # tile -> visit count (for count-based reward)
        # What every square seen so far is (walkable, wall, grass, ...), per
        # map.  Persists across episodes and is saved with the live run.
        self.tile_map = T.TileMap()
        self.view = None                   # last read_view(): squares on screen
        self._tiles_map, self._tiles_settled = -1, 0
        self._frames = 0                  # frames emulated so far
        self._tiles_map_frame = 0         # frame the current map id was first seen
        # What the game's UI shows (menu, text box, battle menu, ...) and for
        # how many steps it has shown it.
        self.ui = U.UIState()
        self.ui_steps: int = 0
        # visited_maps is intentionally NOT reset between episodes — each map_id
        # can only ever award the +2.0 new-map bonus ONCE across the entire
        # training run.  This prevents the agent from farming the same
        # Pallet Town → Route 1 → Viridian City loop every episode and forces
        # it to always push toward genuinely unexplored territory.
        self.visited_maps: set = set()
        self.current_step: int = 0
        self.steps_since_new_tile: int = 0
        self.prev_badges: int = 0
        self.prev_level_sum: int = 0
        self.prev_pokedex_count: int = 0
        self.prev_battle_flag: int = 0
        self.prev_xp_total: int = 0
        self.xp_at_battle_start: int = 0   # XP snapshot when battle began
        self.prev_money: int = 0
        self.prev_tile = None
        self.prev_enemy_hp: float = 0.0
        self.prev_nav = None               # (map, x, y, hops, target, field key)
        self._best_hops = float("inf")     # fewest areas to the target so far
        self._pending_hops = None          # (hops before a map change, new map)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        options = options or {}
        looks_stuck = len(self.visited_tiles) < self.stuck_reset_tiles
        keep_playing = (
            self.continue_on_reset
            and self._has_loaded_state
            and not looks_stuck
            and not options.get("from_start", False)
        )
        if not keep_playing:
            self.pyboy.load_state(io.BytesIO(self.init_state_bytes))
            self._has_loaded_state = True
            # Tick a few frames to let the game stabilise after state load
            self.pyboy.tick(4, False)

        # Reset per-episode trackers.
        # NOTE: tile_visit_count, visited_maps, and guide state are intentionally
        # NOT reset — they accumulate globally so the agent is always pushed
        # toward genuinely unexplored tiles/maps/milestones.
        self.visited_tiles = set()
        # self.visited_maps  ← NOT reset; persists across episodes
        self.guide.reset()  # no-op by design; call kept for interface clarity
        self.current_step = 0
        self.steps_since_new_tile = 0
        self.prev_tile = None
        self.prev_nav = None
        self._sync_trackers()

        return self._get_obs(), {}

    def _sync_trackers(self):
        """Snapshot game-state counters so rewards are measured from here."""
        self.prev_badges = read_badges(self.pyboy.memory)
        self.prev_level_sum = read_party_level_sum(self.pyboy.memory)
        self.prev_pokedex_count = count_bits(self.pyboy.memory, POKEDEX_OWNED_START, 19)
        self.prev_battle_flag = 0
        self.prev_xp_total = read_party_xp_total(self.pyboy.memory)
        self.xp_at_battle_start = self.prev_xp_total
        self.prev_money = read_bcd(self.pyboy.memory, MONEY_0, 3)

    def step(self, action: int):
        if self.autopilot:
            # A step takes ~17 frames and actions are 16, so the player is
            # often still mid-step (and its coordinates not yet updated) when
            # a move ends.  Let that step finish before planning the next.
            self._finish_walk()
        self._track_battle_stall()
        auto = self._autopilot_move()
        self.autopilot_active = auto is not None
        if auto is None:
            self.autopilot_mode = None
        self._bumped = False
        self._no_pp_pick = False
        self._move_pick = None
        self._evo_b_blocked = False
        if self.evolving and ACTIONS[int(action)] == "b":
            action = ACTIONS.index("a")       # never cancel an evolution
            self._evo_b_blocked = True
        if auto is not None:
            action = auto
        else:
            if (ACTIONS[int(action)] == "start" and self.autopilot
                    and not is_in_battle(self.pyboy.memory) and self.ui.state == U.FREE):
                # The start menu does nothing for the AI out of battle yet
                # (it opened and closed it for minutes at a time): B instead.
                action = ACTIONS.index("b")
            action = self._avoid_known_wall(int(action))
            action = self._avoid_empty_move(int(action))
            self._move_pick = self._picked_move(int(action))
        self.last_action = int(action)
        self._press_action(action)
        if self.autopilot_active:
            self._finish_walk()

        obs = self._get_obs()
        reward = self._compute_reward()

        self.current_step += 1
        self.total_steps += 1
        mem = self.pyboy.memory
        wiped = mem[PARTY_COUNT] > 0 and read_party_hp_fraction(mem) == 0.0
        if wiped and not self._wiped:
            self.whiteouts += 1
            reward -= self.whiteout_penalty
        self._wiped = wiped
        terminated = False
        truncated = self.max_steps is not None and self.current_step >= self.max_steps

        info = {
            "visited_tiles": len(self.visited_tiles),
            "badges": self.prev_badges,
            "level_sum": self.prev_level_sum,
            "pokedex": self.prev_pokedex_count,
            "guide_milestone": self.guide.milestone_index,
            "guide_name": self.guide.milestone_name,
            "whiteouts": self.whiteouts,
            "ui": self.ui.name,
            "next_area": self.nav.next_map(),
            "autopilot": self.autopilot_active,
            "steps_to_exit": self.nav.steps_to_exit,
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        rgb = np.array(self.pyboy.screen.image)  # (144, 160, 3)
        if self.render_mode == "rgb_array":
            return rgb
        # "human" mode: nothing extra — PyBoy window=null, caller must handle display
        return rgb

    def close(self):
        self.pyboy.stop()

    def set_tile_obs(self, on: bool) -> None:
        """Include the "tiles" map in observations or not.  Models trained
        before it existed need it off; call before wrapping the env."""
        self.tile_obs = on
        self._build_observation_space()

    def set_ui_obs(self, on: bool) -> None:
        """Include the "ui" vector in observations or not (same idea)."""
        self.ui_obs = on
        self._build_observation_space()

    def set_world_obs(self, on: bool) -> None:
        self.world_obs = on
        self._build_observation_space()

    def set_obs_keys(self, keys) -> None:
        """Match a checkpoint's observation layout (a set of obs names)."""
        self.tile_obs = "tiles" in keys
        self.ui_obs = "ui" in keys
        self.battle_obs = "battle" in keys
        self.world_obs = "world" in keys
        self._build_observation_space()

    def _build_observation_space(self) -> None:
        H, W = self.screen_size
        obs = {
            "screen": spaces.Box(low=0, high=255, shape=(H, W, 1), dtype=np.uint8),
            "memory_features": spaces.Box(low=0.0, high=1.0, shape=(17,), dtype=np.float32),
        }
        if self.tile_obs:
            obs["tiles"] = spaces.Box(low=0.0, high=1.0,
                                      shape=(T.OBS_CHANNELS, T.OBS_SIZE, T.OBS_SIZE),
                                      dtype=np.float32)
        if self.ui_obs:
            obs["ui"] = spaces.Box(low=0.0, high=1.0, shape=(U.OBS_SIZE,), dtype=np.float32)
        if self.battle_obs:
            obs["battle"] = spaces.Box(low=0.0, high=1.0, shape=(B.OBS_SIZE,), dtype=np.float32)
        if self.world_obs:
            obs["world"] = spaces.Box(low=0.0, high=1.0, shape=(Wd.OBS_SIZE,), dtype=np.float32)
        self.observation_space = spaces.Dict(obs)

    def tile_log_json(self) -> dict:
        """The per-map tile log in its saved (readable) form."""
        return self.tile_map.to_json(map_name)

    def world_map_json(self) -> dict:
        """How the areas seen so far connect (readable form)."""
        return self.nav.graph.to_json(map_name)

    def route_text(self) -> str:
        """Next area on the way to the guide's target, e.g. 'Route 1 (north)'."""
        return self.nav.describe(map_name)

    # ------------------------------------------------------------------
    # Save / resume (live play)
    # ------------------------------------------------------------------

    def save_progress(self, directory: str) -> None:
        """Write the emulator state plus exploration/guide memory to disk.

        Files are written to a temp name and swapped in, so a crash mid-save
        never leaves a half-written save behind.  The previous save is kept
        as *.bak.
        """
        os.makedirs(directory, exist_ok=True)
        state_path = os.path.join(directory, "game.state")
        meta_path = os.path.join(directory, "progress.json")

        buf = io.BytesIO()
        self.pyboy.save_state(buf)
        meta = {
            "total_steps": self.total_steps,
            "whiteouts": self.whiteouts,
            "play_seconds": round(self.play_seconds, 1),
            "visited_maps": sorted(int(m) for m in self.visited_maps),
            "tile_visit_count": [[int(m), int(x), int(y), int(c)]
                                 for (m, x, y), c in self.tile_visit_count.items()],
            "guide": self.guide.state_dict(),
            "map_entries": [[int(m), int(c)] for m, c in self.nav.map_entries.items()],
        }

        tiles_path = os.path.join(directory, "tile_map.json")
        world_path = os.path.join(directory, "world_map.json")
        for path, data, mode in ((state_path, buf.getvalue(), "wb"),
                                 (meta_path, json.dumps(meta), "w"),
                                 (tiles_path, json.dumps(self.tile_log_json(), indent=1), "w"),
                                 (world_path, json.dumps(self.world_map_json(), indent=1), "w")):
            tmp = path + ".tmp"
            with open(tmp, mode) as f:
                f.write(data)
            if os.path.exists(path):
                os.replace(path, path + ".bak")
            os.replace(tmp, path)

    def load_progress(self, directory: str) -> bool:
        """Resume from save_progress() output.  Returns False if none exists."""
        state_path = os.path.join(directory, "game.state")
        meta_path = os.path.join(directory, "progress.json")
        if not (os.path.exists(state_path) and os.path.exists(meta_path)):
            return False

        with open(state_path, "rb") as f:
            self.pyboy.load_state(io.BytesIO(f.read()))
        with open(meta_path) as f:
            meta = json.load(f)

        self._has_loaded_state = True
        self.total_steps = meta.get("total_steps", 0)
        self.whiteouts = meta.get("whiteouts", 0)
        self.play_seconds = float(meta.get("play_seconds", 0.0))
        self.play_seconds_saved = "play_seconds" in meta
        self.visited_maps = set(meta.get("visited_maps", []))
        self.tile_visit_count = {(m, x, y): c
                                 for m, x, y, c in meta.get("tile_visit_count", [])}
        self.guide.load_state_dict(meta.get("guide", {}))
        tiles_path = os.path.join(directory, "tile_map.json")
        if os.path.exists(tiles_path):
            with open(tiles_path) as f:
                self.tile_map = T.TileMap.from_json(json.load(f))
        world_path = os.path.join(directory, "world_map.json")
        if os.path.exists(world_path):
            with open(world_path) as f:
                self.nav.graph = Wd.WorldGraph.from_json(json.load(f))
        self.nav.map_entries = {m: c for m, c in meta.get("map_entries", [])}
        for a, b, n in T.repair_warp_smears(self.tile_map, self.nav.graph.links):
            print(f"Tile map: cleared {n} squares of map {a} copied from map {b} during a warp")
        # Every square it has walked on is walkable, whatever the screen said.
        for (m, x, y) in self.tile_visit_count:
            self.tile_map.mark_walked(m, x, y)
        self.nav.map_id = -1
        self.pyboy.tick(1, True)
        self._sync_trackers()
        self.prev_battle_flag = self.pyboy.memory[BATTLE_FLAG]
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _press_action(self, action_idx: int):
        """Hold a button for 8 frames, release, then idle for the remainder.
        The final tick uses render=True so pyboy.screen.image is fresh for
        the next observation read.
        """
        btn = ACTIONS[action_idx]
        self.pyboy.send_input(PRESS[btn])
        self._tick(8, render=False)
        self.pyboy.send_input(RELEASE[btn])
        self._tick(self.frame_skip - 9, render=False)  # all but last frame headless
        self._tick(1, render=True)                     # final frame updates screen buffer

    def _tick(self, frames: int, render: bool):
        self._frames += frames
        if not self.live:
            self.pyboy.tick(frames, render)
            return
        # Live: one frame at a time so every frame is rendered and its audio
        # sampled (PyBoy only samples sound on the last frame of a
        # multi-frame tick).
        for _ in range(frames):
            self.pyboy.tick(1, True, True)
            if self.frame_callback is not None:
                self.frame_callback()

    def _get_obs(self) -> dict:
        self._update_tiles()
        self._update_ui()
        mem = self.pyboy.memory
        self._nav_update(mem)
        battle_vec, self.moves = B.obs_vector(mem, self.move_data,
                                              self.ui.state == U.BATTLE_MOVES)
        obs = {
            "screen": self._get_screen_obs(),
            "memory_features": self._get_memory_features(),
        }
        if self.tile_obs:
            obs["tiles"] = T.local_obs(self.view, self._novelty())
        if self.ui_obs:
            obs["ui"] = U.obs_vector(self.ui, self.ui_steps)
        if self.battle_obs:
            obs["battle"] = battle_vec
        if self.world_obs:
            obs["world"] = self.nav.obs_vector(mem)
        return obs

    def _update_ui(self) -> None:
        """Read what the UI shows and count how long it has shown it."""
        ui = U.read_ui(self.pyboy.memory)
        same = ui.state == self.ui.state
        self.ui_steps = self.ui_steps + 1 if same else 0
        self.ui = ui

    def _update_tiles(self) -> None:
        """Read what is on screen and add it to the per-map tile log.

        In battle the view is cleared.  During text boxes, menus or mid-step
        the screen buffer isn't the plain map, so the last good view is kept.
        """
        mem = self.pyboy.memory
        if not T.overworld_visible(mem):
            self.view = None
            return
        if not T.overworld_settled(mem):
            return
        # Right after a warp the map id has changed but the screen can still
        # show the previous map for a few steps; logging it then would paint
        # the old area into the new one.  Wait until the map has been
        # settled for a few steps.
        m = mem[MAP_ID]
        if m != self._tiles_map:
            self._tiles_map, self._tiles_settled = m, 0
            self._tiles_map_frame = self._frames
        self._tiles_settled += 1
        # Settled checks can come twice a step (after the move and after the
        # walk finishes), so also insist on ~1.5 s of frames since the map id
        # changed: the old screen lingers for about 33.
        if self._tiles_settled < 4 or self._frames - self._tiles_map_frame < 96:
            return
        view = T.read_view(mem)
        if self.tile_map.record(mem, view):
            self.view = view
            self._revealed += self.tile_map.new_squares

    def _novelty(self) -> np.ndarray:
        """1 / sqrt(1 + times stood on) for each square of the 9x9 window."""
        mem = self.pyboy.memory
        m, px, py = mem[MAP_ID], mem[PLAYER_X], mem[PLAYER_Y]
        r = T.OBS_RADIUS
        out = np.ones((T.OBS_SIZE, T.OBS_SIZE), dtype=np.float32)
        counts = self.tile_visit_count
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                c = counts.get((m, px + dx, py + dy), 0)
                if c:
                    out[dy + r, dx + r] = 1.0 / np.sqrt(1 + c)
        return out

    def _get_screen_obs(self) -> np.ndarray:
        """Capture Game Boy screen, convert to grayscale, resize to screen_size."""
        rgb = np.array(self.pyboy.screen.image)       # (144, 160, 3)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)  # (144, 160)
        H, W = self.screen_size
        resized = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)  # (H, W)
        return resized[:, :, np.newaxis]  # (H, W, 1)

    def _get_memory_features(self) -> np.ndarray:
        """Build a 17-element float32 observation vector from game memory."""
        mem = self.pyboy.memory

        badges      = read_badges(mem)
        party_count = mem[PARTY_COUNT]
        hp_frac     = read_party_hp_fraction(mem)
        level_sum   = read_party_level_sum(mem)
        owned       = count_bits(mem, POKEDEX_OWNED_START, 19)
        seen        = count_bits(mem, POKEDEX_SEEN_START, 19)
        map_id      = mem[MAP_ID]
        px          = mem[PLAYER_X]
        py          = mem[PLAYER_Y]
        in_battle   = float(is_in_battle(mem))
        unique_tiles = len(self.visited_tiles)

        # Lead Pokemon info (slot 0)
        lead = read_party_pokemon(mem, 0) if party_count > 0 else {}
        lead_level   = lead.get("level", 0)
        lead_healthy = float(lead.get("status", 1) == 0)
        lead_species = lead.get("species", 0)

        money = read_bcd(mem, MONEY_0, 3)

        features = np.array([
            badges       / 8.0,                       # 0  badge count
            party_count  / 6.0,                       # 1  team size
            hp_frac,                                  # 2  mean HP fraction
            lead_level   / 100.0,                     # 3  lead Pokemon level
            level_sum    / 600.0,                     # 4  total party levels
            owned        / 151.0,                     # 5  Pokedex owned
            seen         / 151.0,                     # 6  Pokedex seen
            map_id       / 255.0,                     # 7  current map
            px           / 255.0,                     # 8  player X tile
            py           / 255.0,                     # 9  player Y tile
            in_battle,                                # 10 battle flag
            min(unique_tiles / 2000.0, 1.0),          # 11 exploration count
            lead_healthy,                             # 12 lead status OK
            lead_species / 151.0,                     # 13 lead species
            min(money    / 999999.0, 1.0),            # 14 money
            self.guide.progress,                      # 15 guide: milestone progress [0,1]
            self.guide.target_map_id / 255.0,         # 16 guide: next target map
        ], dtype=np.float32)

        return features

    def _compute_reward(self) -> float:
        mem = self.pyboy.memory

        # Tiny per-step cost — just enough to avoid doing nothing being free.
        reward = -0.001

        # --- Count-based exploration reward ---
        # Paid only for stepping onto a square (standing still or bumping
        # into a wall earns nothing), scale / sqrt(times stood there).  The
        # count is global, so squares walked over thousands of times are
        # worth almost nothing and the pull is always toward new ground.
        # (The old version paid a floor of 0.01 every step, even standing
        # still, which made loitering anywhere familiar worth more than the
        # step cost.)
        tile = (mem[MAP_ID], mem[PLAYER_X], mem[PLAYER_Y])
        prev = self.prev_tile
        moved = prev is not None and tile != prev
        self.prev_tile = tile
        if moved and prev[0] == tile[0] and abs(tile[1] - prev[1]) + abs(tile[2] - prev[2]) == 1:
            self.tile_map.mark_walked(*tile)       # a real one-square step: walkable
        if moved:
            raw_count = self.tile_visit_count.get(tile, 0) + 1
            self.tile_visit_count[tile] = raw_count
            reward += self.exploration_reward_scale / np.sqrt(raw_count)
        elif tile not in self.tile_visit_count:
            self.tile_visit_count[tile] = 1

        # Track truly new tiles (used for stuck detection only).  Battles,
        # text boxes and menus don't count as time spent stuck.
        walking = not is_in_battle(mem) and self.ui.state == U.FREE
        if tile not in self.visited_tiles:
            self.visited_tiles.add(tile)
            self.steps_since_new_tile = 0
        elif self.prev_nav is not None and self.prev_nav[0] != tile[0]:
            self.steps_since_new_tile = 0       # moved on to another area
        elif walking and not self.autopilot_active:
            self.steps_since_new_tile += 1

        # Stuck penalty — grows the longer the agent walks around without
        # reaching a square it hasn't been on this episode.
        if self.steps_since_new_tile > 300:
            reward -= 0.01
        elif self.steps_since_new_tile > 150:
            reward -= 0.003

        # --- Picked a direction into a known wall (swapped in step()) ---
        if self._bumped:
            reward -= self.wall_bump_penalty
        if self._no_pp_pick:
            reward -= 3 * self.wall_bump_penalty

        if self._evo_b_blocked:
            reward -= 0.02          # tried to cancel an evolution
        # --- Type matchups: which move it chose against this foe ---
        # Super effective +0.05, not very effective -0.02, no effect -0.05;
        # a status move (no damage) is neutral.  Only when a damaging move
        # with PP and a better matchup was available does a weak pick cost.
        if self._move_pick is not None:
            reward += self._matchup_reward(self._move_pick)
            self._move_pick = None

        # --- Seeing new ground ---
        if self._revealed:
            reward += min(self._revealed * self.reveal_reward, self.reveal_reward_cap)
            self._revealed = 0

        # --- Route progress (env/world.py) ---
        # Getting closer to the exit that leads toward the guide's target
        # pays nav_step_reward per step, moving away costs the same, so going
        # back and forth earns nothing.  Crossing into a map that is closer
        # to the target (fewer areas away) pays nav_map_reward per area;
        # going the wrong way costs it.
        reward += self._route_reward(mem)

        # --- New map bonus ---
        # Strong one-off reward the first time the agent enters any map ID
        # (new route, building, cave).  visited_maps is global (never reset)
        # so this fires at most once per map across the whole training run,
        # permanently forcing the agent to push toward new territory.
        map_id = mem[MAP_ID]
        if map_id not in self.visited_maps:
            self.visited_maps.add(map_id)
            reward += 2.0

        # Read badges once; reused for guide update, badge delta, and run-penalty.
        badges = read_badges(mem)

        # --- Guide milestone bonus ---
        # The GameGuide checks whether the badge/map state matches the next
        # walkthrough milestone and fires a large one-time bonus reward when
        # a milestone is first reached.  This creates a clear reward signal
        # aligned with actual game progression (gyms, story gates, etc.).
        guide_bonus = self.guide.update(mem[BADGES], self.visited_maps, event_reader(mem))
        if guide_bonus > 0:
            reward += guide_bonus

        # --- Stuck in a menu ---
        # Outside battle, sitting in a menu the bot opened itself (start
        # menu, bag, party, naming screen, ...) for more than a few moves
        # costs a little each step, so it learns to close menus with B
        # instead of idling in them.  Battle menus and dialogue are exempt.
        if (not is_in_battle(mem) and self.ui.state in U.SELF_OPENED
                and self.ui_steps >= self.menu_stuck_steps):
            reward -= self.menu_stuck_penalty

        # --- Battle participation reward (off by default) ---
        # It used to pay 0.02 per step in battle, which made dragging a
        # battle out (Tail Whip forever) worth more than winning it.
        if is_in_battle(mem):
            reward += self.battle_step_reward

        # --- Damage dealt ---
        # Knocking the foe's HP down pays damage_reward_scale per full HP
        # bar, so damaging, super-effective moves pay off and status moves
        # only pay off when they help win.  (A new foe coming out with full
        # HP is not a loss.)
        if is_in_battle(mem):
            enemy_hp = self.ui.enemy_hp
            if self.prev_battle_flag != 0 and enemy_hp < self.prev_enemy_hp:
                reward += (self.prev_enemy_hp - enemy_hp) * self.damage_reward_scale
            self.prev_enemy_hp = enemy_hp
        else:
            self.prev_enemy_hp = 0.0

        # --- Badges ---
        badge_delta = badges - self.prev_badges
        if badge_delta > 0:
            reward += badge_delta * self.badge_reward
            self.prev_badges = badges

        # --- Party level sum ---
        level_sum = read_party_level_sum(mem)
        level_delta = level_sum - self.prev_level_sum
        if level_delta > 0:
            reward += level_delta * self.level_reward_scale
            self.prev_level_sum = level_sum

        # --- XP gained ---
        # XP increases every time an enemy is defeated, not just on level-up.
        # This gives the agent tight, frequent feedback for actually winning
        # battles rather than running — the key signal for game progression.
        xp_total = read_party_xp_total(mem)
        xp_delta = xp_total - self.prev_xp_total
        if xp_delta > 0:
            reward += xp_delta * self.xp_reward_scale
            self.prev_xp_total = xp_total

        # --- Money gained ---
        # Money increases when defeating trainers.  Rewards engaging with
        # the overworld trainer fights that gate gym progression.
        money = read_bcd(mem, MONEY_0, 3)
        money_delta = money - self.prev_money
        if money_delta > 0:
            reward += money_delta * self.money_reward_scale
            self.prev_money = money

        # --- Pokedex (owned) ---
        owned = count_bits(mem, POKEDEX_OWNED_START, 19)
        pokedex_delta = owned - self.prev_pokedex_count
        if pokedex_delta > 0:
            reward += pokedex_delta * self.pokedex_reward_scale
            self.prev_pokedex_count = owned

        # (Whiting out costs whiteout_penalty once, in step().)

        # --- Battle win bonus + run penalty ---
        # xp_at_battle_start is set when battle begins (flag 0→nonzero) and
        # compared against xp_total when battle ends (flag nonzero→0).  This
        # spans the full battle regardless of how many steps the XP animation
        # takes, making it immune to frame-skip timing issues.
        cur_battle_flag = mem[BATTLE_FLAG]
        if self.prev_battle_flag == 0 and cur_battle_flag != 0:
            # Battle just started — snapshot XP so we can measure the gain.
            self.xp_at_battle_start = xp_total

        if self.prev_battle_flag != 0 and cur_battle_flag == 0:
            # Battle just ended.
            xp_gained_in_battle = xp_total > self.xp_at_battle_start
            no_level_gain = (read_party_level_sum(mem) == self.prev_level_sum)
            no_dex_gain   = (count_bits(mem, POKEDEX_OWNED_START, 19) == self.prev_pokedex_count)
            if xp_gained_in_battle:
                # Bonus for actually winning — on top of the per-XP reward.
                reward += 1.0
            elif no_level_gain and no_dex_gain:
                # No XP, no level, no catch → agent fled or was wiped.
                reward += self.run_penalty

        self.prev_battle_flag = cur_battle_flag

        return reward

    def _finish_walk(self, max_frames: int = 24) -> None:
        mem = self.pyboy.memory
        if mem[T.W_WALK_COUNTER] == 0 or is_in_battle(mem):
            return
        n = 0
        while mem[T.W_WALK_COUNTER] != 0 and n < max_frames:
            self._tick(1, render=False)
            n += 1
        self._tick(1, render=True)
        self._update_tiles()
        self._nav_update(mem)

    def _avoid_known_wall(self, action: int) -> int:
        """If the policy walks into a square the tile log already knows is a
        wall (or water / a cut tree it can't get past yet, or the door of an
        explored dead end), press a direction
        that can move instead: the route's next step if that is one, else a
        random open direction.  The policy's own choice is still what PPO
        learns from, and _compute_reward charges wall_bump_penalty for it,
        so it learns not to pick walls.  Signs are left alone (you face them
        to read them), as are NPCs (they move)."""
        name = ACTIONS[action]
        if name not in Wd.STEP:
            return action
        mem = self.pyboy.memory
        if is_in_battle(mem) or self.ui.state != U.FREE:
            return action
        grid = self.tile_map.grid(mem[MAP_ID])
        if grid is None:
            return action
        walls = Wd.blocked_classes(self.nav.abilities) - {T.SIGN}
        x, y = mem[PLAYER_X], mem[PLAYER_Y]
        h, w = grid.shape
        # Doors into explored dead ends count as walls too.
        dead_doors = self.nav.dead_end_doors(mem[MAP_ID])

        # So does stepping into a dead-end section of this area (once it has
        # been explored and holds no exit or unseen square), unless the
        # player is already inside it.
        nav = self.nav
        in_pocket = nav.in_dead_pocket(x, y)

        def is_wall(d):
            dx, dy = Wd.STEP[d]
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                return False
            return (grid[ny, nx] in walls or (nx, ny) in dead_doors
                    or (not in_pocket and nav.in_dead_pocket(nx, ny)))

        if not is_wall(name):
            return action
        self._bumped = True
        self.wall_swaps += 1
        step = self.nav.step_dir
        if step in Wd.STEP and not is_wall(step):
            return ACTIONS.index(step)
        open_dirs = [d for d in Wd.STEP if not is_wall(d)]
        if not open_dirs:
            return action
        return ACTIONS.index(open_dirs[self.np_random.integers(len(open_dirs))])

    def _avoid_empty_move(self, action: int) -> int:
        """In the FIGHT move list, pressing A on a move with no PP left just
        shows "No PP left!".  Move the cursor toward the nearest move that
        still has PP instead (and charge wall_bump_penalty * 3 for picking
        it, so the policy learns).  If no move has PP the game uses Struggle
        by itself, so nothing is changed then."""
        if ACTIONS[action] != "a" or self.ui.state != U.BATTLE_MOVES:
            return action
        moves = self.moves
        c = self.ui.cursor
        if not (0 <= c < len(moves)) or not moves[c] or moves[c]["pp"] > 0:
            return action
        with_pp = [i for i, mv in enumerate(moves) if mv and mv["pp"] > 0]
        if not with_pp:
            return action
        self._no_pp_pick = True
        target = min(with_pp, key=lambda i: abs(i - c))
        return ACTIONS.index("down" if target > c else "up")

    def _nav_update(self, mem) -> None:
        """Navigator update; a bug in it must never take a training worker
        down, so errors are printed (once per kind) and the step goes on."""
        try:
            self.nav.update(mem, self.tile_map, self._nav_target(mem), self.tile_map.version,
                            heal=self.healing)
        except Exception as e:                    # noqa: BLE001
            key = f"{type(e).__name__}: {e}"
            if key not in self._nav_errors:
                self._nav_errors.add(key)
                import traceback
                print(f"[navigator] {key} (ignored)\n{traceback.format_exc()}", flush=True)
            self.nav.step_dir = self.nav.explore_dir = self.nav.talk_action = None

    def _nav_target(self, mem) -> int:
        """Where the navigator heads: the guide's target, or the nearest known
        Pokemon Center while the team is hurt (below 35% HP in total, until
        healed back to 95%)."""
        if is_in_battle(mem):
            return self.nav.target
        frac = read_party_hp_fraction(mem) if mem[PARTY_COUNT] else 1.0
        if self.healing and frac >= 0.95:
            self.healing = False
        elif not self.healing and frac < 0.35:
            self.healing = True
        if self.healing:
            centers = [m for m, sv in self.nav.graph.services().items() if sv == "heal"]
            if centers:
                here = mem[MAP_ID]
                if here in centers:
                    return here
                key = (here, tuple(sorted(centers)), self.nav._settled_steps >= 4)
                if self._heal_key != key:
                    pos = (mem[PLAYER_X], mem[PLAYER_Y])
                    best = min(centers, key=lambda c: self.nav.graph.route(
                        here, c, self.nav.town, self.tile_map, pos, self.nav.abilities,
                        {}, self.nav.badges)[1])
                    self._heal_key, self._heal_center = key, best
                return self._heal_center
            self.healing = False
        return self.guide.target_map_id

    def _evo_hook(self, on):
        self.evolving = on

    def _picked_move(self, action: int):
        """The move chosen if this press of A uses one from the move list."""
        if ACTIONS[action] != "a" or self.ui.state != U.BATTLE_MOVES:
            return None
        c = self.ui.cursor
        moves = self.moves
        if 0 <= c < len(moves) and moves[c] and moves[c]["pp"] > 0:
            return moves[c]
        return None

    @staticmethod
    def _matchup_reward_for(mv, moves) -> float:
        if not mv["damaging"]:
            return 0.0
        eff = mv["effectiveness"]
        best = max((m["effectiveness"] for m in moves
                    if m and m["damaging"] and m["pp"] > 0), default=eff)
        if eff > 1.0:
            return 0.05
        if eff < best:
            return -0.05 if eff == 0.0 else -0.02
        return 0.0

    def _matchup_reward(self, mv) -> float:
        return self._matchup_reward_for(mv, self.moves)

    def _track_battle_stall(self) -> None:
        """Moves in this battle since any HP changed (ours or the foe's)."""
        mem = self.pyboy.memory
        if not is_in_battle(mem):
            self._battle_stall, self._battle_sig = 0, None
            return
        sig = (round(self.ui.enemy_hp, 3), round(read_party_hp_fraction(mem), 3))
        if sig != self._battle_sig:
            self._battle_sig, self._battle_stall = sig, 0
        else:
            self._battle_stall += 1

    def _battle_assist(self, st):
        """The AI has gone BATTLE_STALL_STEPS moves without anyone losing
        HP (stuck picking RUN against a trainer, an empty move, a menu...):
        take FIGHT and the best move with PP for it until HP changes."""
        self._assist_phase = getattr(self, "_assist_phase", 0) + 1
        if st == U.BATTLE_MENU:
            self.autopilot_mode = "fight"
            # FIGHT is item 0, top-left: steer there, then A.
            if self.ui.cursor == 0:
                return ACTIONS.index("a")
            return ACTIONS.index(("up", "left")[self._assist_phase % 2])
        if st == U.BATTLE_MOVES:
            self.autopilot_mode = "fight"
            moves = self.moves
            ok = [i for i, mv in enumerate(moves) if mv and mv["pp"] > 0]
            if not ok:
                return ACTIONS.index("a")       # Struggle
            best = [i for i in ok if moves[i].get("best")] or ok
            target = max(best, key=lambda i: moves[i].get("score", 0))
            c = self.ui.cursor
            if c == target:
                return ACTIONS.index("a")
            return ACTIONS.index("down" if target > c else "up")
        if st in (U.LIST_MENU, U.OTHER_MENU, U.START_MENU):
            self.autopilot_mode = "fight"
            return ACTIONS.index("b")             # out of the bag
        return None

    def autopilot_ready(self) -> bool:
        """Would the next step be walked by the autopilot?"""
        return self._auto_cooldown == 0 and self._autopilot_check() is not None

    def _autopilot_check(self):
        """The planned move if the autopilot may take this step, else None.

        It walks whenever the player is free to walk (no battle, menu or
        text box) on a map whose links are known:
          * toward the exit on the way to the guide's target, along the
            shortest path on the tile map (squares not seen yet are assumed
            walkable and re-planned around as they come into view), or
          * if no known exit leads that way, to the nearest edge of what has
            been seen, leaning toward the target, to explore.
        Outside battle it also reads through text boxes (B), closes menus
        the policy opened (B) and answers yes/no prompts: yes to the nurse,
        no elsewhere (trades, buying, nicknames).  Battles and the naming
        screen are left to the policy."""
        self.autopilot_mode = None
        if not self.autopilot:
            return None
        mem = self.pyboy.memory
        nav = self.nav
        if self.evolving:
            return None
        st = self.ui.state
        if is_in_battle(mem):
            # Fights are the AI's, but "Wild X appeared!" and the like are
            # just read on (B can't pick anything by mistake there).
            if st == U.BATTLE_TEXT and self.ui.waiting:
                self.autopilot_mode = "dialog"
                return ACTIONS.index("b")
            if self._battle_stall >= BATTLE_STALL_STEPS:
                return self._battle_assist(st)
            return None
        if st != U.FREE or self.ui.waiting:
            if st in (U.TEXT, U.FREE, U.OTHER_MENU) and (self.ui.waiting or st == U.TEXT):
                # B reads on like A does, but can't start the same
                # conversation over again when the box closes.
                self.autopilot_mode = "dialog"
                return ACTIONS.index("b")
            if st == U.YES_NO:
                self.autopilot_mode = "dialog"
                yes = (Wd.service_of(nav.graph.tilesets.get(mem[MAP_ID])) == "heal"
                       or mem[MAP_ID] in Wd.YES_MAPS)
                return ACTIONS.index("a" if yes else "b")
            if st in (U.START_MENU, U.LIST_MENU, U.PARTY_MENU, U.OTHER_MENU):
                self.autopilot_mode = "dialog"
                return ACTIONS.index("b")
            return None
        m = mem[MAP_ID]
        if m not in nav.graph.visited or self.tile_map.grid(m) is None:
            return None
        if nav.talk_action is not None:
            self.autopilot_mode = nav.mode            # talk / heal
            return ACTIONS.index(nav.talk_action)
        if nav.exits and nav.step_dir is not None:
            self.autopilot_mode = nav.mode            # route / visit / heal
            return ACTIONS.index(nav.step_dir)
        if nav.explore_dir is not None:
            self.autopilot_mode = "explore"
            return ACTIONS.index(nav.explore_dir)
        return None

    def _autopilot_move(self):
        """Decide this step's autopilot move, handling bumps: if the planned
        step keeps not moving the player (an NPC in the way, an event that
        stops you), mark that square blocked for a while and hand control
        back to the policy for a few dozen moves."""
        if self._auto_cooldown > 0:
            # The AI has the controls after a bump, but text boxes and
            # stray menus are still read through / closed for it (a bump
            # into a sign or a person usually opens one).
            self._auto_cooldown -= 1
            move = self._autopilot_check()
            return move if self.autopilot_mode in ("dialog", "fight") else None
        mem = self.pyboy.memory
        pos = (mem[MAP_ID], mem[PLAYER_X], mem[PLAYER_Y])
        # Turning / pressing A doesn't move, nor does pushing against the
        # wall next to a door warp (that's how those warps are used).
        talking = self.nav.talk_action is not None or self.nav.steps_to_exit == 0
        # The game ignoring the pad (a trainer walking up, a cutscene) is not
        # a bump either.
        joy_ignored = mem[W_JOY_IGNORE] != 0
        if self.autopilot_active and pos == self._auto_last_pos and self.ui.state == U.FREE \
                and not talking and not joy_ignored:
            self._auto_fail += 1
        else:
            self._auto_fail = 0
        self._auto_last_pos = pos
        move = self._autopilot_check()
        if move is None:
            return None
        if self._auto_fail >= 4:
            dx, dy = Wd.STEP[ACTIONS[move]]
            self.nav.block(pos[0], pos[1] + dx, pos[2] + dy)
            self.nav._plan_step = -1000          # re-plan around it
            self._auto_fail = 0
            self._auto_cooldown = 12
            return None
        return move

    def _route_reward(self, mem) -> float:
        """Reward for getting closer to the guide's target.

        Changing map pays nav_map_reward per area closer, but only once the
        new map's route has been planned from where the player really
        stands (a plan made on arrival can be over-hopeful), and only for
        getting closer than ever before for this target: hopping back and
        forth between two areas (a ladder pair in Mt. Moon) must not pay
        each time.  Moving away still costs."""
        nav = self.nav
        if is_in_battle(mem):
            return 0.0
        m, x, y = mem[MAP_ID], mem[PLAYER_X], mem[PLAYER_Y]
        cur = (m, x, y, nav.hops, nav.target, nav._dist_key)
        prev, self.prev_nav = self.prev_nav, cur
        if prev is None or prev[0] == m:
            # The dead ends as known before this step (re-planning on entry
            # keeps the current map off the list).
            self._prev_dead_ends = nav.dead_ends
        if prev is None or prev[4] != nav.target:
            self._best_hops = nav.hops
            self._pending_hops = None
            return 0.0              # first step, or the guide just moved on
        reward = 0.0
        if prev[0] != m:
            if self._pending_hops is None:
                self._pending_hops = (prev[3], m)
            else:
                self._pending_hops = (self._pending_hops[0], m)
            if m in self._prev_dead_ends and m != nav.target:
                reward -= self.dead_end_penalty
            self._prev_dead_ends = nav.dead_ends
            if m == nav.target and self._best_hops > 0:
                # Arrived: no need to wait for a plan (the guide may move on
                # to the next target right away).
                reward += float(min(self._best_hops, 1.0)) * self.nav_map_reward
                self._best_hops, self._pending_hops = 0.0, None
            return reward
        if self._pending_hops is not None and nav._settled_steps >= 4:
            before = self._pending_hops[0]
            self._pending_hops = None
            if nav.hops > before:
                reward += float(max(before - nav.hops, -1.0)) * self.nav_map_reward
            elif nav.hops < self._best_hops:
                reward += float(min(self._best_hops - nav.hops, 1.0)) * self.nav_map_reward
            self._best_hops = min(self._best_hops, nav.hops)
            return reward
        if (prev[1], prev[2]) == (x, y) or prev[5] != nav._dist_key:
            return 0.0
        before, after = nav.distance_at(prev[1], prev[2]), nav.distance_at(x, y)
        if before < 0 or after < 0:
            return 0.0
        return float(np.clip(before - after, -1, 1)) * self.nav_step_reward
