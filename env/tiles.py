"""What each map tile is: read from Pokemon Blue's memory, logged per map.

The game draws the overworld as a 20x18 grid of 8x8 tiles (wTileMap) and the
player moves on 16x16 squares (2x2 tiles).  To decide whether a square can be
walked on, the game looks at the bottom-left 8x8 tile of that square and checks
it against the current tileset's list of passable tiles.  This module does the
same thing for every square on screen, and adds what else is there: tall
grass, water, ledges, warps (doors, stairs, cave exits), signs, cuttable trees
and NPCs.

The visible area is 10 squares wide and 9 tall; the player stands on square
(column 4, row 4).

Tile data comes from pret/pokered:
  data/tilesets/collision_tile_ids.asm   passable tiles per tileset
  data/tilesets/tileset_headers.asm      grass tile per tileset
  data/tilesets/ledge_tiles.asm          ledge tiles (overworld only)
  data/tilesets/water_tilesets.asm       tilesets that can have water
  engine/overworld/cut.asm               cuttable tree tiles
"""

import numpy as np

# ---------------------------------------------------------------------------
# Tile classes
# ---------------------------------------------------------------------------

UNKNOWN, FLOOR, WALL, GRASS, WATER, LEDGE, WARP, SIGN, TREE, NPC = range(10)
NUM_CLASSES = 10

CLASS_NAMES = ["unknown", "walkable", "wall", "grass", "water", "ledge",
               "warp", "sign", "cut tree", "npc"]
# One character per class for the human-readable map log (tile_map.json).
CLASS_CHARS = "?.#\"~vDST@"
CHAR_TO_CLASS = {c: i for i, c in enumerate(CLASS_CHARS)}

# Classes the policy sees as one-hot planes (UNKNOWN is all zeros).
OBS_CLASSES = list(range(1, NUM_CLASSES))
OBS_RADIUS = 4                       # 9x9 squares centred on the player
OBS_SIZE = 2 * OBS_RADIUS + 1
OBS_CHANNELS = len(OBS_CLASSES) + 1  # + "how new is this square" plane

# ---------------------------------------------------------------------------
# Memory addresses (pokeblue.sym)
# ---------------------------------------------------------------------------

W_SPRITE_STATE_1 = 0xC100   # 16 sprites x 16 bytes; +0 picture id, +2 image ($FF = off screen)
W_SPRITE_STATE_2 = 0xC200   # +4 map Y, +5 map X (both offset by 4)
W_TILE_MAP = 0xC3A0         # 20x18 screen tile buffer
W_FONT_LOADED = 0xCFC4      # bit 0 set while a text box / menu is up
W_WALK_COUNTER = 0xCFC5     # non-zero while the player is mid-step
W_IS_IN_BATTLE = 0xD057
W_CUR_MAP = 0xD35E
W_Y_COORD = 0xD361
W_X_COORD = 0xD362
W_CUR_MAP_TILESET = 0xD367
W_CUR_MAP_HEIGHT = 0xD368   # in 2x2-square blocks
W_CUR_MAP_WIDTH = 0xD369
W_NUM_WARPS = 0xD3AE
W_WARP_ENTRIES = 0xD3AF     # 4 bytes each: Y, X, warp id, map id
W_NUM_SIGNS = 0xD4B0
W_SIGN_COORDS = 0xD4B1      # 2 bytes each: Y, X
W_NUM_SPRITES = 0xD4E1

SCREEN_W, SCREEN_H = 20, 18
VIEW_W, VIEW_H = 10, 9      # squares on screen
PLAYER_COL, PLAYER_ROW = 4, 4

# ---------------------------------------------------------------------------
# Tileset tables
# ---------------------------------------------------------------------------

(OVERWORLD, REDS_HOUSE_1, MART, FOREST, REDS_HOUSE_2, DOJO, POKECENTER, GYM,
 HOUSE, FOREST_GATE, MUSEUM, UNDERGROUND, GATE, SHIP, SHIP_PORT, CEMETERY,
 INTERIOR, CAVERN, LOBBY, MANSION, LAB, CLUB, FACILITY, PLATEAU) = range(24)

_REDS_HOUSE = {0x01, 0x02, 0x03, 0x11, 0x12, 0x13, 0x14, 0x1C, 0x1A}
_MART = {0x11, 0x1A, 0x1C, 0x3C, 0x5E}
_GYM = {0x11, 0x16, 0x19, 0x2B, 0x3C, 0x3D, 0x3F, 0x4A, 0x4C, 0x4D, 0x03}
_GATE = {0x01, 0x12, 0x14, 0x1A, 0x1C, 0x37, 0x38, 0x3B, 0x3C, 0x5E}

PASSABLE = {
    OVERWORLD: {0x00, 0x10, 0x1B, 0x20, 0x21, 0x23, 0x2C, 0x2D, 0x2E, 0x30, 0x31,
                0x33, 0x39, 0x3C, 0x3E, 0x52, 0x54, 0x58, 0x5B},
    REDS_HOUSE_1: _REDS_HOUSE, REDS_HOUSE_2: _REDS_HOUSE,
    MART: _MART, POKECENTER: _MART,
    DOJO: _GYM, GYM: _GYM,
    FOREST: {0x1E, 0x20, 0x2E, 0x30, 0x34, 0x37, 0x39, 0x3A, 0x40, 0x51, 0x52,
             0x5A, 0x5C, 0x5E, 0x5F},
    HOUSE: {0x01, 0x12, 0x14, 0x28, 0x32, 0x37, 0x44, 0x54, 0x5C},
    FOREST_GATE: _GATE, MUSEUM: _GATE, GATE: _GATE,
    UNDERGROUND: {0x0B, 0x0C, 0x13, 0x15, 0x18},
    SHIP: {0x04, 0x0D, 0x17, 0x1D, 0x1E, 0x23, 0x34, 0x37, 0x39, 0x4A},
    SHIP_PORT: {0x0A, 0x1A, 0x32, 0x3B},
    CEMETERY: {0x01, 0x10, 0x13, 0x1B, 0x22, 0x42, 0x52},
    INTERIOR: {0x04, 0x0F, 0x15, 0x1F, 0x3B, 0x45, 0x47, 0x55, 0x56},
    CAVERN: {0x05, 0x15, 0x18, 0x1A, 0x20, 0x21, 0x22, 0x2A, 0x2D, 0x30},
    LOBBY: {0x14, 0x17, 0x1A, 0x1C, 0x20, 0x38, 0x45},
    MANSION: {0x01, 0x05, 0x11, 0x12, 0x14, 0x1A, 0x1C, 0x2C, 0x53},
    LAB: {0x0C, 0x26, 0x16, 0x1E, 0x34, 0x37},
    CLUB: {0x0F, 0x1A, 0x1F, 0x26, 0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F, 0x41},
    FACILITY: {0x01, 0x10, 0x11, 0x13, 0x1B, 0x20, 0x21, 0x22, 0x30, 0x31, 0x32,
               0x42, 0x43, 0x48, 0x52, 0x55, 0x58, 0x5E},
    PLATEAU: {0x1B, 0x23, 0x2C, 0x2D, 0x3B, 0x45},
}
GRASS_TILE = {OVERWORLD: 0x52, FOREST: 0x20, PLATEAU: 0x45}
WATER_TILESETS = {OVERWORLD, FOREST, DOJO, GYM, SHIP, SHIP_PORT, CAVERN, FACILITY, PLATEAU}
WATER_TILES = {0x14, 0x32, 0x48}   # 0x14 water, 0x32 / 0x48 coastline (surfable)
LEDGE_TILES = {OVERWORLD: {0x36, 0x37, 0x27, 0x0D, 0x1D}}
CUT_TREE_TILES = {OVERWORLD: {0x3D}, GYM: {0x50}}


def _build_lookup():
    """lookup[tileset, tile_id] -> class, for the terrain of a square."""
    lut = np.full((256, 256), WALL, dtype=np.uint8)
    for ts in range(256):
        passable = PASSABLE.get(ts, set())
        for t in passable:
            lut[ts, t] = FLOOR
        if ts in WATER_TILESETS:
            for t in WATER_TILES:
                if t not in passable:
                    lut[ts, t] = WATER
        for t in LEDGE_TILES.get(ts, ()):
            lut[ts, t] = LEDGE
        for t in CUT_TREE_TILES.get(ts, ()):
            lut[ts, t] = TREE
        if ts in GRASS_TILE:
            lut[ts, GRASS_TILE[ts]] = GRASS
    return lut


LOOKUP = _build_lookup()


# ---------------------------------------------------------------------------
# Reading the screen
# ---------------------------------------------------------------------------

def overworld_visible(mem) -> bool:
    """True when the screen shows the map (not a battle)."""
    return mem[W_IS_IN_BATTLE] == 0


def overworld_settled(mem) -> bool:
    """True when the screen tile buffer can be trusted as the map around the
    player: no battle, no text box or menu, not mid-step."""
    return (mem[W_IS_IN_BATTLE] == 0
            and not (mem[W_FONT_LOADED] & 1)
            and mem[W_WALK_COUNTER] == 0)


W_OVERWORLD_MAP = 0xC6E8     # current map's blocks, with a 3-block border
W_CUR_MAP_HEIGHT = 0xD368
W_CUR_MAP_WIDTH = 0xD369
W_TILESET_BANK = 0xD52B
W_TILESET_BLOCKS_PTR = 0xD52C   # 2 bytes, little-endian
MAP_BORDER = 3
_block_cache: dict = {}


def _block_tiles(mem, bank, ptr, blk) -> bytes:
    key = (bank, ptr, blk)
    b = _block_cache.get(key)
    if b is None:
        a = ptr + blk * 16
        if 0x4000 <= a < 0x8000:
            b = bytes(mem[bank, a:a + 16])
        else:
            b = bytes(mem[a:a + 16])
        if len(_block_cache) > 8192:
            _block_cache.clear()
        _block_cache[key] = b
    return b


def view_tiles(mem, px, py) -> np.ndarray:
    """(9, 10) tile ids the game checks for collision (each square's
    bottom-left 8x8 tile) around the player, from wOverworldMap + the
    tileset's blocks."""
    w, h = mem[W_CUR_MAP_WIDTH], mem[W_CUR_MAP_HEIGHT]
    bank = mem[W_TILESET_BANK]
    ptr = mem[W_TILESET_BLOCKS_PTR] | (mem[W_TILESET_BLOCKS_PTR + 1] << 8)
    stride = w + 2 * MAP_BORDER
    out = np.zeros((VIEW_H, VIEW_W), dtype=np.uint8)
    for r in range(VIEW_H):
        y = py - PLAYER_ROW + r
        by = (y >> 1) + MAP_BORDER
        for c in range(VIEW_W):
            x = px - PLAYER_COL + c
            bx = (x >> 1) + MAP_BORDER
            if 0 <= bx < stride and 0 <= by < h + 2 * MAP_BORDER:
                blk = mem[W_OVERWORLD_MAP + by * stride + bx]
            else:
                blk = 0
            out[r, c] = _block_tiles(mem, bank, ptr, blk)[((y & 1) * 2 + 1) * 4 + (x & 1) * 2]
    return out


def read_view(mem, with_npcs: bool = True) -> np.ndarray:
    """Classify the 9x10 squares on screen.  Returns uint8 (9, 10); the player
    is at [4, 4].  Warps, signs and (optionally) NPCs are drawn over terrain."""
    px, py = mem[W_X_COORD], mem[W_Y_COORD]
    # The squares on screen, read from the map's own block data rather than
    # the screen buffer: the buffer is sometimes caught half-redrawn (battle
    # transitions, text boxes closing), which logged bridges and paths as
    # walls (Nugget Bridge).
    corner = view_tiles(mem, px, py)
    view = LOOKUP[mem[W_CUR_MAP_TILESET], corner].copy()

    def put(x, y, cls):
        col, row = x - px + PLAYER_COL, y - py + PLAYER_ROW
        if 0 <= col < VIEW_W and 0 <= row < VIEW_H:
            view[row, col] = cls

    n_warps = min(mem[W_NUM_WARPS], 32)
    if n_warps:
        w = mem[W_WARP_ENTRIES:W_WARP_ENTRIES + 4 * n_warps]
        for i in range(n_warps):
            put(w[4 * i + 1], w[4 * i], WARP)
    n_signs = min(mem[W_NUM_SIGNS], 16)
    if n_signs:
        s = mem[W_SIGN_COORDS:W_SIGN_COORDS + 2 * n_signs]
        for i in range(n_signs):
            put(s[2 * i + 1], s[2 * i], SIGN)
    if with_npcs:
        for x, y in npc_positions(mem):
            put(x, y, NPC)
    return view


def npc_sprites(mem):
    """[(sprite index, x, y)] of the visible NPCs / items on this map."""
    out = []
    n = min(mem[W_NUM_SPRITES], 15)
    for i in range(1, n + 1):
        s1 = W_SPRITE_STATE_1 + 16 * i
        if mem[s1] == 0 or mem[s1 + 2] == 0xFF:
            continue
        s2 = W_SPRITE_STATE_2 + 16 * i
        out.append((i, mem[s2 + 5] - 4, mem[s2 + 4] - 4))
    return out


def npc_positions(mem):
    """Map coordinates of the visible NPCs / boulders / items on this map."""
    out = []
    n = min(mem[W_NUM_SPRITES], 15)
    for i in range(1, n + 1):
        s1 = W_SPRITE_STATE_1 + 16 * i
        if mem[s1] == 0 or mem[s1 + 2] == 0xFF:
            continue
        s2 = W_SPRITE_STATE_2 + 16 * i
        out.append((mem[s2 + 5] - 4, mem[s2 + 4] - 4))
    return out


# ---------------------------------------------------------------------------
# Persistent per-map log
# ---------------------------------------------------------------------------

class TileMap:
    """Everything the agent has seen, per map: uint8 grid of tile classes.

    NPCs are not stored (they move); everything else is.  Each map's grid is
    sized from the map header the first time it is seen.
    """

    def __init__(self):
        self.maps: dict[int, np.ndarray] = {}
        # Squares the player has walked onto: walkable whatever the screen
        # reading says (a tile the lookup gets wrong must not wall off a path).
        self.walked: dict[int, set] = {}
        self.version = 0     # bumped whenever a stored square changes
        self.new_squares = 0  # squares seen for the first time by the last record()

    def __len__(self):
        return sum(int((g != UNKNOWN).sum()) for g in self.maps.values())

    def grid(self, map_id: int):
        return self.maps.get(map_id)

    def record(self, mem, view: np.ndarray) -> bool:
        """Store the static part of a read_view() result.  Returns False (and
        stores nothing) if the screen does not look like the map around the
        player, e.g. halfway through loading a new map."""
        under = view[PLAYER_ROW, PLAYER_COL]
        if under in (WALL, TREE, UNKNOWN):
            return False
        map_id = mem[W_CUR_MAP]
        h, w = mem[W_CUR_MAP_HEIGHT] * 2, mem[W_CUR_MAP_WIDTH] * 2
        if h == 0 or w == 0:
            return False
        grid = self.maps.get(map_id)
        if grid is None or grid.shape != (h, w):
            grid = self._resized(grid, h, w)
            self.maps[map_id] = grid
            self.version += 1
        px, py = mem[W_X_COORD], mem[W_Y_COORD]
        x0, y0 = px - PLAYER_COL, py - PLAYER_ROW
        # Clip the view to the map's bounds (beyond them are border blocks or
        # the next map's edge, which belong to no square of this map).
        c0, r0 = max(0, -x0), max(0, -y0)
        c1, r1 = min(VIEW_W, w - x0), min(VIEW_H, h - y0)
        if c0 >= c1 or r0 >= r1:
            return True
        patch = view[r0:r1, c0:c1].copy()
        old = grid[y0 + r0:y0 + r1, x0 + c0:x0 + c1]
        npc = patch == NPC
        patch[npc] = old[npc]          # keep what we knew under an NPC
        self.new_squares = int(((old == UNKNOWN) & (patch != UNKNOWN)).sum())
        if not np.array_equal(old, patch):
            grid[y0 + r0:y0 + r1, x0 + c0:x0 + c1] = patch
            self._apply_walked(map_id)
            self.version += 1
        return True

    def mark_walked(self, map_id: int, x: int, y: int) -> None:
        """The player stood on (x, y): it is walkable."""
        self.walked.setdefault(map_id, set()).add((x, y))
        self._apply_walked(map_id, [(x, y)])

    def _apply_walked(self, map_id, squares=None) -> None:
        grid = self.maps.get(map_id)
        if grid is None:
            return
        h, w = grid.shape
        for x, y in (squares if squares is not None else self.walked.get(map_id, ())):
            if 0 <= x < w and 0 <= y < h and grid[y, x] in (WALL, TREE, UNKNOWN):
                grid[y, x] = FLOOR
                self.version += 1

    @staticmethod
    def _resized(grid, h, w):
        new = np.zeros((h, w), dtype=np.uint8)
        if grid is not None:
            gh, gw = min(h, grid.shape[0]), min(w, grid.shape[1])
            new[:gh, :gw] = grid[:gh, :gw]
        return new

    def merge(self, other: "TileMap") -> None:
        """Fill squares we don't know from another log (training workers)."""
        for map_id, g in other.maps.items():
            mine = self.maps.get(map_id)
            if mine is None:
                self.maps[map_id] = g.copy()
                continue
            if mine.shape != g.shape:
                continue
            unknown = mine == UNKNOWN
            mine[unknown] = g[unknown]

    # -- save / load as readable text ----------------------------------

    def to_json(self, map_name=None) -> dict:
        maps = {}
        for map_id in sorted(self.maps):
            g = self.maps[map_id]
            counts = {CLASS_NAMES[c]: int((g == c).sum()) for c in range(1, NUM_CLASSES)
                      if (g == c).any()}
            maps[str(map_id)] = {
                "name": map_name(map_id) if map_name else str(map_id),
                "width": int(g.shape[1]),
                "height": int(g.shape[0]),
                "known_tiles": int((g != UNKNOWN).sum()),
                "counts": counts,
                "rows": ["".join(CLASS_CHARS[c] for c in row) for row in g],
            }
        legend = {CLASS_CHARS[c]: CLASS_NAMES[c] for c in range(NUM_CLASSES) if c != NPC}
        return {"version": 1, "legend": legend, "maps": maps}

    @classmethod
    def from_json(cls, data: dict) -> "TileMap":
        tm = cls()
        for key, m in (data or {}).get("maps", {}).items():
            rows = m.get("rows", [])
            if not rows:
                continue
            g = np.array([[CHAR_TO_CLASS.get(ch, UNKNOWN) for ch in r] for r in rows],
                         dtype=np.uint8)
            g[g == NPC] = UNKNOWN
            tm.maps[int(key)] = g
        return tm


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

def repair_warp_smears(tile_map: "TileMap", links: dict) -> list:
    """Undo squares a map change painted into the wrong map.

    Leaving a small map (a gate, a house) by a door, the map id can switch
    to the big map outside a moment before the screen and the player's
    coordinates do; a view recorded then copies the small map's squares
    into the big one at the small map's own coordinates (its top-left
    corner).  Spot that: a big map whose corner matches a door-linked small
    map square for square (20+ seen squares, 90%+ equal, walls and a door
    among them) gets those squares reset to unseen.  Returns the
    (map, linked map, squares reset) repaired."""
    fixed = []
    for a, nbs in links.items():
        ga = tile_map.grid(a)
        if ga is None:
            continue
        for b, exits in nbs.items():
            gb = tile_map.grid(b)
            if gb is None or not any(e[0] == "warp" for e in exits):
                continue
            hb, wb = gb.shape
            if ga.shape[0] <= hb and ga.shape[1] <= wb:
                continue                       # only a smaller map smears into a bigger one
            h, w = min(hb, ga.shape[0]), min(wb, ga.shape[1])
            ra, rb = ga[:h, :w], gb[:h, :w]
            both = (ra != UNKNOWN) & (rb != UNKNOWN)
            same = both & (ra == rb)
            if same.sum() < 20 or same.sum() < 0.9 * both.sum():
                continue
            if not ((ra[same] == WARP).any() and (ra[same] == WALL).any()):
                continue
            ra[same] = UNKNOWN
            tile_map.version += 1
            fixed.append((a, b, int(same.sum())))
    return fixed


def local_obs(view: np.ndarray | None, novelty: np.ndarray | None) -> np.ndarray:
    """(OBS_CHANNELS, 9, 9) float32: one-hot tile classes around the player,
    plus a plane saying how rarely each square has been stood on (1 = never).
    view None (in battle) gives all zeros."""
    out = np.zeros((OBS_CHANNELS, OBS_SIZE, OBS_SIZE), dtype=np.float32)
    if view is None:
        return out
    # The screen shows 4 squares left of the player and 5 right: drop the last column.
    v = view[:, :OBS_SIZE]
    for i, c in enumerate(OBS_CLASSES):
        out[i] = v == c
    if novelty is not None:
        out[-1] = novelty
    return out
