"""Where the player is in the world and how to get where it needs to go.

Three layers:

1. Area knowledge (from the ROM).  Every map has a position on the in-game
   Town Map (ExternalMapEntries for towns and routes, InternalMapEntries for
   buildings and dungeons, which take the position of the town or route they
   are in).  That gives a rough "how far / which way" between any two areas,
   even ones never visited.

2. A world graph learned while playing (from WRAM).  Whenever the player is on
   a map, the map header in memory says which maps join it on the north /
   south / west / east edges (wCurMapConnections + connection headers) and
   where its doors, stairs and cave exits lead (wWarpEntries).  These links
   are stored per map, kept for the whole run and saved with it, so once an
   area has been visited the bot knows a way back through it.

3. A route.  From the current map to the guide's target map, the shortest
   chain of known links is found (A*).  Maps that are known to exist but have
   not been visited yet are scored by their Town Map distance to the target,
   so the bot heads into the unknown in the right direction.  The first link
   of the route is the exit to take from this map: an edge or a warp.  Inside
   the map, a breadth-first search over the tile log (env/tiles.py) gives the
   number of steps to that exit and which way to step first.  Squares not
   seen yet are assumed walkable, so the path also leads into unexplored
   parts of the map.

The result feeds a "world" observation and a route-progress reward that pays
for getting closer to the next exit and for crossing into a map that is
closer to the target (and charges the same amount for going the other way,
so walking in circles earns nothing).
"""

from collections import deque

import numpy as np

from . import tiles as T

# ---------------------------------------------------------------------------
# Addresses
# ---------------------------------------------------------------------------

W_CUR_MAP = 0xD35E
W_Y_COORD = 0xD361
W_X_COORD = 0xD362
W_LAST_MAP = 0xD365
W_CUR_MAP_TILESET = 0xD367
W_CUR_MAP_HEIGHT = 0xD368
W_CUR_MAP_WIDTH = 0xD369
W_CUR_MAP_CONNECTIONS = 0xD370
W_CONNECTION_HEADERS = {"N": 0xD371, "S": 0xD37C, "W": 0xD387, "E": 0xD392}
CONNECTION_BITS = {"N": 0x08, "S": 0x04, "W": 0x02, "E": 0x01}
W_NUM_WARPS = 0xD3AE
W_WARP_ENTRIES = 0xD3AF          # 4 bytes each: Y, X, dest warp id, dest map
W_IS_IN_BATTLE = 0xD057

EXTERNAL_MAP_ENTRIES = (0x1C, 0x5313)   # 3 bytes per outdoor map: (y << 4 | x), name ptr
INTERNAL_MAP_ENTRIES = (0x1C, 0x5382)   # 4 bytes: first map id of next group, (y << 4 | x), ptr
FIRST_INDOOR_MAP = 0x25
LAST_MAP_DEST = 0xFF                    # warp leads back to wLastMap

DIRS = ("N", "S", "W", "E")
STEP = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

# Area kinds (for the observation)
TOWN, ROUTE, BUILDING, DUNGEON, GYM = range(5)
KIND_NAMES = ["town", "route", "building", "cave / forest", "gym"]
_DUNGEON_TILESETS = {T.CAVERN, T.FOREST, T.CEMETERY, T.SHIP, T.FACILITY, T.MANSION}


def _rom_offset(bank, addr):
    return bank * 0x4000 + (addr - 0x4000)


class TownMap:
    """Town Map coordinates of every map id, read from the ROM."""

    def __init__(self, rom: bytes):
        self.coords = {}
        o = _rom_offset(*EXTERNAL_MAP_ENTRIES)
        for m in range(FIRST_INDOOR_MAP):
            b = rom[o + 3 * m]
            self.coords[m] = (b & 0x0F, b >> 4)
        o = _rom_offset(*INTERNAL_MAP_ENTRIES)
        groups = []
        while rom[o] != 0xFF and len(groups) < 80:
            groups.append((rom[o], (rom[o + 1] & 0x0F, rom[o + 1] >> 4)))
            o += 4
        for m in range(FIRST_INDOOR_MAP, 256):
            for end, xy in groups:
                if m < end:
                    self.coords[m] = xy
                    break

    def get(self, map_id):
        return self.coords.get(map_id, (0, 0))

    def distance(self, a, b) -> int:
        (ax, ay), (bx, by) = self.get(a), self.get(b)
        return abs(ax - bx) + abs(ay - by)


def area_kind(map_id: int, tileset: int) -> int:
    if map_id <= 0x0A:
        return TOWN
    if map_id < FIRST_INDOOR_MAP:
        return ROUTE
    if tileset == T.GYM:
        return GYM
    if tileset in _DUNGEON_TILESETS:
        return DUNGEON
    return BUILDING


# ---------------------------------------------------------------------------
# World graph
# ---------------------------------------------------------------------------

class WorldGraph:
    """Links between maps, learned from map headers while playing.

    links[map][neighbour] = list of exits from `map` to `neighbour`:
        ("N"|"S"|"W"|"E",)  walk off that edge
        ("warp", x, y)      step on that door / stair / cave exit
    visited = maps whose header has been read (their links are complete).
    """

    def __init__(self):
        self.links: dict[int, dict[int, list]] = {}
        self.visited: set[int] = set()

    def observe(self, mem) -> bool:
        """Read the current map's header.  Returns True if anything new."""
        m = mem[W_CUR_MAP]
        links = {}
        conns = mem[W_CUR_MAP_CONNECTIONS]
        for d in DIRS:
            if conns & CONNECTION_BITS[d]:
                links.setdefault(mem[W_CONNECTION_HEADERS[d]], []).append((d,))
        n = min(mem[W_NUM_WARPS], 32)
        for i in range(n):
            a = W_WARP_ENTRIES + 4 * i
            y, x, dest = mem[a], mem[a + 1], mem[a + 3]
            if dest == LAST_MAP_DEST:
                dest = mem[W_LAST_MAP]
            if dest == m:
                continue
            links.setdefault(dest, []).append(("warp", x, y))
        old = self.links.get(m)
        if m in self.visited and old is not None:
            # A warp back to "the last map" depends on how we came in: keep
            # every destination ever seen.
            changed = False
            for dest, exits in links.items():
                cur = old.setdefault(dest, [])
                for e in exits:
                    if e not in cur:
                        cur.append(e)
                        changed = True
            return changed
        self.links[m] = links
        self.visited.add(m)
        return True

    def known_maps(self) -> set:
        out = set(self.visited)
        for ns in self.links.values():
            out.update(ns)
        return out

    def route(self, start: int, target: int, town: TownMap):
        """Shortest known chain of maps from start toward target.

        Returns (path, hops) where path is [start, next, ..., end] and hops
        is the estimated number of map changes to the target (exact when the
        whole way is known)."""
        if start == target:
            return [start], 0
        # Dijkstra over known links; an unvisited map ends a path with the
        # Town Map distance to the target as its estimated remaining cost.
        import heapq
        best = {start: 0}
        prev = {}
        heap = [(0, start)]
        end, end_cost = start, float("inf")
        while heap:
            g, m = heapq.heappop(heap)
            if g > best.get(m, 1e9):
                continue
            if m == target:
                if g < end_cost:
                    end, end_cost = m, g
                break
            if m not in self.visited:
                est = g + town.distance(m, target) + 0.5
                if est < end_cost:
                    end, end_cost = m, est
                continue
            for nb in self.links.get(m, {}):
                ng = g + 1
                if ng < best.get(nb, 1e9):
                    best[nb] = ng
                    prev[nb] = m
                    heapq.heappush(heap, (ng, nb))
        if end_cost == float("inf"):          # nothing known leads anywhere
            return [start], float(town.distance(start, target)) + 1.0
        path = [end]
        while path[-1] != start:
            path.append(prev[path[-1]])
        path.reverse()
        return path, end_cost

    # -- save / load ----------------------------------------------------

    def to_json(self, map_name=None) -> dict:
        out = {}
        for m in sorted(self.links):
            out[str(m)] = {
                "name": map_name(m) if map_name else str(m),
                "visited": m in self.visited,
                "links": [{"to": int(nb), "name": map_name(nb) if map_name else str(nb),
                           "exits": [list(e) for e in exits]}
                          for nb, exits in sorted(self.links[m].items())],
            }
        return {"version": 1, "maps": out}

    @classmethod
    def from_json(cls, data) -> "WorldGraph":
        g = cls()
        for key, m in (data or {}).get("maps", {}).items():
            mid = int(key)
            g.links[mid] = {int(l["to"]): [tuple(e) for e in l["exits"]]
                            for l in m.get("links", [])}
            if m.get("visited"):
                g.visited.add(mid)
        return g


# ---------------------------------------------------------------------------
# Paths inside a map
# ---------------------------------------------------------------------------

_BLOCKED = {T.WALL, T.WATER, T.SIGN, T.TREE}


def distance_field(grid: np.ndarray, exits: list) -> np.ndarray:
    """Steps from every square of `grid` to the nearest of `exits` (int32,
    -1 = no known way).  Unknown squares count as walkable.  Ledges can only
    be crossed going down."""
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    q = deque()

    def passable(x, y):
        return grid[y, x] not in _BLOCKED

    for e in exits:
        if e[0] == "warp":
            x, y = e[1], e[2]
            if 0 <= x < w and 0 <= y < h and dist[y, x] < 0:
                dist[y, x] = 0
                q.append((x, y))
            continue
        d = e[0]
        if d == "N":
            cells = [(x, 0) for x in range(w)]
        elif d == "S":
            cells = [(x, h - 1) for x in range(w)]
        elif d == "W":
            cells = [(0, y) for y in range(h)]
        else:
            cells = [(w - 1, y) for y in range(h)]
        for x, y in cells:
            if passable(x, y) and dist[y, x] < 0:
                dist[y, x] = 0
                q.append((x, y))

    while q:
        x, y = q.popleft()
        nd = dist[y, x] + 1
        # Predecessors: squares (px, py) from which a step reaches (x, y).
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            px, py = x + dx, y + dy
            if not (0 <= px < w and 0 <= py < h) or dist[py, px] >= 0:
                continue
            if not passable(px, py):
                continue
            moving_down = dy == -1          # pred above us, stepping down
            if (grid[y, x] == T.LEDGE or grid[py, px] == T.LEDGE) and not moving_down:
                continue
            dist[py, px] = nd
            q.append((px, py))
    return dist


def first_step(dist: np.ndarray, x: int, y: int):
    """Direction ('up'/'down'/'left'/'right') that lowers the distance."""
    h, w = dist.shape
    if not (0 <= x < w and 0 <= y < h) or dist[y, x] < 0:
        return None
    best, best_d = None, dist[y, x]
    for name, (dx, dy) in STEP.items():
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h and 0 <= dist[ny, nx] < best_d:
            best, best_d = name, dist[ny, nx]
    if best is None and dist[y, x] == 0:
        return None
    return best


# ---------------------------------------------------------------------------
# Navigator: route + in-map path, updated every step
# ---------------------------------------------------------------------------

OBS_SIZE = 22
#  0-4   next exit: north / south / west / east edge, or a warp (door, stairs)
#  5-8   first step toward it: up / down / left / right
#  9     steps to that exit / 100 (capped at 1)
#  10    a path to the exit is known
#  11    estimated map changes to the target / 10 (capped)
#  12    on the target map
#  13    the target map has been visited before (the way there is known)
#  14    target is east (+) / west (-) on the Town Map, 0.5 = same column
#  15    target is south (+) / north (-), 0.5 = same row
#  16-20 this area is a town / route / building / cave or forest / gym
#  21    this map is new this run (fewer than 2 visits)

EXIT_KIND = {"N": 0, "S": 1, "W": 2, "E": 3, "warp": 4}
DIR_INDEX = {"up": 5, "down": 6, "left": 7, "right": 8}


class Navigator:
    def __init__(self, town: TownMap):
        self.town = town
        self.graph = WorldGraph()
        self.target = 0
        self.map_id = -1
        self.path = []
        self.hops = 0.0
        self.exits = []           # exits from the current map to path[1]
        self.dist = None          # distance field for those exits
        self._dist_key = None
        self._grid_version = -1
        self.map_entries = {}     # map id -> times entered
        self.step_dir = None
        self.steps_to_exit = -1
        self._steps = 0
        self._bfs_step = -100
        self._settled_steps = 0

    def next_map(self):
        return self.path[1] if len(self.path) > 1 else None

    def update(self, mem, tile_map: "T.TileMap", target: int, grid_version: int) -> None:
        """Refresh the route and path for the current position."""
        if mem[W_IS_IN_BATTLE]:
            return
        m = mem[W_CUR_MAP]
        new_map = m != self.map_id
        if new_map:
            self.map_entries[m] = self.map_entries.get(m, 0) + 1
            self._settled_steps = 0
        self._steps += 1
        # The map id changes a moment before the new map's header (warps,
        # connections) is loaded, so only read the header once the player
        # has stood on the new map, outside text boxes, for a few steps (the
        # header lands about 33 frames after the id changes).
        if T.overworld_settled(mem):
            self._settled_steps += 1
        changed = False
        if self._settled_steps == 4 or (self._settled_steps > 4 and self._steps % 16 == 0):
            changed = self.graph.observe(mem)
        if new_map or changed or target != self.target or not self.path:
            self.map_id, self.target = m, target
            self.path, self.hops = self.graph.route(m, target, self.town)
            nxt = self.next_map()
            self.exits = list(self.graph.links.get(m, {}).get(nxt, [])) if nxt is not None else []
            self._dist_key = None
        grid = tile_map.grid(m)
        key = (m, tuple(self.exits))
        stale = grid_version != self._grid_version and self._steps - self._bfs_step >= 8
        if grid is not None and self.exits and (key != self._dist_key or stale
                                                or self.dist is None
                                                or self.dist.shape != grid.shape):
            # Recomputed when the route changes, and at most every 8 steps
            # while newly seen squares change the map.
            self.dist = distance_field(grid, self.exits)
            self._dist_key, self._grid_version = key, grid_version
            self._bfs_step = self._steps
        elif not self.exits or grid is None:
            self.dist = None
            self._dist_key = None
        x, y = mem[W_X_COORD], mem[W_Y_COORD]
        self.steps_to_exit = self.distance_at(x, y)
        self.step_dir = first_step(self.dist, x, y) if self.dist is not None else None
        if self.steps_to_exit == 0 and grid is not None:
            self.step_dir = self._exit_dir(x, y, grid.shape)

    def _exit_dir(self, x, y, shape):
        """On the exit square: which way to press to leave.  Edges: off the
        edge.  Door mats on a building's bottom row: down.  Stairs and other
        warps trigger by standing on them."""
        h, w = shape
        for e in self.exits:
            if e[0] in ("N", "S", "W", "E"):
                if (e[0] == "N" and y == 0) or (e[0] == "S" and y == h - 1) \
                        or (e[0] == "W" and x == 0) or (e[0] == "E" and x == w - 1):
                    return {"N": "up", "S": "down", "W": "left", "E": "right"}[e[0]]
            elif (e[1], e[2]) == (x, y):
                if y == h - 1:
                    return "down"
                if y == 0:
                    return "up"
        return None

    def distance_at(self, x, y) -> int:
        d = self.dist
        if d is None:
            return -1
        h, w = d.shape
        if 0 <= x < w and 0 <= y < h:
            return int(d[y, x])
        return -1

    def obs_vector(self, mem) -> np.ndarray:
        v = np.zeros(OBS_SIZE, dtype=np.float32)
        if mem[W_IS_IN_BATTLE]:
            return v
        m = mem[W_CUR_MAP]
        if self.exits:
            v[EXIT_KIND[self.exits[0][0]]] = 1.0
        if self.step_dir:
            v[DIR_INDEX[self.step_dir]] = 1.0
        if self.steps_to_exit >= 0:
            v[9] = min(self.steps_to_exit / 100.0, 1.0)
            v[10] = 1.0
        v[11] = min(self.hops / 10.0, 1.0)
        v[12] = float(m == self.target)
        v[13] = float(self.target in self.graph.visited)
        (cx, cy), (tx, ty) = self.town.get(m), self.town.get(self.target)
        v[14] = float(np.clip((tx - cx) / 16.0 + 0.5, 0.0, 1.0))
        v[15] = float(np.clip((ty - cy) / 16.0 + 0.5, 0.0, 1.0))
        v[16 + area_kind(m, mem[W_CUR_MAP_TILESET])] = 1.0
        v[21] = float(self.map_entries.get(m, 0) < 2)
        return v

    def describe(self, map_name) -> str:
        """'Route 1 (north)' — the next area and which way the exit is."""
        nxt = self.next_map()
        if nxt is None:
            return ""
        how = ""
        if self.exits:
            k = self.exits[0][0]
            how = {"N": "north", "S": "south", "W": "west", "E": "east", "warp": "door"}[k]
        return f"{map_name(nxt)} ({how})" if how else map_name(nxt)
