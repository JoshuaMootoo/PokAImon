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

# Areas the game won't let you into without badges (badge bitmask needed):
# the Route 22 Gate guard wants the Boulder Badge before Route 23, and the
# League needs all eight.
BADGE_GATES = {
    0xC1: 0x01,      # Route 22 Gate (its guard turns you back without it)
    0x22: 0x01,      # Route 23
    0x6C: 0xFF,      # Victory Road 1F
    0x09: 0xFF,      # Indigo Plateau
}

# Indoor maps you can walk *through* to somewhere else: gates, Viridian
# Forest, caves, the Underground Paths, the Cerulean house with the back
# door.  Any other building entered by a door only leads back out, so the
# route planner never guesses that an unvisited one is on the way to
# somewhere else (pret/pokered map_constants.asm).
PASS_THROUGH_MAPS = frozenset({
    0x2E, 0x2F, 0x31, 0x32, 0x33,                    # Diglett's (Rt 2), forest gates, Route 2 gate, forest
    0x3B, 0x3C, 0x3D, 0x3E, 0x45,                    # Mt. Moon, Cerulean Trashed House
    0x46, 0x47, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E,  # Saffron gates + Underground Path
    0x4F, 0x50, 0x52, 0x54, 0x55, 0x56, 0x57,        # ... Rock Tunnel, Route 11/12 gates
    0x6C, 0x77, 0x79, 0x9C, 0x9F, 0xA0, 0xA1, 0xA2,  # Victory Road, Underground, Safari gate, Seafoam
    0xAE, 0xB8, 0xB9, 0xBA, 0xBB, 0xBE, 0xBF, 0xC0,  # Indigo lobby, Route 15/16/18 gates, Seafoam
    0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xE8,              # Route 22 gate, Victory Road, Diglett's, Rock Tunnel
})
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


# What a building is for, learned from its tileset once visited.
SERVICE_NAMES = {"heal": "heals your team", "shop": "sells items", "gym": "Gym Leader"}


def service_of(tileset) -> str | None:
    if tileset == T.POKECENTER:
        return "heal"
    if tileset == T.MART:
        return "shop"
    if tileset in (T.GYM, T.DOJO):
        return "gym"
    return None


W_PLAYER_FACING = 0xC109   # 0 down, 4 up, 8 left, 0x0C right
FACING = {0x00: "down", 0x04: "up", 0x08: "left", 0x0C: "right"}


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
        self.talked: dict[int, set] = {}      # map -> NPC sprite indices talked to
        self.tilesets: dict[int, int] = {}
        # Each map's warp table as the game stores it: [(x, y, dest map,
        # dest warp index)].  A warp lands on the dest map's warp with that
        # index, which tells which ladder of a cave floor you come out on.
        self.warps: dict[int, list] = {}
        # Map edge crossings: (map, dir) -> (y alignment, x alignment) from
        # the connection header.  Walking off the W/E edge at row y lands
        # on row y + y_align, column x_align of the neighbour (N/S: column
        # x + x_align, row y_align).
        self.conn_align: dict[tuple, tuple] = {}
        self.first_exits = None   # exits of the first map change of the last route()
        self._reach_cache = {}

    def observe(self, mem) -> bool:
        """Read the current map's header.  Returns True if anything new."""
        m = mem[W_CUR_MAP]
        self.tilesets[m] = mem[W_CUR_MAP_TILESET]
        links = {}
        conns = mem[W_CUR_MAP_CONNECTIONS]
        for d in DIRS:
            if conns & CONNECTION_BITS[d]:
                hdr = W_CONNECTION_HEADERS[d]
                links.setdefault(mem[hdr], []).append((d,))
                ya, xa = mem[hdr + 7], mem[hdr + 8]
                self.conn_align[(m, d)] = (ya - 256 if ya > 127 else ya,
                                           xa - 256 if xa > 127 else xa)
        n = min(mem[W_NUM_WARPS], 32)
        table = []
        for i in range(n):
            a = W_WARP_ENTRIES + 4 * i
            y, x, idx, dest = mem[a], mem[a + 1], mem[a + 2], mem[a + 3]
            if dest == LAST_MAP_DEST:
                dest = mem[W_LAST_MAP]
            table.append((x, y, dest, idx))
            if dest == m:
                continue
            links.setdefault(dest, []).append(("warp", x, y))
        warps_changed = self.warps.get(m) != table
        self.warps[m] = table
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
            return changed or warps_changed
        self.links[m] = links
        self.visited.add(m)
        return True

    def services(self) -> dict:
        """{map: 'heal'/'shop'/'gym'} for visited buildings."""
        out = {}
        for m in self.visited:
            sv = service_of(self.tilesets.get(m))
            if sv:
                out[m] = sv
        return out

    def known_maps(self) -> set:
        out = set(self.visited)
        for ns in self.links.values():
            out.update(ns)
        return out

    def route(self, start: int, target: int, town: TownMap, tile_map=None,
              start_pos=None, abilities=frozenset(), blocked=None, badges=0xFF):
        """Shortest known chain of maps from start toward target.

        Returns (path, hops) where path is [start, next, ..., end] and hops
        is the estimated number of map changes to the target (exact when the
        whole way is known).

        An exit only counts if it can be walked to from where the player
        enters that map (using the tile log, with unknown squares counted as
        walkable and trees / water blocked unless Cut / Surf can be used).
        This matters on maps split in two, like Route 2: its north edge
        leads to Pewter City, but from the south half the only way there is
        through Viridian Forest."""
        import heapq
        self.first_exits = None
        if start == target:
            return [start], 0
        blocked = blocked or {}

        def warp_arrival(m, e, nb):
            """The square of nb a warp exit e of m lands on, if known."""
            if e[0] != "warp":
                return None
            for x, y, dest, idx in self.warps.get(m, ()):
                if (x, y) == (e[1], e[2]):
                    table = self.warps.get(nb)
                    if dest == nb and table and idx < len(table):
                        return frozenset([table[idx][:2]])
                    return None
            return None

        def arrival_in(nb, frm):
            """Squares of nb where you come in from frm (its exits back to frm).
            For a map edge, only the squares known to be walkable (the gap in
            the wall where the two maps join), if any are known.  Used when
            the exact landing square isn't known."""
            grid = tile_map.grid(nb) if tile_map is not None else None
            back = self.links.get(nb, {}).get(frm)
            if grid is None or not back:
                return None
            sqs = []
            for e in back:
                cells = _exit_squares(grid, e)
                if e[0] != "warp":
                    known = [(x, y) for x, y in cells
                             if grid[y, x] not in (T.UNKNOWN, T.WALL, T.TREE, T.WATER, T.SIGN)]
                    cells = known or cells
                sqs.extend(cells)
            return frozenset(sqs)

        def edge_arrival(m, nb, exits, mask):
            """Where walking off m's edge lands in nb, from the edge squares
            that can be walked to (mask): a map split in two (Cerulean's
            west edge) only leads into the matching part of the next map."""
            if not exits or any(e[0] == "warp" for e in exits):
                return None
            grid = tile_map.grid(m)
            ngrid = tile_map.grid(nb)
            if grid is None or ngrid is None:
                return None
            nh, nw = ngrid.shape
            sqs = set()
            for e in exits:
                al = self.conn_align.get((m, e[0]))
                if al is None:
                    return None
                ya, xa = al
                for x, y in _exit_squares(grid, e):
                    if not mask[y, x]:
                        continue
                    if e[0] in ("W", "E"):
                        nx, ny = xa, y + ya
                    else:
                        nx, ny = x + xa, ya
                    if 0 <= nx < nw and 0 <= ny < nh and ngrid[ny, nx] not in (
                            T.WALL, T.TREE, T.WATER, T.SIGN):
                        sqs.add((nx, ny))
            return frozenset(sqs) or None

        def merge_connected(nb, exact):
            """Join landing squares of nb that are walkable to each other
            (a gate's two door squares, a wide exit): they are one way on."""
            items = list(exact.items())
            grid = tile_map.grid(nb) if tile_map is not None else None
            if grid is None or len(items) < 2:
                return items
            merged = []
            for arr, es in items:
                for k, (arr2, es2) in enumerate(merged):
                    sq = next(iter(arr))
                    seen = reachable(grid, arr2, abilities, set(blocked.get(nb, ())))
                    if seen[sq[1], sq[0]] if (0 <= sq[0] < grid.shape[1] and 0 <= sq[1] < grid.shape[0]) else False:
                        merged[k] = (arr2 | arr, es2 + es)
                        break
                else:
                    merged.append((arr, list(es)))
            return merged

        def groups(m):
            """[(neighbour, exits, arrival)]: m's exits to each neighbour,
            split by where they land.  Cave floors are joined by several
            ladders that come out in different, unconnected parts of the
            next floor (Mt. Moon), so each ladder is its own way on."""
            out = []
            for nb, exits in self.links.get(m, {}).items():
                exact, rest = {}, []
                for e in exits:
                    arr = warp_arrival(m, e, nb)
                    if arr is None:
                        rest.append(e)
                    else:
                        exact.setdefault(arr, []).append(e)
                for arr, es in merge_connected(nb, exact):
                    out.append((nb, tuple(es), arr))
                if rest:
                    out.append((nb, tuple(rest), arrival_in(nb, m)))
            return out

        def exits_from(m, arrival):
            """[(neighbour, cost, exits, arrival there)] of m reachable from
            the arrival squares.  Cost 1, or 3 when the way there crosses
            squares never seen (so a route over known ground wins over a
            guess)."""
            grid = tile_map.grid(m) if tile_map is not None else None
            if grid is None or not arrival:
                return [(nb, 1, es, arr) for nb, es, arr in groups(m)]
            key = (m, arrival, abilities, hash(grid.tobytes()),
                   tuple(sorted(blocked.get(m, ()))), len(self.warps),
                   getattr(tile_map, "version", 0), len(self.conn_align))
            hit = self._reach_cache.get(key)
            if hit is None:
                bl = set(blocked.get(m, ()))
                seen = reachable(grid, arrival, abilities, bl)
                known = np.where(grid == T.UNKNOWN, T.WALL, grid).astype(grid.dtype)
                seen_known = reachable(known, arrival, abilities, bl)
                hit = []
                for nb, es, arr in groups(m):
                    ok_known = [e for e in es if _reaches(seen_known, known, e)]
                    if ok_known:
                        hit.append((nb, 1, tuple(ok_known),
                                    edge_arrival(m, nb, ok_known, seen_known) or arr))
                        continue
                    ok = [e for e in es if _reaches(seen, grid, e)]
                    if ok:
                        hit.append((nb, 3, tuple(ok), edge_arrival(m, nb, ok, seen) or arr))
                if len(self._reach_cache) > 512:
                    self._reach_cache.clear()
                self._reach_cache[key] = hit
            return hit

        s0 = (start, frozenset([start_pos]) if start_pos else None)
        best = {s0: 0}
        prev = {}
        heap = [(0, 0, s0)]
        tie = 1
        end, end_cost = s0, float("inf")
        while heap:
            g, _, st = heapq.heappop(heap)
            if g > best.get(st, 1e9):
                continue
            m, arrival = st
            if m == target:
                if g < end_cost:
                    end, end_cost = st, g
                break
            if m not in self.visited:
                # Not visited: guess the rest from the Town Map.  Buildings,
                # gates and caves share the Town Map spot of the town or
                # route they belong to, which can be far off (Viridian
                # Forest's north gate sits with Route 2, not Pewter).  So a
                # map entered by a door is scored no worse than the map the
                # door is in, plus 1 for being a building that may lead
                # nowhere.
                h = town.distance(m, target)
                par = prev.get(st)
                par = par[0] if par is not None else None
                if par is not None and any(e[0] == "warp" for e in
                                           self.links.get(par[0], {}).get(m, [])):
                    if m >= FIRST_INDOOR_MAP and m not in PASS_THROUGH_MAPS:
                        # An ordinary building (house, Mart, gym...) that is
                        # not the target: it can only lead back out.
                        continue
                    h = min(h, town.distance(par[0], target)) + 1
                est = g + h + 0.5
                if est < end_cost:
                    end, end_cost = st, est
                continue
            for nb, cost, es, arr in exits_from(m, arrival):
                need = BADGE_GATES.get(nb, 0)
                if badges & need != need:
                    continue                  # the game won't let you in yet
                nst = (nb, arr)
                ng = g + cost
                if ng < best.get(nst, 1e9):
                    best[nst] = ng
                    prev[nst] = (st, es)
                    heapq.heappush(heap, (ng, tie, nst))
                    tie += 1
        if end_cost == float("inf"):          # nothing known leads anywhere
            return [start], float(town.distance(start, target)) + 1.0
        path, via = [end], []
        while path[-1] != s0:
            p, es = prev[path[-1]]
            path.append(p)
            via.append(es)
        path.reverse()
        via.reverse()
        if via:
            self.first_exits = list(via[0])
        return [st[0] for st in path], end_cost

    # -- save / load ----------------------------------------------------

    def to_json(self, map_name=None) -> dict:
        out = {}
        for m in sorted(self.links):
            out[str(m)] = {
                "name": map_name(m) if map_name else str(m),
                "visited": m in self.visited,
                "tileset": self.tilesets.get(m),
                "service": service_of(self.tilesets.get(m)),
                "talked": sorted(self.talked.get(m, ())),
                "warps": [list(w) for w in self.warps.get(m, ())],
                "align": {d: list(self.conn_align[(m, d)]) for d in DIRS
                          if (m, d) in self.conn_align},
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
            if m.get("tileset") is not None:
                g.tilesets[mid] = int(m["tileset"])
            if m.get("talked"):
                g.talked[mid] = set(int(i) for i in m["talked"])
            for d, al in (m.get("align") or {}).items():
                g.conn_align[(mid, d)] = tuple(int(v) for v in al)
            if m.get("warps"):
                g.warps[mid] = [tuple(int(v) for v in w) for w in m["warps"]]
        return g

    def dead_ends(self, tile_map, keep=(), explored: float = 0.6) -> set:
        """Areas that lead nowhere new: visited, mostly seen, and every link
        but one goes to another dead end (a house, a single-room building,
        the upstairs of a house...).  Maps in `keep` (the target and the
        maps on the way to it) and Pokemon Centers (healing) never count.
        Outdoor maps (towns and routes) never count either."""
        dead = set()
        changed = True
        while changed:
            changed = False
            for m in self.visited:
                if m in dead or m in keep or m < FIRST_INDOOR_MAP:
                    continue
                if self.tilesets.get(m) == T.POKECENTER:
                    continue
                grid = tile_map.grid(m) if tile_map is not None else None
                if grid is None or (grid != T.UNKNOWN).mean() < explored:
                    continue
                live = [nb for nb in self.links.get(m, {}) if nb not in dead]
                if len(live) <= 1:
                    dead.add(m)
                    changed = True
        return dead


# ---------------------------------------------------------------------------
# Paths inside a map
# ---------------------------------------------------------------------------

_BLOCKED = {T.WALL, T.WATER, T.SIGN, T.TREE}

# Field moves (pret/pokered: Cut needs the Cascade Badge, Surf the Soul Badge)
MOVE_CUT, MOVE_SURF = 0x0F, 0x39
BADGE_CASCADE, BADGE_SOUL = 0x02, 0x10
W_PARTY_COUNT = 0xD163
W_PARTY_MONS = 0xD16B            # 44 bytes each; moves at +8..+11
W_OBTAINED_BADGES = 0xD356


def field_moves(mem) -> frozenset:
    """Which obstacles the player can get past right now: 'cut' (cut trees)
    and 'surf' (water).  Needs the badge and a party Pokemon that knows it."""
    moves = set()
    for i in range(min(mem[W_PARTY_COUNT], 6)):
        base = W_PARTY_MONS + 44 * i
        moves.update(mem[base + 8 + k] for k in range(4))
    badges = mem[W_OBTAINED_BADGES]
    out = set()
    if MOVE_CUT in moves and badges & BADGE_CASCADE:
        out.add("cut")
    if MOVE_SURF in moves and badges & BADGE_SOUL:
        out.add("surf")
    return frozenset(out)


def blocked_classes(abilities=frozenset()) -> set:
    b = set(_BLOCKED)
    if "cut" in abilities:
        b.discard(T.TREE)
    if "surf" in abilities:
        b.discard(T.WATER)
    return b


def _can_step(grid, ax, ay, bx, by, walls, blocked) -> bool:
    """Can the player step from square A to the neighbouring square B?
    Ledges are one-way: only crossed going down."""
    if grid[by, bx] in walls or (bx, by) in blocked:
        return False
    if (grid[by, bx] == T.LEDGE or grid[ay, ax] == T.LEDGE) and by != ay + 1:
        return False
    return True


# Things to press A on that aren't people, while a story event needs them:
# map -> [((x, y), direction to face it, fn(event) -> bool)].  Event numbers from pret/pokered
# constants/event_constants.asm.
W_EVENT_FLAGS = 0xD747
STORY_OBJECTS = {
    # Bill's house: once Bill (stuck as a Pokemon) has walked into his
    # machine, run the Cell Separation System on the PC at the back.
    # It's a hidden object: only works from below, facing up.
    0x58: [((1, 4), "up", lambda ev: ev(0x55E) and not ev(0x55B))],
}
# Maps where a yes/no prompt should be answered YES (Bill asks for help).
YES_MAPS = {0x58}


def story_objects(mem, m) -> list:
    """[(pseudo sprite index, x, y)] of story objects active on map m."""
    out = []
    ev = lambda i: bool(mem[W_EVENT_FLAGS + (i >> 3)] & (1 << (i & 7)))
    for k, ((ox, oy), _face, cond) in enumerate(STORY_OBJECTS.get(m, ())):
        if cond(ev):
            out.append((200 + k, ox, oy))
    return out


def _exit_squares(grid, e):
    h, w = grid.shape
    if e[0] == "warp":
        return [(e[1], e[2])] if 0 <= e[1] < w and 0 <= e[2] < h else []
    if e[0] == "N":
        return [(x, 0) for x in range(w)]
    if e[0] == "S":
        return [(x, h - 1) for x in range(w)]
    if e[0] == "W":
        return [(0, y) for y in range(h)]
    return [(w - 1, y) for y in range(h)]


def _reaches(seen, grid, e) -> bool:
    """Is exit e reachable in the `seen` grid?  A warp counts if the player
    can stand next to it (its square may be logged wrongly as wall)."""
    h, w = grid.shape
    for x, y in _exit_squares(grid, e):
        if seen[y, x]:
            return True
        if e[0] == "warp":
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and seen[ny, nx]:
                    return True
    return False


def reachable(grid, starts, abilities=frozenset(), blocked=()) -> np.ndarray:
    """Bool grid of squares the player can walk to from any of `starts`
    (unknown squares count as walkable)."""
    h, w = grid.shape
    walls = blocked_classes(abilities)
    seen = np.zeros((h, w), dtype=bool)
    q = deque()
    for x, y in starts:
        if 0 <= x < w and 0 <= y < h and not seen[y, x]:
            seen[y, x] = True
            q.append((x, y))
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and not seen[ny, nx] \
                    and _can_step(grid, x, y, nx, ny, walls, blocked):
                seen[ny, nx] = True
                q.append((nx, ny))
    return seen


def distance_field(grid: np.ndarray, exits: list, blocked=(),
                   abilities=frozenset()) -> np.ndarray:
    """Steps from every square of `grid` to the nearest of `exits` (int32,
    -1 = no known way).  Unknown squares count as walkable.  Ledges can only
    be crossed going down.  `blocked` squares (x, y) count as walls."""
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    q = deque()

    walls = blocked_classes(abilities)

    def passable(x, y):
        return grid[y, x] not in walls and (x, y) not in blocked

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
            if not passable(px, py) or not _can_step(grid, px, py, x, y, walls, blocked):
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


def dead_pockets(grid, start, targets, walls) -> np.ndarray:
    """Bool grid: squares in a dead-end section of the map, seen from the
    player at `start`.

    A section is dead if it hangs off the rest of the map by a single square
    (a cut vertex of the walkable-square graph) and holds nothing worth
    going for: no exit to another area that isn't itself a dead end and no
    unexplored square.  Found with one depth-first search from the player
    (Tarjan's articulation points): the subtree below an articulation point
    that contains no target is a dead end.  Ledge direction is ignored."""
    h, w = grid.shape
    dead = np.zeros((h, w), dtype=bool)
    sx, sy = start
    if not (0 <= sx < w and 0 <= sy < h):
        return dead
    node = (grid != T.UNKNOWN) & ~np.isin(grid, list(walls)) | (grid == T.UNKNOWN)
    tgt = targets | (grid == T.UNKNOWN)
    if not node[sy, sx]:
        return dead
    N = h * w
    disc = np.full(N, -1, dtype=np.int64)
    low = np.zeros(N, dtype=np.int64)
    tcount = np.zeros(N, dtype=np.int64)
    end = np.zeros(N, dtype=np.int64)
    order = []
    nodeflat = node.ravel()
    tflat = tgt.ravel()

    def nbrs(i):
        y, x = divmod(i, w)
        if y > 0:
            yield i - w
        if y < h - 1:
            yield i + w
        if x > 0:
            yield i - 1
        if x < w - 1:
            yield i + 1

    root = sy * w + sx
    disc[root] = low[root] = 0
    order.append(root)
    tcount[root] = int(tflat[root])
    stack = [(root, -1, nbrs(root))]
    cut_children = []          # (child) whose subtree hangs off its parent alone
    while stack:
        v, par, it = stack[-1]
        advanced = False
        for u in it:
            if not nodeflat[u] or u == par:
                continue
            if disc[u] < 0:
                disc[u] = low[u] = len(order)
                order.append(u)
                tcount[u] = int(tflat[u])
                stack.append((u, v, nbrs(u)))
                advanced = True
                break
            low[v] = min(low[v], disc[u])
        if advanced:
            continue
        stack.pop()
        end[v] = len(order)
        if par >= 0:
            low[par] = min(low[par], low[v])
            tcount[par] += tcount[v]
            if low[v] >= disc[par] and tcount[v] == 0:
                cut_children.append(v)
    flat = dead.ravel()
    for c in cut_children:
        flat[order[disc[c]:end[c]]] = True
    return dead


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
        self._exit_try_key, self._exit_tries = None, 0
        # Squares the autopilot bumped into (an NPC standing still, a
        # cutscene trigger, a mislabelled tile): map -> {(x, y): expiry step}.
        self.blocked: dict[int, dict] = {}
        self.abilities = frozenset()      # 'cut' / 'surf' when usable
        self.badges = 0
        self.dead_ends = set()            # explored areas that lead nowhere new
        self.pockets = None               # dead-end sections of this map (bool grid)
        self._pocket_step, self._pocket_version = -1000, -1
        self._plan_step = -1000
        # Exploring: when no known exit leads toward the target, walk to the
        # edge of what has been seen (a "frontier" square next to unseen ones).
        self.explore_goal = None          # (x, y) on the current map
        self.explore_dir = None           # next step toward it
        self._explore_dist = None
        self._explore_key = None
        self._explore_pick_step = -1000
        self._explore_bfs_step = -1000
        # Buildings: visit every door on the way, talk to everyone inside.
        self.mode = "route"               # route / visit / talk / heal
        self.visit_map = None             # building being walked to
        self.locked = {}                  # building -> step until which its door counts as locked
        self.talk_action = None           # 'a' or a direction while talking to someone
        self.talk_target = None           # (sprite index, x, y)
        self._talk_steps = {}             # map -> steps spent trying to talk there
        self.heal = False                 # heading to a Pokemon Center to heal
        self._visit_steps = {}            # building -> steps spent trying to get in
        self._visit_skip = {}             # map -> step until which its doors aren't tried
        self._explore_idle = {}           # map -> (grid version, steps exploring without news)
        self._npcs_here = set()
        self._talked_visit = set()        # who was talked to on this visit (target map)
        self._talk_skip = {}              # (map, sprite) -> step until which it isn't tried
        self._a_key, self._a_presses = None, 0

    def next_map(self):
        return self.path[1] if len(self.path) > 1 else None

    def update(self, mem, tile_map: "T.TileMap", target: int, grid_version: int,
               heal: bool = False) -> None:
        """Refresh the route and path for the current position.

        heal: the team needs healing and target is a Pokemon Center."""
        self.heal = heal
        if mem[W_IS_IN_BATTLE]:
            self._in_battle = True
            return
        if getattr(self, "_in_battle", False):
            # A battle just ended.  A square blocked just before it was most
            # likely the trainer who walked up to start it (or the rival's
            # cutscene), not a wall: forget those.
            self._in_battle = False
            here = self.blocked.get(mem[W_CUR_MAP], {})
            for sq, until in list(here.items()):
                if until - 400 >= self._steps - 40:
                    del here[sq]
                    self._plan_step = -1000
        m = mem[W_CUR_MAP]
        new_map = m != self.map_id
        if new_map:
            self.map_entries[m] = self.map_entries.get(m, 0) + 1
            self._settled_steps = 0
            self._talked_visit = set()
            self._talk_steps[m] = 0 if m == target else self._talk_steps.get(m, 0)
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
        if self._steps % 16 == 1 or new_map:
            abil = field_moves(mem)
            if abil != self.abilities:
                self.abilities, changed = abil, True
            if mem[W_OBTAINED_BADGES] != self.badges:
                self.badges, changed = mem[W_OBTAINED_BADGES], True
        x, y = mem[W_X_COORD], mem[W_Y_COORD]
        replan = self._steps - self._plan_step >= 64     # the tile log has grown
        # On entering a map the route is first planned without knowing where
        # the player stands; plan again as soon as that is known, so exits
        # that can't be walked to from here (Route 2's south half) are dropped.
        replan = replan or self._settled_steps == 4
        if new_map or changed or replan or target != self.target or not self.path:
            self.map_id, self.target = m, target
            self._plan_step = self._steps
            blocked = {mm: set(self._blocked_here(mm)) for mm in self.blocked}
            self.path, self.hops = self.graph.route(
                m, target, self.town, tile_map, (x, y) if self._settled_steps >= 4 else None,
                self.abilities, blocked, self.badges)
            self.dead_ends = self.graph.dead_ends(tile_map, keep=set(self.path) | {target})
            nxt = self.next_map()
            if nxt is None:
                self.exits = []
            elif self.graph.first_exits:
                self.exits = list(self.graph.first_exits)
            else:
                self.exits = list(self.graph.links.get(m, {}).get(nxt, []))
            self._dist_key = None
        grid = tile_map.grid(m)
        blocked = self._blocked_here(m)
        route_exits = self.exits
        self.mode, self.visit_map = ("heal" if heal else "route"), None
        if (not heal and grid is not None and T.overworld_settled(mem)
                and self._visit_skip.get(m, -1) <= self._steps):
            doors = self._unvisited_doors(m)
            if doors:
                self.exits = [e for _nb, e in doors]
                self.mode, self.visit_map = "visit", doors[0][0]
        key = (m, tuple(self.exits), tuple(sorted(blocked)), self.abilities)
        stale = grid_version != self._grid_version and self._steps - self._bfs_step >= 8
        if grid is not None and self.exits and (key != self._dist_key or stale
                                                or self.dist is None
                                                or self.dist.shape != grid.shape):
            # Recomputed when the route changes, and at most every 8 steps
            # while newly seen squares change the map.
            self.dist = distance_field(grid, self.exits, blocked, self.abilities)
            self._dist_key, self._grid_version = key, grid_version
            self._bfs_step = self._steps
        elif not self.exits or grid is None:
            self.dist = None
            self._dist_key = None
        self._update_pockets(m, x, y, grid, grid_version, new_map)
        self.steps_to_exit = self.distance_at(x, y)
        if (self.mode != "visit" and self.exits and self.dist is not None and self.steps_to_exit < 0
                and self._settled_steps >= 4 and self._steps - self._plan_step >= 8):
            self._plan_step = -1000       # the exit can't be reached from here: re-plan next step
        self.step_dir = first_step(self.dist, x, y) if self.dist is not None else None
        if self.steps_to_exit != 0:
            self._exit_try_key = None
        if self.steps_to_exit == 0 and grid is not None:
            self.step_dir = self._exit_dir(x, y, grid)
        if self.mode == "visit" and self.step_dir is None:
            # Can't get to those doors from here: carry on with the route
            # (and plan its path now, not on the next step, where the same
            # unreachable doors would win again).
            self.mode, self.visit_map, self.exits = "route", None, route_exits
            self._visit_skip[m] = self._steps + 32      # look again in a while
            if grid is not None and route_exits:
                self.dist = distance_field(grid, route_exits, blocked, self.abilities)
                self._dist_key = (m, tuple(route_exits), tuple(sorted(blocked)), self.abilities)
            else:
                self.dist, self._dist_key = None, None
            self.steps_to_exit = self.distance_at(x, y)
            self.step_dir = first_step(self.dist, x, y) if self.dist is not None else None
            if self.steps_to_exit == 0 and grid is not None:
                self.step_dir = self._exit_dir(x, y, grid)
        if self.mode == "visit" and self.steps_to_exit > 0 and self.dist is not None:
            self.visit_map = self._door_owner(m, x, y)
        if self.mode == "visit" and self.visit_map is not None:
            # A door that won't open ("The Gym's doors are locked") shows a
            # text box instead of bumping: give up on it after a while.
            n = self._visit_steps.get(self.visit_map, 0) + 1
            self._visit_steps[self.visit_map] = n
            if n > 120:
                self.locked[self.visit_map] = self._steps + 5000
                self._visit_steps[self.visit_map] = 0
                self._plan_step = -1000
        # Inside a building: talk to everyone once (heal at the nurse when
        # that is why it came).
        self.talk_action, self.talk_target = None, None
        if grid is not None and T.overworld_settled(mem) and self._is_building(m, mem):
            self._plan_talk(mem, m, x, y, grid, blocked)
            if self.talk_action is not None:
                self.mode = "heal" if heal else "talk"
                self.step_dir = None
        if self.step_dir is None and grid is not None and T.overworld_settled(mem):
            idle = self._explore_idle.get(m, (grid_version, 0))
            idle = (grid_version, idle[1] + 1) if idle[0] == grid_version else (grid_version, 0)
            self._explore_idle[m] = idle
            if idle[1] < 60:          # 60 steps of exploring without seeing anything new: stop
                self._npcs_here = {(nx, ny) for _i, nx, ny in T.npc_sprites(mem)}
                self._update_explore(m, x, y, grid, blocked, grid_version, new_map)
            else:
                self.explore_goal = self.explore_dir = None
        else:
            self.explore_goal = self.explore_dir = None

    # -- buildings ------------------------------------------------------

    def _is_building(self, m, mem) -> bool:
        return (m >= FIRST_INDOOR_MAP and m not in PASS_THROUGH_MAPS
                and area_kind(m, mem[W_CUR_MAP_TILESET]) in (BUILDING, GYM))

    def _unvisited_doors(self, m):
        """[(building, warp exit)] for doors here into buildings not yet
        visited (not gates or caves, not locked), nearest first is decided
        by the distance field."""
        out = []
        for nb, exits in self.graph.links.get(m, {}).items():
            if nb in self.graph.visited or nb < FIRST_INDOOR_MAP or nb in PASS_THROUGH_MAPS:
                continue
            if self.locked.get(nb, -1) > self._steps:
                continue
            need = BADGE_GATES.get(nb, 0)
            if self.badges & need != need:
                continue
            out.extend((nb, e) for e in exits if e[0] == "warp")
        return out

    def _door_owner(self, m, x, y):
        """Which building the walk from (x, y) ends at."""
        d = self.dist
        for _ in range(300):
            if d is None or not (0 <= y < d.shape[0] and 0 <= x < d.shape[1]) or d[y, x] <= 0:
                break
            step = first_step(d, x, y)
            if step is None:
                break
            x, y = x + STEP[step][0], y + STEP[step][1]
        for nb, exits in self.graph.links.get(m, {}).items():
            if ("warp", x, y) in [tuple(e) for e in exits]:
                return nb
        return self.visit_map

    def _plan_talk(self, mem, m, x, y, grid, blocked) -> None:
        """Walk next to someone not talked to yet (or the nurse, to heal),
        face them and press A.  Counters count: you can talk across one.
        Story objects that aren't people (Bill's Cell Separator PC) come
        first while the story needs them."""
        npcs = T.npc_sprites(mem)
        story = story_objects(mem, m)
        if not npcs and not story:
            return
        done = self.graph.talked.setdefault(m, set())
        if story and not self.heal:
            todo = story
            done = set()                        # keep trying until the story moves on
        elif self.heal:
            if service_of(mem[W_CUR_MAP_TILESET]) != "heal":
                return                          # not here: head for the Center
            # The nurse stands at the top, behind the counter.
            todo = [min(npcs, key=lambda n: n[2])]
        else:
            if self._talk_steps.get(m, 0) > 200:
                return                          # tried long enough here
            if m == self.target:
                # Something to do here (Oak's Lab with the parcel...): talk
                # to everyone again on every visit.
                done = self._talked_visit
            todo = [n for n in npcs if n[0] not in done]
        todo = [n for n in todo if self._talk_skip.get((m, n[0]), -1) <= self._steps]
        if not todo:
            return
        self._talk_steps[m] = self._talk_steps.get(m, 0) + 1
        h, w = grid.shape
        walls = blocked_classes(self.abilities)
        occupied = {(nx, ny) for _i, nx, ny in npcs}
        # Sprites can sit outside the map's squares (off the edge, or stale
        # data right after a warp): only plan for ones inside it.
        todo = [n for n in todo if 0 <= n[1] < w and 0 <= n[2] < h]
        if not todo:
            return
        spots = {}                              # standing square -> (npc, facing dir)
        story_face = {200 + k: f for k, (_xy, f, _c) in enumerate(STORY_OBJECTS.get(m, ()))}
        for n in todo:
            _i, nx, ny = n
            for name, (dx, dy) in STEP.items():
                if _i in story_face:
                    # A thing, not a person: only from the side it is used
                    # from, right next to it.
                    if name != story_face[_i]:
                        continue
                    sx, sy = nx - dx, ny - dy
                    if 0 <= sx < w and 0 <= sy < h and grid[sy, sx] not in walls \
                            and (sx, sy) not in occupied and (sx, sy) not in blocked:
                        spots.setdefault((sx, sy), (n, name))
                    continue
                for reach in (1, 2):
                    sx, sy = nx - dx * reach, ny - dy * reach
                    if not (0 <= sx < w and 0 <= sy < h) or (sx, sy) in occupied:
                        continue
                    if grid[sy, sx] in walls or (sx, sy) in blocked:
                        continue
                    if reach == 2:
                        mx_, my_ = nx - dx, ny - dy
                        if not (0 <= mx_ < w and 0 <= my_ < h) or grid[my_, mx_] != T.WALL:
                            continue            # only across a counter
                    spots.setdefault((sx, sy), (n, name))
        if not spots:
            return
        if (x, y) in spots:
            n, face = spots[(x, y)]
            self.talk_target = n
            if FACING.get(mem[W_PLAYER_FACING] & 0x0C) != face:
                self.talk_action = face         # turn toward them (they block the step)
            else:
                self.talk_action = "a"
                if not self.heal:
                    done.add(n[0])
                key = (m, x, y, n[0])
                self._a_presses = self._a_presses + 1 if key == self._a_key else 1
                self._a_key = key
                if self._a_presses > 6:
                    # Pressed A here six times and nothing answered: give up
                    # on them for a while and let the AI have the controls.
                    self._talk_skip[(m, n[0])] = self._steps + 300
                    self._talked_visit.add(n[0])
                    self.graph.talked.setdefault(m, set()).add(n[0])
                    self.talk_action, self.talk_target = None, None
            return
        d = distance_field(grid, [("warp", sx, sy) for sx, sy in spots], set(blocked) | occupied,
                           self.abilities)
        step = first_step(d, x, y)
        if step is not None:
            self.talk_action = step
            self.talk_target = spots[min(spots, key=lambda p: abs(p[0] - x) + abs(p[1] - y))][0]

    # -- exploring ------------------------------------------------------

    def frontier(self, grid, blocked=()) -> np.ndarray:
        """Bool grid: seen, walkable squares next to an unseen one."""
        walls = blocked_classes(self.abilities)
        unk = grid == T.UNKNOWN
        for nx, ny in getattr(self, "_npcs_here", ()):
            # Squares under NPCs that never move stay unseen: not worth a look.
            if 0 <= ny < unk.shape[0] and 0 <= nx < unk.shape[1]:
                unk[ny, nx] = False
        ok = ~unk & ~np.isin(grid, list(walls))
        near = np.zeros_like(unk)
        near[1:, :] |= unk[:-1, :]
        near[:-1, :] |= unk[1:, :]
        near[:, 1:] |= unk[:, :-1]
        near[:, :-1] |= unk[:, 1:]
        f = ok & near
        for bx, by in blocked:
            if 0 <= by < f.shape[0] and 0 <= bx < f.shape[1]:
                f[by, bx] = False
        return f

    def _update_explore(self, m, x, y, grid, blocked, grid_version, new_map) -> None:
        """Pick (and keep) a frontier square to walk to and the step toward it.

        The goal is the nearest frontier square by walking distance over seen
        ground, nudged toward the guide's target on the Town Map, and is kept
        until it stops being a frontier (its unseen neighbours came into view),
        is reached, or turns out unreachable."""
        g = self.explore_goal
        keep = (not new_map and g is not None and self._explore_key == m
                and 0 <= g[1] < grid.shape[0] and 0 <= g[0] < grid.shape[1]
                and g != (x, y) and self._steps - self._explore_pick_step < 96)
        if keep:
            gx, gy = g
            keep = bool(self.frontier(grid[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2])
                        [gy - max(0, gy - 1), gx - max(0, gx - 1)]) and (gx, gy) not in blocked
        if not keep:
            g = self._pick_frontier(m, x, y, grid, blocked)
            self.explore_goal, self._explore_key = g, m
            self._explore_pick_step = self._steps
            self._explore_dist = None
            if g is None:
                self.explore_dir = None
                return
        stale = grid_version != self._grid_version and self._steps - self._explore_bfs_step >= 8
        d = self._explore_dist
        if d is None or d.shape != grid.shape or stale or d[y, x] < 0:
            d = distance_field(grid, [("warp",) + tuple(self.explore_goal)], blocked, self.abilities)
            self._explore_dist = d
            self._explore_bfs_step = self._steps
        self.explore_dir = first_step(d, x, y)
        if self.explore_dir is None:          # can't get there after all
            self.explore_goal = None

    def _pick_frontier(self, m, x, y, grid, blocked):
        f = self.frontier(grid, blocked)
        if not f.any():
            return None
        h, w = grid.shape
        walls = blocked_classes(self.abilities)
        # Walking distance from the player over seen squares only.
        dist = np.full((h, w), -1, dtype=np.int32)
        if not (0 <= x < w and 0 <= y < h):
            return None
        dist[y, x] = 0
        q = deque([(x, y)])
        known = grid != T.UNKNOWN
        while q:
            cx, cy = q.popleft()
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and dist[ny, nx] < 0 and known[ny, nx] \
                        and _can_step(grid, cx, cy, nx, ny, walls, blocked):
                    dist[ny, nx] = dist[cy, cx] + 1
                    q.append((nx, ny))
        cand = f & (dist > 0)
        if self.pockets is not None and self.pockets.shape == cand.shape:
            cand &= ~self.pockets          # dead-end corners aren't worth a look
        if not cand.any():
            return None
        ys, xs = np.nonzero(cand)
        score = dist[ys, xs].astype(np.float32)
        # Lean toward where the target is on the Town Map.
        (ax, ay), (bx, by) = self.town.get(m), self.town.get(self.target)
        vx, vy = bx - ax, by - ay
        norm = (vx * vx + vy * vy) ** 0.5
        if norm > 0:
            score -= 0.5 * ((xs - x) * vx + (ys - y) * vy) / norm
        i = int(np.argmin(score))
        return int(xs[i]), int(ys[i])

    def _blocked_here(self, m) -> set:
        b = self.blocked.get(m)
        if not b:
            return set()
        for sq in [sq for sq, until in b.items() if until <= self._steps]:
            del b[sq]
        return set(b)

    def block(self, m, x, y, steps=400) -> None:
        """Treat (x, y) on map m as a wall for a while.  If it is the door of
        a building not visited yet, the building counts as locked for a long
        while (Viridian Gym stays shut until late in the game)."""
        self.blocked.setdefault(m, {})[(x, y)] = self._steps + steps
        for nb, exits in self.graph.links.get(m, {}).items():
            if nb not in self.graph.visited and ("warp", x, y) in [tuple(e) for e in exits]:
                self.locked[nb] = self._steps + 5000

    def _update_pockets(self, m, x, y, grid, grid_version, new_map) -> None:
        """Dead-end sections of this map (see dead_pockets), refreshed when
        the map changes and every 16 steps while it is being explored."""
        if grid is None:
            self.pockets = None
            return
        if not (new_map or self.pockets is None or self.pockets.shape != grid.shape
                or (self._steps - self._pocket_step >= 16
                    and grid_version != self._pocket_version)):
            return
        targets = np.zeros(grid.shape, dtype=bool)
        h, w = grid.shape
        for nb, exits in self.graph.links.get(m, {}).items():
            if nb in self.dead_ends:
                continue
            for e in exits:
                for ex, ey in _exit_squares(grid, e):
                    targets[ey, ex] = True
        walls = blocked_classes(self.abilities)
        self.pockets = dead_pockets(grid, (x, y), targets, walls)
        self._pocket_step, self._pocket_version = self._steps, grid_version

    def in_dead_pocket(self, x, y) -> bool:
        p = self.pockets
        return p is not None and 0 <= y < p.shape[0] and 0 <= x < p.shape[1] and bool(p[y, x])

    def dead_end_doors(self, m) -> set:
        """Squares of map m whose warp leads into a known dead end."""
        out = set()
        for nb, exits in self.graph.links.get(m, {}).items():
            if nb in self.dead_ends:
                out.update((e[1], e[2]) for e in exits if e[0] == "warp")
        return out

    def path_is_mapped(self, x, y, grid, limit=500) -> bool:
        """True if every square on the planned path from (x, y) to the exit
        has been seen (none are guesses)."""
        d = self.dist
        if d is None or grid is None or d.shape != grid.shape:
            return False
        h, w = d.shape
        for _ in range(limit):
            if not (0 <= x < w and 0 <= y < h) or d[y, x] < 0:
                return False
            if grid[y, x] == T.UNKNOWN:
                return False
            if d[y, x] == 0:
                return True
            step = first_step(d, x, y)
            if step is None:
                return False
            dx, dy = STEP[step]
            x, y = x + dx, y + dy
        return False

    def _exit_dir(self, x, y, grid):
        """On the exit square: which way to press to leave.  Edges: off the
        edge.  Warps: the game warps you when you push against something
        solid while standing on one (door mats, the back door of a house),
        so push toward the walls around it in turn; if none of those works,
        step off so the next step walks back onto it (stairs and ladders
        trigger when stepped on)."""
        h, w = grid.shape
        for e in self.exits:
            if e[0] in ("N", "S", "W", "E"):
                if (e[0] == "N" and y == 0) or (e[0] == "S" and y == h - 1) \
                        or (e[0] == "W" and x == 0) or (e[0] == "E" and x == w - 1):
                    return {"N": "up", "S": "down", "W": "left", "E": "right"}[e[0]]
            elif (e[1], e[2]) == (x, y):
                push, off = [], []
                for d in ("down", "up", "left", "right"):
                    dx, dy = STEP[d]
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < w and 0 <= ny < h):
                        push.append(d)          # off the map: always solid
                    elif grid[ny, nx] in (T.WALL, T.TREE, T.WATER, T.SIGN):
                        push.append(d)
                    elif grid[ny, nx] != T.UNKNOWN:
                        off.append(d)
                options = push + off[:1]
                if not options:
                    return None
                key = (self.map_id, x, y)
                if key != self._exit_try_key:
                    self._exit_try_key, self._exit_tries = key, 0
                self._exit_tries += 1
                if self._exit_tries > 24:
                    return None                 # it won't open: leave it to the policy
                # Two presses per direction (the first may only turn the
                # player to face it).
                return options[((self._exit_tries - 1) // 2) % len(options)]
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
        if self.mode == "visit" and self.visit_map is not None:
            return f"Visiting {map_name(self.visit_map)} (door)"
        if self.mode == "talk":
            return "Talking to people here"
        if self.mode == "heal" and self.talk_action is not None:
            return "Healing at the counter"
        nxt = self.next_map()
        if nxt is None:
            return ""
        how = ""
        if self.exits:
            k = self.exits[0][0]
            how = {"N": "north", "S": "south", "W": "west", "E": "east", "warp": "door"}[k]
        return f"{map_name(nxt)} ({how})" if how else map_name(nxt)
