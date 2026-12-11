"""Pokemon Blue Game Guide — rule-based progression tracker.

This is the second "AI" in the two-agent system.  It is entirely
deterministic and requires no training — it simply reads the current
game state, works out which milestone has been reached, and tells the
PPO learner:

  1. How far through the game it is (normalised progress scalar)
  2. Which map it should be heading toward next (target map hint)
  3. A one-time bonus reward every time a new milestone is unlocked

Milestone state intentionally persists across episodes (like
tile_visit_count / visited_maps) so the guide always points toward
genuinely new territory rather than resetting its knowledge each time.

Walkthrough reference: bulbapedia.bulbagarden.net/wiki/
    Walkthrough:Pokémon_Red_and_Blue/Part_1  …/Part_17
"""

# ---------------------------------------------------------------------------
# Map ID constants  (values stored at 0xD35E in WRAM).
# Taken from pret/pokered constants/map_constants.asm.
# ---------------------------------------------------------------------------

MAP_PALLET_TOWN      = 0x00
MAP_VIRIDIAN_CITY    = 0x01
MAP_PEWTER_CITY      = 0x02
MAP_CERULEAN_CITY    = 0x03
MAP_LAVENDER_TOWN    = 0x04
MAP_VERMILION_CITY   = 0x05
MAP_CELADON_CITY     = 0x06
MAP_FUCHSIA_CITY     = 0x07
MAP_CINNABAR_ISLAND  = 0x08
MAP_INDIGO_PLATEAU   = 0x09
MAP_SAFFRON_CITY     = 0x0A

MAP_ROUTE_1          = 0x0C
MAP_ROUTE_2          = 0x0D
MAP_ROUTE_3          = 0x0E
MAP_ROUTE_4          = 0x0F
MAP_ROUTE_22         = 0x21
MAP_ROUTE_24         = 0x23
MAP_ROUTE_25         = 0x24
MAP_BILLS_HOUSE      = 0x58
MAP_OAKS_LAB         = 0x28
MAP_VIRIDIAN_MART    = 0x2A
MAP_VIRIDIAN_GYM     = 0x2D
MAP_VIRIDIAN_FOREST  = 0x33
MAP_PEWTER_GYM       = 0x36
MAP_MT_MOON_1F       = 0x3B
MAP_MT_MOON_B1F      = 0x3C
MAP_MT_MOON_B2F      = 0x3D
MAP_CERULEAN_GYM     = 0x41
MAP_ROCK_TUNNEL_1F   = 0x52
MAP_VERMILION_GYM    = 0x5C
MAP_SS_ANNE          = 0x5F   # S.S. Anne 1F
MAP_VICTORY_ROAD_1F  = 0x6C
MAP_E4_LANCE         = 0x71
MAP_HALL_OF_FAME     = 0x76
MAP_CHAMPION_ROOM    = 0x78
MAP_CELADON_GYM      = 0x86
MAP_POKEMON_TOWER_1F = 0x8E
MAP_FUCHSIA_GYM      = 0x9D
MAP_POKEMON_MANSION  = 0xA5   # Pokemon Mansion 1F
MAP_CINNABAR_GYM     = 0xA6
MAP_SAFFRON_GYM      = 0xB2
MAP_SILPH_CO_1F      = 0xB5
MAP_SEAFOAM_1F       = 0xC0
MAP_SAFARI_ZONE      = 0xD9   # Safari Zone East
MAP_E4_LORELEI       = 0xF5
MAP_E4_BRUNO         = 0xF6
MAP_E4_AGATHA        = 0xF7

# ---------------------------------------------------------------------------
# Badge bitmasks  (0xD356)
# ---------------------------------------------------------------------------

BADGE_BOULDER  = 0x01   # Brock     — Pewter Gym
BADGE_CASCADE  = 0x02   # Misty     — Cerulean Gym
BADGE_THUNDER  = 0x04   # Lt. Surge — Vermilion Gym
BADGE_RAINBOW  = 0x08   # Erika     — Celadon Gym
BADGE_SOUL     = 0x10   # Koga      — Fuchsia Gym
BADGE_MARSH    = 0x20   # Sabrina   — Saffron Gym
BADGE_VOLCANO  = 0x40   # Blaine    — Cinnabar Gym
BADGE_EARTH    = 0x80   # Giovanni  — Viridian Gym

# Event flags (wEventFlags at 0xD747, one bit each; pret/pokered
# constants/event_constants.asm)
W_EVENT_FLAGS = 0xD747
EVENT_GOT_STARTER = 0x22
EVENT_GOT_POKEDEX = 0x25
EVENT_OAK_GOT_PARCEL = 0x38
EVENT_GOT_OAKS_PARCEL = 0x39
# Bill (Route 25): talk to him (he's stuck as a Pokemon, say YES), use
# the Cell Separator PC at the back of the room, talk to him again.
EVENT_MET_BILL = 0x550
EVENT_USED_CELL_SEPARATOR_ON_BILL = 0x55B
EVENT_GOT_SS_TICKET = 0x55C
EVENT_BILL_SAID_USE_CELL_SEPARATOR = 0x55E


def event_reader(mem):
    """fn(index) -> bool reading the game's event flags."""
    return lambda i: bool(mem[W_EVENT_FLAGS + (i >> 3)] & (1 << (i & 7)))


# ---------------------------------------------------------------------------
# Milestone table
#
# Each entry is a tuple:
#   (name,  next_target_map_id,  detector_fn)
#
# detector_fn(badge_bitmask: int, visited_maps: set[int], event: fn(index) -> bool) -> bool
#   Returns True once this milestone has been reached.
#
# Milestones are ordered — the guide advances through them linearly.
# The detector for milestone N is evaluated only after milestone N-1 is done.
# ---------------------------------------------------------------------------

MILESTONES = [
    # 0 — game begins in Pallet Town; head north to Viridian City
    ("start",
     MAP_VIRIDIAN_CITY,
     lambda b, vm, ev: True),

    # 1 — reached Viridian City.  The Poke Mart clerk hands over Oak's
    #     Parcel as soon as you walk in.
    ("viridian_city",
     MAP_VIRIDIAN_MART,
     lambda b, vm, ev: MAP_VIRIDIAN_CITY in vm),

    # 2 — got Oak's Parcel; take it back to Oak's Lab in Pallet Town.
    ("got_parcel",
     MAP_OAKS_LAB,
     lambda b, vm, ev: ev(EVENT_GOT_OAKS_PARCEL)),

    # 3 — parcel delivered (Oak gives the Pokedex).  The old man in
    #     Viridian City now lets you pass: go north through Route 2 to
    #     Viridian Forest.
    ("parcel_delivered",
     MAP_VIRIDIAN_FOREST,
     lambda b, vm, ev: ev(EVENT_OAK_GOT_PARCEL)),

    # 4 — entered Viridian Forest; old man has moved, parcel delivered.
    #     Navigate the forest maze north to Pewter City.
    ("viridian_forest",
     MAP_PEWTER_CITY,
     lambda b, vm, ev: MAP_VIRIDIAN_FOREST in vm),

    # 5 — reached Pewter City; challenge Brock in the Pewter Gym.
    ("pewter_city",
     MAP_PEWTER_GYM,
     lambda b, vm, ev: MAP_PEWTER_CITY in vm),

    # 6 — Boulder Badge earned.  Head east on Route 3 toward Mt. Moon.
    ("badge_boulder",
     MAP_MT_MOON_1F,
     lambda b, vm, ev: bool(b & BADGE_BOULDER)),

    # 7 — entered Mt. Moon.  Navigate through to Route 4 east exit.
    ("mt_moon",
     MAP_CERULEAN_CITY,
     lambda b, vm, ev: MAP_MT_MOON_1F in vm),

    # 8 — reached Cerulean City.  Story first: go north over Nugget Bridge
    #     (Route 24) and east along Route 25 to Bill's house.  Bill gives
    #     the S.S. Ticket, without which the S.S. Anne (and HM01 Cut) can't
    #     be reached.
    ("cerulean_city",
     MAP_BILLS_HOUSE,
     lambda b, vm, ev: MAP_CERULEAN_CITY in vm),

    # 9 — got the S.S. Ticket from Bill.  Back to Cerulean to beat Misty.
    ("got_ss_ticket",
     MAP_CERULEAN_GYM,
     lambda b, vm, ev: ev(EVENT_GOT_SS_TICKET)),

    # 9 — Cascade Badge earned.  Head south/east to Vermilion City.
    ("badge_cascade",
     MAP_VERMILION_CITY,
     lambda b, vm, ev: bool(b & BADGE_CASCADE)),

    # 10 — reached Vermilion City.  Board S.S. Anne to get HM01 Cut,
    #     then challenge Lt. Surge.
    ("vermilion_city",
     MAP_VERMILION_GYM,
     lambda b, vm, ev: MAP_VERMILION_CITY in vm),

    # 11 — Thunder Badge earned.  Head east via Diglett's Cave / Rock Tunnel
    #     toward Lavender Town, then west to Celadon City.
    ("badge_thunder",
     MAP_CELADON_CITY,
     lambda b, vm, ev: bool(b & BADGE_THUNDER)),

    # 12 — reached Celadon City.  Defeat Erika; clear Rocket Hideout for
    #      the Silph Scope.
    ("celadon_city",
     MAP_CELADON_GYM,
     lambda b, vm, ev: MAP_CELADON_CITY in vm),

    # 13 — Rainbow Badge earned.  Head to Lavender Town with the Silph
    #      Scope to clear Pokemon Tower and rescue Mr. Fuji (Poke Flute).
    ("badge_rainbow",
     MAP_LAVENDER_TOWN,
     lambda b, vm, ev: bool(b & BADGE_RAINBOW)),

    # 14 — reached Lavender Town.  Climb Pokemon Tower to the 7F, defeat
    #      the Rockets, and get the Poke Flute from Mr. Fuji.
    ("lavender_town",
     MAP_FUCHSIA_CITY,
     lambda b, vm, ev: MAP_LAVENDER_TOWN in vm),

    # 15 — reached Fuchsia City.  Get HM04 Strength from the Safari Zone
    #      Warden; challenge Koga in the Fuchsia Gym.
    ("fuchsia_city",
     MAP_FUCHSIA_GYM,
     lambda b, vm, ev: MAP_FUCHSIA_CITY in vm),

    # 16 — Soul Badge earned.  Head to Saffron City (give a beverage to
    #      the gate guard if not done already); clear Silph Co.
    ("badge_soul",
     MAP_SAFFRON_CITY,
     lambda b, vm, ev: bool(b & BADGE_SOUL)),

    # 17 — reached Saffron City.  Clear Silph Co. for the Master Ball;
    #      then challenge Sabrina.
    ("saffron_city",
     MAP_SAFFRON_GYM,
     lambda b, vm, ev: MAP_SAFFRON_CITY in vm),

    # 18 — Marsh Badge earned.  Surf west along Routes 19-20 to reach
    #      Cinnabar Island.  Explore Pokemon Mansion for the Secret Key.
    ("badge_marsh",
     MAP_CINNABAR_ISLAND,
     lambda b, vm, ev: bool(b & BADGE_MARSH)),

    # 19 — reached Cinnabar Island.  Get Secret Key from Pokemon Mansion;
    #      challenge Blaine.
    ("cinnabar_island",
     MAP_CINNABAR_GYM,
     lambda b, vm, ev: MAP_CINNABAR_ISLAND in vm),

    # 20 — Volcano Badge earned.  Return north to Viridian City and
    #      challenge Giovanni to earn the final badge.
    ("badge_volcano",
     MAP_VIRIDIAN_GYM,
     lambda b, vm, ev: bool(b & BADGE_VOLCANO)),

    # 21 — Earth Badge earned!  All 8 badges collected.  Head to Route 23
    #      and through Victory Road to the Indigo Plateau.
    ("badge_earth",
     MAP_VICTORY_ROAD_1F,
     lambda b, vm, ev: bool(b & BADGE_EARTH)),

    # 22 — entered Victory Road.  Solve the boulder puzzles to exit north.
    ("victory_road",
     MAP_E4_LORELEI,
     lambda b, vm, ev: MAP_VICTORY_ROAD_1F in vm),

    # 23 — entered Elite Four.  Defeat Lorelei, Bruno, Agatha, Lance, then
    #      the Champion to reach the Hall of Fame.
    ("elite_four",
     MAP_HALL_OF_FAME,
     lambda b, vm, ev: MAP_E4_LORELEI in vm),

    # 24 — Hall of Fame!  Game completed.
    ("hall_of_fame",
     MAP_HALL_OF_FAME,
     lambda b, vm, ev: MAP_HALL_OF_FAME in vm),
]

NUM_MILESTONES = len(MILESTONES)  # 26
MILESTONE_LAYOUT = 2        # bump when milestones are inserted (see load_state_dict)

# Reward given each time a new milestone is unlocked.
MILESTONE_BONUS = 10.0


# ---------------------------------------------------------------------------
# GameGuide class
# ---------------------------------------------------------------------------

class GameGuide:
    """Deterministic rule-based guide agent.

    Usage inside PokemonBlueEnv:

        # __init__
        self.guide = GameGuide()

        # _compute_reward  (after updating visited_maps)
        guide_bonus = self.guide.update(badges, self.visited_maps)
        reward += guide_bonus

        # _get_memory_features  (replace the reserved [15] slot)
        features[15] = self.guide.progress
        features[16] = self.guide.target_map_id / 255.0
    """

    def __init__(self):
        # milestone_index persists across episodes — once a milestone is
        # unlocked it stays unlocked, just like visited_maps.
        self.milestone_index: int = 0
        self._last_rewarded: int = -1   # highest milestone already rewarded

    def reset(self):
        """Episode reset hook — intentionally does NOT reset milestone state.

        Call this from PokemonBlueEnv.reset() so the interface is consistent,
        but the guide's progress memory is preserved across all episodes.
        """
        pass   # state intentionally preserved

    def update(self, badges: int, visited_maps: set, events=None) -> float:
        """Advance the guide and return a milestone bonus if progress was made.

        Call once per step, after visited_maps has been updated.

        Args:
            badges:       raw bitmask from memory address 0xD356.
            visited_maps: global set of map IDs ever visited (env instance).
            events:       fn(index) -> bool for the game's event flags
                          (event_reader(mem)); None = all unset.

        Returns:
            Bonus reward (0.0 normally; MILESTONE_BONUS per new milestone).
        """
        # Walk forward through milestones, advancing as far as the game state
        # allows.  We stop at the first milestone whose detector returns False.
        # Re-checked from the start every step, so a step the story needs
        # (Bill's S.S. Ticket) is never skipped: a run that beat Misty
        # before seeing Bill is sent back to Bill.  Bonuses are only paid
        # once (see _last_rewarded).
        ev = events or (lambda i: False)
        k = 0
        while k < NUM_MILESTONES - 1:
            _name, _target, detector = MILESTONES[k + 1]
            if detector(badges, visited_maps, ev):
                k += 1
            else:
                break
        self.milestone_index = k

        # Fire a one-time bonus for every newly reached milestone.
        bonus = 0.0
        if self.milestone_index > self._last_rewarded:
            bonus = MILESTONE_BONUS * (self.milestone_index - self._last_rewarded)
            self._last_rewarded = self.milestone_index

        return bonus

    # ------------------------------------------------------------------
    # Persistence (used by live play to resume where it left off)
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {"milestone_index": self.milestone_index,
                "milestone_name": self.milestone_name,
                "last_rewarded": self._last_rewarded,
                "layout": MILESTONE_LAYOUT}

    def load_state_dict(self, state: dict) -> None:
        idx = int(state.get("milestone_index", 0))
        last = int(state.get("last_rewarded", idx))
        if state.get("layout", 1) < 2:
            # Saved before "got_ss_ticket" was added after cerulean_city.
            if idx > 8:
                idx += 1
            if last > 8:
                last += 1
        names = [m[0] for m in MILESTONES]
        if state.get("milestone_name") in names:
            idx = names.index(state["milestone_name"])
        self.milestone_index = min(idx, NUM_MILESTONES - 1)
        self._last_rewarded = min(last, NUM_MILESTONES - 1)

    # ------------------------------------------------------------------
    # Observation features (read-only properties)
    # ------------------------------------------------------------------

    @property
    def progress(self) -> float:
        """Normalised game progress in [0, 1].  Slot [15] of memory_features."""
        return self.milestone_index / (NUM_MILESTONES - 1)

    @property
    def target_map_id(self) -> int:
        """Map ID the agent should currently be heading toward.  Slot [16]."""
        _name, target_map, _det = MILESTONES[self.milestone_index]
        return target_map

    @property
    def milestone_name(self) -> str:
        """Human-readable label for the current milestone (logging / debug)."""
        name, _t, _d = MILESTONES[self.milestone_index]
        return name
