"""What the moves in a battle do: read from the game's own data.

Every move's power, type, accuracy, max PP and effect come from the ROM's move
table, and type matchups from its type chart, so nothing is typed in by hand.
In battle, the active Pokemon's four moves and PP and the foe's types come
from WRAM.  From that each move gets a short description the policy can use:

  * does it deal damage (power > 0) or is it a status move;
  * how effective it is against the foe (no effect / not very / normal / super);
  * same-type attack bonus (STAB), accuracy and PP left;
  * what a status move does (lowers a foe stat, raises our stat, puts the foe
    to sleep / poisons / paralyses / confuses it);
  * whether it is the best damaging move right now.

The move under the cursor in the FIGHT menu is described separately, so the
policy can see what pressing A will do.

ROM addresses (Pokemon Blue, pret/pokered pokeblue.sym):
  Moves        0e:4000   6 bytes each: animation (= move id), effect, power,
                         type, accuracy (0-255), PP
  TypeEffects  0f:6474   3 bytes each: attacker type, defender type,
                         multiplier x10; ends with $FF
  MoveNames    2c:4000   "@"-terminated names, in move id order
"""

import numpy as np

# ---------------------------------------------------------------------------
# WRAM (pokeblue.sym)
# ---------------------------------------------------------------------------

W_IS_IN_BATTLE = 0xD057
W_ENEMY_MON_HP = 0xCFE6
W_ENEMY_MON_STATUS = 0xCFE9
W_ENEMY_MON_TYPE1 = 0xCFEA
W_ENEMY_MON_TYPE2 = 0xCFEB
W_ENEMY_MON_LEVEL = 0xCFF3
W_ENEMY_MON_MAX_HP = 0xCFF4
W_BATTLE_MON_STATUS = 0xD018
W_BATTLE_MON_TYPE1 = 0xD019
W_BATTLE_MON_TYPE2 = 0xD01A
W_BATTLE_MON_MOVES = 0xD01C        # 4 move ids
W_BATTLE_MON_LEVEL = 0xD022
W_BATTLE_MON_PP = 0xD02D           # 4 bytes, low 6 bits = PP left
W_PLAYER_MON_ATTACK_MOD = 0xCD1A   # 6 stat stages, 7 = normal
W_ENEMY_MON_ATTACK_MOD = 0xCD2E
# Move list cursor (see env/ui.py): wCurrentMenuItem
W_CURRENT_MENU_ITEM = 0xCC26

# ---------------------------------------------------------------------------
# ROM tables
# ---------------------------------------------------------------------------

def _rom_offset(bank: int, addr: int) -> int:
    return bank * 0x4000 + (addr - 0x4000) if bank else addr


MOVES_ROM = (0x0E, 0x4000)
TYPE_EFFECTS_ROM = (0x0F, 0x6474)
MOVE_NAMES_ROM = (0x2C, 0x4000)
NUM_MOVES = 165

# Move effects (constants/move_effect_constants.asm)
_STAT_DOWN = set(range(0x12, 0x18)) | set(range(0x3A, 0x40))
_STAT_UP = set(range(0x0A, 0x10)) | set(range(0x32, 0x38))
_INFLICT = {0x20, 0x31, 0x42, 0x43, 0x54}   # sleep, confuse, poison, paralyse, leech seed
SPECIAL_DAMAGE_EFFECT = 0x29                 # Sonic Boom, Seismic Toss, Night Shade, ...
OHKO_EFFECT = 0x26
SUPER_FANG_EFFECT = 0x28

TYPE_NAMES = {0x00: "Normal", 0x01: "Fighting", 0x02: "Flying", 0x03: "Poison",
              0x04: "Ground", 0x05: "Rock", 0x07: "Bug", 0x08: "Ghost",
              0x14: "Fire", 0x15: "Water", 0x16: "Grass", 0x17: "Electric",
              0x18: "Psychic", 0x19: "Ice", 0x1A: "Dragon"}

_CHARS = {0x7F: " ", 0xE3: "-", 0xE8: ".", 0xE0: "'"}
for _i in range(26):
    _CHARS[0x80 + _i] = chr(ord("A") + _i)
    _CHARS[0xA0 + _i] = chr(ord("a") + _i)
for _i in range(10):
    _CHARS[0xF6 + _i] = str(_i)


class MoveData:
    """Move table + type chart + move names, read once from the ROM file."""

    def __init__(self, rom: bytes):
        o = _rom_offset(*MOVES_ROM)
        self.moves = {}
        for move_id in range(1, NUM_MOVES + 1):
            b = rom[o + 6 * (move_id - 1): o + 6 * move_id]
            self.moves[move_id] = {"effect": b[1], "power": b[2], "type": b[3],
                                   "accuracy": b[4], "pp": b[5]}
        o = _rom_offset(*TYPE_EFFECTS_ROM)
        self.chart = {}
        while rom[o] != 0xFF and len(self.chart) < 200:
            self.chart[(rom[o], rom[o + 1])] = rom[o + 2] / 10.0
            o += 3
        o = _rom_offset(*MOVE_NAMES_ROM)
        self.names = {}
        for move_id in range(1, NUM_MOVES + 1):
            end = rom.index(0x50, o)
            raw = rom[o:end]
            self.names[move_id] = "".join(_CHARS.get(c, "?") for c in raw).title()
            o = end + 1

    @classmethod
    def from_file(cls, rom_path: str) -> "MoveData":
        with open(rom_path, "rb") as f:
            return cls(f.read())

    def effectiveness(self, move_type: int, def_types) -> float:
        mult = 1.0
        for t in dict.fromkeys(def_types):     # a mono-type mon has type1 == type2
            mult *= self.chart.get((move_type, t), 1.0)
        return mult

    def name(self, move_id: int) -> str:
        return self.names.get(move_id, "")


# ---------------------------------------------------------------------------
# Battle observation
# ---------------------------------------------------------------------------

MOVE_FEATURES = 13
#  0  move exists
#  1  power / 150 (capped at 1); fixed-damage moves count as 40
#  2  deals damage
#  3  super effective vs the foe
#  4  not very effective
#  5  no effect at all
#  6  same type as the user (STAB, 1.5x)
#  7  PP left / max PP
#  8  has PP left
#  9  accuracy / 255
# 10  status move that lowers a foe stat (Growl, Tail Whip, ...)
# 11  status move that raises our stat (Withdraw, Harden, ...)
# 12  status move that sleeps / poisons / paralyses / confuses / seeds the foe
EXTRA_FEATURES = 9
#  0  in battle
#  1  this move is the best damaging move with PP (one flag per slot: 1-4)
#  5  our level / 100
#  6  level difference (ours - foe's) / 20 + 0.5, clipped to 0..1
#  7  foe already has a status condition
#  8  how far the foe's stats are already lowered (0..1)
OBS_SIZE = 4 * MOVE_FEATURES + MOVE_FEATURES + EXTRA_FEATURES   # 4 moves + cursor move + extras = 74


def _expected_damage(m, eff, stab):
    """Rough damage score for ranking moves (not the game's formula)."""
    if m["effect"] in (SPECIAL_DAMAGE_EFFECT, SUPER_FANG_EFFECT):
        power = 40
    elif m["effect"] == OHKO_EFFECT:
        power = 60
    else:
        power = m["power"]
    return power * eff * (1.5 if stab else 1.0) * (m["accuracy"] / 255.0)


def read_moves(mem, data: MoveData) -> list:
    """Describe our active Pokemon's moves against the current foe.  Returns a
    list of 4 dicts (None for an empty slot)."""
    foe_types = (mem[W_ENEMY_MON_TYPE1], mem[W_ENEMY_MON_TYPE2])
    own_types = {mem[W_BATTLE_MON_TYPE1], mem[W_BATTLE_MON_TYPE2]}
    out = []
    for i in range(4):
        move_id = mem[W_BATTLE_MON_MOVES + i]
        m = data.moves.get(move_id)
        if not m:
            out.append(None)
            continue
        damaging = m["power"] > 0 or m["effect"] in (SPECIAL_DAMAGE_EFFECT, SUPER_FANG_EFFECT,
                                                     OHKO_EFFECT)
        eff = data.effectiveness(m["type"], foe_types) if damaging else 1.0
        if m["effect"] in (SPECIAL_DAMAGE_EFFECT, SUPER_FANG_EFFECT) and eff > 0:
            eff = 1.0       # fixed damage ignores matchups (except immunity)
        stab = damaging and m["type"] in own_types
        pp = mem[W_BATTLE_MON_PP + i] & 0x3F
        out.append({
            "id": move_id, "name": data.name(move_id), "type": m["type"],
            "power": m["power"], "damaging": damaging, "effect": m["effect"],
            "effectiveness": eff, "stab": stab, "pp": pp, "max_pp": m["pp"],
            "accuracy": m["accuracy"],
            "score": _expected_damage(m, eff, stab) if damaging and pp > 0 else 0.0,
        })
    best = max((mv["score"] for mv in out if mv), default=0.0)
    for mv in out:
        if mv:
            mv["best"] = best > 0 and mv["score"] == best
    return out


def _move_vec(mv) -> np.ndarray:
    v = np.zeros(MOVE_FEATURES, dtype=np.float32)
    if not mv:
        return v
    eff = mv["effectiveness"]
    v[0] = 1.0
    power = mv["power"] or (40 if mv["damaging"] else 0)
    v[1] = min(power / 150.0, 1.0)
    v[2] = float(mv["damaging"])
    v[3] = float(mv["damaging"] and eff > 1.0)
    v[4] = float(mv["damaging"] and 0.0 < eff < 1.0)
    v[5] = float(mv["damaging"] and eff == 0.0)
    v[6] = float(mv["stab"])
    v[7] = mv["pp"] / mv["max_pp"] if mv["max_pp"] else 0.0
    v[8] = float(mv["pp"] > 0)
    v[9] = mv["accuracy"] / 255.0
    if not mv["damaging"]:
        v[10] = float(mv["effect"] in _STAT_DOWN)
        v[11] = float(mv["effect"] in _STAT_UP)
        v[12] = float(mv["effect"] in _INFLICT)
    return v


def foe_stat_drop(mem) -> float:
    """0 when the foe's stats are untouched, 1 when they are lowered a lot."""
    drop = sum(max(0, 7 - mem[W_ENEMY_MON_ATTACK_MOD + i]) for i in range(6))
    return min(drop / 6.0, 1.0)


def obs_vector(mem, data: MoveData, cursor_on_moves: bool = False):
    """(OBS_SIZE,) float32 battle description; all zeros outside battle.
    Also returns the move list (for the dashboard / rewards)."""
    v = np.zeros(OBS_SIZE, dtype=np.float32)
    if mem[W_IS_IN_BATTLE] == 0:
        return v, []
    moves = read_moves(mem, data)
    for i, mv in enumerate(moves):
        v[i * MOVE_FEATURES:(i + 1) * MOVE_FEATURES] = _move_vec(mv)
    if cursor_on_moves:
        c = mem[W_CURRENT_MENU_ITEM]
        if 0 <= c < 4:
            v[4 * MOVE_FEATURES:5 * MOVE_FEATURES] = _move_vec(moves[c])
    x = 5 * MOVE_FEATURES
    v[x] = 1.0
    for i, mv in enumerate(moves):
        if mv and mv.get("best"):
            v[x + 1 + i] = 1.0
    own, foe = mem[W_BATTLE_MON_LEVEL], mem[W_ENEMY_MON_LEVEL]
    v[x + 5] = min(own / 100.0, 1.0)
    v[x + 6] = float(np.clip((own - foe) / 20.0 + 0.5, 0.0, 1.0))
    v[x + 7] = float(mem[W_ENEMY_MON_STATUS] != 0)
    v[x + 8] = foe_stat_drop(mem)
    return v, moves


def describe(mv) -> str:
    """'Tackle · 35 pow' / 'Water Gun · 40 pow · super' / 'Tail Whip · lowers foe'."""
    if not mv:
        return ""
    parts = [mv["name"]]
    if mv["damaging"]:
        parts.append(f"{mv['power']} pow" if mv["power"] else "fixed dmg")
        eff = mv["effectiveness"]
        if eff == 0:
            parts.append("no effect")
        elif eff > 1:
            parts.append("super")
        elif eff < 1:
            parts.append("weak")
    elif mv["effect"] in _STAT_DOWN:
        parts.append("lowers foe")
    elif mv["effect"] in _STAT_UP:
        parts.append("raises own")
    elif mv["effect"] in _INFLICT:
        parts.append("status")
    else:
        parts.append("no damage")
    if mv["pp"] == 0:
        parts.append("no PP")
    return " · ".join(parts)
