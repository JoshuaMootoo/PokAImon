"""XP needed for each level, per species, read from the ROM.

Each species has a growth rate (BaseStats entry byte 19; Mew's entry is kept
separately) and every growth rate is a cubic in the level
(data/growth_rates.asm in pret/pokered):

    Medium Fast  n^3              Fast  4/5 n^3
    Medium Slow  6/5 n^3 - 15 n^2 + 100 n - 140
    Slow         5/4 n^3          (Slightly Fast / Slow are unused)

Party species are the game's internal index, mapped to the Pokedex number
with PokedexOrder.
"""

BASE_STATS = (0x0E, 0x43DE)       # 28 bytes per Pokemon, Pokedex order, #1-#150
MEW_BASE_STATS = (0x01, 0x425B)
POKEDEX_ORDER = (0x10, 0x5024)    # internal index - 1 -> Pokedex number
ENTRY = 28
GROWTH_OFFSET = 19

_RATES = {0: (1, 1, 0, 0, 0), 1: (3, 4, 10, 0, 30), 2: (3, 4, 20, 0, 70),
          3: (6, 5, -15, 100, 140), 4: (4, 5, 0, 0, 0), 5: (5, 4, 0, 0, 0)}


def _off(bank, addr):
    return bank * 0x4000 + (addr - 0x4000) if bank else addr


def xp_for_level(rate: int, n: int) -> int:
    a, b, c, d, e = _RATES.get(rate, _RATES[0])
    if n <= 1:
        return 0
    return max(0, a * n ** 3 // b + c * n * n + d * n - e)


class GrowthRates:
    def __init__(self, rom: bytes):
        self.by_dex = {}
        o = _off(*BASE_STATS)
        for dex in range(1, 151):
            self.by_dex[dex] = rom[o + (dex - 1) * ENTRY + GROWTH_OFFSET]
        self.by_dex[151] = rom[_off(*MEW_BASE_STATS) + GROWTH_OFFSET]
        o = _off(*POKEDEX_ORDER)
        self.dex = {i + 1: rom[o + i] for i in range(190)}

    @classmethod
    def from_file(cls, rom_path: str) -> "GrowthRates":
        with open(rom_path, "rb") as f:
            return cls(f.read())

    def level_progress(self, species: int, level: int, xp: int) -> float:
        """How far from this level to the next, 0..1 (1 at level 100)."""
        if level >= 100:
            return 1.0
        rate = self.by_dex.get(self.dex.get(species, 0), 0)
        lo, hi = xp_for_level(rate, level), xp_for_level(rate, level + 1)
        if hi <= lo:
            return 0.0
        return min(max((xp - lo) / (hi - lo), 0.0), 1.0)

    def to_next(self, species: int, level: int, xp: int) -> int:
        if level >= 100:
            return 0
        rate = self.by_dex.get(self.dex.get(species, 0), 0)
        return max(0, xp_for_level(rate, level + 1) - xp)
