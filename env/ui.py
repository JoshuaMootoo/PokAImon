"""What the game's UI is showing: text boxes, menus, battle menus, naming.

Read from Pokemon Blue's memory so the policy knows whether the D-pad walks,
moves a menu cursor or does nothing, whether the game is waiting for A, which
menu is open and where its cursor is.  Without this the bot can only guess
from a 36x40 grayscale screen and mostly mashes.

How it is read:
  * The screen tile buffer (wTileMap, 20x18 tiles) holds everything the game
    draws, text boxes and menus included.  A menu's cursor is the "▶" tile,
    always drawn at column wTopMenuItemX (see PlaceMenuCursor), so a "▶" in
    that column means a menu is waiting for input.
  * Where the cursor sits says which menu it is (the start menu's cursor is in
    column 11, the battle menu's at FIGHT/PKMN/ITEM/RUN, the move list's in
    column 5, ...).  wCurrentMenuItem / wMaxMenuItem give its position.
  * A "▼" in the bottom text box means the game is waiting for A or B.
  * The naming screen is recognised by its letter grid.

Addresses and screen positions come from pret/pokered (pokeblue.sym,
home/window.asm, engine/menus/*.asm, engine/battle/core.asm).
"""

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Memory addresses (pokeblue.sym)
# ---------------------------------------------------------------------------

W_TILE_MAP = 0xC3A0          # 20x18 screen tile buffer
W_TOP_MENU_ITEM_Y = 0xCC24
W_TOP_MENU_ITEM_X = 0xCC25
W_CURRENT_MENU_ITEM = 0xCC26
W_MAX_MENU_ITEM = 0xCC28
W_LIST_SCROLL_OFFSET = 0xCC36
W_FONT_LOADED = 0xCFC4       # bit 0 set while text boxes / menus can be drawn
W_ENEMY_MON_HP = 0xCFE6      # 2 bytes, big-endian
W_ENEMY_MON_MAX_HP = 0xCFF4
W_BATTLE_MON_HP = 0xD015
W_BATTLE_MON_MAX_HP = 0xD023
W_BATTLE_MON_PP = 0xD02D     # 4 bytes, low 6 bits = PP left
W_IS_IN_BATTLE = 0xD057
W_BATTLE_TYPE = 0xD05A
H_DOWN_ARROW_BLINK_1 = 0xFF8B

SCREEN_W, SCREEN_H = 20, 18

# Tiles (constants/charmap.asm)
T_SPACE = 0x7F
T_BOX_TL, T_BOX_BR = 0x79, 0x7E
T_CURSOR = 0xED              # ▶
T_DOWN_ARROW = 0xEE          # ▼

# ---------------------------------------------------------------------------
# UI states
# ---------------------------------------------------------------------------

(FREE, TEXT, START_MENU, YES_NO, LIST_MENU, PARTY_MENU,
 BATTLE_MENU, BATTLE_MOVES, BATTLE_TEXT, NAMING, OTHER_MENU) = range(11)
NUM_STATES = 11

STATE_NAMES = ["walking", "text", "start menu", "yes/no", "list menu", "party menu",
               "battle menu", "choosing move", "battle text", "naming screen", "menu"]

# States where the bot opened something itself and should get out again
# (outside battle).  Used for the "stuck in a menu" penalty.
SELF_OPENED = {START_MENU, LIST_MENU, PARTY_MENU, OTHER_MENU, NAMING}
MENU_STATES = {START_MENU, YES_NO, LIST_MENU, PARTY_MENU, BATTLE_MENU,
               BATTLE_MOVES, NAMING, OTHER_MENU}

# Observation vector layout
OBS_SIZE = 20
#  0-10  one-hot state
#  11    game is waiting for A/B (▼ shown)
#  12    cursor position / (options - 1)
#  13    cursor on first option
#  14    cursor on last option
#  15    number of options / 8
#  16    move under the cursor has PP left (move menu only)
#  17    enemy HP fraction (battle)
#  18    our active Pokemon's HP fraction (battle)
#  19    how long this state has lasted (steps / 64, capped at 1)

# ---------------------------------------------------------------------------
# Text decoding (for the dashboard)
# ---------------------------------------------------------------------------

_CHARS = {T_SPACE: " ", 0xBA: "é", 0xE0: "'", 0xE1: "Pk", 0xE2: "Mn", 0xE3: "-",
          0xE6: "?", 0xE7: "!", 0xE8: ".", 0xEF: "♂", 0xF0: "¥", 0xF1: "×",
          0xF2: ".", 0xF3: "/", 0xF4: ",", 0xF5: "♀", 0x9A: "(", 0x9B: ")",
          0x9C: ":", 0x9D: ";", 0x9E: "[", 0x9F: "]", 0xBB: "'d", 0xBC: "'l",
          0xBD: "'s", 0xBE: "'t", 0xBF: "'v", 0xE4: "'r", 0xE5: "'m", 0x75: "…",
          0x54: "POKé", 0x6E: "Lv", 0x73: "ID", 0x74: "№", 0x72: "“", 0x71: "’"}
for _i in range(26):
    _CHARS[0x80 + _i] = chr(ord("A") + _i)
    _CHARS[0xA0 + _i] = chr(ord("a") + _i)
for _i in range(10):
    _CHARS[0xF6 + _i] = str(_i)


def decode(tiles) -> str:
    """Screen tiles -> text.  Anything that isn't a letter becomes a space."""
    return " ".join("".join(_CHARS.get(int(t), " ") for t in tiles).split())


# ---------------------------------------------------------------------------
# Reading the state
# ---------------------------------------------------------------------------

@dataclass
class UIState:
    state: int = FREE
    in_battle: bool = False
    waiting: bool = False            # ▼ shown: press A/B to continue
    cursor: int = 0                  # menu item under the cursor
    options: int = 0                 # number of menu items (0 = no menu)
    cursor_xy: tuple | None = None   # cursor's tile on screen
    selected: str = ""               # text next to the cursor (option name)
    text: str = ""                   # text in the bottom text box
    move_has_pp: bool = False
    enemy_hp: float = 0.0
    own_hp: float = 0.0

    @property
    def name(self) -> str:
        return STATE_NAMES[self.state]

    def label(self) -> str:
        """Short description for the dashboard, e.g. 'Battle menu: FIGHT'."""
        name = self.name[0].upper() + self.name[1:]
        if self.state in MENU_STATES and self.selected:
            return f"{name}: {self.selected}"
        if self.waiting:
            return f"{name}: press A"
        return name


def screen_tiles(mem) -> np.ndarray:
    """The 20x18 screen tile buffer as a (18, 20) uint8 array."""
    return np.array(mem[W_TILE_MAP:W_TILE_MAP + SCREEN_W * SCREEN_H],
                    dtype=np.uint8).reshape(SCREEN_H, SCREEN_W)


def _word(mem, addr):
    return (mem[addr] << 8) | mem[addr + 1]


def _frac(cur, mx):
    return min(cur / mx, 1.0) if mx > 0 else 0.0


def _find_cursor(tiles, top_x, top_y):
    """The ▶ in the menu's column (the one PlaceMenuCursor drew)."""
    if not 0 <= top_x < SCREEN_W:
        return None
    rows = np.nonzero(tiles[:, top_x] == T_CURSOR)[0]
    if len(rows) == 0:
        return None
    below = [r for r in rows if r >= top_y]
    return top_x, int(below[0] if below else rows[0])


def _has_bottom_box(tiles):
    return tiles[12, 0] == T_BOX_TL and tiles[17, 19] == T_BOX_BR


def _is_naming_screen(tiles):
    # Letter grid box from (0,4) to (19,14) with "A"/"a" at (2,5)
    return (tiles[4, 0] == T_BOX_TL and tiles[14, 19] == T_BOX_BR
            and tiles[5, 2] in (0x80, 0xA0))


def read_ui(mem, tiles: np.ndarray | None = None) -> UIState:
    """Work out what the UI is showing right now."""
    if tiles is None:
        tiles = screen_tiles(mem)
    in_battle = mem[W_IS_IN_BATTLE] != 0
    ui = UIState(in_battle=in_battle)
    font = bool(mem[W_FONT_LOADED] & 1)

    if in_battle:
        ui.enemy_hp = _frac(_word(mem, W_ENEMY_MON_HP), _word(mem, W_ENEMY_MON_MAX_HP))
        ui.own_hp = _frac(_word(mem, W_BATTLE_MON_HP), _word(mem, W_BATTLE_MON_MAX_HP))

    bottom_box = _has_bottom_box(tiles)
    if bottom_box:
        ui.text = decode(tiles[13:17, 1:19].ravel())
        ui.waiting = bool((tiles[13:17, 1:19] == T_DOWN_ARROW).any())
        if not ui.waiting and tiles[16, 18] == T_SPACE and mem[H_DOWN_ARROW_BLINK_1]:
            ui.waiting = True    # caught the ▼ on its "off" blink

    cursor = None
    if font or in_battle:
        cursor = _find_cursor(tiles, mem[W_TOP_MENU_ITEM_X], mem[W_TOP_MENU_ITEM_Y])

    if cursor is None:
        if in_battle:
            ui.state = BATTLE_TEXT
        elif bottom_box and (font or ui.text):
            ui.state = TEXT
        elif font:
            # Full-screen pages with no cursor (a Pokemon's summary, the
            # Pokedex entry, the trainer card...): B closes them.
            ui.state = OTHER_MENU
        else:
            ui.state = FREE
        return ui

    x, y = cursor
    ui.cursor_xy = cursor
    ui.cursor = mem[W_CURRENT_MENU_ITEM]
    ui.options = mem[W_MAX_MENU_ITEM] + 1
    ui.selected = decode(tiles[y, x + 1:SCREEN_W])
    ui.waiting = False           # a menu wants a choice, not A to continue

    if _is_naming_screen(tiles):
        ui.state = NAMING
        ui.selected = ""
    elif in_battle and y in (14, 16) and x in (9, 15, 1, 13):
        ui.state = BATTLE_MENU
        # FIGHT/PKMN on the left, ITEM/RUN on the right: index = column*2 + row
        ui.cursor = (2 if x in (15, 13) else 0) + (1 if y == 16 else 0)
        ui.options = 4
    elif in_battle and x == 5 and 13 <= y <= 16:
        ui.state = BATTLE_MOVES
        ui.cursor = y - 13
        ui.options = max(1, mem[W_MAX_MENU_ITEM] - 1)   # wMaxMenuItem = moves + 1
        ui.move_has_pp = (mem[W_BATTLE_MON_PP + ui.cursor] & 0x3F) > 0
    elif x == 5 and mem[W_TOP_MENU_ITEM_Y] == 4:
        ui.state = LIST_MENU
        ui.cursor += mem[W_LIST_SCROLL_OFFSET]
    elif x == 11 and not in_battle and ui.options >= 4:
        ui.state = START_MENU
    elif x == 0 and y % 2 == 1 and y <= 11:
        ui.state = PARTY_MENU
    elif ui.options == 2:
        ui.state = YES_NO
    else:
        ui.state = OTHER_MENU
    return ui


def obs_vector(ui: UIState, steps_in_state: int) -> np.ndarray:
    v = np.zeros(OBS_SIZE, dtype=np.float32)
    v[ui.state] = 1.0
    v[11] = float(ui.waiting)
    if ui.options > 0:
        last = max(ui.options - 1, 1)
        v[12] = min(ui.cursor / last, 1.0)
        v[13] = float(ui.cursor == 0)
        v[14] = float(ui.cursor >= ui.options - 1)
        v[15] = min(ui.options / 8.0, 1.0)
    v[16] = float(ui.move_has_pp)
    v[17] = ui.enemy_hp
    v[18] = ui.own_hp
    v[19] = min(steps_in_state / 64.0, 1.0)
    return v
