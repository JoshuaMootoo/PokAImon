"""Single-window live view: the game plus a stream-style dashboard.

Everything is drawn at the window's real resolution (no upscaling of a fixed
canvas), so text and shapes stay sharp in fullscreen.  Sizes are written in
"design units" on a 720-unit-tall canvas and multiplied by self.k, the number
of screen pixels per unit.  The Game Boy screen itself is scaled by a whole
number with nearest-neighbour so its pixels stay crisp and even.

Wide layout (16:9 and wider)          Narrow layout (16:10, 3:2, 4:3)
+------------+---------------+        +-----------+-----------+
|            | Milestone     |        |  Game     | Milestone |
|   Game     | Team          |        +-----------+ Team      |
|            +-------+-------+        | Map|Stats |           |
|            | Map   | Stats |        +-----------+-----------+
+------------+-------+-------+
"""

import ctypes
import math
import os
import sys
import threading
import time

import cv2
import numpy as np
import pygame
import pygame.gfxdraw

from env.guide import NUM_MILESTONES
from env.maps import map_name
from env.memory import (
    BADGES, BATTLE_FLAG, MAP_ID, MONEY_0, PARTY_COUNT, PLAYER_X, PLAYER_Y,
    POKEDEX_OWNED_START, count_bits, read_bcd, read_party_pokemon,
)
from env import tiles
from env import battle as battle_mod
from env.xp import GrowthRates
from env import ui as ui_mod
from env.species import TYPE_NAMES, species_dex, species_name
from viewer.settings import ASPECT_RATIOS, save_settings
from viewer.sprites import SPRITE_SETS, download_set, is_installed, set_dir

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG_TOP = (12, 16, 30)
BG_BOTTOM = (22, 28, 48)
CARD = (27, 33, 56)
CARD_EDGE = (46, 55, 88)
SLOT = (34, 41, 68)
SLOT_EMPTY = (22, 27, 46)
TILE = (44, 53, 86)
TRACK = (16, 20, 36)
TEXT = (234, 238, 250)
MUTED = (134, 145, 178)
DIM = (70, 80, 112)
ACCENT = (79, 209, 255)
GOLD = (255, 203, 5)
RED = (255, 90, 95)
GREEN = (91, 227, 125)
YELLOW = (255, 210, 80)

# Map card: colour per tile class (index = env.tiles class id)
MAP_BG = (14, 18, 32)
TILE_RGB = np.array([
    MAP_BG,            # unknown
    (96, 110, 160),    # walkable
    (36, 43, 70),      # wall
    (88, 196, 112),    # grass
    (70, 140, 240),    # water
    (240, 170, 70),    # ledge
    (240, 90, 200),    # warp
    (255, 214, 90),    # sign
    (40, 120, 72),     # cut tree
    (96, 110, 160),    # npc (never stored; drawn as dots)
], dtype=np.uint8)
NPC_RGB = (255, 120, 110)
LEGEND_ORDER = [tiles.FLOOR, tiles.GRASS, tiles.WATER, tiles.LEDGE, tiles.WARP,
                tiles.SIGN, tiles.TREE, tiles.WALL]
LEGEND_NAMES = {tiles.FLOOR: "Path", tiles.GRASS: "Grass", tiles.WATER: "Water",
                tiles.LEDGE: "Ledge", tiles.WARP: "Door", tiles.SIGN: "Sign",
                tiles.TREE: "Tree", tiles.WALL: "Wall", tiles.NPC: "NPC"}
LEGEND_RGB = {c: tuple(int(v) for v in TILE_RGB[c]) for c in LEGEND_ORDER}
LEGEND_RGB[tiles.NPC] = NPC_RGB

DESIGN_H = 720
MARGIN = 24
TOP = 76            # y where the game and the column start
RIBBON = 40         # location line under the game
COL_MIN = 470       # narrowest the right column may get
UNDER_MIN = 190     # height kept for the map/stats row under the game (narrow layout)
FILL_MIN_RATIO = 4 / 3   # "Fill window" keeps the canvas within these ratios
FILL_MAX_RATIO = 21 / 9
GAME_MAX_H = DESIGN_H - TOP - RIBBON - 8

BADGE_INFO = [
    ("Boulder", (170, 170, 182)), ("Cascade", (80, 170, 255)),
    ("Thunder", (255, 176, 70)), ("Rainbow", (120, 220, 140)),
    ("Soul", (230, 110, 200)), ("Marsh", (235, 200, 75)),
    ("Volcano", (255, 100, 70)), ("Earth", (110, 200, 120)),
]

TYPE_COLORS = {
    "Normal": (168, 168, 120), "Fighting": (192, 48, 40), "Flying": (168, 144, 240),
    "Poison": (160, 64, 160), "Ground": (224, 192, 104), "Rock": (184, 160, 56),
    "Bug": (168, 184, 32), "Ghost": (112, 88, 152), "Fire": (240, 128, 48),
    "Water": (104, 144, 240), "Grass": (120, 200, 80), "Electric": (248, 208, 48),
    "Psychic": (248, 88, 136), "Ice": (152, 216, 216), "Dragon": (112, 56, 248),
}

MILESTONE_TITLES = {
    "start": "Setting off from Pallet Town",
    "got_parcel": "Got Oak's Parcel",
    "parcel_delivered": "Parcel delivered to Oak",
    "got_ss_ticket": "Got the S.S. Ticket from Bill",
    "mt_moon": "Mt. Moon",
    "elite_four": "The Elite Four",
    "hall_of_fame": "Hall of Fame!",
}

ACTION_LABELS = {"up": "Up", "down": "Down", "left": "Left", "right": "Right",
                 "a": "A", "b": "B", "start": "Start"}


# UI-state chip under the game: colour per kind of screen
UI_COLORS = {
    ui_mod.FREE: (40, 90, 120), ui_mod.TEXT: (70, 80, 112),
    ui_mod.BATTLE_MENU: (150, 50, 60), ui_mod.BATTLE_MOVES: (150, 50, 60),
    ui_mod.BATTLE_TEXT: (110, 45, 55), ui_mod.NAMING: (120, 90, 20),
}
UI_MENU_COLOR = (120, 90, 20)
XP_BLUE = (80, 170, 255)


def milestone_title(key: str) -> str:
    if key in MILESTONE_TITLES:
        return MILESTONE_TITLES[key]
    if key.startswith("badge_"):
        return f"{key[6:].title()} Badge"
    return key.replace("_", " ").title()


def status_label(status, fainted):
    if fainted:
        return "FNT", (150, 150, 160)
    if status & 0x07:
        return "SLP", (160, 160, 190)
    if status & 0x08:
        return "PSN", (200, 120, 220)
    if status & 0x10:
        return "BRN", (255, 140, 80)
    if status & 0x20:
        return "FRZ", (140, 220, 255)
    if status & 0x40:
        return "PAR", (250, 210, 70)
    return None


def format_duration(seconds) -> str:
    """12345 -> '3:25:45' (hours keep growing past 99)."""
    t = int(seconds)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _hp_color(frac):
    if frac > 0.5:
        return GREEN
    if frac > 0.2:
        return YELLOW
    return RED


def _enable_dpi_awareness():
    """Stop Windows from bitmap-stretching the window on scaled displays."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------

class Overlay:
    def __init__(self, env, settings, title="PokAImon"):
        _enable_dpi_awareness()
        pygame.init()
        pygame.display.set_caption(title)
        self.env = env
        self.settings = settings
        self.start_time = time.time()

        self.model_label = "Waiting for a model"
        self.model_flash_until = 0.0
        self.action = None
        self.last_save = None
        self.perf_text = ""
        self.learning = None             # dict from stream.Live, None when watch-only
        self.muted = False
        self.audio = None                # viewer.audio.AudioOut, for the volume setting
        self.growth = GrowthRates.from_file(env.rom_path)
        self.toasts = []                 # [(text, color, created)]
        self.panel = None
        self.under = None
        self.settings_open = False
        self.settings_row = 0
        self._settings_hits = []         # [(rect, row, action)]
        self._dropdown_open = None       # row whose list is open (0 aspect, 1 sprites)
        self._dropdown_pick = 0          # highlighted option while open
        self._slider_drag = False        # dragging the volume slider
        self._slider_track = None        # its track rect (canvas coords)
        self._fonts = {}
        self._sprites = {}
        self._circles = {}
        self._download = None            # (thread, key)
        self._download_msgs = []         # filled by the download thread

        self._open_window()
        self._snapshot = None
        self.snapshot_state()
        if not is_installed(self.settings["sprite_set"]):
            self.toast("Press S to pick and download a sprite set", MUTED)

    # ------------------------------------------------------------------
    # Window, scaling and layout
    # ------------------------------------------------------------------

    def _open_window(self):
        if self.settings["fullscreen"]:
            # On the chosen screen (main screen by default): left to itself
            # SDL picks the screen the window was last on.
            d = min(int(self.settings.get("display", 0)), self._num_displays() - 1)
            try:
                pygame.display.set_mode((0, 0), pygame.FULLSCREEN, display=d)
            except (TypeError, pygame.error):
                pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            h = int(self.settings.get("window_height", 720))
            ratio = ASPECT_RATIOS[self.settings["aspect"]] or 16 / 9
            pygame.display.set_mode((round(h * ratio), h), pygame.RESIZABLE)
        self._relayout()

    def _relayout(self):
        self.window = pygame.display.get_surface()
        win_w, win_h = self.window.get_size()
        ratio = ASPECT_RATIOS[self.settings["aspect"]]
        if ratio is None:
            # Fill the window, but only between 4:3 and 21:9: the layout is
            # designed for that range, so a taller or wider window gets bars.
            ratio = min(max(win_w / max(1, win_h), FILL_MIN_RATIO), FILL_MAX_RATIO)
        if win_w / win_h > ratio:
            ch, cw = win_h, round(win_h * ratio)
        else:
            cw, ch = win_w, round(win_w / ratio)
        self.canvas = pygame.Rect((win_w - cw) // 2, (win_h - ch) // 2, cw, ch)
        self.k = ch / DESIGN_H
        dw = cw / self.k                               # canvas width in design units

        # Wide: game on the left at up to full height, everything else in the
        # column.  If that would squeeze the game below ~540 units wide, switch
        # to narrow: smaller game with the map/stats row underneath it.
        game_w = min(GAME_MAX_H * 160 / 144, dw - 3 * MARGIN - COL_MIN)
        self.narrow = game_w < 540
        if self.narrow:
            max_h = DESIGN_H - TOP - RIBBON - 10 - UNDER_MIN - MARGIN
            game_w = min(game_w, max_h * 160 / 144)
        game_h = game_w * 144 / 160
        col_x = MARGIN + game_w + MARGIN
        self.L = {
            "game_box": (MARGIN, TOP, game_w, game_h),
            "col": (col_x, TOP, dw - col_x - MARGIN, DESIGN_H - TOP - MARGIN),
        }
        if self.narrow:
            y = self._game_rect().bottom / self.k + RIBBON + 10
            self.L["under"] = (MARGIN, y, game_w, DESIGN_H - MARGIN - y)

        self._fonts.clear()
        self._sprites.clear()
        self._circles.clear()
        self.background = self._make_background()
        self.panel = None
        self.under = None

    def S(self, v):
        """Design units -> screen pixels."""
        return int(round(v * self.k))

    def R(self, x, y, w, h):
        """Design-unit rect -> screen-pixel Rect relative to the canvas."""
        return pygame.Rect(self.S(x), self.S(y), self.S(w), self.S(h))

    def font(self, size, bold=False):
        px = max(8, self.S(size))
        key = (px, bold)
        if key not in self._fonts:
            self._fonts[key] = pygame.font.SysFont(
                "segoeui,helveticaneue,arial,dejavusans", px, bold=bold)
        return self._fonts[key]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_model(self, label: str, flash: bool) -> None:
        self.model_label = label
        if flash:
            self.model_flash_until = time.time() + 4.0
            self.toast(f"New model loaded: {label}", ACCENT)

    def toast(self, text: str, color=TEXT) -> None:
        self.toasts.append((text, color, time.time()))
        self.toasts = self.toasts[-4:]

    def snapshot_state(self) -> None:
        """Record game state used to detect events between steps."""
        mem = self.env.pyboy.memory
        count = min(mem[PARTY_COUNT], 6)
        self._snapshot = {
            "map": mem[MAP_ID],
            "badges": mem[BADGES],
            "battle": mem[BATTLE_FLAG],
            "party": [(m["species"], m["level"]) for m in
                      (read_party_pokemon(mem, i) for i in range(count))],
            "owned": count_bits(mem, POKEDEX_OWNED_START, 19),
            "milestone": self.env.guide.milestone_index,
            "maps_seen": set(self.env.visited_maps),
            "whiteouts": self.env.whiteouts,
        }

    def set_action(self, action_name: str) -> None:
        """Call before env.step(): light up the button and refresh the panels."""
        self.action = action_name
        self._rebuild_panels()

    def on_step(self) -> None:
        """Call after env.step(): pop up toasts for anything that happened."""
        self._detect_events()

    def draw_frame(self) -> None:
        """Draw one emulator frame plus the overlay.  Call every frame."""
        self._drain_download_messages()
        if self.panel is None:
            self._rebuild_panels()
        win = self.window
        win.fill((0, 0, 0))
        win.blit(self.background, self.canvas.topleft)
        canvas = win.subsurface(self.canvas)
        self._draw_top_bar(canvas)
        self._draw_game(canvas)
        self._draw_toasts(canvas)
        canvas.blit(self.panel, self.R(*self.L["col"]).topleft)
        if self.under is not None:
            canvas.blit(self.under, self.R(*self.L["under"]).topleft)
        if self.settings_open:
            self._draw_settings(canvas)
        pygame.display.flip()

    def draw_waiting(self, message: str) -> None:
        self.draw_frame()
        canvas = self.window.subsurface(self.canvas)
        gr = self._game_rect()
        box = pygame.Surface((gr.width, self.S(70)), pygame.SRCALPHA)
        pygame.draw.rect(box, (10, 12, 24, 220), box.get_rect(), border_radius=self.S(12))
        txt = self.font(17, True).render(message, True, TEXT)
        box.blit(txt, txt.get_rect(center=box.get_rect().center))
        canvas.blit(box, (gr.left, gr.centery - box.get_height() // 2))
        pygame.display.flip()

    def poll(self):
        """Handle window events.  Returns a set of commands: quit, mute."""
        cmds = set()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                cmds.add("quit")
            elif ev.type in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED):
                self._relayout()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.settings_open:
                self._settings_click(ev.pos)
            elif ev.type == pygame.MOUSEMOTION and self._slider_drag:
                self._slider_to(self._canvas_pos(ev.pos)[0], save=False)
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self._slider_drag:
                self._slider_drag = False
                self._slider_to(self._canvas_pos(ev.pos)[0])
            elif ev.type == pygame.KEYDOWN:
                if self.settings_open:
                    self._settings_key(ev.key)
                elif ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    cmds.add("quit")
                elif ev.key == pygame.K_m:
                    cmds.add("mute")
                elif ev.key in (pygame.K_f, pygame.K_F11):
                    self._set_fullscreen(not self.settings["fullscreen"])
                elif ev.key == pygame.K_s:
                    self.settings_open = True
                    self.settings_row = 0
        return cmds

    def close(self) -> None:
        pygame.quit()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def _settings_rows(self):
        key = self.settings["sprite_set"]
        if self._download and self._download[1] == key:
            note = ("Downloading...", ACCENT)
        elif is_installed(key):
            note = ("Downloaded", GREEN)
        else:
            note = ("Not downloaded: press D or click here to download", YELLOW)
        return [
            ("Aspect ratio", self.settings["aspect"], None),
            ("Pokémon sprites", SPRITE_SETS[key][1], note),
            ("Fullscreen", "On" if self.settings["fullscreen"] else "Off", None),
            ("Volume", f"{self.settings['volume']}%", None),
            ("Fullscreen on", self._display_label(), None),
        ]

    def _display_label(self):
        n = self._num_displays()
        d = min(int(self.settings.get("display", 0)), n - 1)
        return "Main screen" if d == 0 else f"Screen {d + 1}"

    @staticmethod
    def _num_displays():
        try:
            return max(1, len(pygame.display.get_desktop_sizes()))
        except Exception:                      # noqa: BLE001
            return 1

    def _settings_key(self, key):
        if self._dropdown_open is not None:
            options = self._dropdown_options(self._dropdown_open)
            if key in (pygame.K_ESCAPE, pygame.K_s):
                self._dropdown_open = None
            elif key == pygame.K_UP:
                self._dropdown_pick = (self._dropdown_pick - 1) % len(options)
            elif key == pygame.K_DOWN:
                self._dropdown_pick = (self._dropdown_pick + 1) % len(options)
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self._pick_option(self._dropdown_open, options[self._dropdown_pick][0])
            return
        if key in (pygame.K_s, pygame.K_ESCAPE):
            self.settings_open = False
        elif key == pygame.K_UP:
            self.settings_row = (self.settings_row - 1) % len(self._settings_rows())
        elif key == pygame.K_DOWN:
            self.settings_row = (self.settings_row + 1) % len(self._settings_rows())
        elif key == pygame.K_LEFT:
            self._change_setting(self.settings_row, -1)
        elif key == pygame.K_RIGHT:
            self._change_setting(self.settings_row, 1)
        elif key == pygame.K_d and self.settings_row == 1:
            self._start_download(self.settings["sprite_set"])
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if self.settings_row in (0, 1):
                self._open_dropdown(self.settings_row)
            else:
                self._change_setting(self.settings_row, 1)

    def _dropdown_options(self, row):
        """[(key, label)] for a dropdown row."""
        if row == 0:
            return [(k, k) for k in ASPECT_RATIOS]
        return [(k, SPRITE_SETS[k][1]) for k in SPRITE_SETS]

    def _open_dropdown(self, row):
        self._dropdown_open = row
        current = self.settings["aspect"] if row == 0 else self.settings["sprite_set"]
        keys = [k for k, _ in self._dropdown_options(row)]
        self._dropdown_pick = keys.index(current) if current in keys else 0

    def _pick_option(self, row, key):
        self._dropdown_open = None
        if row == 0:
            self._set_aspect(key)
        else:
            self.settings["sprite_set"] = key
            self._sprites.clear()
            self.panel = None
            save_settings(self.settings)

    def _canvas_pos(self, pos):
        return pos[0] - self.canvas.left, pos[1] - self.canvas.top

    def _settings_click(self, pos):
        x, y = self._canvas_pos(pos)
        for rect, row, action in self._settings_hits:
            if not rect.collidepoint(x, y):
                continue
            if isinstance(action, tuple) and action[0] == "option":
                self._pick_option(row, action[1])
                return
            if self._dropdown_open is not None:
                continue                 # only the list takes clicks while open
            self.settings_row = row
            if action == "download":
                self._start_download(self.settings["sprite_set"])
            elif action == "dropdown":
                if self._dropdown_open == row:
                    self._dropdown_open = None
                else:
                    self._open_dropdown(row)
            elif action == "slider":
                self._slider_drag = True
                self._slider_to(x, save=False)
            else:
                self._change_setting(row, action)
            return
        self._dropdown_open = None       # click elsewhere closes the list

    def _slider_to(self, x, save=True):
        track = self._slider_track
        if track is None:
            return
        frac = min(max((x - track.left) / max(track.width, 1), 0.0), 1.0)
        self.settings["volume"] = int(round(frac * 100))
        self.apply_volume()
        if save:
            save_settings(self.settings)

    def _set_aspect(self, name):
        self.settings["aspect"] = name
        ratio = ASPECT_RATIOS[name]
        if ratio and not self.settings["fullscreen"]:
            h = self.window.get_height()
            pygame.display.set_mode((round(h * ratio), h), pygame.RESIZABLE)
        self._relayout()
        save_settings(self.settings)

    def _change_setting(self, row, delta):
        if row == 0:
            options = list(ASPECT_RATIOS)
            i = (options.index(self.settings["aspect"]) + delta) % len(options)
            self._set_aspect(options[i])
            return
        elif row == 1:
            options = list(SPRITE_SETS)
            i = (options.index(self.settings["sprite_set"]) + delta) % len(options)
            self.settings["sprite_set"] = options[i]
            self._sprites.clear()
            self.panel = None
        elif row == 2:
            self._set_fullscreen(not self.settings["fullscreen"])
            return
        elif row == 4:
            n = self._num_displays()
            self.settings["display"] = (int(self.settings.get("display", 0)) + delta) % n
            save_settings(self.settings)
            if self.settings["fullscreen"]:
                self._open_window()
            return
        elif row == 3:
            vol = min(100, max(0, self.settings["volume"] + 5 * delta))
            self.settings["volume"] = vol
            self.apply_volume()
        save_settings(self.settings)

    def apply_volume(self) -> None:
        if self.audio is not None:
            self.audio.volume = self.settings["volume"] / 100.0

    def _set_fullscreen(self, on):
        if on:
            self.settings["window_height"] = self.window.get_height()
        self.settings["fullscreen"] = on
        save_settings(self.settings)
        self._open_window()

    def _start_download(self, key):
        if self._download or is_installed(key):
            return

        def run():
            try:
                n = download_set(key, log=print)
                self._download_msgs.append((f"{SPRITE_SETS[key][1]} sprites ready ({n})", GREEN))
            except Exception as e:
                self._download_msgs.append((f"Sprite download failed: {e}", RED))
            self._download = None

        t = threading.Thread(target=run, daemon=True)
        self._download = (t, key)
        t.start()

    def _drain_download_messages(self):
        while self._download_msgs:
            text, color = self._download_msgs.pop(0)
            self.toast(text, color)
            self._sprites.clear()
            self.panel = None

    def _draw_settings(self, canvas):
        S = self.S
        shade = pygame.Surface(canvas.get_size(), pygame.SRCALPHA)
        shade.fill((5, 7, 14, 170))
        canvas.blit(shade, (0, 0))
        w, h = 600, 114 + 62 * len(self._settings_rows())
        x = (canvas.get_width() / self.k - w) / 2
        y = (DESIGN_H - h) / 2
        box = self.R(x, y, w, h)
        pygame.draw.rect(canvas, CARD, box, border_radius=S(16))
        pygame.draw.rect(canvas, CARD_EDGE, box, width=max(1, S(1)), border_radius=S(16))
        canvas.blit(self.font(22, True).render("Settings", True, TEXT), (box.left + S(24), box.top + S(18)))
        self._settings_hits = []
        dropdown_btns = {}
        for i, (label, value, note) in enumerate(self._settings_rows()):
            row = self.R(x + 16, y + 66 + i * 62, w - 32, 54)
            if i == self.settings_row:
                pygame.draw.rect(canvas, SLOT, row, border_radius=S(10))
            lab = self.font(15, True).render(label, True, TEXT if i == self.settings_row else MUTED)
            canvas.blit(lab, (row.left + S(14), row.top + (S(8) if note else (row.height - lab.get_height()) // 2)))
            if note:
                canvas.blit(self.font(12).render(note[0], True, note[1]),
                            (row.left + S(14), row.top + S(30)))
                if note[1] == YELLOW:
                    self._settings_hits.append((pygame.Rect(row.left, row.top, row.width // 2, row.height), i, "download"))
            cy = row.centery
            if i in (0, 1):
                # Dropdown button: current value and a caret
                btn = pygame.Rect(0, 0, S(190) if i == 0 else S(240), S(34))
                btn.midright = (row.right - S(14), cy)
                pygame.draw.rect(canvas, (18, 22, 40), btn, border_radius=S(8))
                pygame.draw.rect(canvas, ACCENT if self._dropdown_open == i else CARD_EDGE, btn,
                                 width=max(1, S(1)), border_radius=S(8))
                val = self._fit(value, 15, True, btn.width - S(40), TEXT, min_size=12)
                canvas.blit(val, (btn.left + S(12), cy - val.get_height() // 2))
                cx, a7 = btn.right - S(16), S(5)
                pts = [(cx - a7, cy - a7 // 2), (cx + a7, cy - a7 // 2), (cx, cy + a7 // 2 + S(2))]
                pygame.gfxdraw.aapolygon(canvas, pts, ACCENT)
                pygame.gfxdraw.filled_polygon(canvas, pts, ACCENT)
                self._settings_hits.append((btn, i, "dropdown"))
                dropdown_btns[i] = btn
            elif i == 3:
                # Volume slider
                vol = self.settings["volume"]
                val = self.font(15, True).render(f"{vol}%", True, TEXT)
                track = pygame.Rect(0, 0, S(220), max(4, S(6)))
                track.midright = (row.right - S(24), cy)
                canvas.blit(val, (track.left - S(18) - val.get_width(), cy - val.get_height() // 2))
                pygame.draw.rect(canvas, (18, 22, 40), track, border_radius=track.height // 2)
                fill = track.copy()
                fill.width = int(track.width * vol / 100)
                if fill.width:
                    pygame.draw.rect(canvas, ACCENT, fill, border_radius=track.height // 2)
                self._circle(canvas, TEXT, (track.left + fill.width, cy), S(9))
                self._circle(canvas, ACCENT, (track.left + fill.width, cy), S(6))
                self._slider_track = track
                self._settings_hits.append((track.inflate(S(20), S(26)), i, "slider"))
            else:
                # < value >
                val = self.font(16, True).render(value, True, TEXT)
                arrow = S(7)
                rx = row.right - S(14) - arrow
                lx = rx - S(16) - val.get_width() - S(16)
                for ax, d in ((lx, -1), (rx, 1)):
                    pts = [(ax - d * arrow // 2, cy - arrow), (ax + d * arrow, cy), (ax - d * arrow // 2, cy + arrow)]
                    pygame.gfxdraw.aapolygon(canvas, pts, ACCENT)
                    pygame.gfxdraw.filled_polygon(canvas, pts, ACCENT)
                    self._settings_hits.append((pygame.Rect(ax - S(16), cy - S(16), S(32), S(32)), i, d))
                canvas.blit(val, (lx + S(16), cy - val.get_height() // 2))

        if self._dropdown_open in dropdown_btns:
            # The open list, drawn last so it sits on top; its hits go first.
            row_i = self._dropdown_open
            btn = dropdown_btns[row_i]
            options = self._dropdown_options(row_i)
            current = self.settings["aspect"] if row_i == 0 else self.settings["sprite_set"]
            n = len(options)
            item_h = S(34) if n <= 8 else S(28)
            below = canvas.get_height() - S(8) - (btn.bottom + S(4)) - S(8)
            above = (btn.top - S(4)) - S(8) - S(8)
            # Open downwards, else upwards, squeezing rows a little if needed;
            # if neither side has room, use the whole height (covers the button).
            if below >= n * S(22):
                item_h = min(item_h, below // n)
                lst = pygame.Rect(btn.left, btn.bottom + S(4), btn.width, item_h * n + S(8))
            elif above >= n * S(22):
                item_h = min(item_h, above // n)
                lst = pygame.Rect(btn.left, 0, btn.width, item_h * n + S(8))
                lst.bottom = btn.top - S(4)
            else:
                item_h = min(item_h, (canvas.get_height() - S(24)) // n)
                lst = pygame.Rect(btn.left, 0, btn.width, item_h * n + S(8))
                lst.centery = canvas.get_height() // 2
            pygame.draw.rect(canvas, (14, 18, 34), lst, border_radius=S(8))
            pygame.draw.rect(canvas, ACCENT, lst, width=max(1, S(1)), border_radius=S(8))
            hits = []
            for k, (key, name) in enumerate(options):
                it = pygame.Rect(lst.left + S(4), lst.top + S(4) + k * item_h, lst.width - S(8), item_h)
                if k == self._dropdown_pick:
                    pygame.draw.rect(canvas, SLOT, it, border_radius=S(6))
                color = GOLD if key == current else TEXT
                t = self._fit(name, 14, key == current, it.width - S(20) - (S(80) if row_i == 1 else 0),
                              color, min_size=11)
                canvas.blit(t, (it.left + S(10), it.centery - t.get_height() // 2))
                if row_i == 1 and is_installed(key):
                    mark = self.font(11).render("downloaded", True, GREEN)
                    canvas.blit(mark, (it.right - mark.get_width() - S(8), it.centery - mark.get_height() // 2))
                hits.append((it, row_i, ("option", key)))
            self._settings_hits = hits + self._settings_hits

        hint = self._fit(
            "Up/Down choose   Left/Right change   Enter open list   D download sprites   S or Esc close",
            12, False, box.width - S(32), MUTED, min_size=10)
        canvas.blit(hint, hint.get_rect(midbottom=(box.centerx, box.bottom - S(16))))

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _detect_events(self) -> None:
        old = self._snapshot
        self.snapshot_state()
        new = self._snapshot

        if new["map"] != old["map"] and new["map"] not in old["maps_seen"]:
            self.toast(f"New area: {map_name(new['map'])}", ACCENT)

        if new["milestone"] > old["milestone"]:
            self.toast(f"Milestone: {milestone_title(self.env.guide.milestone_name)}", GOLD)

        gained = new["badges"] & ~old["badges"]
        for i, (name, _c) in enumerate(BADGE_INFO):
            if gained & (1 << i):
                self.toast(f"Earned the {name} Badge!", GOLD)

        if old["battle"] == 0 and new["battle"] != 0:
            self.toast("Trainer battle!" if new["battle"] == 2 else "A wild Pokémon appeared!", RED)

        if len(new["party"]) > len(old["party"]):
            sp = new["party"][-1][0]
            self.toast(f"{species_name(sp)} joined the team!", GREEN)
        else:
            for (sp_o, lv_o), (sp_n, lv_n) in zip(old["party"], new["party"]):
                if sp_o == sp_n and lv_n > lv_o:
                    self.toast(f"{species_name(sp_n)} grew to Lv {lv_n}!", GREEN)

        if new["owned"] > old["owned"]:
            self.toast(f"Pokédex: {new['owned']} caught", GREEN)

        if new["whiteouts"] > old["whiteouts"]:
            n = new["whiteouts"]
            self.toast(f"Whited out! ({n} time{'s' if n != 1 else ''} so far)", RED)

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _make_background(self):
        bg = pygame.Surface(self.canvas.size)
        h = max(1, self.canvas.height)
        for y in range(h):
            pygame.draw.line(bg, _lerp(BG_TOP, BG_BOTTOM, y / h), (0, y), (self.canvas.width, y))
        return bg

    def _card(self, w, h):
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        rad = self.S(14)
        pygame.draw.rect(surf, CARD, surf.get_rect(), border_radius=rad)
        pygame.draw.rect(surf, CARD_EDGE, surf.get_rect(), width=max(1, self.S(1)), border_radius=rad)
        return surf

    def _label(self, surf, text, pos, color=MUTED, max_w=None):
        if max_w is None:
            surf.blit(self.font(12, True).render(text.upper(), True, color), pos)
        else:
            surf.blit(self._fit(text.upper(), 12, True, max_w, color, min_size=10), pos)

    def _shorten(self, text, size, bold, max_w):
        """text, cut with an ellipsis so it renders no wider than max_w."""
        f = self.font(size, bold)
        if f.size(text)[0] <= max_w:
            return text
        while len(text) > 1 and f.size(text.rstrip() + "…")[0] > max_w:
            text = text[:-1]
        return text.rstrip() + "…"

    def _fit(self, text, size, bold, max_w, color, min_size=None):
        """Render text no wider than max_w: shrink the font down to min_size
        (default size - 4), then cut with an ellipsis."""
        max_w = max(1, int(max_w))
        lo = max(8, size - 4) if min_size is None else min_size
        for s in range(size, lo - 1, -1):
            if self.font(s, bold).size(text)[0] <= max_w:
                return self.font(s, bold).render(text, True, color)
        return self.font(lo, bold).render(self._shorten(text, lo, bold, max_w), True, color)

    def _chip(self, surf, text, x, y, fg, bg, size=12, right=False, bold=True):
        t = self.font(size, bold).render(text, True, fg)
        r = pygame.Rect(0, 0, t.get_width() + self.S(20), t.get_height() + self.S(6))
        if right:
            r.topright = (x, y)
        else:
            r.topleft = (x, y)
        pygame.draw.rect(surf, bg, r, border_radius=r.height // 2)
        surf.blit(t, t.get_rect(center=r.center))
        return r

    def _circle(self, surf, color, center, r, width=0):
        """Anti-aliased circle: drawn 4x larger once, smoothed down, then cached."""
        x, y, r = int(center[0]), int(center[1]), int(r)
        if r <= 0:
            return
        key = (tuple(color), r, width)
        img = self._circles.get(key)
        if img is None:
            ss = 4
            size = (2 * r + 2) * ss
            big = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.circle(big, color, (size // 2, size // 2), r * ss, width * ss)
            img = pygame.transform.smoothscale(big, (2 * r + 2, 2 * r + 2))
            self._circles[key] = img
        surf.blit(img, (x - r - 1, y - r - 1))

    @staticmethod
    def _bar(surf, rect, frac, color):
        rad = rect.height // 2
        pygame.draw.rect(surf, TRACK, rect, border_radius=rad)
        fill = rect.copy()
        fill.width = int(rect.width * max(0.0, min(frac, 1.0)))
        if 0 < fill.width < rect.height:
            fill.width = rect.height
        if fill.width:
            pygame.draw.rect(surf, color, fill, border_radius=rad)

    def _pokeball(self, surf, center, r, color, hole=SLOT_EMPTY):
        x, y = center
        w = max(2, self.S(2))
        self._circle(surf, color, center, r, width=w)
        pygame.draw.line(surf, color, (x - r, y), (x + r, y), w)
        self._circle(surf, hole, center, r // 3)
        self._circle(surf, color, center, r // 3, width=w)

    # -- top bar -------------------------------------------------------

    def _draw_top_bar(self, s):
        """LIVE + title + run timer on the left, status chips on the right.
        When the canvas is narrow, items are trimmed step by step (subtitle,
        sparkline, shorter chip text, ...) until the two sides don't touch."""
        S = self.S
        pulse = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(time.time() * 4))
        live = self._chip(s, "LIVE", S(24), S(22), TEXT, _lerp((90, 20, 30), RED, pulse))
        title = self.font(22, True).render("PokAImon", True, TEXT)
        sub = self.font(15).render("AI plays Pokémon Blue", True, MUTED)
        W = s.get_width()

        # (show subtitle, compact timer, show title, right-side trim level)
        plans = [(True, False, True, 0), (False, False, True, 0), (False, True, True, 0)]
        plans += [(False, True, True, lvl) for lvl in range(1, 5)]
        plans += [(False, True, False, 4)]
        for show_sub, compact, show_title, lvl in plans:
            left = live.right + S(14)
            if show_title:
                left += title.get_width() + S(12)
            if show_sub:
                left += sub.get_width() + S(18)
            timer_w = self._run_timer_width(compact)
            if left + timer_w + S(12) + self._top_right_width(lvl) <= W - S(24):
                break
        x = live.right + S(14)
        if show_title:
            s.blit(title, (x, live.centery - title.get_height() // 2))
            x += title.get_width() + S(12)
        if show_sub:
            s.blit(sub, (x, live.centery - sub.get_height() // 2))
            x += sub.get_width() + S(18)
        timer = self._run_timer(s, x, live.centery, compact)
        self._draw_top_right(s, lvl, max_w=W - S(24) - timer.right - S(12))

    def _top_right_items(self, lvl):
        """Right-hand chips, outermost first: [(text, fg, bg)] and whether the
        learning sparkline is shown.  Higher lvl = more compact."""
        items = []
        flash = time.time() < self.model_flash_until
        model = self.model_label
        if lvl >= 3 and model.startswith("Model: "):
            model = model[len("Model: "):]
        items.append((model, (10, 14, 26) if flash else TEXT, ACCENT if flash else CARD_EDGE))
        spark = False
        if self.learning is not None:
            L = self.learning
            now = L.get("training_now")
            if lvl >= 2:
                label = "LEARNING..." if now else "LEARNING"
            else:
                label = "LEARNING NOW..." if now else f"LEARNING · {L['updates']} updates"
            items.append((label, TEXT, _lerp((20, 80, 45), GREEN, 0.6) if now else (30, 70, 50)))
            spark = lvl < 1 and len(L.get("rewards") or []) >= 2
        if self.env.pyboy.memory[BATTLE_FLAG]:
            items.append(("BATTLE" if lvl >= 4 else "IN BATTLE", TEXT, RED))
        elif getattr(self.env, "autopilot_active", False):
            # Walking a mapped route (or to unexplored ground), not the policy's own moves
            mode = getattr(self.env, "autopilot_mode", None)
            label, bg = {"explore": ("EXPLORING", YELLOW), "visit": ("VISITING", YELLOW),
                         "talk": ("TALKING", ACCENT), "dialog": ("TALKING", ACCENT),
                         "fight": ("FIGHT ASSIST", RED),
                         "heal": ("HEALING", RED)
                         }.get(mode, ("AUTOPILOT", GREEN))
            items.append((label, (10, 14, 26), bg))
        if self.muted:
            items.append(("MUTED" if lvl >= 4 else "MUTED (M)", TEXT, DIM))
        return items, spark

    def _top_right_width(self, lvl):
        items, spark = self._top_right_items(lvl)
        f = self.font(12, True)
        w = sum(f.size(t)[0] + self.S(20) for t, _fg, _bg in items) + self.S(10) * (len(items) - 1)
        if spark:
            w += self.S(90) + self.S(12)
        return w

    def _draw_top_right(self, s, lvl, max_w):
        S = self.S
        items, spark = self._top_right_items(lvl)
        x = s.get_width() - S(24)
        over = self._top_right_width(lvl) - max_w
        for i, (text, fg, bg) in enumerate(items):
            if i == 0 and over > 0:          # last resort: cut the model label
                text = self._shorten(text, 12, True, max(S(30), self.font(12, True).size(text)[0] - over))
            r = self._chip(s, text, x, S(22), fg, bg, right=True)
            x = r.left - S(10)
            if spark and text.startswith("LEARNING"):
                x = self._sparkline(s, x, r)

    def _run_timer_parts(self, compact=False):
        label = self.font(10, True).render("" if compact else "RUN TIME", True, MUTED)
        clock = self.font(20, True).render(format_duration(self.env.play_seconds), True, GOLD)
        return label, clock

    def _run_timer_width(self, compact=False):
        label, clock = self._run_timer_parts(compact)
        gap = 0 if compact else self.S(8)
        return self.S(30) + label.get_width() + gap + clock.get_width() + self.S(10)

    def _run_timer(self, s, x, cy, compact=False):
        """Speedrun-style clock: total time the live run has been playing."""
        S = self.S
        label, clock = self._run_timer_parts(compact)
        r = pygame.Rect(x, 0, self._run_timer_width(compact), clock.get_height() + S(6))
        r.centery = cy
        pygame.draw.rect(s, CARD, r, border_radius=r.height // 2)
        pygame.draw.rect(s, CARD_EDGE, r, width=max(1, S(1)), border_radius=r.height // 2)
        # Stopwatch icon: ring, crown and a hand that sweeps once a minute.
        c, rad = (r.left + S(17), r.centery + S(1)), S(7)
        self._circle(s, GOLD, c, rad, width=max(1, S(2)))
        pygame.draw.line(s, GOLD, (c[0], c[1] - rad - S(1)), (c[0], c[1] - rad - S(3)), max(1, S(2)))
        a = (self.env.play_seconds % 60) / 60 * 2 * math.pi
        pygame.draw.line(s, GOLD, c, (c[0] + math.sin(a) * (rad - S(3)),
                                      c[1] - math.cos(a) * (rad - S(3))), max(1, S(2)))
        lx = r.left + S(30)
        s.blit(label, (lx, r.centery - label.get_height() // 2))
        gap = 0 if compact else S(8)
        s.blit(clock, (lx + label.get_width() + gap, r.centery - clock.get_height() // 2))
        return r

    def _sparkline(self, s, x, r):
        """Reward per learning update, drawn left of the LEARNING chip."""
        S = self.S
        rewards = self.learning.get("rewards") or []
        w, h = S(90), r.height
        box = pygame.Rect(x - w, r.top, w, h)
        lo, hi = min(rewards), max(rewards)
        span = (hi - lo) or 1.0
        pts = [(box.left + i * (w - 1) / (len(rewards) - 1),
                box.bottom - S(3) - (v - lo) / span * (h - S(6)))
               for i, v in enumerate(rewards)]
        pygame.draw.aalines(s, GREEN, False, pts)
        tip = self.font(10).render("reward / update", True, MUTED)
        s.blit(tip, (box.left, box.bottom + S(2)))
        return box.left - S(12)

    # -- game ----------------------------------------------------------

    def _game_rect(self):
        """Screen rect of the game: a whole-number multiple of 160x144 when it fits."""
        box = self.R(*self.L["game_box"])
        scale = min(box.width / 160, box.height / 144)
        if scale >= 1 and int(scale) / scale >= 0.85:
            scale = int(scale)          # whole-number scale: perfectly even pixels
        w, h = int(160 * scale), int(144 * scale)
        return pygame.Rect(box.left + (box.width - w) // 2, box.top + (box.height - h) // 2, w, h)

    def _draw_game(self, s):
        S = self.S
        gr = self._game_rect()
        frame = np.ascontiguousarray(self.env.pyboy.screen.ndarray[:, :, :3])
        surf = pygame.image.frombuffer(frame.tobytes(), (160, 144), "RGB")
        surf = pygame.transform.scale(surf, gr.size)          # nearest-neighbour
        outer = gr.inflate(S(12), S(12))
        pygame.draw.rect(s, (8, 10, 20), outer.inflate(S(8), S(8)), border_radius=S(16))
        pygame.draw.rect(s, CARD_EDGE, outer, border_radius=S(12))
        s.blit(surf, gr.topleft)
        if self.learning and self.learning.get("training_now"):
            band = pygame.Surface((gr.width, self.S(54)), pygame.SRCALPHA)
            band.fill((10, 12, 24, 215))
            t = self.font(17, True).render("Learning from what just happened...", True, GREEN)
            band.blit(t, t.get_rect(center=band.get_rect().center))
            s.blit(band, (gr.left, gr.top + self.S(16)))

        # Location ribbon under the game
        mem = self.env.pyboy.memory
        t = self.font(17, True).render(map_name(mem[MAP_ID]), True, TEXT)
        y = outer.bottom + S(10)
        self._circle(s, ACCENT, (gr.left + S(6), y + t.get_height() // 2), S(5))
        s.blit(t, (gr.left + S(18), y))
        used = S(18) + t.get_width()

        # What the UI shows: "Battle menu: FIGHT", "Text: press A", ...
        ui = self.env.ui
        label = ui.label()
        if ui.state == ui_mod.BATTLE_MOVES and 0 <= ui.cursor < len(self.env.moves):
            # What the highlighted move does: "Water Gun · 40 pow · super"
            label = battle_mod.describe(self.env.moves[ui.cursor]) or label
        label = self._shorten(label, 12, True, gr.right - (gr.left + used + S(12)) - S(20))
        color = UI_COLORS.get(ui.state, UI_MENU_COLOR)
        if ui.waiting:
            color = (150, 120, 30)
        chip_y = y + (t.get_height() - self.font(12, True).get_height() - S(6)) // 2
        chip = self._chip(s, label, gr.left + used + S(12), chip_y, TEXT, color)
        used = chip.right - gr.left
        elapsed = int(time.time() - self.start_time)
        saved = "not yet" if self.last_save is None else f"{int(time.time() - self.last_save)}s ago"
        perf = f"{self.perf_text}  ·  " if self.perf_text else ""
        for text in (f"Watching {elapsed // 3600}:{elapsed // 60 % 60:02d}:{elapsed % 60:02d}"
                     f"  ·  {perf}Autosaved {saved}  ·  S settings  M mute  F fullscreen  Q quit",
                     f"{perf}S settings  M mute  F fullscreen  Q quit",
                     "S settings  M mute  F fullscreen  Q quit"):
            info = self.font(11).render(text, True, MUTED)
            if gr.left + used + S(16) + info.get_width() <= gr.right:
                s.blit(info, (gr.right - info.get_width(), y + (t.get_height() - info.get_height()) // 2))
                break

    def _draw_toasts(self, s):
        S = self.S
        now = time.time()
        self.toasts = [t for t in self.toasts if now - t[2] < 7.0]
        gr = self._game_rect()
        y = gr.bottom - S(16)
        prev_clip = s.get_clip()
        s.set_clip(gr)                   # toasts stay on the game, even mid-slide
        for text, color, created in reversed(self.toasts):
            age = now - created
            alpha = 255 if age < 5.5 else int(255 * (7.0 - age) / 1.5)
            slide = max(0.0, 1.0 - age / 0.25)
            t = self._fit(text, 17, True, gr.width - S(32) - S(34), TEXT, min_size=13)
            w, h = t.get_width() + S(34), t.get_height() + S(14)
            box = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(box, (10, 12, 24, 225), box.get_rect(), border_radius=S(10))
            pygame.draw.rect(box, color, pygame.Rect(0, 0, S(6), h), border_radius=S(3))
            box.blit(t, (S(20), S(7)))
            box.set_alpha(alpha)
            y -= h + S(8)
            s.blit(box, (gr.left + S(16) - int(slide * S(40)), y))
        s.set_clip(prev_clip)

    # -- panels --------------------------------------------------------

    def _rebuild_panels(self):
        S = self.S
        _x, _y, cw, ch = self.L["col"]
        panel = pygame.Surface((S(cw), S(ch)), pygame.SRCALPHA)
        y = self._progress_card(panel, 0) + S(12)
        if self.narrow:
            self._party_card(panel, y, panel.get_height() - y)
            _ux, _uy, uw, uh = self.L["under"]
            under = pygame.Surface((S(uw), S(uh)), pygame.SRCALPHA)
            self._bottom_row(under, 0, S(uh))
            self.under = under
        else:
            party_h = min(S(300), panel.get_height() - y - S(150))
            y = self._party_card(panel, y, party_h) + S(12)
            self._bottom_row(panel, y, panel.get_height() - y)
            self.under = None
        self.panel = panel

    def _bottom_row(self, surf, y, h):
        S = self.S
        w = surf.get_width()
        half = (w - S(12)) // 2
        self._map_card(surf, 0, y, half, h)
        self._stats_card(surf, half + S(12), y, w - half - S(12), h)

    def _progress_card(self, panel, y):
        """Milestone, where the guide points next, progress bar and badges."""
        S = self.S
        g = self.env.guide
        bits = self.env.pyboy.memory[BADGES]
        W = panel.get_width()
        card = self._card(W, S(150))
        self._label(card, f"Milestone {g.milestone_index} of {NUM_MILESTONES - 1}", (S(18), S(12)))
        card.blit(self._fit(milestone_title(g.milestone_name), 24, True, W - S(36), TEXT, min_size=18),
                  (S(18), S(27)))
        heading = f"Heading for  {map_name(g.target_map_id)}"
        route = self.env.route_text()
        if route and not route.startswith(map_name(g.target_map_id)):
            heading += f"   ·   next: {route}"
        elif route:
            heading = f"Heading for  {route}"
        card.blit(self.font(15).render(self._shorten(heading, 15, False, W - S(36)), True, ACCENT),
                  (S(18), S(58)))
        bar = pygame.Rect(S(18), S(84), W - S(36), max(4, S(8)))
        self._bar(card, bar, max(g.progress, 0.01), GOLD)
        for i in range(1, NUM_MILESTONES - 1):
            x = bar.left + int(bar.width * i / (NUM_MILESTONES - 1))
            pygame.draw.line(card, CARD, (x, bar.top), (x, bar.bottom - 1), max(1, S(1)))
        slot = (W - S(36)) / 8
        for i, (name, color) in enumerate(BADGE_INFO):
            cx, cy = int(S(18) + slot * i + slot / 2), S(113)
            if bits & (1 << i):
                self._circle(card, _lerp(color, (255, 255, 255), 0.35), (cx, cy), S(12))
                self._circle(card, color, (cx, cy), S(10))
                self._circle(card, (255, 255, 255), (cx - S(4), cy - S(4)), max(1, S(2)))
                fg = TEXT
            else:
                self._circle(card, (18, 22, 40), (cx, cy), S(11))
                self._circle(card, DIM, (cx, cy), S(11), width=max(1, S(2)))
                fg = DIM
            t = self.font(11).render(name, True, fg)
            card.blit(t, t.get_rect(center=(cx, cy + S(23))))
        panel.blit(card, (0, y))
        return y + card.get_height()

    def _party_card(self, panel, y, h):
        S = self.S
        mem = self.env.pyboy.memory
        count = min(mem[PARTY_COUNT], 6)
        W = panel.get_width()
        card = self._card(W, h)
        self._label(card, f"Team  {count}/6", (S(18), S(12)))
        wo = self.env.whiteouts
        wo_text = self.font(12, True).render(
            f"WHITED OUT  {wo}", True, RED if wo else MUTED)
        skull_r = S(5)
        wx = W - S(18) - wo_text.get_width()
        card.blit(wo_text, (wx, S(12)))
        self._circle(card, RED if wo else DIM, (wx - S(10), S(12) + wo_text.get_height() // 2), skull_r)
        cols = 3 if W >= S(820) else 2
        rows = 6 // cols
        gap, top, pad = S(8), S(32), S(14)
        sw = (W - 2 * pad - (cols - 1) * gap) // cols
        sh = (h - top - pad - (rows - 1) * gap) // rows
        for i in range(6):
            r = pygame.Rect(pad + (i % cols) * (sw + gap), top + (i // cols) * (sh + gap), sw, sh)
            if i >= count:
                pygame.draw.rect(card, SLOT_EMPTY, r, border_radius=S(12))
                self._pokeball(card, r.center, min(S(14), sh // 4), DIM)
                continue
            self._party_slot(card, r, read_party_pokemon(mem, i), lead=(i == 0))
        panel.blit(card, (0, y))
        return y + card.get_height()

    def _sprite(self, species, size, fainted):
        """Sprite trimmed to its visible pixels and fitted into size x size."""
        dex = species_dex(species)
        if dex is None or size <= 0:
            return None
        key = (self.settings["sprite_set"], dex, size, fainted)
        if key in self._sprites:
            return self._sprites[key]
        surf = None
        path = os.path.join(set_dir(self.settings["sprite_set"]), f"{dex}.png")
        if os.path.exists(path):
            try:
                img = pygame.image.load(path).convert_alpha()
                bbox = img.get_bounding_rect()
                if bbox.width and bbox.height:
                    img = img.subsurface(bbox).copy()
                    fit = size / max(bbox.width, bbox.height)
                    w, h = max(1, round(bbox.width * fit)), max(1, round(bbox.height * fit))
                    if fit > 1:
                        # Blow up crisply by a whole number first, then ease into the
                        # exact size, so pixel art stays sharp without uneven pixels.
                        n = math.ceil(fit)
                        img = pygame.transform.scale(img, (bbox.width * n, bbox.height * n))
                    surf = pygame.transform.smoothscale(img, (w, h))
                    if fainted:
                        surf = pygame.transform.grayscale(surf)
                        surf.set_alpha(110)
            except pygame.error:
                surf = None
        self._sprites[key] = surf
        return surf

    def _party_slot(self, card, r, mon, lead):
        S = self.S
        fainted = mon["cur_hp"] == 0
        pygame.draw.rect(card, SLOT, r, border_radius=S(12))
        if lead:
            pygame.draw.rect(card, _lerp(CARD_EDGE, ACCENT, 0.5), r, width=max(1, S(1)), border_radius=S(12))

        # Portrait tile: the sprite is trimmed to its visible pixels and centred.
        inset = S(7)
        side = min(r.height - 2 * inset, int(r.width * 0.34))
        tile = pygame.Rect(r.left + inset, r.centery - side // 2, side, side)
        pygame.draw.rect(card, TILE, tile, border_radius=S(10))
        sprite = self._sprite(mon["species"], int(side * 0.86), fainted)
        if sprite is not None:
            card.blit(sprite, sprite.get_rect(center=tile.center))
        else:
            self._pokeball(card, tile.center, side // 4, MUTED, hole=TILE)

        x = tile.right + S(12)
        right = r.right - S(12)
        lv = self.font(12, True).render(f"Lv {mon['level']}", True, GOLD)
        name_color = MUTED if fainted else TEXT
        sname = species_name(mon["species"])
        # Level beside the name when both fit; otherwise it moves down to the
        # type row so the name keeps its full width.
        lv_on_name = self.font(14, True).size(sname)[0] <= right - lv.get_width() - S(6) - x
        name_w = right - x - (lv.get_width() + S(6) if lv_on_name else 0)
        xp_h = max(2, S(4))
        bar_h = max(3, S(7))
        # Name, type row, HP bar, XP bar stacked; with the HP numbers and an
        # "XP" label to the right.  Fonts measure differently per system
        # (Segoe UI is ~1/3 taller than most), so try roomier layouts first
        # and take the first whose height fits the slot.
        avail = r.height - 2 * S(5)
        for name_size, chip_size, g_name, g_chip, show_xp in (
                (17, 11, 4, 8, True), (15, 11, 3, 6, True), (15, 10, 2, 4, True),
                (14, 10, 2, 3, False), (12, 9, 1, 2, False)):
            name = self._fit(sname, name_size, True, name_w, name_color, min_size=min(12, name_size))
            hp = self.font(chip_size).render(f"{mon['cur_hp']}/{mon['max_hp']}", True, MUTED)
            xp_txt = self.font(max(8, chip_size - 1)).render("XP", True, XP_BLUE)
            chip_h = self.font(chip_size).get_height() + S(6)
            hp_row = max(bar_h, hp.get_height())
            # gap between the HP and XP bars: enough that their labels don't touch
            g_xp = max(S(4), (hp.get_height() + xp_txt.get_height()) // 2 - bar_h // 2 - xp_h // 2) \
                if show_xp else S(4)
            tail = max(xp_h, xp_txt.get_height()) if show_xp else xp_h
            block = (name.get_height() + g_name + chip_h + g_chip + hp_row // 2 + bar_h // 2
                     + g_xp + (xp_h + tail) // 2)
            if block <= avail:
                break
        y0 = r.top + max(S(5), (r.height - block) // 2)
        card.blit(name, (x, y0))
        lv_x = right - lv.get_width()
        if lv_on_name:
            card.blit(lv, (lv_x, y0 + (name.get_height() - lv.get_height()) // 2))
        else:
            lv_x = right + S(8)          # nothing on the name row to keep clear of
        status = status_label(mon["status"], fainted)
        status_w = self.font(chip_size, True).size(status[0])[0] + S(20) if status else 0
        if status:
            sx = lv_x - S(8) - status_w
            if sx > x + name.get_width() + S(6):     # room on the name row
                self._chip(card, status[0], sx, y0 + (name.get_height() - chip_h) // 2,
                           (10, 12, 24), status[1], size=chip_size)
                status = None                        # placed

        # type chips + status
        chip_y = y0 + name.get_height() + g_name
        cx = x
        types = []
        for t in mon["types"]:
            tn = TYPE_NAMES.get(t)
            if tn and tn not in types:
                types.append(tn)
        if not lv_on_name:
            card.blit(lv, (right - lv.get_width(), chip_y + (chip_h - lv.get_height()) // 2))
            right_chips = right - lv.get_width() - S(6)
        else:
            right_chips = right
        reserve = status_w + S(5) if status else 0  # keep room for the status chip
        for tn in types:
            if cx + self.font(chip_size).size(tn.upper())[0] + S(20) + reserve > right_chips:
                break
            chip = self._chip(card, tn.upper(), cx, chip_y, TEXT,
                              _lerp(TYPE_COLORS[tn], (30, 30, 40), 0.25), size=chip_size, bold=False)
            cx = chip.right + S(5)
        if status:
            self._chip(card, status[0], cx, chip_y, (10, 12, 24), status[1], size=chip_size)

        # HP bar
        frac = mon["cur_hp"] / mon["max_hp"] if mon["max_hp"] else 0.0
        hp_y = chip_y + chip_h + g_chip + hp_row // 2
        label_w = max(hp.get_width(), xp_txt.get_width() if show_xp else 0)
        bar = pygame.Rect(x, hp_y - bar_h // 2, right - x - label_w - S(8), bar_h)
        self._bar(card, bar, frac, _hp_color(frac))
        card.blit(hp, (right - hp.get_width(), hp_y - hp.get_height() // 2))

        # XP bar: progress from this level to the next
        xp_frac = self.growth.level_progress(mon["species"], mon["level"], mon["xp"])
        xp_bar = pygame.Rect(x, bar.bottom + g_xp, bar.width, xp_h)
        self._bar(card, xp_bar, xp_frac, XP_BLUE)
        if show_xp:
            card.blit(xp_txt, (right - label_w, xp_bar.centery - xp_txt.get_height() // 2))

    def _map_card(self, panel, x, y, w, h):
        """What every square of the current area is, as far as the AI has seen.
        Squares it has stood on are drawn brighter; NPCs are dots."""
        S = self.S
        mem = self.env.pyboy.memory
        card = self._card(w, h)
        cur = mem[MAP_ID]
        self._label(card, "Map of this area", (S(16), S(12)))
        grid = self.env.tile_map.grid(cur)
        known = 0 if grid is None else int((grid != tiles.UNKNOWN).sum())
        title_w = self.font(12, True).size("MAP OF THIS AREA")[0]
        for text in (f"{known:,} tiles  ·  {len(self.env.visited_maps)} areas", f"{known:,} tiles"):
            count = self.font(11).render(text, True, MUTED)
            if S(16) + title_w + S(12) + count.get_width() <= w - S(16):
                card.blit(count, (w - S(16) - count.get_width(), S(13)))
                break

        present = []
        if grid is not None and known:
            present = [c for c in LEGEND_ORDER if (grid == c).any()]
        legend_rows = self._legend_layout(present, w - S(32))
        legend_h = len(legend_rows) * S(16)
        area = pygame.Rect(S(16), S(32), w - S(32), h - S(44) - legend_h)
        pygame.draw.rect(card, MAP_BG, area, border_radius=S(8))

        if known and area.width > 8 and area.height > 8:
            ys, xs = np.nonzero(grid != tiles.UNKNOWN)
            my, mx = int(ys.min()), int(xs.min())
            gh, gw = int(ys.max()) - my + 1, int(xs.max()) - mx + 1
            # Whole explored area if it fits at a readable size, otherwise a
            # window of it centred on the player.
            min_scale = max(2, S(6))
            fit = min((area.width - S(8)) // gw, (area.height - S(8)) // gh)
            if fit < min_scale:
                px, py = mem[PLAYER_X], mem[PLAYER_Y]
                vw = min(gw, max(1, (area.width - S(8)) // min_scale))
                vh = min(gh, max(1, (area.height - S(8)) // min_scale))
                mx = min(max(mx, px - vw // 2), mx + gw - vw)
                my = min(max(my, py - vh // 2), my + gh - vh)
                gw, gh = vw, vh
            sub = grid[my:my + gh, mx:mx + gw]
            rgb = TILE_RGB[sub].copy()
            visits = np.zeros((gh, gw), dtype=bool)
            for (m, tx, ty) in self.env.tile_visit_count:
                if m == cur and mx <= tx < mx + gw and my <= ty < my + gh:
                    visits[ty - my, tx - mx] = True
            walk = np.isin(sub, (tiles.FLOOR, tiles.GRASS, tiles.WARP, tiles.WATER))
            unseen_here = walk & ~visits
            rgb[unseen_here] = (rgb[unseen_here] * 0.6).astype(np.uint8)
            scale = max(1, min((area.width - S(8)) // gw, (area.height - S(8)) // gh, S(14)))
            img = pygame.image.frombuffer(np.ascontiguousarray(rgb).tobytes(), (gw, gh), "RGB")
            img = pygame.transform.scale(img, (gw * scale, gh * scale))
            ox = area.centerx - img.get_width() // 2
            oy = area.centery - img.get_height() // 2
            card.blit(img, (ox, oy))

            def centre(tx, ty):
                return (ox + (tx - mx) * scale + scale // 2, oy + (ty - my) * scale + scale // 2)

            if tiles.overworld_visible(mem):
                for nx, ny in tiles.npc_positions(mem):
                    if mx <= nx < mx + gw and my <= ny < my + gh:
                        self._circle(card, NPC_RGB, centre(nx, ny), max(S(2), scale // 3))
            px, py = mem[PLAYER_X], mem[PLAYER_Y]
            if mx <= px < mx + gw and my <= py < my + gh:
                rad = max(S(3), min(scale // 2 + S(2), S(7)))
                self._circle(card, (10, 12, 24), centre(px, py), rad + S(2))
                self._circle(card, (255, 255, 255), centre(px, py), rad)
        elif area.height > S(20):
            msg = self.font(11).render("Nothing mapped here yet", True, DIM)
            card.blit(msg, msg.get_rect(center=area.center))

        ly = area.bottom + S(6)
        for row in legend_rows:
            lx = S(16)
            for cls, label_w in row:
                sw = S(9)
                pygame.draw.rect(card, LEGEND_RGB[cls], (lx, ly + S(3), sw, sw), border_radius=S(2))
                t = self.font(10).render(LEGEND_NAMES[cls], True, MUTED)
                card.blit(t, (lx + sw + S(4), ly))
                lx += label_w
            ly += S(16)
        panel.blit(card, (x, y))

    def _legend_layout(self, classes, width):
        """Split legend entries into rows that fit width: [[(cls, entry_w), ...], ...]."""
        rows, row, used = [], [], 0
        for c in classes:
            ew = self.S(9) + self.S(4) + self.font(10).size(LEGEND_NAMES[c])[0] + self.S(10)
            if row and used + ew > width:
                rows.append(row)
                row, used = [], 0
            row.append((c, ew))
            used += ew
        if row:
            rows.append(row)
        return rows[:3]

    def _stats_card(self, panel, x, y, w, h):
        S = self.S
        mem = self.env.pyboy.memory
        card = self._card(w, h)
        owned = count_bits(mem, POKEDEX_OWNED_START, 19)
        money = read_bcd(mem, MONEY_0, 3)
        rows = [("Pokédex", f"{owned}/151"), ("Money", f"${money:,}")]
        if self.learning is not None:
            rows.append(("Moves learned from|Learned from", f"{self.learning['learned']:,}"))
        else:
            rows.append(("Steps played", f"{self.env.total_steps:,}"))
        for i, (k, v) in enumerate(rows):
            ry = S(10) + i * S(22)
            t = self._fit(v, 17, True, (w - S(32)) * 0.55, TEXT, min_size=13)
            card.blit(t, (w - S(16) - t.get_width(), ry + (self.font(17, True).get_height() - t.get_height()) // 2))
            room = w - S(32) - t.get_width() - S(10)
            for k in k.split("|"):        # long label, then a shorter one
                if self.font(12, True).size(k.upper())[0] <= room:
                    break
            self._label(card, k, (S(16), ry + S(3)), max_w=room)
        ctrl = pygame.Rect(S(16), S(80), w - S(32), h - S(90))
        if ctrl.height > S(50):
            self._controller(card, ctrl)
        panel.blit(card, (x, y))

    def _controller(self, card, area):
        S = self.S
        pygame.draw.rect(card, (36, 42, 70), area, border_radius=S(18))
        on = self.action

        def col(btn):
            return ACCENT if on == btn else (70, 80, 115)

        a = S(13)
        lab_h = self.font(13, True).get_height()
        stack_h = lab_h + S(6) + S(10)          # action label + Start pill
        dpad_l = area.left + S(38) - a * 3 // 2
        b_left = area.right - S(40) - S(34) - S(13)
        # The label and Start sit between the D-pad and B when there is room,
        # otherwise underneath them (narrow cards are tall enough for that).
        side = (b_left - S(6)) - (dpad_l + a * 3 + S(6)) >= S(40)
        below = not side and area.height >= 3 * a + S(16) + stack_h + S(10)
        cy = area.centery - (stack_h + S(8)) // 2 if below else area.centery
        if below:
            # centre the D-pad + buttons group horizontally in the card
            group = (area.right - S(40) + S(13)) - dpad_l
            shift = (area.width - group) // 2 - (dpad_l - area.left)
        else:
            shift = 0

        # D-pad
        cx = area.left + S(38) + shift
        base = (20, 24, 40)
        pygame.draw.rect(card, base, (cx - a * 3 // 2 - 2, cy - a // 2 - 2, a * 3 + 4, a + 4), border_radius=S(4))
        pygame.draw.rect(card, base, (cx - a // 2 - 2, cy - a * 3 // 2 - 2, a + 4, a * 3 + 4), border_radius=S(4))
        for btn, (dx, dy) in {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}.items():
            pygame.draw.rect(card, col(btn), (cx + dx * a - a // 2, cy + dy * a - a // 2, a, a), border_radius=S(3))
        # A / B
        bx, by = area.right - S(40) + shift, cy - S(6)
        for btn, (ox, oy) in {"a": (0, 0), "b": (-S(34), S(12))}.items():
            self._circle(card, col(btn), (bx + ox, by + oy), S(13))
            t = self.font(12, True).render(btn.upper(), True, TEXT)
            card.blit(t, t.get_rect(center=(bx + ox, by + oy)))

        # Current action label and the Start button
        if side:
            gl, gr = cx + a * 3 // 2 + S(6), bx - S(34) - S(13) - S(6)
            top = area.centery - stack_h // 2
        elif below:
            gl, gr = area.left + S(10), area.right - S(10)
            top = cy + a * 3 // 2 + S(12)
        else:
            return
        gx = (gl + gr) // 2
        if on:
            lab = self._fit(ACTION_LABELS.get(on, on), 13, True, gr - gl, ACCENT, min_size=10)
            card.blit(lab, lab.get_rect(midtop=(gx, top)))
        sr = pygame.Rect(0, 0, min(S(40), gr - gl), S(10))
        sr.midtop = (gx, top + lab_h + S(6))
        pygame.draw.rect(card, col("start"), sr, border_radius=S(5))
