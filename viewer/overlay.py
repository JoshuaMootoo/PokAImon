"""Single-window live view: the game plus a stream-style dashboard.

Layout (1280x720 canvas, scales with the window):

    +----------------------------------------------------------------+
    | LIVE  PokAImon                         model chip   run time   |
    +-------------------------------+--------------------------------+
    |                               | Milestone + progress bar       |
    |                               | Badges                         |
    |   Game Boy screen (4x)        | Party (6 slots, HP bars)       |
    |   + event toasts              +----------------+---------------+
    |                               | Map heatmap    | Stats         |
    |                               |                | Controller    |
    +-------------------------------+----------------+---------------+
"""

import math
import os
import time

import cv2
import numpy as np
import pygame

from env.guide import NUM_MILESTONES
from env.maps import map_name
from env.memory import (
    BADGES, BATTLE_FLAG, MAP_ID, MONEY_0, PARTY_COUNT, PLAYER_X, PLAYER_Y,
    POKEDEX_OWNED_START, count_bits, read_bcd, read_party_pokemon,
)
from env.species import TYPE_NAMES, species_dex, species_name

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
W, H = 1280, 720
BG_TOP = (12, 16, 30)
BG_BOTTOM = (22, 28, 48)
CARD = (27, 33, 56)
CARD_EDGE = (46, 55, 88)
TEXT = (234, 238, 250)
MUTED = (134, 145, 178)
DIM = (70, 80, 112)
ACCENT = (79, 209, 255)
GOLD = (255, 203, 5)
RED = (255, 90, 95)
GREEN = (91, 227, 125)
YELLOW = (255, 210, 80)

GAME_X, GAME_Y, GAME_SCALE = 24, 76, 4
GAME_W, GAME_H = 160 * GAME_SCALE, 144 * GAME_SCALE
COL_X = GAME_X + GAME_W + 24
COL_W = W - COL_X - 24

BADGE_INFO = [
    ("Boulder", (170, 170, 182)), ("Cascade", (80, 170, 255)),
    ("Thunder", (255, 176, 70)), ("Rainbow", (120, 220, 140)),
    ("Soul", (230, 110, 200)), ("Marsh", (235, 200, 75)),
    ("Volcano", (255, 100, 70)), ("Earth", (110, 200, 120)),
]

MILESTONE_TITLES = {
    "start": "Setting off from Pallet Town",
    "mt_moon": "Mt. Moon",
    "elite_four": "The Elite Four",
    "hall_of_fame": "Hall of Fame!",
}

SPRITE_DIR = os.path.join("assets", "sprites", "red-blue")

TYPE_COLORS = {
    "Normal": (168, 168, 120), "Fighting": (192, 48, 40), "Flying": (168, 144, 240),
    "Poison": (160, 64, 160), "Ground": (224, 192, 104), "Rock": (184, 160, 56),
    "Bug": (168, 184, 32), "Ghost": (112, 88, 152), "Fire": (240, 128, 48),
    "Water": (104, 144, 240), "Grass": (120, 200, 80), "Electric": (248, 208, 48),
    "Psychic": (248, 88, 136), "Ice": (152, 216, 216), "Dragon": (112, 56, 248),
}

ACTION_LABELS = {"up": "Up", "down": "Down", "left": "Left", "right": "Right",
                 "a": "A", "b": "B", "start": "Start"}


def milestone_title(key: str) -> str:
    if key in MILESTONE_TITLES:
        return MILESTONE_TITLES[key]
    if key.startswith("badge_"):
        return f"{key[6:].title()} Badge"
    return key.replace("_", " ").title()


def pokeball(surf, center, r, color):
    """Outline Poke Ball, used for empty slots and missing sprites."""
    x, y = center
    pygame.draw.circle(surf, color, center, r, width=2)
    pygame.draw.line(surf, color, (x - r, y), (x + r, y), 2)
    pygame.draw.circle(surf, CARD, center, r // 3)
    pygame.draw.circle(surf, color, center, r // 3, width=2)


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


def _font(size, bold=False):
    return pygame.font.SysFont("segoeui,helveticaneue,arial,dejavusans", size, bold=bold)


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _hp_color(frac):
    if frac > 0.5:
        return GREEN
    if frac > 0.2:
        return YELLOW
    return RED


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------

class Overlay:
    def __init__(self, env, title="PokAImon"):
        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
        self.env = env
        self.start_time = time.time()

        self.f_title = _font(22, True)
        self.f_big = _font(24, True)
        self.f_med = _font(17, True)
        self.f_body = _font(15)
        self.f_small = _font(12, True)
        self.f_tiny = _font(11)

        self.background = self._make_background()
        self.panel = None            # right column, rebuilt once per AI step
        self.model_label = "Waiting for a model"
        self.model_flash_until = 0.0
        self.action = None
        self.last_save = None
        self.muted = False
        self.toasts = []             # [(text, color, created)]
        self._snapshot = None
        self._sprites = {}
        self.snapshot_state()
        if not os.path.isdir(SPRITE_DIR):
            self.toast("Tip: run setup_sprites.py to show team sprites", MUTED)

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
            "fainted": False,
        }

    def set_action(self, action_name: str) -> None:
        """Call before env.step(): light up the button and refresh the panel."""
        self.action = action_name
        self.panel = self._build_panel()

    def on_step(self) -> None:
        """Call after env.step(): pop up toasts for anything that happened."""
        self._detect_events()

    def draw_frame(self) -> None:
        """Draw one emulator frame plus the overlay.  Call every frame."""
        if self.panel is None:
            self.panel = self._build_panel()
        s = self.screen
        s.blit(self.background, (0, 0))
        self._draw_top_bar(s)
        self._draw_game(s)
        self._draw_toasts(s)
        s.blit(self.panel, (COL_X, GAME_Y))
        pygame.display.flip()

    def draw_waiting(self, message: str) -> None:
        self.draw_frame()
        box = pygame.Surface((GAME_W, 70), pygame.SRCALPHA)
        pygame.draw.rect(box, (10, 12, 24, 220), box.get_rect(), border_radius=12)
        txt = self.f_med.render(message, True, TEXT)
        box.blit(txt, txt.get_rect(center=box.get_rect().center))
        self.screen.blit(box, (GAME_X, GAME_Y + GAME_H // 2 - 35))
        pygame.display.flip()

    def poll(self):
        """Handle window events.  Returns a set of commands: quit, mute, fullscreen."""
        cmds = set()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                cmds.add("quit")
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    cmds.add("quit")
                elif ev.key == pygame.K_m:
                    cmds.add("mute")
                elif ev.key in (pygame.K_f, pygame.K_F11):
                    pygame.display.toggle_fullscreen()
        return cmds

    def close(self) -> None:
        pygame.quit()

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _detect_events(self) -> None:
        old = self._snapshot
        self.snapshot_state()
        new = self._snapshot
        mem = self.env.pyboy.memory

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

        count = min(mem[PARTY_COUNT], 6)
        fainted = count > 0 and all(
            read_party_pokemon(mem, i)["cur_hp"] == 0 for i in range(count))
        if fainted and not old["fainted"]:
            self.toast("The whole team fainted...", RED)
        new["fainted"] = fainted

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _make_background(self):
        bg = pygame.Surface((W, H))
        for y in range(H):
            pygame.draw.line(bg, _lerp(BG_TOP, BG_BOTTOM, y / H), (0, y), (W, y))
        return bg

    @staticmethod
    def _card(w, h):
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, CARD, surf.get_rect(), border_radius=14)
        pygame.draw.rect(surf, CARD_EDGE, surf.get_rect(), width=1, border_radius=14)
        return surf

    def _label(self, surf, text, pos, color=MUTED):
        surf.blit(self.f_small.render(text.upper(), True, color), pos)

    def _chip(self, surf, text, x, y, fg, bg, font=None, right=False):
        font = font or self.f_small
        t = font.render(text, True, fg)
        r = pygame.Rect(0, 0, t.get_width() + 22, t.get_height() + 10)
        if right:
            r.topright = (x, y)
        else:
            r.topleft = (x, y)
        pygame.draw.rect(surf, bg, r, border_radius=r.height // 2)
        surf.blit(t, t.get_rect(center=r.center))
        return r

    # -- top bar -------------------------------------------------------

    def _draw_top_bar(self, s):
        pulse = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(time.time() * 4))
        live = self._chip(s, "LIVE", 24, 20, TEXT, _lerp((90, 20, 30), RED, pulse), self.f_small)
        title = self.f_title.render("PokAImon", True, TEXT)
        s.blit(title, (live.right + 14, 16))
        sub = self.f_body.render("AI plays Pokémon Blue", True, MUTED)
        s.blit(sub, (live.right + 14 + title.get_width() + 12, 22))

        mem = self.env.pyboy.memory
        x = W - 24
        flash = time.time() < self.model_flash_until
        r = self._chip(s, self.model_label, x, 20, (10, 14, 26) if flash else TEXT,
                       ACCENT if flash else CARD_EDGE, right=True)
        x = r.left - 10
        if mem[BATTLE_FLAG]:
            r = self._chip(s, "IN BATTLE", x, 20, TEXT, RED, right=True)
            x = r.left - 10
        if self.muted:
            r = self._chip(s, "MUTED (M)", x, 20, TEXT, DIM, right=True)
            x = r.left - 10

    # -- game ----------------------------------------------------------

    def _draw_game(self, s):
        frame = np.ascontiguousarray(self.env.pyboy.screen.ndarray[:, :, :3])
        surf = pygame.image.frombuffer(frame.tobytes(), (160, 144), "RGB")
        surf = pygame.transform.scale(surf, (GAME_W, GAME_H))
        outer = pygame.Rect(GAME_X - 6, GAME_Y - 6, GAME_W + 12, GAME_H + 12)
        pygame.draw.rect(s, (8, 10, 20), outer.inflate(8, 8), border_radius=16)
        pygame.draw.rect(s, CARD_EDGE, outer, border_radius=12)
        s.blit(surf, (GAME_X, GAME_Y))

        # Location ribbon under the game
        mem = self.env.pyboy.memory
        loc = f"{map_name(mem[MAP_ID])}"
        t = self.f_med.render(loc, True, TEXT)
        y = GAME_Y + GAME_H + 14
        pygame.draw.circle(s, ACCENT, (GAME_X + 8, y + t.get_height() // 2), 5)
        s.blit(t, (GAME_X + 22, y))
        elapsed = int(time.time() - self.start_time)
        saved = "not yet" if self.last_save is None else f"{int(time.time() - self.last_save)}s ago"
        info = self.f_tiny.render(
            f"Watching for {elapsed // 3600}:{elapsed // 60 % 60:02d}:{elapsed % 60:02d}"
            f"   ·   Autosaved {saved}   ·   M mute  F fullscreen  Q save & quit",
            True, MUTED)
        s.blit(info, (GAME_X + GAME_W - info.get_width(), y + 4))

    def _draw_toasts(self, s):
        now = time.time()
        self.toasts = [t for t in self.toasts if now - t[2] < 7.0]
        y = GAME_Y + GAME_H - 16
        for text, color, created in reversed(self.toasts):
            age = now - created
            alpha = 255 if age < 5.5 else int(255 * (7.0 - age) / 1.5)
            slide = max(0.0, 1.0 - age / 0.25)
            t = self.f_med.render(text, True, TEXT)
            w, h = t.get_width() + 34, t.get_height() + 14
            box = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(box, (10, 12, 24, 225), box.get_rect(), border_radius=10)
            pygame.draw.rect(box, color, pygame.Rect(0, 0, 6, h), border_radius=3)
            box.blit(t, (20, 7))
            box.set_alpha(alpha)
            y -= h + 8
            s.blit(box, (GAME_X + 16 - int(slide * 40), y))

    # -- right column --------------------------------------------------

    def _build_panel(self):
        panel = pygame.Surface((COL_W, GAME_H + 40), pygame.SRCALPHA)
        y = 0
        y = self._progress_card(panel, y) + 12
        y = self._party_card(panel, y) + 12
        bottom_h = panel.get_height() - y
        half = (COL_W - 12) // 2
        self._map_card(panel, 0, y, half, bottom_h)
        self._stats_card(panel, half + 12, y, COL_W - half - 12, bottom_h)
        return panel

    def _progress_card(self, panel, y):
        """Milestone, where the guide points next, progress bar and badges."""
        g = self.env.guide
        bits = self.env.pyboy.memory[BADGES]
        card = self._card(COL_W, 150)
        self._label(card, f"Milestone {g.milestone_index} of {NUM_MILESTONES - 1}", (18, 12))
        card.blit(self.f_big.render(milestone_title(g.milestone_name), True, TEXT), (18, 28))
        nxt = self.f_body.render(f"Heading for  {map_name(g.target_map_id)}", True, ACCENT)
        card.blit(nxt, (18, 58))
        # progress bar with a notch per milestone
        bar = pygame.Rect(18, 84, COL_W - 36, 8)
        pygame.draw.rect(card, (16, 20, 36), bar, border_radius=4)
        fill = bar.copy()
        fill.width = max(8, int(bar.width * g.progress))
        pygame.draw.rect(card, GOLD, fill, border_radius=4)
        for i in range(1, NUM_MILESTONES - 1):
            x = bar.left + int(bar.width * i / (NUM_MILESTONES - 1))
            pygame.draw.line(card, CARD, (x, bar.top), (x, bar.bottom - 1))
        # badges
        slot = (COL_W - 36) / 8
        for i, (name, color) in enumerate(BADGE_INFO):
            cx, cy = int(18 + slot * i + slot / 2), 114
            if bits & (1 << i):
                pygame.draw.circle(card, _lerp(color, (255, 255, 255), 0.35), (cx, cy), 12)
                pygame.draw.circle(card, color, (cx, cy), 10)
                pygame.draw.circle(card, (255, 255, 255), (cx - 4, cy - 4), 2)
                fg = TEXT
            else:
                pygame.draw.circle(card, (18, 22, 40), (cx, cy), 11)
                pygame.draw.circle(card, DIM, (cx, cy), 11, width=2)
                fg = DIM
            t = self.f_tiny.render(name, True, fg)
            card.blit(t, t.get_rect(center=(cx, cy + 22)))
        panel.blit(card, (0, y))
        return y + card.get_height()

    def _sprite(self, species):
        """64x64 sprite surface for an internal species index, or None."""
        dex = species_dex(species)
        if dex is None:
            return None
        if dex not in self._sprites:
            surf = None
            path = os.path.join(SPRITE_DIR, f"{dex}.png")
            if os.path.exists(path):
                try:
                    img = pygame.image.load(path).convert_alpha()
                    w, h = img.get_size()
                    canvas = pygame.Surface((56, 56), pygame.SRCALPHA)
                    canvas.blit(img, ((56 - w) // 2, 56 - h))   # bottom-centred like in game
                    surf = pygame.transform.scale(canvas, (64, 64))
                except pygame.error:
                    surf = None
            self._sprites[dex] = surf
        return self._sprites[dex]

    def _party_card(self, panel, y):
        mem = self.env.pyboy.memory
        count = min(mem[PARTY_COUNT], 6)
        card = self._card(COL_W, 290)
        self._label(card, f"Team  {count}/6", (18, 12))
        sw, sh = (COL_W - 36 - 10) // 2, 80
        for i in range(6):
            sx = 18 + (i % 2) * (sw + 10)
            sy = 32 + (i // 2) * (sh + 4)
            r = pygame.Rect(sx, sy, sw, sh)
            if i >= count:
                pygame.draw.rect(card, (22, 27, 46), r, border_radius=12)
                pokeball(card, r.center, 14, DIM)
                continue
            self._party_slot(card, r, read_party_pokemon(mem, i), lead=(i == 0))
        panel.blit(card, (0, y))
        return y + card.get_height()

    def _party_slot(self, card, r, mon, lead):
        fainted = mon["cur_hp"] == 0
        pygame.draw.rect(card, (34, 41, 68), r, border_radius=12)
        if lead:
            pygame.draw.rect(card, _lerp(CARD_EDGE, ACCENT, 0.5), r, width=1, border_radius=12)

        # sprite on a soft circle
        spot = (r.left + 40, r.centery)
        pygame.draw.circle(card, (44, 53, 86), spot, 32)
        sprite = self._sprite(mon["species"])
        if sprite is not None:
            if fainted:
                sprite = pygame.transform.grayscale(sprite)
                sprite.set_alpha(110)
            card.blit(sprite, sprite.get_rect(center=spot))
        else:
            pokeball(card, spot, 18, MUTED)

        x = r.left + 80
        right = r.right - 12
        name = self.f_med.render(species_name(mon["species"]), True, MUTED if fainted else TEXT)
        card.blit(name, (x, r.top + 6))
        lv = self.f_small.render(f"Lv {mon['level']}", True, GOLD)
        card.blit(lv, (right - lv.get_width(), r.top + 10))

        # type chips + status
        cx = x
        types = []
        for t in mon["types"]:
            tn = TYPE_NAMES.get(t)
            if tn and tn not in types:
                types.append(tn)
        for tn in types:
            chip = self._chip(card, tn.upper(), cx, r.top + 31, TEXT,
                              _lerp(TYPE_COLORS[tn], (30, 30, 40), 0.25), self.f_tiny)
            cx = chip.right + 5
        status = status_label(mon["status"], fainted)
        if status:
            text, color = status
            self._chip(card, text, cx + 4, r.top + 31, (10, 12, 24), color, self.f_tiny)

        # HP bar
        frac = mon["cur_hp"] / mon["max_hp"] if mon["max_hp"] else 0.0
        hp = self.f_tiny.render(f"{mon['cur_hp']}/{mon['max_hp']}", True, MUTED)
        bar = pygame.Rect(x, r.bottom - 15, right - x - hp.get_width() - 8, 7)
        pygame.draw.rect(card, (16, 20, 36), bar, border_radius=4)
        fill = bar.copy()
        fill.width = int(bar.width * max(0.0, min(frac, 1.0)))
        if fill.width:
            pygame.draw.rect(card, _hp_color(frac), fill, border_radius=4)
        card.blit(hp, (right - hp.get_width(), bar.centery - hp.get_height() // 2))

    def _map_card(self, panel, x, y, w, h):
        mem = self.env.pyboy.memory
        card = self._card(w, h)
        cur = mem[MAP_ID]
        self._label(card, "Explored here", (16, 12))
        tiles = {(tx, ty): c for (m, tx, ty), c in self.env.tile_visit_count.items() if m == cur}
        area = pygame.Rect(16, 32, w - 32, h - 66)
        pygame.draw.rect(card, (14, 18, 32), area, border_radius=8)
        if tiles:
            xs = [p[0] for p in tiles]
            ys = [p[1] for p in tiles]
            mx, my = min(xs), min(ys)
            gw, gh = max(xs) - mx + 1, max(ys) - my + 1
            grid = np.zeros((gh, gw), dtype=np.float32)
            for (tx, ty), c in tiles.items():
                grid[ty - my, tx - mx] = c
            visited = grid > 0
            grid = np.log1p(grid)
            norm = (grid / grid.max() * 200 + 55).astype(np.uint8)
            rgb = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_PLASMA), cv2.COLOR_BGR2RGB)
            rgb[~visited] = (14, 18, 32)
            scale = min((area.width - 8) / gw, (area.height - 8) / gh, 14)
            img = pygame.image.frombuffer(np.ascontiguousarray(rgb).tobytes(), (gw, gh), "RGB")
            img = pygame.transform.scale(img, (max(1, int(gw * scale)), max(1, int(gh * scale))))
            ox = area.centerx - img.get_width() // 2
            oy = area.centery - img.get_height() // 2
            card.blit(img, (ox, oy))
            px, py = mem[PLAYER_X], mem[PLAYER_Y]
            if mx <= px < mx + gw and my <= py < my + gh:
                c = (int(ox + (px - mx + 0.5) * scale), int(oy + (py - my + 0.5) * scale))
                rad = max(3, min(int(scale / 2) + 2, 7))
                pygame.draw.circle(card, (10, 12, 24), c, rad + 2)
                pygame.draw.circle(card, (255, 255, 255), c, rad)
        foot = self.f_tiny.render(
            f"{len(self.env.tile_visit_count):,} tiles  ·  {len(self.env.visited_maps)} areas visited",
            True, MUTED)
        card.blit(foot, (16, h - 26))
        panel.blit(card, (x, y))

    def _stats_card(self, panel, x, y, w, h):
        mem = self.env.pyboy.memory
        card = self._card(w, h)
        owned = count_bits(mem, POKEDEX_OWNED_START, 19)
        money = read_bcd(mem, MONEY_0, 3)
        rows = [("Pokédex", f"{owned}/151"), ("Money", f"${money:,}"),
                ("Steps played", f"{self.env.total_steps:,}")]
        for i, (k, v) in enumerate(rows):
            ry = 10 + i * 22
            self._label(card, k, (16, ry + 3))
            t = self.f_med.render(v, True, TEXT)
            card.blit(t, (w - 16 - t.get_width(), ry))
        self._controller(card, pygame.Rect(16, 80, w - 32, h - 90))
        panel.blit(card, (x, y))

    def _controller(self, card, area):
        pygame.draw.rect(card, (36, 42, 70), area, border_radius=18)
        on = self.action

        def col(btn):
            return ACCENT if on == btn else (70, 80, 115)

        # D-pad
        cx, cy, a = area.left + 46, area.centery - 6, 13
        pygame.draw.rect(card, (20, 24, 40), (cx - a * 3 // 2 - 2, cy - a // 2 - 2, a * 3 + 4, a + 4), border_radius=4)
        pygame.draw.rect(card, (20, 24, 40), (cx - a // 2 - 2, cy - a * 3 // 2 - 2, a + 4, a * 3 + 4), border_radius=4)
        for btn, (dx, dy) in {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}.items():
            pygame.draw.rect(card, col(btn), (cx + dx * a - a // 2, cy + dy * a - a // 2, a, a), border_radius=3)
        # A / B
        bx, by = area.right - 40, area.centery - 10
        for btn, (ox, oy) in {"a": (0, 0), "b": (-34, 12)}.items():
            pygame.draw.circle(card, col(btn), (bx + ox, by + oy), 13)
            t = self.f_small.render(btn.upper(), True, TEXT)
            card.blit(t, t.get_rect(center=(bx + ox, by + oy)))
        # Start
        sr = pygame.Rect(0, 0, 40, 10)
        sr.center = (area.centerx + 2, area.bottom - 16)
        pygame.draw.rect(card, col("start"), sr, border_radius=5)
        t = self.f_tiny.render("START", True, MUTED)
        card.blit(t, t.get_rect(center=(sr.centerx, sr.top - 9)))
        if on:
            lab = self.f_small.render(ACTION_LABELS.get(on, on), True, ACCENT)
            card.blit(lab, lab.get_rect(midtop=(area.centerx + 2, area.top + 8)))
