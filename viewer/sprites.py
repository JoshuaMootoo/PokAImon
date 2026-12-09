"""Sprite sets for the dashboard's team panel.

Sprites come from veekun's per-generation downloads and are stored locally
in assets/sprites/<set>/<national dex number>.png.  They are Nintendo's
artwork, so assets/sprites/ is git-ignored and never committed.
"""

import io
import os
import re
import tarfile
import urllib.request
from collections import deque

import cv2
import numpy as np

SPRITE_ROOT = os.path.join("assets", "sprites")
URL = "https://veekun.com/static/pokedex/downloads/generation-{gen}.tar.gz"

# key -> (veekun generation pack, display name)
SPRITE_SETS = {
    "red-blue":             (1, "Red / Blue"),
    "red-green":            (1, "Red / Green (JP)"),
    "yellow":               (1, "Yellow"),
    "gold":                 (2, "Gold"),
    "silver":               (2, "Silver"),
    "crystal":              (2, "Crystal"),
    "ruby-sapphire":        (3, "Ruby / Sapphire"),
    "emerald":              (3, "Emerald"),
    "firered-leafgreen":    (3, "FireRed / LeafGreen"),
    "diamond-pearl":        (4, "Diamond / Pearl"),
    "platinum":             (4, "Platinum"),
    "heartgold-soulsilver": (4, "HeartGold / SoulSilver"),
    "black-white":          (5, "Black / White"),
}
DEFAULT_SET = "red-blue"


def set_dir(key: str) -> str:
    return os.path.join(SPRITE_ROOT, key)


def is_installed(key: str) -> bool:
    d = set_dir(key)
    return os.path.isdir(d) and any(f.endswith(".png") for f in os.listdir(d))


def _transparent_background(bgr: np.ndarray) -> np.ndarray:
    """White pixels connected to the border become transparent (BGRA out)."""
    h, w = bgr.shape[:2]
    white = np.all(bgr >= 245, axis=2)
    bg = np.zeros((h, w), dtype=bool)
    queue = deque((y, x) for y in range(h) for x in (0, w - 1) if white[y, x])
    queue.extend((y, x) for x in range(w) for y in (0, h - 1) if white[y, x])
    while queue:
        y, x = queue.popleft()
        if bg[y, x]:
            continue
        bg[y, x] = True
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= ny < h and 0 <= nx < w and white[ny, nx] and not bg[ny, nx]:
                queue.append((ny, nx))
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[bg, 3] = 0
    return bgra


def download_set(key: str, log=print) -> int:
    """Download one sprite set (Pokemon #1-151 front sprites).  Returns count."""
    gen, label = SPRITE_SETS[key]
    url = URL.format(gen=gen)
    log(f"Downloading {label} sprites from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "PokAImon-setup"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()

    member_re = re.compile(rf"^pokemon/main-sprites/{re.escape(key)}/(\d{{1,3}})\.png$")
    out_dir = set_dir(key)
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            m = member_re.match(member.name)
            if not m or not member.isfile() or not 1 <= int(m.group(1)) <= 151:
                continue
            raw = np.frombuffer(tar.extractfile(member).read(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.shape[2] == 3:          # Gen 1/2 sprites have a white background
                img = _transparent_background(img)
            cv2.imwrite(os.path.join(out_dir, f"{int(m.group(1))}.png"), img)
            count += 1
    log(f"Saved {count} {label} sprites to {out_dir}")
    return count
