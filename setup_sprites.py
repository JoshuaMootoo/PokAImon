"""Download Pokemon Red/Blue front sprites for the live dashboard.

Fetches veekun's Generation I sprite pack once, keeps only the Red/Blue
front sprites, makes their white background transparent, and writes them to
assets/sprites/red-blue/<national dex number>.png.

The sprites are Nintendo's artwork, so they stay local: assets/sprites/ is
git-ignored.  stream.py works without them (it draws placeholders).

Usage:
    python setup_sprites.py
"""

import io
import os
import re
import sys
import tarfile
import urllib.request
from collections import deque

import cv2
import numpy as np

URL = "https://veekun.com/static/pokedex/downloads/generation-1.tar.gz"
OUT_DIR = os.path.join("assets", "sprites", "red-blue")
MEMBER = re.compile(r"^pokemon/main-sprites/red-blue/(\d{1,3})\.png$")


def transparent_background(bgr: np.ndarray) -> np.ndarray:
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


def main():
    print(f"Downloading {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "PokAImon-setup"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()

    os.makedirs(OUT_DIR, exist_ok=True)
    count = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            m = MEMBER.match(member.name)
            if not m or not member.isfile():
                continue
            dex = int(m.group(1))
            if not 1 <= dex <= 151:
                continue
            raw = np.frombuffer(tar.extractfile(member).read(), dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            cv2.imwrite(os.path.join(OUT_DIR, f"{dex}.png"), transparent_background(bgr))
            count += 1

    if count == 0:
        sys.exit("No Red/Blue sprites found in the download; the pack layout may have changed.")
    print(f"Saved {count} sprites to {OUT_DIR}")


if __name__ == "__main__":
    main()
