"""Download Pokemon sprites for the live dashboard's team panel.

Sprites come from veekun's downloads and stay local in assets/sprites/
(git-ignored: they are Nintendo's artwork).  stream.py works without them,
and its settings menu (S) can also download a set.

Usage:
    python setup_sprites.py                          # the set chosen in settings.json (default Red/Blue)
    python setup_sprites.py --set firered-leafgreen
    python setup_sprites.py --list
    python setup_sprites.py --all
"""

import argparse
import sys

from viewer.settings import load_settings
from viewer.sprites import SPRITE_SETS, download_set, is_installed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=sorted(SPRITE_SETS), default=None)
    parser.add_argument("--list", action="store_true", help="List available sprite sets")
    parser.add_argument("--all", action="store_true", help="Download every set")
    args = parser.parse_args()

    if args.list:
        for key, (gen, label) in SPRITE_SETS.items():
            mark = "installed" if is_installed(key) else ""
            print(f"  {key:<22} Gen {gen}  {label:<24} {mark}")
        return

    keys = list(SPRITE_SETS) if args.all else [args.set or load_settings()["sprite_set"]]
    for key in keys:
        if download_set(key) == 0:
            sys.exit(f"No sprites found for '{key}'; the download layout may have changed.")


if __name__ == "__main__":
    main()
