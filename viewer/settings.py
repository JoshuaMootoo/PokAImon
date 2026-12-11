"""Viewer settings, stored in settings.json (git-ignored) next to stream.py.

Change them in the window with S, or edit the file.
"""

import json
import os

from viewer.sprites import DEFAULT_SET, SPRITE_SETS

SETTINGS_PATH = "settings.json"

# label -> width/height ratio (None = fill whatever the window/screen is)
ASPECT_RATIOS = {
    "Fill window": None,
    "16:9": 16 / 9,
    "16:10": 16 / 10,
    "21:9": 21 / 9,
    "3:2": 3 / 2,
    "4:3": 4 / 3,
}

DEFAULTS = {
    "aspect": "16:9",
    "sprite_set": DEFAULT_SET,
    "fullscreen": False,
    "window_height": 720,
    "volume": 100,          # percent, 0-100 in steps of 10
    "display": 0,           # screen for fullscreen: 0 = main screen
}


def load_settings() -> dict:
    settings = dict(DEFAULTS)
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH) as f:
                settings.update(json.load(f))
        except (OSError, ValueError) as e:
            print(f"Ignoring unreadable {SETTINGS_PATH}: {e}")
    if settings["aspect"] not in ASPECT_RATIOS:
        settings["aspect"] = DEFAULTS["aspect"]
    try:
        settings["volume"] = min(100, max(0, int(settings["volume"])))
    except (TypeError, ValueError):
        settings["volume"] = DEFAULTS["volume"]
    if settings["sprite_set"] not in SPRITE_SETS:
        settings["sprite_set"] = DEFAULTS["sprite_set"]
    return settings


def save_settings(settings: dict) -> None:
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)
