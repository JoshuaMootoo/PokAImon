# PokAImon

A PPO agent (Stable-Baselines3 + PyBoy) that learns to play Pokémon Blue, plus a
live viewer to watch it play with sound.

You need your own ROM (`pokemon_blue.gb`) in the project root. ROMs and save
states are git-ignored and must never be committed.

## Setup

```
pip install -r requirements.txt
python create_save_state.py    # play the intro, press Enter in the terminal to save init.state
python setup_sprites.py        # optional: sprites for the team panel (not committed); --list for other games
```

## Train

```
python train.py                 # 8 headless games, checkpoints every 100k steps
python train.py --resume checkpoints/pokemon_blue_ppo_<N>_steps.zip
```

Episodes are 4096 steps long, but by default each game **keeps going** across
episode boundaries instead of jumping back to `init.state`. A game only restarts
if it visited fewer than 10 different tiles in an episode (it is assumed stuck).
`--reset-each-episode` restores the old always-restart behaviour.

## Watch it play (and learn) live

```
python stream.py                # resume the live run and keep learning as it plays
python stream.py --fresh        # new game from init.state with a fresh model
python stream.py --watch-only   # just play the newest checkpoint, no learning
```

One window (resizable, F for fullscreen, drawn at your screen's real
resolution) with the game and its audio, plus a dashboard: milestone progress
and where the guide is heading, badges, the team (sprite, level, types, status
and HP), the exploration heatmap for the current area, the buttons the AI is
pressing, learning progress, and pop-ups for new areas, battles, level ups and
catches. S opens settings (aspect ratio, which game's sprites to use, and
fullscreen; it can download a sprite set for you). M mutes, Q / Esc saves and
quits. Settings are kept in `settings.json`.

**Learning live.** Every 512 moves (about 2-3 minutes at normal speed) the
game pauses for a moment while the model does a PPO update on what just
happened, then carries on with the improved model. The dashboard shows the
number of updates, a small graph of reward per update, and how many moves it
has learned from. That is only a few thousand moves an hour, so on its own it
improves slowly. Run `train.py` alongside it to speed things up: whenever a
background checkpoint has trained on more moves than the live model, the live
run switches to it and keeps learning from there.

**The tile map.** The AI reads what every square on screen is straight from
the game's memory, the same way the game decides where you can walk:
walkable, wall, tall grass, water, ledge, door/warp, sign, cuttable tree and
NPC. Two things use it:

- The model sees a 9x9 grid of tile types around the player (plus how often
  it has stood on each square) as part of its observation, so it can learn
  to walk through doors, avoid walls and head for unexplored paths instead of
  working that out from pixels alone.
- Everything it has seen is kept as a map per area and saved with the run as
  `saves/live/tile_map.json` (and `checkpoints/tile_map.json` for `train.py`,
  merged from all games). Each area is stored as readable rows, one
  character per square: `.` walkable, `#` wall, `"` grass, `~` water,
  `v` ledge, `D` door/warp, `S` sign, `T` cut tree, `?` not seen yet.
  The dashboard's map card draws it in colour with the player and NPCs.

Checkpoints trained before the tile map existed still load (with
`--resume` or in `stream.py`); they just play without the tile observation.
To get a model that uses it, train from scratch.

**The game's menus.** The AI also reads what the game's UI is showing, from
memory and the screen's tile buffer: walking, a text box (and whether it is
waiting for A), the start menu, a yes/no prompt, the bag or another list, the
party menu, the battle menu (FIGHT / PKMN / ITEM / RUN), the move list, battle
text or the naming screen. The model gets this as a small "ui" observation:
which screen it is, where the menu cursor is and how many options there are,
whether the highlighted move has PP, both Pokémon's HP and how long the screen
has been up. So it no longer has to guess from pixels whether the D-pad walks
or moves a cursor. Outside battle, staying in a menu it opened itself (start
menu, bag, party, naming screen) for more than 12 moves costs a little each
move, so it learns to back out with B. The dashboard shows the current screen
next to the area name, e.g. "Battle menu: FIGHT" or "Text: press A", and the
unstick moves press B in a menu and A at a text box instead of guessing.

Checkpoints trained before this still load; they play without the "ui"
observation. To get a model that uses it, train from scratch.

If the AI goes 300 moves without finding a new tile, it tries a burst of 40
random moves (shown on screen) to get unstuck (`--stuck-after 0` turns this off).

The live run never resets. The game, exploration/milestone memory and the live
model are autosaved to `saves/live/` every 500 moves and on quit, and resumed
next time.
