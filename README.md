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

If the AI goes 300 moves without finding a new tile, it tries a burst of 40
random moves (shown on screen) to get unstuck (`--stuck-after 0` turns this off).

The live run never resets. The game, exploration/milestone memory and the live
model are autosaved to `saves/live/` every 500 moves and on quit, and resumed
next time.
