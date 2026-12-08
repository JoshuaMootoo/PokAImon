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

## Watch live

```
python stream.py                # resumes the saved live run, hot-loads the newest checkpoint
python stream.py --fresh        # start a new live run from init.state
python stream.py --model checkpoints/final_model.zip --speed 2 --mute
```

One window (resizable, F for fullscreen, drawn at your screen's real resolution) with the game at 4x and its
audio, plus a dashboard: milestone progress and where the guide is heading,
badges, the team (Red/Blue sprite, level, types, status and HP), the exploration heatmap for the current area, the
buttons the AI is pressing, and pop-ups for new areas, battles, level ups and
catches. S opens settings (aspect ratio, which game's sprites to use, and
fullscreen; it can download a sprite set for you). M mutes, Q / Esc saves and
quits. Settings are kept in `settings.json`.

The live run never resets. It autosaves to `saves/live/` every 500 actions and
on quit, and resumes from there next time. The previous save is kept as `*.bak`.

Run `train.py` and `stream.py` side by side to watch the agent improve without
the game restarting.
