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

**What moves do.** In battle the AI reads its Pokémon's four moves and PP
and the foe's types from memory, and looks each move up in the game's own
move table and type chart (in the ROM). For every move it sees: does it deal
damage or is it a status move, its power, whether it is super effective /
not very effective / has no effect on this foe, same-type bonus, PP left,
accuracy, what a status move does (lowers a foe stat, raises its own, puts
the foe to sleep / poisons / paralyses / confuses it) and which move is the
best damaging one right now. The move under the cursor gets its own copy, so
it can see what pressing A will do. Dealing damage is rewarded (by how much
of the foe's HP bar it takes), so damaging, effective moves pay off and
Tail-Whip-forever doesn't. The dashboard shows the highlighted move, e.g.
"Water Gun · 40 pow · super".

**The world map.** The AI knows which area it is in (town, route, building,
cave/forest, gym) and how areas connect. Every map's header in memory says
which areas join its north/south/west/east edges and where its doors and
stairs lead; these links are remembered for the whole run (saved as
`saves/live/world_map.json`). The game's Town Map positions (in the ROM) say
roughly where every area is, even unvisited ones. From that it plans a route
to the area the guide is heading for: through areas it already knows, and
toward the target's direction where it hasn't been yet. Inside an area, a
path search over the tile map gives the steps to the exit to take next and
which way to step first; the model sees all of this as a small "world"
observation. Getting closer to that exit, and crossing into an area that is
closer to the target, is rewarded, and going the other way costs the same,
so running in circles earns nothing. The dashboard shows the next area, e.g.
"Heading for Viridian City (north)". The guide now also covers the parcel
errand: Viridian Mart for Oak's Parcel, back to Oak's Lab, then north.

**Autopilot: walking is planned from the map.** Whenever the bot is free
to walk on an area whose links are known, the env walks for it, using the
tile map it has built:

* *Route:* toward the exit that leads to the guide's target, along the
  shortest path on the tile map (dashboard: AUTOPILOT). Squares not seen
  yet are assumed walkable; they come into view as it walks, and the path
  is re-planned around anything that turns out to be a wall.
* *Explore:* if no known exit leads toward the target, it walks to the
  nearest edge of what it has seen (a seen square next to unseen ones),
  leaning toward the target's direction on the Town Map
  (dashboard: EXPLORING).

Every door, ladder and warp it uses is remembered with where it leads and
which square it lands on (saves/live/world_map.json), so the planner knows
that Mt. Moon's ladders come out in different, separate parts of the next
floor and picks the one that leads on. To go through a door it is standing
on, it pushes against the wall next to it (how the game triggers doors and
mats), trying each side in turn. Outside battle it also reads through text
boxes (B), closes menus the AI opened, and answers yes/no prompts (yes to
the nurse, no to trades and purchases).

Battles, the naming screen and the goal area itself are left to the AI. If a
step keeps bumping into something (an NPC, a locked door), that square is
treated as blocked for a while and the AI gets control back. The route
planner only uses exits that can be walked to from where the bot entered
an area (Route 2's north edge can't be reached from its south half; the way
is through Viridian Forest), and never guesses that an unvisited house,
shop or gym leads anywhere unless it is the target (only gates, caves,
Viridian Forest and the Underground Paths are walked through). Cut trees
and water are never part of a path unless a party Pokémon knows Cut / Surf
and the badge that allows it outside battle has been earned. Every square
seen for the first time pays a little (0.004, up to 0.04 a move).

**Buildings: visit, talk, remember.** Every unvisited building door the
bot comes across (houses, shops, Pokémon Centers, gyms; not locked ones)
is walked into before carrying on (dashboard: VISITING). Inside, it walks
up to everyone (and every item ball) it hasn't talked to yet, faces them
and presses A, across counters too (TALKING); the text and menus that
follow are the AI's to handle. In the area the guide is heading for (Oak's
Lab with the parcel...) it talks to everyone again on each visit. What
each building is for is remembered in world_map.json ("service": heal /
shop / gym, plus who it has talked to). A door that turns out to be locked
(Viridian Gym) is skipped for a long while.

**Healing.** When the team is below 35% of its total HP, the bot heads for
the nearest Pokémon Center it knows and talks to the nurse (HEALING),
until the team is back above 95%.

**Type matchups.** The battle observation already gives every move's
effectiveness against the foe's types. Choosing a super-effective move now
pays 0.05; choosing a not-very-effective one (-0.02) or one with no effect
(-0.05) costs, when a better damaging move with PP was available.

**Evolutions are never cancelled.** While a Pokémon is evolving (the game's
EvolveMon routine, hooked in the emulator) a press of B is turned into A
and costs 0.02, since holding B is what stops an evolution.

**No walking into known walls.** If the AI picks a direction into a square
the tile log already knows is a wall (or water / a cut tree it can't pass
yet), the env presses a direction that can move instead (the route's next
step if possible) and charges 0.003, so the policy learns not to pick it.
Signs and NPCs are left alone.

**Dead ends.** Inside an area, any section that hangs off the rest by a
single square and holds nothing new (no exit to another area worth going to,
no unseen square) is marked a dead end, recomputed as the area is explored
(articulation points of the walkable squares, seen from the player).
Stepping into one, or through the door of an explored building that leads
nowhere new (houses; Pokémon Centers never count), is swapped like a wall
move, and walking into such a building costs 0.5 once.

**Empty moves.** In the FIGHT list, pressing A on a move with 0 PP moves the
cursor toward the nearest move that still has PP instead (and costs a
little). With no PP anywhere the game uses Struggle by itself.

**Rewards that caused loops (fixed).** The entropy bonus was 0.15, which kept
the policy almost random (entropy 1.89 of a possible 1.95 after 30M steps);
it is now 0.02. Standing on a familiar square no longer pays (exploration
pays only for stepping somewhere, less each visit), the +0.02 per move in
battle is gone (it paid more to drag battles out than to win them), and
whiting out costs 2 once.

**Dashboard extras.** Each team member has an XP bar (progress to the next
level, using that species' growth rate from the ROM). Settings (S) has a
volume slider and dropdowns for the aspect ratio and sprite set.

Models trained before move knowledge and the world map still load but play
without them. To get a model that uses them, train from scratch.

If the AI goes 300 moves without finding a new tile, it tries a burst of 40
random moves (shown on screen) to get unstuck (`--stuck-after 0` turns this off).

The live run never resets. The game, exploration/milestone memory and the live
model are autosaved to `saves/live/` every 500 moves and on quit, and resumed
next time.
