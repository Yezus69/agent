# How to build a practice game

One agent, a single brain, will learn to play video games by playing the ones written here. It sees only the picture and holds only a gamepad. Later it is put cold into real games it has never seen (3D platformers, sword-and-boss games, battle royales, adventures) and one day into a robot in a stranger's kitchen. So the games here must be **real games**: a purpose, a long way to it, things that can kill you, places that look like places. If a ten-year-old would not want to finish it, it is not good enough.

## What an eight-year-old brings, and what every game here must therefore ask for
1. **Which one is me?** Tries the stick and every button in the first seconds and sees what answers.
2. **The world is solid and stays there.** Floors, edges, heights, what is behind the wall; a thing that went out of sight still exists and may come back round the other side.
3. **Can I get up there?** Knows its own speed, jump and reach; turns the camera to see before it leaps.
4. **What is that for?** A door opens, a key fits a lock, a lever does something, a crack breaks, a ladder is climbed, shiny things are good, spikes, fire and angry things hurt.
5. **What do I want?** Reads it off the screen, a sign, a character, the counter in the corner. Breaks it up: the star is behind the gate, the gate needs three gems, one is in the tower.
6. **It is trying to hurt me.** Watches the wind-up, gets out of the way, strikes in the gap, runs when nearly dead, comes back when healed.
7. **I died. Again.** Remembers what killed it, does something else. Learns a boss by losing to it.
8. **Where was that locked door?** Keeps a map in its head: where I have been, what I have not tried, what I must come back to.
9. **Moving things.** Times a jump onto a platform, leads a shot, dodges, catches, throws.
10. **Others.** Some help, some follow, some hunt you, some want the same thing first.

Name in `skills` the numbers a game really asks for. Every game needs at least seven of the ten.

## A full game means
- **A goal several steps away** that takes a good player 4 to 12 minutes: at least three stages that build on each other, and at least one thing found early that is needed later somewhere else (so one has to remember and go back). Tell the player the goal on the screen the way real games do.
- **Danger that kills.** Health, foes or hazards that take it, a real death (back to a checkpoint, or lives and a game over). Foes notice, chase, lose track, search, hit with a visible wind-up. Most games end with a boss or a rival with several attacks and a second phase.
- **A world that goes on when nobody looks.** Foes patrol and hunt behind walls, platforms keep their time, what was dropped lies where it was dropped, opened doors stay open.
- **Continuous control.** How far the stick is pushed matters (creep, walk, run), bodies have weight and take time to turn, the right stick turns the view.
- **Real depth in three dimensions.** Floors above floors, balconies behind railings, stairs that turn, bridges, towers, caves, ledges only seen from above. The straight line is often not the way.
- **A new place every time.** `build(r)` lays out the plan itself from `r`: rooms, routes, where the key is, how many foes, the time of day, the materials, the colours. Two builds must be two different places of the same game. Never one fixed map with details moved.
- **Easy to hard.** `Yard.hard` runs from 0 (a small child wins it: short, few and slow foes) to 1 (hard for a good player). Use it everywhere.
- **Fair.** Everything that matters can be found out by looking around, listening to nobody. No invisible rules.

## What real games are made of (this is counted)
The agent will meet star-hunting 3D platformers, dungeon adventures, heavy sword games, battle royales, and in the end a real kitchen. Your game must feel like them in the hand, not only in the picture.
- **Physics you can feel.** Bodies have momentum: speed builds up and dies away, turning round at full speed skids, steep ground slides, a run-up jumps farther. Loose things are really loose (`RigidBody3D`, joints; Jolt does it well): crates tip and stack, barrels roll downhill, ropes swing, doors turn on hinges, a struck foe is thrown back, a dropped plate breaks, heavy things need a long push. No sliding along by tween where a body should move. At least three loose things must really get moved in most runs.
- **Pieces of play.** `yard/play.json` lists about a hundred of them in seven families (the body, the fight, things with weight, ways and riddles, others, the plan, the hands). Each time one really happens in your game call `Yard.did("wall kick")` (the exact name from the list; the kit does it for what it does itself, look whether it does). **At least 12 different ones out of at least 4 families must happen while the teacher plays**, and they must matter: a wall kick that is never needed teaches nothing.
- **An objective that takes a plan.** Say on the screen within the first seconds what is wanted in the end, and always what is wanted now. At least four real steps (`Yard.gain`) that build on each other, at least one that makes the player come back to a place seen before with something found elsewhere (`Yard.did("come back with it")`), and at least one real choice of order or way.
- **The skills of a morning in a strange kitchen, in every game.** Making breakfast in a home one has never seen means: look for things in closed places, know them by sight, take and set down exactly, open and close, pour, turn, heat for the right time, keep the order of the steps, do one thing while another cooks, tidy up. Put at least two of these into your game in its own dress: brew a potion, load a cannon, mend a machine, lay and light a fire, set the table for a feast, sort letters into the right boxes.

## How it must look
Like a real game by a good studio, at 640 x 480. Light it properly: a sun or lamps with shadows, a sky, fog where it helps, ambient light, contrast between places. Use the library (`Lib`) for people, creatures, buildings, plants, furniture and surfaces; they are animated and textured. **No naked boxes, balls and capsules as things, no plain single-colour ground or walls**, nothing floating, nothing standing inside something else, true sizes (a person is about 1.7 m, a door 2.1 m). Creatures walk, attack, get hit and die with their animations. Hits flash, things picked up sparkle, the player can tell what happened. Keep one art style within a life; different lives may use different styles, times of day and palettes. Text and bars must be readable at 320 x 240.

## The files
Your game lives in `play/<name>/`, main script `play/<name>/game.gd`, as many further scripts and shaders beside it as you like (`preload("res://play/<name>/...")`, no `class_name`). Godot 4.8, GDScript, Jolt physics at 60 steps a second, metres, y up, things face -z.
```gdscript
extends "res://yard/game.gd"

func about() -> Dictionary:
	return {
		"title": "...",
		"manual": "What the booklet in the box would say to a child: what this game is, what you want, what each button does, what hurts.",
		"buttons": {"a": "jump", "b": "swing the sword", "zl": "raise the shield"},  # only the used ones
		"steer": "camera",   # the stick moves the body relative to the view; "tank": x turns the body, y drives it (cars, boats)
		"skills": [1, 2, 3, 4, 5, 6, 7, 9],
		"minutes": 8,
	}

func build(r: RandomNumberGenerator) -> void:   # lay out a new place, set Yard.me, Yard.tall, register things, spots and roads
func wants() -> Array:                          # what somebody who knows this game would go for right now, best first
```

### The gamepad (Godot's own `Input`)
Sticks: `Input.get_vector("left", "right", "forward", "back")` and `Input.get_vector("look_left", "look_right", "look_up", "look_down")`; pushing the right stick right turns the view right, up looks up. Buttons: `a b x y l r zl zr start select d_up d_down d_left d_right` with `Input.is_action_pressed("a")`, `is_action_just_pressed`, `is_action_just_released`. Usual meanings: `a` jump or confirm, `b` strike or cancel, `x` use, pick up, talk, `y` second weapon or item, `zl` crouch, block or aim, `zr` heavy strike or shoot, `l` lock on, `r` dodge or run. Use them unless your game has a reason not to.

### The harness (`Yard`, always there)
- `Yard.me = body`: the body the player steers (origin at its feet, set it again when that changes, for example in a car); `Yard.tall`.
- `Yard.gain(share, "got the red key")` for a real step toward the end. **All gains of a won game add up to 1.** Give them for the steps that matter, not for walking. Never give the same one twice.
- `Yard.treat("coin")` for small good things that are not needed.
- `Yard.hurt(share_of_full_health, "bitten by the wolf")`, `Yard.heal(share)`; `Yard.health` is the truth, show it on the screen. When it reaches 0 the game calls `Yard.died("why")` (health is full again after that) and puts the player back, or ends.
- `Yard.over(true)` when the game is won, `Yard.over(false)` when it is lost for good (for example after the third death).
- `Yard.did("parry")` whenever a piece of play from `yard/play.json` has really happened.
- Falling out of the world must be a death of your own (a kill height below everything); when the harness has to end it for you, the check fails.
- `Yard.thing(node, "wolf", {"hurts": true, "size": Vector3(1, 1, 2)})` for everything that matters: foes, keys, doors, chests, levers, friends, goals. Flags `good`, `hurts`, `use`. Its origin is at its underside.
- `Yard.spot("tower top", position, radius)` and `Yard.road("tower foot", "tower top", "climb", func(): return gate_open)`: places one can stand and the ways between them (walk jump climb ride swim drop door), so that the teacher finds its way. Put spots at doors, stair heads and feet, bends, platforms, no more than about 12 m or one jump apart. Each piece of road must be walkable almost straight. A road that is shut returns false.
- `Yard.r` for chance while playing (or `randf()`); `Yard.hard`.
- Arrows, compasses and maps that show where the goal is: draw them only while `not Yard.feel.get("bare", false)` (the kit's `hud.mark`, `map` and `compass` do that by themselves). In half of the practice lives they stay away: many real games have none, one finds the way by looking, reading and remembering. So what is wanted must also be plain from the text on the screen and from the place itself.

### wants()
Each want: `{"what": "red key", "verb": "take", "at": node_or_position, "radius": 0.8}`. The first one counts. `what` must be a name that stays the same while the want is the same.
- `"far": func(): return metres` when closeness alone does not say how much is left. It must fall smoothly as one gets nearer to done, and it should hold everything still to do for this want. A foe with three hearts: `distance to striking range + 4.0 * hearts`. Bring the box to the plate: `distance to the box + distance box to plate` until it is held, then `distance box to plate`.
- `"press": "a"` when only a button is wanted (close a text, start the game).
- `"hidden": true` when the player cannot know yet where it is: the teacher then searches the spots it has not been to, until the thing has been in sight once.
- When health is low and a foe is near, wanting to get away or to heal first is a perfectly good want.
Do not jump back and forth between two wants: keep the one chosen until it is done or clearly worse.

### Rules that keep two runs the same (the teacher tries moves in copies of the running game)
Everything that decides anything happens in `_physics_process`, timed by counting `delta`; looks (particles, camera shake, bobbing) may use `_process`. Hits are decided by timers, distances and shapes, not by animation callbacks, `VisibleOnScreenNotifier3D` or anything read back from the picture. No threads, files, network, `OS`, `HTTPRequest`, `ResourceLoader.load_threaded_*`. `randomize()` and clocks are harmless here (the engine makes them repeatable).
The engine here is a fast one and says nothing about a value of the wrong type or a missing key: the variable silently becomes null and the script goes on. Lay out a dozen lives of your game once with `bin/yardgodot_debug` (same options as `bin/yardgodot`), which tells you.
The game must be light: at most 0.35 ms per physics step without pictures (keep scripts of far-away creatures cheap, use one body per creature, simple collision shapes for props), under 250 MB, and built within 4 seconds.

## The library (`Lib`, always there)
```gdscript
Lib.find("chest", "toon") -> Array            # entries that carry all these words; style: "toon", "painted", "real", "retro" or "" for any
Lib.pick("chest", r, "toon") -> Dictionary    # one of them by chance ({} if there is none)
Lib.make(entry_or_words, tall) -> Node3D      # ready to use: metres, origin at the middle of its underside, facing -z; tall > 0 scales it to that height
Lib.solid(node, "box" | "hull" | "mesh") -> StaticBody3D   # puts the node into a solid body and returns that
Lib.play(node, "run", blend, speed)           # animations by plain names: idle walk run sprint sneak jump fall land roll hit die attack1 attack2 attack3 heavy block cast shoot aim pick throw carry climb swim sit wave cheer sleep eat fly
Lib.has(node, "roll") -> bool
Lib.surface("mossy stone wall", r, metres) -> StandardMaterial3D   # a real surface; one repeat covers that many metres
Lib.sky("sunset clouds", r) -> Sky
Lib.font("pixel", r) -> Font     Lib.icon("heart") -> Texture2D
```
`lib/catalog.json` lists everything, `lib/sheets/<kind>.jpg` shows it: **look at the sheets before you choose**.

## The kit (`res://kit/`)
Tested building blocks, each described at the top of its file: `hero.gd` (a player's body with many moves), `cam.gd` (cameras), `foe.gd` and `boss.gd`, `place.gd` (ground, walls, stairs, towers, caves, water), `items.gd` (doors, keys, chests, levers, platforms, ladders, portals, things to carry), `hud.gd`, `look.gd` (sky, light, weather, styles). Use them, change them through their settings, extend them, or write your own where your game wants another feel. Games that all feel alike teach little.

## Check it
`python -m yard.check <name>` (from the folder above `games/`) plays it without pictures with the teacher on several layouts, easy and hard, and with random buttons; compares two runs; measures speed; draws pictures. It says what is wrong. **Look at every picture it makes with a critical eye.** A game is finished when the teacher wins most easy layouts and some hard ones, random buttons never win, there are no script errors, and a stranger looking at the pictures would take it for a real game.
