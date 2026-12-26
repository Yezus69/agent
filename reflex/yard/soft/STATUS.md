Start a game with `engine/yardgodot_soft --display-driver soft --rendering-driver dummy --audio-driver Dummy --path games ...`; `YardHost.draw(at, width, height)` answers with the seconds of processor time it took.

Build (complete: about seven minutes on twelve threads; after a change in soft/ about three, nearly all of it the link over the whole engine), then a new file and `mv` onto `engine/yardgodot_soft`:

    cd /home/yezus/agent/runs/lab/worlds/20261223/engine/godot_soft && nice -n 5 capped --max 20G ../scons_env/bin/scons platform=linuxbsd arch=x86_64 target=template_release threads=no custom_modules=/home/yezus/agent/reflex disable_path_overrides=no debug_symbols=no wayland=no libdecor=no speechd=no accesskit=no lto=full ccflags="-fprofile-use=$PWD/profile -fprofile-partial-training -Wno-missing-profile -Wno-coverage-mismatch" -j12

`profile/` (in godot_soft, not in git) holds what three lives of each of the 52 practised games were busy with over 300 decisions with pictures; it is made anew by an engine built with `-fprofile-generate` (a life ends by `_exit`, so it must call `__gcov_dump` itself, and the names of the files carry the folder of the tree). Without `lto=full` and the ccflags it builds as well, in half a minute after a change in soft/, and is some 10% slower; do that in a copy of the tree, for going from one to the other builds everything again.

The changes to the engine itself are in `engine.patch` (`git diff` in godot_soft). Mine: `core/templates/safe_refcount.h`, `modules/text_server_adv/text_server_adv.cpp`, `scene/3d/skeleton_3d.*`, `scene/3d/physics/physical_bone_simulator_3d.*`, `scene/resources/image_texture.cpp`, `scene/resources/portable_compressed_texture.*`, `servers/rendering/dummy/*`, `servers/rendering/renderer_scene_cull.*`. Not mine, they were there before: `core/math/math_funcs.cpp`, `core/math/random_pcg.*`, `core/os/time.cpp`, `drivers/unix/thread_posix.cpp`, `drivers/vulkan/rendering_context_driver_vulkan.cpp`.

Pictures against the card's: `python reflex/yard/soft/compare.py OUT --games duel,trick`.

- 18:08 first version. Works in all 61 games: right camera, ground, walls, things and skinned figures with their pictures and colours, sun, lamps, soft light, plain sky, fog, tone curve, words in the world. Not yet: HUD (2D), shadows, drawn skies, water/lava/flames (their plane is plain or white: shaders of the games' own are guessed by their first picture or colour), blob shadows are white squares, reflections. 3.5 ms at 160x120 (median of the games; 0.2 to 13).
- 18:18 the HUD: words, bars, icons, frames, smooth at any size, hardly to be told from the card's. All 61 games run. 3.4 ms at 160x120 (median of the games, worst 9.3), 5.7 at 320x240.
- 18:45 the games' own shaders run as they are (materials, glows, marks on the ground, skies, the last touch over the picture): `duel` shows the orange and the red wind-up, the red flash of a hit, sparks, shock waves, sky and colour mood as the card does. Not yet: shadows. All 61 games run. duel 2 to 4 ms at 160x120 on the busy machine, 39 to 67 MB private per life, 0.07 s of processor per new life.
- 18:56 figures no longer vanish in the look of early consoles (coarse dots); fog by depth and height is right; pictures and meshes that are met more than once lie in the shared store (`YARD_STORE` with .3 after its name: `/dev/shm/yard_store` without it is only used by the engine of 18:45 and may go when nothing runs on that one any more).
- 19:02 own memory per life of duel 25 MB at birth and 28 MB after 40 steps (was 39 and 43): pictures of the library are taken out of a game once they lie in the shared store, large blocks go back to the machine when they are freed. All 61 games run.
- 19:13 the sun throws shadows (a picture from the sun, 256 dots wide at 160x120), as sharp and in the same places as the card's; indoors the sun stays outside. duel about 2.5 ms on the busy machine; next is speed.
- 19:37 the shaders run as machine code. A whole decision of duel (12 lives at once on 6 cores of the busy machine, same lives and pads, truth equal in every number): 8.8 ms with the engine of 19:13, 7.0 ms now.
- 19:56 shader functions written out in the machine code, looks at pictures that do not count are left out, a picture with several names is looked at once, the sky is looked at on a coarser net where it is smooth, figures are drawn as finely as they are near (also those with odd bones), glows and flashes need no second pass of geometry, brush strokes as wide as on the card. duel 0.9 ms a picture on a quieter machine. A whole decision, the same 12 lives and pads side by side with the engine of 19:13: 0.66 of its time (5.1 -> 3.3 ms; truth equal in every number).
- 20:20 the shade has the card's colour and brightness now (light of the sky by the shader's own pass for it, taken whole as the card does; flat background as light; haze tinted by the sky): mean difference over all 62 games 13.5 -> 9.5, duel 12 -> 8.7, trick 8.6 -> 3.9, signal_war 53 -> 12. Shadows in duel are now as pale as on the card. Corners, triangle setup and looks at pictures sixteen at a time.
- 20:56 built with a profile of 24 fights of `duel` (the compiler then knows what is hot in the whole engine), counters no longer atomic (one thread), results nobody uses left out. Round shadows under figures in the two console styles; things made thin (the body when the camera is close, leaves in the way) are seen through; rain, snow and dust as strong as on the card. All 62 games run and were compared: mean difference 9.4, duel 7.0 over 24 seeds. A whole decision of duel, the same lives and pads side by side with the engine of 19:13, truth equal in every number: 12 lives on 6 cores 6.1 -> 3.7 ms (0.6), 120 lives at once on the full machine 11.0 -> 8.1 ms (0.74): in the crowd most of the time goes to memory that is no longer in the caches; that is next.
- 21:12 scratch memory that is new to a life is mapped sixteen pages at a time: page faults 213 -> 37 a decision with 96 lives. A whole decision of duel, engine of 19:13 against this one, side by side on 12 threads of 6 cores, truth equal in every number: 12 lives of each 6.2 -> 3.4 ms, 64 lives 6.8 -> 3.7 ms, 120 lives 6.8 -> 3.8 ms (0.55). Of what is left in the crowd the picture is half (colouring 0.9 ms, HUD and last touch 0.45, rain and glows 0.3, the sun's picture 0.3, sky 0.25, triangles 0.25). On 6 threads while the machine was fullest (load 170) it was only 0.65. Lives copied from the middle of another life still map the scratch memory page by page.
- `Yards(..., warm=8)` instead of 1 would make a new life 10 to 20 ms of processor and 3 MB cheaper (more looks are ready before the copies are made). The number of lives in the truth (column 94) then counts from 9 instead of 2; all other columns and the pictures were the same over 48 lives of 60 steps.
- 22:18 less memory. **The shared store was full**: `/dev/shm/yard_store.3` holds 22 GB in 131,055 of 131,072 places, a third of it old states of letter pictures; since then nothing new was shared and every life made its things twice. This engine opens a new one, `/dev/shm/yard_store.4`, that takes at most 8 GB, never letters, and the rarer a thing is the less likely the fuller it is. **`/dev/shm/yard_store.3` can be deleted as soon as no game of an older engine runs: 22 GB.** Own memory of a life over the 52 practised games (seeds never met before): 50.8 MB after 300 steps -> 33 after 205 (35 after 300, see the table below). How: memory of its own allocator (what a life throws away of its sleeper's stays untouched, `heap.cpp`), letters one byte a dot in smaller pictures, pictures made by scripts lie in the store when others make them too, meshes of one life pressed together after its first picture, no lists of what lies in whose light. Truth equal in every number in all 52 games against the engine of 21:12 (3 lives, 60 steps), also for lives copied from the middle of another; pictures the same; a new life 10% cheaper.
- 22:54 what lies behind something else is no longer worked on: a thing, and each patch of it, is asked first whether its box can show in front of what is there already (near things go first), in the picture and in the shadow picture. Same pictures to the last bit in 51 of the 52 practised games (in `cat_and_giant` more fits into the picture than before), truth equal in every number in all 52. Low_tide 0.59 of the time a decision, clock_tower and wide_ashes 0.73, horse_and_tower 0.78, duel 0.84 (3 lives, side by side).
- 02:24 (26 Dec) faster over all 52 practised games. A whole decision with a picture on average, 12 lives of each game on 6 cores, after 200 steps, the engines in turns on the same lives and pads at a load of about 100: 22:16 engine 6.09 ms, 22:54 engine 5.55, this one **4.47** (1.87 of it the game itself). The engine of 21:12, in a second run: 6.77 against 4.62. (How full the machine is counts as much: with empty stores at the fullest hour the 22:54 engine took 8.1 in such a test.) How: far things have up to six coarser forms, made when first asked for and kept in the store; things of one look are coloured together; small triangles, runs of dots and shadows sixteen at a time; words and frames of the HUD kept as stamps; bones are only turned into skins when a picture is made; the whole engine optimised across files with a profile of all 52 games. Truth equal in every number in all 52 games against the 22:54 engine (3 lives, 60 steps) and for lives copied from the middle of another.
  Picture faults repaired that the engines of 22:16 and 22:54 have: the see-through flash over a hit figure was solid white or red; ground that reaches behind the eye showed wrong wedges of light and shadow, and two-sided sheets close to the eye were lit from the wrong side; figures far from the world's origin were drawn with much too few corners (from 19:56 on). Mean difference to the card over 63 games 9.4 -> 8.7 (deep_blue 21.5 -> 8.3, cat_and_giant 29.1 -> 15.4, errand_town 16.7 -> 11.3).
  It opens its own store, `/dev/shm/yard_store.5` (8 GB at most). **`/dev/shm/yard_store.4` can be deleted as soon as no game of the engines of 22:16 and 22:54 runs.** With an empty store the first lives of a game cost more, until the coarser forms are made.
- 03:37 the coarser forms of the meshes that a life makes for itself (the islands of low_tide, snow_peak) are made with its first picture. The engine of 02:24 made them in the middle of play, up to 0.5 s inside one decision.
- 04:43 nearer to the card: every lamp that touches a thing counts (it was the first twelve), HUD boards with shadows are solid, people between camera and hero stay to be seen, bursts are soft puffs instead of bright squares, ink lines of the style "cel", lamps that are only for some things, the sea of last_one, shadows inside houses. Truth, memory and cost as before.
- 07:16 a moment may sleep and be taken up again, and a life may go on unseen and be looked at later: the picture is then that of a life that was looked at all the time but for a few dots, nearly always by 2 of 255 at most (`ours.py` needs it).
- 08:27 it says where a named thing is to be seen: how many dots it has and in which of the 15 x 20 fields, what is hidden left out (`YardHost.seek`, `YardHost.found`). It costs microseconds, for the picture is there already.
- 09:22 the engine that runs now.
- Not working: glow, light scattered in mist, gloss and glints on water and wet ground, shadows of lamps, ambient occlusion, creases inside ink lines, particles, noise made with a sine; cobwebs are thinner, rain at 160x120 is dotted, edges far away are harder than on the card, a thin wall in hundred_doors lets lines through, strange_kitchen has sun on some stairs near the camera that lie in shade.

## Own memory of a life, the ten worst of the 52 practised games

MB after 300 steps, mean of 4 lives; before: engine of 21:12; after: 02:24. Mean of all 52: 50.8 -> 35.0.

| game | before | after |
|---|---|---|
| low_tide | 144 | 82 |
| iron_ring | 108 | 68 |
| orders_up | 84 | 40 |
| nine_doors | 84 | 64 |
| hundred_doors | 84 | 46 |
| cat_and_giant | 74 | 49 |
| say_and_do | 73 | 39 |
| last_street | 71 | 45 |
| moss_wardens | 69 | 37 |
| toy_planets | 69 | 63 |

The ten worst now: low_tide 82, iron_ring 68, nine_doors 64, toy_planets 63, last_one 60, night_house 57, wide_ashes 57, tidy_up 55, seven_echoes 51, cat_and_giant 49.

What it went into: pages of the sleeper that a life threw away and filled with something else (now they stay untouched), letters in four bytes a dot in half-empty pictures (9 MB), pictures made by scripts in every life again, meshes kept as numbers and as drawn, lists of what lies in whose light (17 MB in clock_tower). What is left: what the game's own scripts make anew in every life; in low_tide the islands, 49 MB as numbers and 32 as drawn.

## A whole decision with a picture, the ten dearest of the 52 practised games

ms of processor, 12 lives on 6 cores after 200 steps, load about 100. Alone: the same decision without a picture. The shares are samples of where the processor was; figures: animation, bones and places of nodes.

| game | 22:16 | 02:24 | alone | drawing | scripts | figures | physics | what is dear in the picture |
|---|---|---|---|---|---|---|---|---|
| iron_ring | 13.9 | 12.8 | 6.4 | 21% | 26% | 35% | 6% | not the drawing (3.4 ms): its many figures, whose animation, bones and HUD are only worked on when somebody looks (3 ms) |
| wreck_island | 11.6 | 10.2 | 3.2 | 49% | 23% | 9% | 8% | grass and leaves cut out of sheets: five times as many dots coloured as the picture has (1.6 ms), the sun's picture (1.4), a blur over the whole picture |
| storm_island | 10.7 | 9.2 | 5.4 | 24% | 36% | 18% | 5% | two sheets of water over each other (0.8 ms); the HUD script draws anew every time (7% of all) |
| horse_and_tower | 11.4 | 8.5 | 2.8 | 45% | 28% | 16% | 1% | 1600 tufts of grass: their triangles 1.6 ms, asking each whether it shows 0.4 |
| sky_garden | 9.1 | 8.1 | 2.1 | 40% | 31% | 5% | 5% | triangles of islands and plants 1.1 ms, colour 1.2, sun's picture 0.5 |
| last_one | 14.3 | 7.5 | 3.3 | 40% | 28% | 13% | 5% | a wood of small trees: triangles 0.9 ms, sun's picture 0.8, cut-out leaves 0.7, asking each whether it shows 0.4; HUD script 9% of all |
| frost_sled | 9.4 | 7.3 | 3.1 | 33% | 29% | 15% | 9% | colouring snow and sky with the game's own shaders 1.4 ms, a glass sheet of 5200 triangles 0.3, cut-out trees 0.2 |
| sea_of_sails | 8.9 | 7.3 | 4.0 | 28% | 36% | 15% | 4% | the sea: its colour 0.7 ms, a glass sheet of water 0.5, the ships in the sun's picture 0.7 |
| snow_peak | 9.9 | 6.2 | 1.6 | 61% | 23% | 6% | 1% | meshes of 1000 to 7000 triangles near the eye 1.7 ms, snow 1.3, pines in the sun's picture 0.9 |
| deep_blue | 6.0 | 6.1 | 2.4 | 37% | 32% | 14% | 3% | triangles of reefs and weed 0.8 ms, colour 0.7, sun's picture 0.7, water as glass 0.3 |

What would come next: cut-out things asked for their holes before they are coloured (wreck_island perhaps a tenth, last_one a twentieth, others less); the HUD scripts of the games, which draw everything anew for every picture (3 to 9% in the dear games); figures that are not in the picture need no animation, where no script asks for their bones.

## All games

Difference to the card: mean over every dot and colour, of 255, three moments of a life at 160x120. ms: a picture alone, median of the first 90 steps with an empty store at 160x120 / 320x240 / 640x480 on the busy machine. MB: own memory of a life after 300 steps. s: processor time of a new life. decision: ms as above (practised games only).

| game | difference | ms a picture | MB | s | decision |
|---|---|---|---|---|---|
| ashen_keep | 11.2 | 1.73 / 4.56 / 14.97 | 30 | 0.12 |  |
| beast_valley | 7.5 | 3.85 / 9.10 / 24.38 | 25 | 0.14 | 5.0 |
| bell_harbour | 7.2 | 1.40 / 3.94 / 11.67 | 47 | 0.33 | 4.5 |
| big_ones | 8.5 | 1.54 / 3.85 / 10.49 | 17 | 0.10 | 2.9 |
| bring_it | 7.0 | 1.08 / 3.73 / 12.12 | 26 | 0.23 | 3.5 |
| cat_and_giant | 15.4 | 10.72 / 17.80 / 35.75 | 49 | 0.27 | 5.4 |
| clock_tower | 11.4 | 1.51 / 3.31 / 8.78 | 38 | 0.14 | 4.4 |
| cup_of_dust | 3.3 | 1.12 / 2.53 / 7.32 | 21 | 0.08 | 3.4 |
| deep_blue | 8.3 | 2.80 / 7.00 / 18.67 | 34 | 0.22 | 6.1 |
| drowned_keys | 26.1 | 2.36 / 6.14 / 18.86 | 26 | 0.17 |  |
| duel | 8.7 | 0.82 / 2.64 / 9.25 | 15 | 0.05 | 2.2 |
| ember_mine | 13.5 | 1.02 / 2.75 / 8.69 | 15 | 0.12 | 1.4 |
| errand_town | 11.3 | 2.02 / 5.62 / 17.27 | 57 | 0.38 |  |
| find_it | 8.0 | 2.04 / 5.15 / 12.47 | 20 | 0.16 | 3.2 |
| first | 2.2 | 0.21 / 0.69 / 2.39 | 5 | 0.01 | 0.3 |
| five_bridges | 6.7 | 2.20 / 4.77 / 11.19 | 14 | 0.20 | 2.9 |
| frost_sled | 4.1 | 2.64 / 9.03 / 45.47 | 35 | 0.36 | 7.3 |
| giant_tamer | 10.7 | 2.70 / 5.90 / 12.49 | 19 | 0.25 | 2.4 |
| glass_ball | 6.2 | 1.56 / 3.47 / 8.56 | 17 | 0.16 | 3.5 |
| goal_yard | 8.8 | 2.07 / 7.77 / 44.34 | 36 | 0.14 | 5.9 |
| grand_workshop | 6.8 | 1.27 / 3.12 / 9.05 | 20 | 0.49 |  |
| horse_and_tower | 6.6 | 3.49 / 7.79 / 18.19 | 33 | 0.30 | 8.5 |
| hundred_doors | 3.5 | 1.26 / 3.59 / 12.65 | 46 | 0.52 | 4.7 |
| iron_ring | 7.6 | 3.05 / 7.04 / 20.21 | 68 | 0.40 | 12.8 |
| jump_show | 6.1 | 1.36 / 3.72 / 10.19 | 14 | 0.05 | 2.2 |
| lantern_house | 11.1 | 1.00 / 2.78 / 9.83 | 30 | 0.08 | 5.2 |
| last_one | 10.1 | 3.91 / 8.14 / 19.37 | 60 | 0.27 | 7.5 |
| last_street | 5.3 | 4.05 / 8.86 / 20.84 | 45 | 0.14 | 4.0 |
| leaps | 5.7 | 1.13 / 3.18 / 9.70 | 61 | 0.58 |  |
| low_tide | 7.5 | 4.20 / 7.88 / 18.47 | 82 | 1.11 | 5.5 |
| many_bodies | 4.7 | 1.74 / 4.40 / 11.43 | 13 | 0.12 | 3.2 |
| moss_wardens | 5.5 | 4.24 / 12.06 / 57.18 | 37 | 0.25 | 5.4 |
| new_house | 6.2 | 1.91 / 4.75 / 11.65 | 28 | 0.21 | 2.4 |
| night_house | 16.8 | 3.65 / 8.80 / 22.37 | 57 | 0.32 | 4.0 |
| night_porter | 11.3 | 1.82 / 4.12 / 13.25 | 26 | 0.24 | 2.6 |
| nine_doors | 13.7 | 1.37 / 4.20 / 13.87 | 64 | 0.40 | 4.2 |
| orders_up | 8.8 | 1.94 / 5.60 / 18.70 | 40 | 0.25 | 3.6 |
| pocket_kingdom | 2.9 | 0.46 / 1.13 / 3.99 | 28 | 0.12 | 3.0 |
| rail_run | 7.6 | 1.84 / 4.24 / 10.75 | 33 | 0.37 | 3.3 |
| red_ridge | 10.4 | 2.55 / 6.14 / 15.66 | 32 | 0.30 |  |
| ring_of_beasts | 5.4 | 2.75 / 6.65 / 18.36 | 16 | 0.12 |  |
| runaway_park | 6.2 | 2.02 / 4.64 / 11.09 | 36 | 0.36 | 2.8 |
| say_and_do | 5.6 | 2.93 / 8.42 / 45.51 | 39 | 0.39 | 5.0 |
| sea_of_sails | 7.8 | 2.79 / 6.48 / 18.20 | 40 | 0.14 | 7.3 |
| seven_echoes | 12.0 | 0.67 / 1.98 / 5.98 | 51 | 0.10 | 2.4 |
| signal_war | 11.5 | 1.88 / 4.60 / 11.43 | 24 | 0.22 | 5.4 |
| silent_shrines | 14.4 | 3.61 / 8.32 / 22.75 | 30 | 0.62 | 4.2 |
| sky_garden | 6.8 | 2.43 / 6.71 / 21.35 | 31 | 0.36 | 8.1 |
| sky_riders | 6.0 | 2.03 / 5.55 / 15.41 | 43 | 0.29 | 3.7 |
| small_deeds | 6.2 | 2.42 / 4.86 / 10.37 | 22 | 0.13 | 3.4 |
| snow_peak | 6.7 | 2.85 / 7.19 / 17.32 | 42 | 0.47 | 6.2 |
| star_isles | 6.0 | 3.22 / 7.45 / 18.69 | 20 | 0.18 |  |
| star_observatory | 4.6 | 1.20 / 3.33 / 9.33 | 44 | 0.17 | 2.6 |
| storm_island | 15.3 | 3.76 / 7.54 / 23.70 | 41 | 0.26 | 9.2 |
| strange_kitchen | 14.5 | 3.12 / 6.90 / 16.50 | 39 | 0.45 |  |
| sunken_crypts | 18.6 | 2.36 / 5.73 / 16.49 | 48 | 0.71 |  |
| tidy_up | 12.7 | 2.64 / 7.27 / 24.26 | 55 | 0.33 | 3.4 |
| toy_planets | 10.9 | 2.35 / 4.98 / 13.17 | 63 | 0.96 | 2.8 |
| trick | 3.9 | 0.61 / 1.91 / 6.53 | 15 | 0.05 | 1.9 |
| vault_job | 8.0 | 2.60 / 6.70 / 17.98 | 53 | 0.89 |  |
| wide_ashes | 9.6 | 3.49 / 8.23 / 20.54 | 57 | 0.55 | 5.1 |
| wobble_isles | 5.9 | 1.22 / 2.72 / 7.76 | 11 | 0.04 | 2.0 |
| wreck_island | 8.6 | 3.37 / 8.10 / 23.02 | 37 | 0.18 | 10.2 |
| mean of 63 | 8.7 | 2.07 / 5.55 / 14.97 | 35 | 0.29 | 4.5 |
