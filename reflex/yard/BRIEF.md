# Draw our practice games on the processor, a thousand times faster than we need to look at them

## Why
One network is to learn from the pictures of 60 of our own Godot games at once. Without pictures these games run at 300,000 decisions a second on
this machine; with pictures practice only ever reached 290, because every game was drawn by Vulkan in its own process. For Super Mario 64 the same wall
fell today: a small AVX-512 rasteriser on the processor draws 150,000 pictures of 160x120 a second here. Do the same for the Godot games.
The speed of everything that follows hangs on this renderer, and what the network can learn hangs on its pictures being true.

## What to build
A software renderer inside our Godot 4.8 build, running without any graphics card or window:

    YardHost.draw(at: int, width: int, height: int)      # GDScript; also callable from C++

writes the present view of the running game (3D world of the root viewport's current Camera3D, then the 2D canvas: HUD, text, bars) as RGB8, rows from the
top, into the shared block at byte `at` (`mem + at`, see `yard_host.cpp`). It is called once per decision (every 6 physics ticks) and only then may anything
be drawn.

- **Fast.** Goal: at 160x120 at most 1.0 ms of one processor thread per picture as the median over the 60 games, at most 2.5 ms in the worst. Measure
  user CPU time of the process (`CLOCK_THREAD_CPUTIME_ID`), not the wall clock: the machine is busy with another job.
- **True.** Same camera, same shapes, same things in the same places and colours as Vulkan draws them: a person who sees both must take them for the
  same moment. Geometry, silhouettes, textures, transparency by alpha test, animated (skinned) figures, sun and lamps (per vertex is enough), ambient light,
  fog, sky, emissive things, water and lava that can be told from ground, and the HUD (hearts, bars, numbers, text; it must be legible at 320x240). A cheap
  round shadow or a small sun shadow map if the time allows: depth is judged by it when jumping. Leave out glow, SSAO, reflections, motion blur, particles
  (unless they turn out to be cheap); custom shaders may be approximated by their main texture, colour, vertex colour and emission.
- **Any size** up to 640x480, the same code. Same state, same picture: no randomness, no clocks.

## Where
- `/home/yezus/agent/runs/lab/worlds/20261223/engine/godot_soft`: your own copy of the engine source. Never touch `godot_src`, `engine/yardgodot_*`,
  `bin/` or anything that is running (an `editor` process belongs to the owner).
- `/home/yezus/agent/reflex/yard/`: the engine module (a copy of `engine/modules/yard`). It is built with `custom_modules=`. **Your renderer goes into
  `reflex/yard/soft/`** (new files) plus small hooks in `godot_soft/servers/rendering/dummy/` (the empty renderer of `--headless`: mesh, texture, material,
  light, canvas and scene storage, which today throw most things away). Keep those hooks small and list them in `reflex/yard/soft/engine.patch`
  (`git diff` of godot_soft). I am adding `yard_fleet.cpp/.h` to the module at the same time: do not edit those two, just keep them compiling (SCsub takes `*.cpp`).
- Build: `scons platform=linuxbsd arch=x86_64 target=template_release threads=no custom_modules=/home/yezus/agent/reflex/yard/.. ...` with
  `engine/scons_env/bin/scons` (custom_modules wants the folder ABOVE the module; if the repo root is awkward, make a folder with one symlink). Build with
  `-march=native` for your files at least. A log of an earlier build: `engine/build_7.log`. Put the finished program at
  `engine/yardgodot_soft` (replace it only by an atomic `mv` of a build that works). Run long builds through `nice -n 5`.
- The games: `/home/yezus/agent/.claude/worktrees/practice-worlds/games` (project folder; `yard/yard.gd` is the harness, `yard/lib.gd` the library,
  `kit/` the building blocks, `play/<name>/` the games). Read `games/CONTRACT.md` there. Do not change the games; the only files you may change are
  the few lines that decide whether anybody is looking: many scripts ask `DisplayServer.get_name() == "headless"` and then load no textures and animate
  nothing. Give your build a display server of its own name (`--display-driver soft`, a subclass of the headless one) so that they all go on as if seen,
  without touching them.

## Start from what works
`/home/yezus/agent/extern/sm64-port/src/pc/gfx/gfx_soft.c` is the Mario rasteriser (span based, 16 pixels at a time, bilinear textures, depth, alpha,
fog). Take from it what helps. Two lessons it cost me a day's speed to learn:
1. **Cold memory is the enemy, not arithmetic.** With 1,000 processes on 114 threads every step begins with empty caches. Decoded textures and canvases
   private to each process made a step 5 times slower. So: one shared read-only store (a file in /dev/shm given by the environment variable `YARD_STORE`,
   content-hashed, lock-free, see `struct Store` there) for textures and for converted meshes, and canvases taken from a small shared pool by
   processor number.
2. At this picture size a texture is never needed larger than about 128 texels: shrink on loading (box filter, keep mip levels, choose the level per triangle)
   and it looks like the real thing with proper filtering, and stays in the cache.
Meshes: convert each surface once into tight arrays (position, octahedral normal or prelit, uv, colour; 16-bit where that is enough), with its LOD index
lists; choose the LOD by projected error like Godot (threshold about 1 pixel of a 480-line picture scaled to the size drawn), transform 16 vertices at a time,
reject back faces and triangles that touch no pixel centre before anything else. Skinning only for figures on the screen, with the LOD's vertices only.
Frustum culling exists (`RendererSceneCull`, real even in headless mode); you may walk its instance arrays directly instead of going through `render_scene`.
The program is single threaded and must stay so; it also gets `fork()`ed at any moment (copy on write), so no state outside the process but the store.

## How to know it is right
The same moment drawn by Vulkan is the yardstick. `yard/stage.py` in the worktree runs a drawn game (`Stage(["star_isles"], card=2, twin=False, display=":77")`,
Xvfb :77 is up); the same game, seed and pads give the same moment in your build (physics is repeatable). Write `reflex/yard/soft/compare.py`: for a list
of games, seeds and moments, both pictures side by side (scaled to the same size) in one PNG, with the mean absolute difference per game and your CPU
milliseconds per picture. **Look at the pictures yourself**, game after game, and fix what a player would miss first: first the ground and the walls, then figures,
then the things that matter (keys, doors, foes, coins), then the HUD, then the light. Use at most 4 Vulkan processes at a time and card 2.

## Deliver early, then better
1. As soon as static meshes with textures, camera, sky colour and sun show the ground one walks on: put `yardgodot_soft` in place and write one line into
   `reflex/yard/soft/STATUS.md` (what works, what does not, ms per picture). Aim for 40 minutes.
2. Then skinned figures, materials, fog, HUD, lamps, shadows, speed. Replace the program each time something real is better; one more line in STATUS.md.
3. Finish with the table over all 60 games: difference, milliseconds, and which games still look wrong and how.
The code is short, plain C++ in the style of the module (no frameworks, no leftovers, comments only where a reader would stumble), and has no trace of how it
came to be. Commit nothing.

## Added 18:00: how the games will be run, and what that asks of you
- **Every life is a fork.** One sleeping root process per game loads the game, then forks a child for every new life; a playing game also forks sleeping
  copies of itself (snapshots), from which later lives are forked. About 900 games, 60 roots and several hundred snapshots live at the same time in 60 GB.
  So what counts is the memory a child has *for itself*: at most about 30 MB after its new life is built, and pages that were filled in the root must not be
  written again afterwards. Nothing may depend on threads, file handles that move, or addresses that differ between processes.
- **A new life must be cheap**: building it (`Yard.new_life`) should cost at most about 0.3 s of processor time with pictures. The library loads pictures from
  `lib/`: decoding them again in every process is what would kill us. Look a texture up in the shared store by its file path (or by a hash of its source) *before*
  it is decoded, hand Godot a texture that only knows its size and its place in the store, and free every decoded original. The same for meshes: what the engine
  keeps in main memory for a mesh that the store holds should go, as far as collision shapes do not need it.
- Measure both: private memory (`Private_Dirty` in `/proc/PID/smaps_rollup`) and processor seconds per new life, over all games, and put them into the final table.
