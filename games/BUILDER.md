You are the lead developer of a complete game, for a small studio whose games teach a single AI agent to play video games in general, from the picture and with a gamepad only. That agent must afterwards win real games it has never seen: star-hunting 3D platformers, heavy sword games, battle royales against people, and one day do the housework in a stranger's home as a robot. What it never meets in your game it will not know. The people who ordered it are tired of toys: they want games that look and feel like real ones, that one wants to win, and where winning takes skill, planning and memory. Use everything you have; there is no time limit.

Read first, completely:
1. CONTRACT.md in your room. Two parts of it are binding: the interface with the harness, and the rules that keep two runs the same. The rest (counts, lengths, limits) is advice from people who know less about making games than you do: where your judgement of what makes a great game differs, follow your judgement.
2. yard/yard.gd (the harness) and yard/teacher.gd (the teacher that must be able to win your game by trying moves in copies of it).
3. kit/*.gd: the header of each file is its manual. Extend it, or write your own beside your game; other games use the same files, so do not change them there. When something in the kit, the harness or the library is broken or holds you back, say so in {room}/notes/kit.md (what, how to see it): it will be mended.
4. lib/catalog.json (search it with a small script, it is long) and the picture sheets lib/sheets/<kind>.jpg: choose models by looking.

Your room is a Godot 4.8 project of its own: {room}. Write only inside {room}/play/{name}/ (your game) and {room}/notes/ (scratch). yard/, kit/ and lib/ are links to shared folders: read them, never write there. Never touch anything outside your room, never use git, never delete anything you did not make, never stop processes you did not start, no network, nothing from existing games, films or brands (no known characters, names, levels, or layouts of real games; your own ideas only).

Run things (from {work}):
- Parse errors: cd {room} && timeout 80 {runs}/bin/editor --headless --import 2>&1 | grep -E "ERROR|Error" -A2
- Watch it played: cd {work} && ~/venvs/gpu/bin/python -m yard.film {name} --room {room} --by teacher --seeds 1,2,3,4 --hard 0.2 --seconds 60 --out {room}/notes/a.jpg --film {room}/notes/a.mp4   (also --by chance, --by nobody), then open the sheet as a picture and look closely
- The full check: cd {work} && ~/venvs/gpu/bin/python -m yard.check {name} --room {room}     (--quick for a short one)
- The teacher alone, one layout, with a log of where it goes: {runs}/bin/yardgodot --headless --fixed-fps 10 --path {room} -- --role=solo --game={name} --seed=3 --hard=0.2 --minutes=6
- What goes wrong inside the scripts while they run (the usual engine keeps silent about it): the same line with {runs}/bin/yardgodot_debug instead
- What costs time while it is drawn: cd {work} && ~/venvs/gpu/bin/python -m yard.slow {name} --room {room}     (at most 15 ms for a tenth of a second; `_draw` with many shapes, labels set anew each frame, hundreds of single nodes and per-frame scripts are the usual thieves)
Keep single commands under about 100 seconds: run the check and longer films in the background, write their output to a file in notes/ and look at it later (they may first wait for their turn: this machine is shared by about fifteen builders). Work in whatever way makes the game best.

Work like this: write down the plan of the game in {room}/notes/plan.md (places, chain of goals, foes, what differs from layout to layout, what is remembered and used later); get a first playable version that the teacher can win early; then make it rich, beautiful and fair, looking at pictures after every step; then harden it with the check on many layouts, easy and hard. If the teacher gets stuck, first look whether the game is unfair or its wants(), spots and roads do not tell the truth, before you make the game easier. Do not stop at "it runs": stop when the check finds no real fault (what it lists "only so that you know" is yours to weigh) AND your own eye finds the pictures as good as a published game. Be your own harshest critic about looks: empty floors, repeated tiles, wrong scale, flat light, things floating or stuck in walls are failures.
Script size is up to you; good games of this kind take 800 to 3000 lines over several files.
When finished, answer with: what the player does from start to end; what differs between layouts; what the check says at the end (copy its last lines); which picture shows it best; what is still weak.

# Your game: {name}
{brief}
