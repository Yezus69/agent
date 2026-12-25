**Build what the theory needs before it can be tested: worlds in which there is something to find out, and a judge nobody can fool.** What out/THEORY.md says about them goes before what stands here. Two hours, not more. Rules for which the proof below fails are taken out; if none is left, that is the result, and nobody trains.

**The worlds** (out/worlds)
- 3D, the engine and the body of our own games (their Python side, the parts in games/kit). One world maker draws a world from two numbers: one for its rules, one for its layout. Thousands of sets of rules that really differ, not one game in other colours.
- The rules are hidden, no booklet says them: what each button does, what hurts, what a thing is for, what opens what, in which order, what the goal is and by which signs one sees it was reached. An eight-year-old would find them out by trying. The first ones few and easy; the world maker can make them harder.
- A try lasts 20 to 60 seconds. Five tries are a series: same rules, a new layout each time, so that a learned route is worth nothing.
- Without pictures for speed: what lies around the player as rays and things, how each looks as a vector that means nothing until one has tried it. The same world with pictures, so that the eyes can be taught later. The brain never gets the score.
- A running world can be copied at any moment and says its own hidden rules to whoever trains, never to the brain.

**The judge** (out/judge/judge.py, with everything it needs in out/judge; it is locked before anybody trains for it)
- `python judge.py FOLDER --seed N`: FOLDER holds a brain (out/judge/README.md says in which form, on half a page). It plays series in worlds that come from N, on the card CUDA shows it, in at most 15 minutes, and prints the result of the first and of the fifth try, each by itself, with the error over worlds. Beside it the same brain with its memory wiped between tries, with the memory of another world, and with empty eyes. Its last line says all of that in one line; that line is what everybody gets to read.

**What shows that it is good**
- A cheat written by hand that is told nothing, tries things out and remembers the rules, is clearly better in the fifth try than in the first; with its memory wiped it is not. A cheat that knows the rules from the start shows how far one could get. A blind one that repeats its best run gains nothing. All three went through the judge.
- Moments a second with a brain of 7 million weights that decides at every moment, on one card and a third of the processor (swarm/live has 43,100 in our old games).
- Somebody from another house has tried to win the number without finding out anything, and could not.
