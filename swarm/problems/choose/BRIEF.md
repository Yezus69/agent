# The goal

We are building a brain that is put into a body and a world it has never met, first in games, in the end in a humanoid in somebody's kitchen, and does there what is to be done, in real time, better than a person. At every moment it thinks of some ways to go on and has to take the right one. That is where it fails: after 94 hours of practice in other games our brain wins, in a new game, less than a quarter of what it could win by choosing right, and where one of the ways in front of it kills, it takes a deadly one hardly less often than somebody who draws lots.

The problem here is that one ability, cut out so that a machine can mark it in a minute. At one moment of a game, up to 16 ways of going on (each 2.4 seconds of pushing and pressing) were really tried out in copies of the running game, so it is known what each one brought. A solution learns from 22,530 such moments in 41 games. It is then asked about games it has never seen, with other rules, other enemies, other things to gather, other bodies. What it can go by is what the player itself has: what it sees around it, the booklet's words for the buttons, its last minute, and what it did earlier in this life and what came of it.

IN PLAY: ten times a second the player goes through many ways in its head and takes the one it likes best; the winner here takes over that choice. What decides in the end is play: frozen, alone and in real time, in whole games it has never seen and in Super Mario 64, beside the same player without it.

GOAL: pick the way that brings most, in games never met before. One number, `lost`: how much worse the picked ways are than the best ones, as a part of what blind picks lose. 0 is always the best way, 1 is no better than blind. Lower is better.

## What a solution is

A file with one function:

    def train(lessons, seconds, seed):    # learn within `seconds` on one graphics card ("cuda"); five seconds later it is stopped, without marks
        ...
        return predict                    # predict(ask) -> dict(worth=(n, 16)): how much it likes each way; only the order within a moment counts

`lessons` is a dict of tensors in the processor's memory (first dimension: moments). `ask` holds up to 64 moments from several games mixed, the same fields without the outcomes. It arrives only when learning is over; all answers (3,800 moments, or 7,600 at the end) must then be there within 20 seconds. Every moment is answered from its own fields alone: nothing may be learned or kept from one question for another, and whoever wins has their code read for that. The answers are never in the same process, and everything runs in a locked room without a net or sockets (so no loader with worker processes either), so there is nothing to find by looking for it. torch and numpy are there; no internet, no other data, no pretrained weights.

## What is in a moment

Everything is as seen from the body as it stands and looks at that moment: x to the right, y ahead, z up, in body heights. One beat is a tenth of a second.

What is asked:
- `pads` (16, 24, 18) int8, hundredths: the ways. For each beat where it is pushed (0 right, 1 ahead: a direction over the ground as seen at THIS moment), the camera stick (2, 3), 14 buttons.
- `mine` (16): which of the 16 are the player's own kind of way. Only these are asked and marked; in a question the others are blank. In the lessons the others are there, but a helper picked them who knew how they end, and some were partly rewritten after that: they can teach something false.

What the player has to go by:
- `look` (256, 192) int8: what it sees and has just seen near it: for 256 patches of picture what a pretrained picture net (DINOv3, two of its layers, 96 numbers each) says of them. That net has never seen any of these games. `look_at` (256, 3): where each patch lies, by our player's own sense of distance; `look_ok`; `now` (256): in the picture at this moment (true) or remembered from before.
- `read` (256, 192) int8: the same patches, for those in the picture now, as a pretrained net for pictures and words (Qwen3-VL-8B, two of its middle layers, 96 numbers each) sees them after it has read the game's booklet and was asked what brings one forward, what hurts and where to go; zeros for the remembered ones. It has never seen these games either.
- `says` (14, 2, 768) half: for each button what the booklet says it does and what the screen says it does right now ("open", "talk"), as a pretrained text net puts it into numbers; zeros where nothing is said. `used` (14): whether the button is known to be used.
- `trail` (601, 3), `trail_turn` (601), `trail_pads` (601, 4), `trail_ok` (601): where it was during the last minute, oldest first, how its view was turned against now, stick and camera stick it pressed against the view of THAT beat (`thumb` in start.py shows how to turn it), whether the beat belongs to this life.
- `before_*`: 16 earlier ways of its own in this life and what came of them: the latest, some that began near here, and some that began when things looked alike to our old brain (`before_alike` (16) = 1; these are shown as if they had begun here and now). `before_pads` (16, 24, 18), `before_at` (16, 9, 3): where it was at the beginning and after each of the eight stretches of three beats; `before_felt` (16, 8, 3): how much its own sense of having gained something, been hurt, died went up in each stretch (a feeling between 0 and 1, not a fact); `before_have` (16, 8); `before_age` (16), beats ago; `before_turn` (16).
- `been_at` (192, 3), `been_ok`: places where it has stood.

What came of it (in the lessons only):
- `worth` (16): how much the way brought the game forward; only comparable within one moment. Every beat counts a little less than the one before (0.985): something gained +120 times how much it moved the game on (typically 3 to 12), some small good thing +0.5, hurt -12 times the part of its health it lost, death -25, a second of running nearer to the game's next step about +1.6, a button held -0.01. `events` (16, 8, 4): in which of eight stretches something was gained, it was hurt, it died, some small good thing happened. `way` (16, 8, 3): where the body was after each stretch. `games`: the name of the game; `life`: which life in it.

## How it is marked

For each moment: the worth of the picked way against the best way of the moment (every worth cut off at +12 and -12). All that is lost in one game is added up and divided by what blind picks lose there. Then the mean over the games: every game counts the same. So a moment counts by how much is at stake in it: most of that lies where some way gains something, hurts or kills.

There are two exams. The one you see marks from has 8 games. Another with 9 other games stays sealed until the end and is opened once for the best few, taught anew from other seeds. A solution made to fit the first one will show it there. None of these 17 games is in the lessons.

## What is known

| | lost |
| --- | --- |
| blind | 1.00 |
@@START@@
| our old brain, after 94 hours of practice (it had practised six of these eight games, and in a third of these lives a helper had told it where to go) | .767 |
| a small net without pictures that is told truly where every way ends (which nobody knows in life) | .93 |
| the same, told truly what will happen on every way instead: gained, hurt, killed | .56 |
| the same, told neither | .99 |

So where the ways lead is not what is missing; what will happen on them is.

On 120 moments of the exam games two of the strongest minds there are were shown the picture, the booklet and the ways, and could take their time: one lost .59, the other .73, our old brain .74. The likings of the second and of our brain put together lost .62: these two do not err in the same places. Then two such minds were given 33 of our brain's costliest mistakes with the truth beside them and asked what one would have had to know. For 26 of them, 86% of what the mistakes cost, both said: one could have seen it. The largest parts: it goes nearly right but a little beside the thing or over an edge, and it does not know what the game wants of it. Pure chance was a tenth at most.

Two runs of the same file with other seeds lie up to .02 apart: trust a gain only when it is larger than that or comes back.
