# The goal

We are building a brain that is put into a body and a world it has never met, first in games, in the end in a humanoid in somebody's kitchen, and works out from its own first moves what its actions do there. Before it moves it has to foresee: if I go on like this, where do I end up? After 94 hours of practice in other games our brain foresees that in a new game only a quarter better than a rule of thumb.

The problem here is that one ability, cut out so that a machine can mark it in a minute. At one moment of a game, 16 ways of going on (now and then two of them the same; each 2.4 seconds of pushing and pressing) were really tried out in copies of the running game, so it is known where each one led. A solution learns from 22,530 such moments in 41 games. It is then asked about games it has never seen. Every game has another body: other speeds, slides, jumps, mounts, boats, water, other cameras, walls and ledges in other places. What it can go by is what the player itself has: its last minute of movement and presses, what it did earlier in this life and what came of it, and what it sees around it.

IN PLAY: ten times a second the player goes through many ways in its head; where each one leads is half of what it has to know (the other half, what will happen there, is the problem `choose`). What decides in the end is play: frozen, alone and in real time, in whole games it has never seen, beside the same player without it.

GOAL: foresee where each way leads in games never met before. One number, `off`: how far the foreseen ends lie beside the true ones, as a part of how far the ways lead. Lower is better.

## What a solution is

A file with one function:

    def train(lessons, seconds, seed):    # learn within `seconds` on one graphics card ("cuda"); five seconds later it is stopped, without marks
        ...
        return predict                    # predict(ask) -> dict(way=(n, 16, 8, 3), worth=(n, 16) or None)

`lessons` is a dict of tensors in the processor's memory (first dimension: moments). `ask` holds up to 64 moments from several games mixed, the same fields without the outcomes. It arrives only when learning is over; all answers (3,800 moments, or 7,600 at the end) must then be there within 20 seconds. Every moment is answered from its own fields alone: nothing may be learned or kept from one question for another, and whoever wins has their code read for that. The answers are never in the same process, and everything runs in a locked room without a net or sockets (so no loader with worker processes either), so there is nothing to find by looking for it. torch and numpy are there; no internet, no other data, no pretrained weights.

## What is in a moment

Everything is as seen from the body as it stands and looks at that moment: x to the right, y ahead, z up, in body heights. One beat is a tenth of a second.

What is asked:
- `pads` (16, 24, 18) int8, hundredths: the 16 ways. For each beat where it is pushed (0 right, 1 ahead: a direction over the ground as seen at THIS moment; if the view turns on the way, the thumb is turned along, so the push stays the same over the ground), the camera stick (2, 3), 14 buttons.
- `mine` (16): which of the 16 are the player's own kind of way. Only these are asked and marked; in a question the others are blank. In the lessons the others are there, but a helper picked them who knew how they end, and some were partly rewritten after that: they can teach something false.

What the player has to go by:
- `trail` (601, 3): where it was during the last minute, oldest first, the last entry is now. This is its own feeling of movement, which is good but not exact. `trail_turn` (601): how its view was turned then against now, in radians. `trail_pads` (601, 4) int8, hundredths: stick and camera stick it pressed from that beat to the next, against the view of THAT beat (`thumb` in start.py shows how to turn it); the last entry is empty. `trail_ok` (601): whether that beat belongs to this life at all.
- `before_*`: 16 earlier ways of its own in this life and what came of them: the latest, some that began near here, and some that began when things looked alike (`before_alike` (16) = 1; these are shown as if they had begun here and now, seen as they were seen then). `before_pads` (16, 24, 18), directions over the ground like `pads`; `before_at` (16, 9, 3), where it was at the beginning and after each of the eight stretches; `before_felt` (16, 8, 3), how much its own sense of having gained something, been hurt, died went up in each stretch (a feeling between 0 and 1, not a fact); `before_have` (16, 8), which stretches are known (the others are empty, the place stands still); `before_age` (16), beats ago; `before_turn` (16), how its view was turned at their beginning against now, in radians (0 for those that looked alike).
- `seen` (256, 512): what it sees and has just seen near it, as features of patches of picture from the eyes of our old brain, which had practised six of the eight games you are marked on (not the lessons' fault, but do not lean on it: a new game is new to the eyes as well); `seen_at` (256, 3), where these patches lie; `seen_ok`. `been_at` (192, 3), `been_ok`: places where it has stood.
- `does` (14, 512), `used` (14): what the game's booklet says each button does, as a feature vector, and whether the button is used. `told` (4, 4): places it was told or chose to go to, with how sure that is.

What came of it (in the lessons only):
- `way` (16, 8, 3): where the body was after each of eight stretches of three beats; the last is the end. `events` (16, 8, 4): gained, hurt, died, some small good thing. `worth` (16): how much the way brought the game forward, comparable within one moment. `games`: the name of the game; `life`: which life in it.

## How it is marked

For each moment: the distance between foreseen and true ends on the ground (x and y after 24 beats), averaged over the ways marked `mine`. All these misses of one game are added up and divided by the sum of how far its ways really led. Then the mean over the games: every game counts the same. 0 is perfect, 1 is as if nothing were foreseen. Every moment counts, also the few where the body hardly moves whatever is pressed: to foresee a way there costs. Ways that lead more than 40 body heights (a gate, a rocket: 3 of 1000) are not asked; the lessons still hold a few. The marks also show where it is lost. `worth` does not count for `off`; it is marked beside it.

There are two exams. The one you see marks from has 8 games. Another with 9 other games (in some of both only about a hundred moments of the first seconds of two or three lives) stays sealed until the end and is opened once for the best few, taught anew from other seeds. A solution made to fit the first one will show it there. None of these 17 games is in the lessons.

## What is known

| | off |
| --- | --- |
| nothing foreseen | 1.00 |
| rule of thumb: how fast and how slippery it was in the last three seconds | .622 |
| our old brain, after 94 hours of practice (it had practised six of these eight games) | .512 |
| start.py: a small net that corrects the rule: for each stretch another push, direction, slide and pace; 40 seconds of learning, three seeds | .498, .506, .510 |
| nearly the same with 80 seconds of learning: it gets to know its 41 games better and new ones worse | about .01 more |
| a straight line fitted through the other ways of the same moment and where they led (which nobody has in life) | .325 |

Two runs of the same file with other seeds lie up to .01 apart: trust a gain only when it is larger than that or comes back.
