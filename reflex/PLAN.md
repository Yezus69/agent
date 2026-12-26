# reflex: what we know, 26 December 2026, 15:00

The goal: a brain whose experience makes every unfamiliar task cheaper to master. **Not reached.** The childhood in our own games gives a head start in the real Mario; it does not make learning faster, and
from about the tenth step of the way on it makes it slower. That is the open problem. Until it is solved, no new part is added.

The long log of how we got here, with every table: `runs/lab/reflex/evidence_1226/PLAN_before_1450.md`. Weights, logs and evidence are under `runs/`, which is not in git.

## 1. The experiment that counts
Real Super Mario 64 from power-on. Same way to the first star (77 steps, prepared by the coach), same errands, same eyes, no older lives to learn from, and the same learner except for what was meant to help the childhood: there only the
critic learns at first, and the hands are pulled to what they learned before. **One training run per arm.**

Frozen networks in the untouched game, by the clock, the same 24 seeds, 150 s a life, 0 pads late, no language model (`evidence_1226/frozen_pair/`; the error is over lives, not over training runs):

| arm | practice in Mario | steps of 77 | reach the castle | reach the first course |
|---|---|---|---|---|
| newborn | none | 3.0 ± 0.0 | 0 | 0 |
| childhood (84M decisions in our games) | none | 7.3 ± 0.6 | 8 of 24 | 0 |
| the same with a black picture | none | 0 | 0 | 0 |
| **newborn** | **13.1M** | **24.5 ± 0.3** | **24** | **24** |
| newborn that learns on top of the frozen childhood | 13.6M | 19.8 ± 1.0 | 23 | 21 |
| childhood that goes on learning as one network | 14.6M | 17.8 ± 1.2 | 20 | 20 |

Practice until whole fresh tries come so far on average (million decisions, `practice.json`):

| steps | newborn | newborn on top of childhood | childhood, one network |
|---|---|---|---|
| 5 | 4.7 | **2.1** | **2.1** |
| 10 | **5.7** | 6.3 | 7.8 |
| 15 | **7.8** | 8.9 | 9.9 |
| 20 | **8.9** | 13.1 | not within 14.6 |
| 24 | **12.0** | not within 13.6 | not within 14.6 |

An earlier pair (25M decisions each) says the same: 32.7 against 20.7 steps. It was unfair to the childhood (camera mirrored, eyes that did not know the game, errands naming surfaces). The runs above have all three repaired, and the
newborn still wins. The control that was promised for that pair (childhood at the newborn's learning rate) stayed behind as well: 19.0 against 22.7 steps after 13M.

One known disadvantage is left in the runs above: before step 12 the list says "go: star door", but the castle hall has several, and the childhood kept running through the wrong one from about 5 to 8M decisions. A newborn hardly
listens to words. How much of the gap this makes is not measured.

## 2. Established
"Controlled" means: compared at equal conditions with the thing left out. n is the number of trained networks.
- **A player that plays Mario alone** (the baseline, section 5): nothing but its weights, no list, no judge, no language model: 23 of 32 lives take a star in 10 minutes, 7 of 32 two; black picture 0 of 14. Repeated at 15:02 from its frozen folder with new seeds: 21 of 24 and
  4 of 24, black 0 of 8, 0 of 6,000 pads late. n = 1.
- **Skill obeys words in a game it has never practised.** By a fixed list of errands: at the castle bridge in 19 of 24 lives, a newborn in 0 of 24. The same body told other words of the list: 2 of 8. Controlled, n = 1. The eyes had been
  taught Mario's things before, and the list was written from pictures of an older player's practice.
- **For errands in new games the eyes are the wall, not the hands.** Same frozen body, six games it never practised: 23 / 22% done (thing in view / behind him) with its own eyes, 71 / 63% when told truly where the thing is, whenever it
  can be seen. Controlled, some 600 errands a condition. These are errands, not games won: no body has ever finished one of these games.
- **A notebook keyed by the player's own memory works in fights.** Unseen foes beaten within five tries: 50% without, 73% with its own notes, 23% with notes about another foe. Controlled. Only in our own `duel`; never used in Mario.

## 3. Falsified, or claimed and not supported
- "Childhood makes the real Mario cheaper": section 1. **But the evidence conflicts:** in the night a childhood of 22M beat the King in 34 of 48 lives, an equal newborn in 0 of 48. That pair began with 256 lives of an older player to be
  lived again. Which difference decides (the younger body, the old lives, the other learner settings) nobody has tested.
- "He fails because he trembles": a body cured of it (reaction to one shifted pixel 1.08 to 0.07) does as many errands as before (44 / 35 against 44 / 34%).
- "Weights grown large learn slowly": steps in proportion to size bring nothing.
- "Without a coach childhood speeds up learning": three foreign games, one run each: no measurable difference. In the boss game a threefold lead in the first million decisions, none at the end.
- "A language model's notes help in fights": 55% with them, 66% without.
- "A live mind over the fast body helps": castle in 3 of 10 lives of two to four minutes; the same body with a fixed list 8 of 24 in 150 s. No sign of a gain.
- "More lessons in our games carry over": the last one (36 minutes, 11 million decisions, new light and shifted pictures, eyes of every quality) raised errands in the games it practised from 41 to 50%. In the six it never practised:
  46 to 50% (difference +3.5 points, 95% interval -1.3 to +8.5), with perfect eyes 64 to 67% (-1.6 to +7.9). Not measurable.
- "7, 21, 23 of 48" as one line of progress: the first jump was code, the second a longer exam (the owner's audit).
- **No evidence of anything general**, however good the numbers look: eyes taught one game's things from a language model's points (right place 16 to 47%, Mario 8 to 78%) are an adaptation to one game; in every comparison all arms get
  the same eyes. Errands done in practice games are the simulator's own reward.

## 4. What stays and what goes
| part | verdict | because |
|---|---|---|
| the Mario player of 10:59 | **stays, frozen** | the only one that plays alone |
| learner paid for places on the way | stays | with it a newborn learns from nothing |
| own lives lived again from power-on | stays | painting room 1 to 99% of tries in 12 min; before/after only, it still owes its control |
| judge and coach's way | stay as equal conditions for all arms | prepared knowledge, not the player's |
| inner voice | stays with the baseline | two stars in 7 of 32 lives with it, 0 of 10 without |
| errand body (childhood) | stays only as the arm under test | head start yes, faster learning no |
| finder: quick eyes for play, OWL for naming | stays | TIPSv2 as the third goes: no better than none (18 against 16% of errands) |
| notebook | stays as the arm for memory | the only memory with a controlled gain |
| fast renderer and school for our games | stay as tools | 5,200 instead of 3,300 decisions a second, lessons bit for bit the same; not merged yet (`evidence_1226/school/INDEX.txt`) |
| language model's notes in fights (`advise.py`) | **removed** | worse than his own notes |
| proportional steps, full precision, critic-only start, pull to the childhood, newborn on top | **not merged** (`dose/code_*`) | the two run past 13M fall behind the newborn; the others were stopped before 4M, with nothing but the head start |
| words corrected from failures, several errands a step, learner for self-given errands | **not merged** (`dose/code_next`) | never tested |
| Extra DINO inputs, scouts and learned sensory rewards | Removed after `592f3a08` | No wall-clock gain for extra inputs, 0 of 700 for scouts, sensory rewards untested. The visual judge still uses DINO. |
| live mind (`together.py`), self-given errands (`deeds.py`) | parked, only as arms of experiment 5 | no gain shown |

## 5. The baseline
`runs/lab/reflex/baseline_mario/`: weights (md5 0187482fc264), judge, list, words, the code of that hour, checksums; `RUN.md` says how to examine it. Nobody trains on from it in place.

## 6. The controlled experiments
The same for all: one learner, frozen in a commit before the first run, its settings chosen on newborns; equal decisions; every arm the same eyes, way and games; at least three seeds; the rule for success and failure written down before
the start. **The outcome is always frozen play in the untouched game, by the clock, 48 lives: stars, bouts, points, games finished, and the practice it took to get there** (a checkpoint every million decisions, examined afterwards).
Errands, KL, finder scores and pay may explain a result; they are never the result. A black picture beside every exam. The five sealed games once, at the very end, on the owner's word.

1. **Transfer. First; it decides about all others.** Real Mario, 13M decisions, five arms: newborn; childhood of 22M; childhood of 84M; only eyes and memory of the childhood with newborn hands; only its hands with newborn eyes and memory.
   It says whether childhood helps, which dose, and which part brings the head start and which the drag. 15 runs of about 30 minutes, three at a time: two and a half hours.
   *Helps:* at most half of the newborn's practice for the same frozen result, in all three seeds. *Given up:* no arm below three quarters. Anything between is called "head start only".
2. **Perception.** No training. One frozen body, one fixed plan, four of the unfamiliar games; eyes: none, own, taught, perfect. Outcome: points of the game. If perfect eyes do not win more points, eyes are not the wall for winning.
3. **Motor skill.** Perfect eyes and a perfect plan for everybody; bodies: newborn, 22M, 84M, the teacher that reads numbers. How much of a game can these hands win at best?
4. **Memory.** Same body, perfect eyes; memory wiped when the thing leaves the picture, against not; notebook on, off, and another foe's. Known so far: one second after a thing has left the picture its direction is lost (error 77 to 88
   degrees, chance is 90).
5. **Planning.** Same body, same eyes; the next errand comes from chance, a fixed list, a live language model, or the perfect plan.
6. **The goal itself.** Only if experiment 1 shows transfer: five games one after the other, in three orders. Does the k-th cost less than the first, and less than it costs a newborn? By this curve we want to be judged.

## 7. Mistakes not to repeat
- The childhood arm was repaired and tuned five times while the newborn had one setting. Every arm gets the same number of tries.
- One run per arm, and conclusions from it. The direction agrees in the four childhood runs that went past 13M; the size is unknown.
- The six "unfamiliar" games have been looked at too often; they are development games now. Only the five sealed ones can still prove something new.
- A word that means several things misleads exactly the body that obeys. Check every word of a list against what the body does with it, before the comparison, and correct it for all arms.
- Camera, eyes and words were found wrong one after the other because nobody had watched the first ten lives of each arm before the long runs. Watch them first.

## 8. Running
A run: `reflex/run.sh NAME GAME "CARDS" FIRST LAST HOURS [options]`. Its exam: `reflex/exam.sh NAME GAME CARD FIRST LAST SEED MINUTES told:LIVES alone:LIVES black:LIVES`. One arm of a pair: `runs/lab/reflex/dose/one.sh`. Bodies from our games need
`views=(0, 2, 1)` in Mario's pad (their "left" turns the camera the other way); the networks trained in Mario before 13:30 need the old order. The learner of section 1 is `dose/code_things` (newborn), `code_soft` (one network) and
`code_duo` (newborn on top); its frozen exam is `evidence_1226/frozen_pair/frozen.py`.
