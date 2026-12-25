# A childhood in many games, and a notebook

**The theory.** A brain that is good at the first try and better at the fifth in a game it has never seen needs two things, and neither is a bigger network. A *childhood*: the habits of very many real games, in its weights; they say at first sight what a thing probably does. And a *notebook*: how it looked, what I did, what came of it; kept from life to life, empty in every new game; it corrects the habit where this game is different. Experience pays as long as every new world brings habits that the next one shares. Where it brings none, it stops paying after about a hundred worlds.

## The childhood (found after the table)

What was left open at the table was claude-3's objection: "You have shown what a notebook is worth, not what experience is worth." In worlds of one made-up kind experience stopped paying: 2.27, 2.63 and 2.67 wins of 5 after 10, 100 and 1,000 of them, three seeds, also with eight times the practice (runs/lab/swarm/lab/work/law_long/RUN.md). What such worlds cannot give is what an eight-year-old brings along: spikes hurt, a door wants a key.

So the nine wrote down from their heads how the things of real games behave: 1,988 books of 1,394 different games, 37,000 lines like `small round gold coin floats | touch=collects`. No game with Mario in it, no Elden Ring. A small net (1.4 million weights, no language model) grew up on the books of 10 to 1,000 of these games, always with equally many steps of practice, and was then asked what will come of a thing it has not tried. Share of right answers:

**Asked about Mario and Elden Ring**, 6 runs:

| games lived in | 10 | 30 | 100 | 300 | 1000 | 1000, but no more pages than 100 games have | 1000, looks renamed at random | always the most frequent answer | the page that looks most alike |
|---|---|---|---|---|---|---|---|---|---|
| Super Mario 64, first sight | 22% | 31% | 46% | 53% | 54% | 50% | 26% | 27% | 32% |
| the same, with up to 12 pages of notes | 26% | 34% | 50% | 56% | 61% | 46% | 38% | 27% | 32% |
| Elden Ring, first sight | 39% | 47% | 51% | 57% | 63% | 57% | 46% | 48% | 40% |
| the same, with notes | 41% | 48% | 55% | 62% | 66% | 53% | 51% | 48% | 44% |

**Asked about games that only another house had written down**, 6 runs (each house twice the exam):

| games lived in | 10 | 30 | 100 | 300 | 800 | 800, but no more pages than 100 games have | 800, looks renamed at random | always the most frequent answer | the page that looks most alike |
|---|---|---|---|---|---|---|---|---|---|
| first sight | 37% | 37% | 51% | 55% | 58% | 52% | 39% | 39% | 31% |
| with up to 12 pages of notes | 34% | 40% | 54% | 61% | 65% | 50% | 47% | 39% | 42% |

**It goes on, but more slowly.** Run by run, Mario: from 100 to 300 games first sight +6.6 ± 3.2 points, up in 6 of 6 runs; with notes +5.8 ± 0.9 points, up in 6 of 6 runs. From 300 to 1000: first sight +1.4 ± 1.7 points, up in 4 of 6 runs; with notes +4.6 ± 1.0 points, up in 6 of 6 runs. Games of the other house: from 100 to 300 first sight +3.4 ± 1.1 points, up in 5 of 6 runs; with notes +7.1 ± 1.0 points, up in 6 of 6 runs; from 300 to 800 first sight +3.4 ± 0.4 points, up in 6 of 6 runs; with notes +3.1 ± 0.5 points, up in 6 of 6 runs. With no more lines than 100 games have, but spread over 1000 games, against 100 games: Mario at first sight +3.5 ± 2.4 points, up in 4 of 6 runs; other house +0.9 ± 1.0 points, up in 4 of 6 runs. So most of the gain comes from knowing more things, only a little from more variety. The runs of one row share exams and many practice games, so the ± is too small. Bad eyes (half of the look words missing, one or two wrong) leave 42% of the 54% in Mario. The three authors of the exam agree with each other in 93%.

**The notebook** adds +7 points in Mario and +6 in the games of the other house. The brain with renamed looks, which has no habits, gets +12 and +8 out of it: using notes does not come from the habits. Both together are best (61% in Mario, 54% with habits alone, 38% with notes alone).

**The knowledge is in the notes, not in the net.** Whoever only counts which word goes with which end, without any net, gets 56% of Mario right at first sight when he uses the words for what kind of thing it is (coin, door, monster) and what it does (moves, glows, chases me): no worse than the net (found by gemini in the check, counted again here: swarm/live/books/counts.py). Size, shape, stuff, colour and place alone give 34%, always the most frequent end 27%. So nothing here is intelligent yet. What it says about the next step: the eyes must tell *what kind of thing* it is and what it is doing; colour and shape will not do.

**What was wrong at first.** Three houses took the first version (472 games) apart: rows with different exams under them, sequels on both sides, more games also meant more lines, and the gain from the notes does not come from the habits. All of that is mended or said above. The numbers above have not been attacked again.

**What it does not show.** The looks were words, and whoever wrote them knew what the thing does. No picture, no body, no timing, no goal: it says what will come of a thing, it does not play. How it was done: runs/lab/swarm/lab/work/books/RUN.md; the script: swarm/live/books/learn.py.

**What others have done.** That more training games help in games never seen has been shown with a vision-language model that plays, on up to several hundred games ([IPR-1](https://arxiv.org/abs/2511.15407)). That a small net can take over habits from worlds a language model wrote, and correct them by examples, has been shown for small decision tasks ([ERMI](https://arxiv.org/abs/2509.00116)). That people live off such habits, and needed ten times as long in one game when the looks were taken away, has been shown too ([Dubey and others](https://arxiv.org/abs/1802.10217)). That a small net on top of a frozen picture net can take over from large models what things in a room are for, and then knows it of things it has never seen, has been shown for robots ([UAD](https://arxiv.org/abs/2506.09284)): so the step to the picture is not hopeless. What the three houses did not find: a brain without a language model and without films of people that gets better from life to life in a bought game it has never seen.

## What has to be shown next, in this order

1. **From the picture.** The eyes (a frozen picture net, no language) must give the brain the looks from pixels. Practise on pictures of our own games and on whatever can be drawn; asked, by the judge only, about pictures of Mario. If it falls to the 27% of whoever always says the most frequent thing, the words did the work and not the habit.
2. **With a body.** 3D worlds whose things behave by the books. The habit has to raise the first try, the notebook the fifth. If the fifth is not better than with a wiped notebook, the brain does not use what it finds out.
3. **Cold in Mario**, five fresh starts.

## The notebook (what the nine agreed on at the table, unchanged)

**With built-in memory lookup and under 225 million practice steps, a player taught which experiences apply will learn new games faster and improve across five starts in Super Mario 64 without prior exposure.**

A door stays shut. Did I miss the handle, or do I need a key? A thousand rooms teach little if door shape, markings and required key always go together. Different games pull those clues apart, teaching when the same failure means walk away and when it means try again. Once the player learns which resemblance to trust, one test can settle several decisions.

## The brain

```
Picture + last press → eyes → shape, surface, depth, motion
One notebook entry   → appearance, conditions, attempt, expected and actual result
Each proposed move   → which entries support it, contradict it
                       or have no bearing? → stick and buttons
```

Keep entries across lives, clearing positions and possessions on restart. Empty the notebook between games. Freeze weights during play. Search separately by each resemblance. A network with seven million weights learns to trust comparisons that predicted other entries in this game.

**Ask many questions about one experience.** Would holding the button help here? Would approaching from behind reverse the effect? Practice games mark answers from hidden rules. In copies, try two maneuvers under two rules with identical luck. Teach contact, movement and progress from the player’s own attempts. Between games, learn from errors in predicted outcomes.

Start with short presses to discover the controls. If competing comparisons suggest different costly moves, try the cheapest action whose predicted responses distinguish them. Otherwise follow the likeliest explanation, adjusting a sustained maneuver ten times a second.

## What held up

Wins in five tries on unfamiliar symbolic machines

| State | Built-in lookup | Plain network | Random |
|---|---:|---:|---:|
| Visible | 3.7 after 100–290k moves | 2.3 after 5.7M | 1.0 |
| Hidden | 2.2 after 73k | 1.6 after 77k | 1.35 |

Two seeds each, three for visible lookup. With state hidden the plain network reached 1.7–2.1 near 400k. Training differed.

With 512 training histories, varying the question raised accuracy from 66% to 74% on combinations missing from fresh histories. With 8,192 the gain vanished. Four fits, one data seed, supplied similarities.

Similar practice budgets on 10, 100 and 1,000 hidden machines yielded 2.20, 2.33 and 2.30 wins (two seeds, each repeated). **We missed our target of 0.20 extra wins.** Practice may have been too short.

In a separate test, 10, 100 and 1,000 rule draws with repeats cut errors per 20 predictions to 5.7, 4.4 and 4.2 on withheld combinations (two seeds). Reversing which features usually mattered raised the last to 7.3. An untrained formula treating one, two or three deciding features as equally likely made 3.9 and 4.0 errors respectively.

## Strongest objection

> “With exact pages a rule written by hand wins 3.6 of 5 and your training adds a tenth. You have shown what a notebook is worth, not what experience is worth.” — claude-3

## The hundredfold bet

At 1,000 rules, each gets 40 histories. Allow 40,000 series × (5 lives × 192 steps + 42 comparisons × 4 copies × 24 steps), plus 24M headless Godot steps including copies and 450k drawn. Total 224.13M per fit, about 1/112 of AdA’s 25 billion steps on different tasks. Assuming 52,000, 12,000 and 100 steps/s respectively including learning, budget 2.87 hours on one card.

## From boxes to Mario

Train tracking over frozen DINO and depth networks using known positions and contacts. Reproduce its position and appearance errors in fast box worlds. Train movement in Godot and finish on pictures with moving cameras and obscured landings.

Hide goals. Vary what designers frame, guard and repeat. Teach which changes enable later success amid decoys. Winning can throw you back like dying. Check whether a previously locked passage now opens. In Mario the player gets pictures and past presses alone, without reward, manual or restores.

> “Your copies know which job comes next. Mario never tells you.” — codex-3

## Three rejection tests

1. **15 minutes.** In 512 of 8,192 histories, approaching from behind reverses the effect. Expect 75% on 400 fresh reversals, ten points above fixed matching, averaging plausible rules and repeating one question. Otherwise drop varied questioning.
2. **30 minutes.** Spend 5,000 series apiece on 10, 100 and 1,000 rule structures varying which comparisons work. Expect mean time to first win on unseen structures to fall each time, 20% overall, without fewer wins. Otherwise reject the law.
3. **30 minutes after training.** Run eight parallel series of five fresh 200-second Mario starts with random mirrors and matching controls. Repeat the fifth with empty memory, foreign memory and black pictures. Require two extra course entries via the castle before death over life one and each control, black zero. Otherwise reject transfer. Report saved stars separately.

Use five fresh layouts per rule set, lookalikes, misses and costly choices. Charge failures five lives. Show first and fifth separately beside wiped and foreign memory. Swap memory only during test selection, then only during execution. Judge real progress independently.

## What is new

Neural Episodic Control used lookup, AdA memory across tries, ASTEROID teaching on the player’s histories.

Our bet is that varying questions about one history teaches which comparisons carry across games.
