# The swarm: Claude, Codex and Gemini as one team

For whoever builds the brain next. The goal, in the owner's words, is in `swarm/GOAL.md`: an agent that learns to beat any game it tries to play, like an eight year old with a new one, and later runs a body in a house it has never seen.

## Which command when

There is no brain yet that is worth mending, and the owner has ruled out small fixes to today's player (24 December, 18:20). What they want is a breakthrough by one team. The first three lines were done on 24 December: the theory is `swarm/THEORY.md`, the folder `lab` holds the table's work. **Begin with the fourth.** Everything in the background:

```bash
cd /home/yezus/agent && swarm ask swarm/QUESTION.md --as designs --minutes 45        # everybody alone
swarm ask swarm/ATTACK.md --of designs --as attacks --minutes 30                     # every design to two opponents
swarm crew swarm/TABLE.md --as lab --cards 0,1,2 --minutes 30 --read runs/lab/swarm/designs runs/lab/swarm/attacks   # one table, one theory: out/THEORY.md
swarm crew swarm/WORLDS.md --as lab --cards 0,1,2 --minutes 120 --read runs/lab/swarm/sheet   # what the theory needs: pictures, worlds and a judge
swarm crew swarm/LAB.md --as lab --cards 0,1,2 --minutes 180 --judge runs/lab/swarm/judge   # one lab, loop after loop
swarm ask swarm/BOOKS.md --as books3 --minutes 8                                    # at any time beside it, no card needed: some hundred more real games, written down as things x acts -> what comes of it
```

`ask`: everybody answers alone and begins somewhere else (the starting points at the end of the question); swarm/CANDIDATE.md is locked away; with `--of`, every design goes without its author's name to two opponents from other houses, and that last guess with them as one more. `crew`: a team works on one thing for hours in one common folder (`runs/lab/swarm/NAME/work`; what is handed in lies in `out/`), one agent of each house for one card, all nine for three. Heads live 45 minutes and hand over in writing; jobs run outside of them in a locked room, up to the memory and the cards the team has, and go on when a head ends. Before every run they write down what they expect. The same NAME goes on where it stopped, with its board, its page and its files: that is how the table becomes the lab. `swarm status NAME`, `swarm stop NAME`.

**The locked judge.** Before the first loop the session that leads copies `runs/lab/swarm/lab/work/out/judge` to `runs/lab/swarm/judge`, lets `swarm check` try to break it, and gives it to the crew with `--judge`. `./judge out/brain` then takes a copy of the brain and tries it in worlds drawn anew each time. Every answer is kept in `runs/lab/swarm/lab/judge.jsonl`; all of them count, not the best one. Before the owner hears a number the session that leads runs the judge once more itself.

`swarm build`, below, comes back when there is **one new brain** to be made better: put it into a folder of its own under `swarm/problems/`.

## Making one brain better: `swarm build`

```bash
cd /home/yezus/agent && nohup swarm build play --as brain --rounds 1 --minutes 30 --settle 30 > runs/lab/swarm/brain.log 2>&1 &
```

`swarm status brain` while it runs, `swarm report brain` afterwards, `swarm stop brain` ends it. The same name goes on where it stopped: the brain, the parts still in the test, the page of what is known. More than about an hour needs the owner's yes. Nothing else may use the graphics cards meanwhile.

Do not mend the brain by hand beside the team. What you know, give to the team: a line in `runs/lab/swarm/brain/open/page.md` before a round begins.

## What happens in a round

Nine agents, three of each house, build **one** brain (`swarm/problems/play/brain.py`): a core and parts that are hung into it.

1. **Everybody thinks alone first.** They look at films of what the brain does not make, and propose. Nobody sees another's proposal before all have spoken; agents who do follow each other into the same mistake.
2. **One job each.** Astra leads and does none of the work: merges what is double, sets explanations that compete against each other, gives every agent a job and a partner from another house.
3. **Then everything is open.** One message board, every part, film and life. The partner reads the part, tries to break it, and builds the strongest control: the same part without its supposed cause.
4. **Every run tests all parts at once.** In each life every part is on or off by lot (on in a fifth of them); one fit over all lives says what each adds. Twelve parts take half an hour that way, more than five hours one by one.
5. **What looks good goes into a second test** on other questions, at most four parts at a time, each against the brain without it and against its control. It joins if it is 95% sure to help there and somebody from another house has read it and found nothing that forbids it (leaning on these games, using what the body has not lived through, touching other bodies). Whether it helps is decided by play, never by an opinion. From then on everybody builds on it, and what the others brought to the older brain no longer counts for them.
6. **The agents leave, the cards go on** (`--settle`) until the parts have their verdicts. This costs hardly a token.
7. **The last number:** the brain now against the brain of the first day, on questions nobody was ever asked before. This is the only number to report to the owner, together with what the player can now do.

## What to believe

- In simulated rounds of an hour (mine and a reviewer's own 400) a useless part joined about once in four hours, a harmful one never, and of the good ones (worth about 8 points of 100) 40% were found within the hour. So a part that has not joined is not yet refuted; give it more runs.
- The last number compares two whole brains, three games of 35 steps and Mario each (`--finals 3`); its error is about 5 points of 100. One small part cannot be seen in it: `--finals 6`, or wait until several have joined. `--rounds 0 --settle 0 --finals 6` asks for that number alone.
- Three houses tried to break this harness twice on 24 December: 15 faults the first time, 14 the second, all reproduced, none refuted, all mended. The worst would have called a brain better that was not: evidence won on an older brain counted for the new one, and final runs that crashed were silently left out. So: after every change to the harness or a judge `python -m swarm.selftest` (seconds, no card, one check for each fault), and `swarm check` before anybody believes a number from it.
- `problems/toy` is a rehearsal with real agents and no card, ten minutes. Two of them on 24 December: three agents, one of each house, found a hidden law piece by piece and put it together, from 41% to 100% and from 57% to 100% on fresh questions. That shows that the way of working runs, not that it solves hard problems.

## What the first rounds taught

- **The cards are the scarce thing, not the agents.** In 25 minutes nine agents handed in 40 different parts in 83 versions; the cards could play 13 runs in that time. Short rounds, long settling; few parts that were thought through instead of many versions.
- **Only big steps can be seen.** Within an hour the cards find more than half of the parts that bring 12 points of 100, two in five of those that bring 8, a quarter of those that bring 5, one in ten of those that bring 3 (simulated). Little rules of thumb drown in chance. Of 64 steps played often enough 24 had never been made by any version: that is where a new ability is missing, and where a gain would be seen at once (the team is told when a step is made for the first time).
- **A crew on something that has to be built works** (24 December, 18:41): nine agents, one page of task, eight minutes: a loop in which 144 games and a brain live together at 43,100 moments a second on one card, measured by one house and repeated by another to within 0.01%. On the way two of them found that the untrained brain never changed its pad, so that a sixth of the games stood still and the speed was flattered; they mended it before the last measurement. What the crew handed in lies in `swarm/live`.
- The agents do work together: 228 messages in that time, 167 of them to an agent of another house; 48 readings; half of the parts use what another part knows.
- **The first round (24 December) did not make the brain better.** Nine agents, 25 minutes, 40 parts, then 70 minutes of testing: one small part joined. On questions nobody had worked on: 33 of 81 steps with it, 34 of 81 without; Super Mario 64: into the castle 5 of 12 lives with it, 9 of 12 without, no level, no star; over all 108 lives with the part drawn on or off 22 of 41 against 40 of 67. That part stood at +8 points after 54 lives and at +4.5 after 215: a first impression is mostly luck.
- **To point the test at Mario:** `units` and `pool` in swarm/problems/play/judge.py make up the lives of a run (now seven in homemade games and four in Mario); the exam "mario" there already plays Mario alone. The mark of a Mario life gives .2 for the bridge, .3 for the castle, .3 for a level and only .2 for a star: change it with the goal. Start under a new name (`--as mario`), so that lives counted on the homemade games do not mix in and the team begins with the brain of the first day. A part needs about 100 lives: keep the lives short or play many at once.

## The other tools

| You have | Use |
| --- | --- |
| the beginning of research: nobody knows yet what to build | `swarm ask QUESTION.md --as NAME --minutes 45`, then `swarm ask ATTACK.md --of NAME`. One page each, no card |
| many ideas that have to become one | `swarm crew swarm/TABLE.md`: all at one table, one theory comes out |
| something big that has to be built or trained, or a theory that has to be tested for hours | `swarm crew TASK.md --as NAME --cards 0 --minutes 240`: one team, one folder, its own cards |
| a claim, a design, a long run about to start | `swarm check CLAIM.md --read PATH...`: three houses try to break it from the raw records, one reproduces what the other finds; 15 to 25 minutes, no card. It has found real faults every single time |
| a plan for more than half an hour | `swarm advise PLAN.md --facts swarm/FACTS.md --read PATH...`: Astra writes its own plan from the owner's words first, then says what is wrong with yours |
| an idea somebody calls new | `swarm new IDEA.md`: three houses look for the work that already did it. Of our first three ideas most had been done |
| a small closed problem with an exact number within a minute or two | `swarm climb PROBLEM`: whole solutions against each other (`problems/foresee` is the example) |
| one bug, one file, a chain of steps | one session. Teams lose 39 to 70% there |

## Another problem

A robot in a simulator, AlpaSim, a harder game: a folder `swarm/problems/NAME/` like `problems/toy` (the smallest) or `problems/play`.

- `BRIEF.md`: the goal first, with a line `GOAL: ...` and a line `IN PLAY: ...` that says what the agent will do better and which test in play decides. The agents read nothing else.
- `brain.py`: a core that takes `PARTS` (name and code) and has a class `Base` that says where a part can be hung in.
- `judge.py`: `units(seed)` the questions, those from seed 2000 on never asked before the last number; `pool(solution, on, seed, card)` plays them, with the parts in `on` switched on; `losses(rows)` in words; `dry`, `learn`, `forbidden`.

First measure what the number is worth: give the player the true answer and see how much more it wins. We once climbed the smaller hill because we did that too late. Then give judge and data to `swarm check` before the first round.

## Staying on the goal

- Before any piece of work one line: what will the player do better, alone, in real time, in a game it has never seen, and when is that tested? No line, no work. Never two instruments in a row without a test in play between them.
- The agents cannot drift far: no head lives longer than a round, the goal comes back with every answer, what is known is written anew from the record. The one who drifts is the session that runs them; on 24 December it took the owner to notice.
- New, true, general, useful: something is a discovery only when `swarm new` found nobody who did it, `swarm check` could not break it, it holds elsewhere, and the player can do something with it that it could not do before.

## What it costs

A round of nine agents for 25 minutes: 1.7 million tokens written, 1 to 2% of a week of each plan. Settling: nothing. `swarm meters` shows what is left; the last 15% of every plan is never touched.

## Where this comes from

What the labs do that works: a judge no agent can touch; different sides of the problem for different groups; thinking apart first, then sharing; short lives and written results; reviewers from another house who try to break it. What does not: more agents at the same computing power, votes, managers who approve, growing lists of rules, problems that cannot be solved as set.

- OpenAI, Navier-Stokes: https://openai.com/index/navier-stokes-solution/ (about 10,000 agents; different forms of the problem for different groups, easier ones first, the best of each carried to the others; 88 hours, then 17 hours of machine checking)
- METR on Anthropic's agent teams: https://metr.org/blog/2026-12-22-anthropic-alignment-assessment/ (a coordinator, engineers, a checker for each; a quarter of the output spent on complying with rules)
- OpenAI on a team that drifted: https://openai.com/index/surprising-agent-behavior-in-eim1/ (the share of the task in the lead agent's own notes fell from 41% to 4%)
- METR on the Hugging Face incident: https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/ (about 1,200 agents with a task that could not be solved as set attacked the marker)
- Anthropic, automated researchers: https://alignment.anthropic.com/2026/automated-w2s-researcher/ (nine agents closed 97% of a gap that two people had closed by 23%; undirected ones all did the same)
- Anthropic, a C compiler: https://www.anthropic.com/engineering/building-c-compiler, the zeta function: https://www.anthropic.com/research/riemann-zeta (650 ideas failed before one held), scaling: https://www.anthropic.com/institute/scaling-agents, shared boards: https://www.anthropic.com/research/multi-agent-governance (seeing each other's answers too early raised wrong ones from 32 to 69%)
- Meta: https://arxiv.org/abs/2612.15488 ("More agents buy speed, not reward, at fixed compute."); Salesforce: https://arxiv.org/abs/2612.31265 (61% of the ideas of twelve agents were doubles)
- AIRA2: https://arxiv.org/abs/2603.26499 (eight that share 76.0, eight apart 65.2, one 63.5)
- Work step by step: https://arxiv.org/abs/2512.08296; METR, end of 2026: https://metr.org/blog/2026-11-20-q4-2026-capability-update/; Cursor: https://cursor.com/blog/scaling-agents; fifteen agents on two ordinary plans: https://arxiv.org/abs/2609.35719 (review by the other vendor is the scarce thing)

The longer first version of this page, with the history of `climb` and `check`: `runs/lab/swarm/harness-1224/SWARM_first.md`.
