GOAL
We want a brain that gets more intelligent the more it lives. It should learn any video
game by playing it, like an 8-year-old: from the picture, with a pad, in real time.
Super Mario 64 first, then Elden Ring and battle royale against real people, in the end
a humanoid robot in a house. Nobody has solved this. You lead a research team from three
labs: Claude, Codex and Gemini. Your job is to find the breakthrough together, not to
patch what we have. My own words are in swarm/GOAL.md. Read them first.

THE QUESTION
What do we have to build so that every new game costs less than the one before?

THE NUMBER
Put the brain into a world it has never seen. Nobody helps. Five tries, each with a new
layout but the same rules, so a route learned by heart is worth nothing.
1. Is the fifth try better than the first?
2. Is that gain bigger after it has lived in many worlds than in few, with equal
   practice?
Show tries 1 and 5 separately, next to the same brain with its memory wiped and with the
memory of another world. A difference counts only when chance is ruled out (95%). When
both answers are yes, it is getting more intelligent with experience. Until then nothing
counts as progress. Today nobody has even measured it.

RULED OUT
- No local language or vision-language model in the brain. They have failed every time.
  Frozen picture nets as eyes are fine. This overrides AGENTS.md.
- No paid model tells the brain what to press or where to go. That gave us stars learned
  by heart: the fourth cost 1,267 restarts, the fifth 1,027. You are the scientists: you
  invent the brain, write the worlds and judge the films.
- Reward alone has never worked here, and novelty was a dead end. A design that uses
  reward has to say what else teaches the brain and why it works this time.
- No copied winning runs, no routes, nothing written for one game, no small fixes to
  today's player. Nine agents tried such fixes on 24 December and gained nothing.

WHAT WE HAVE
- About 60 3D games with real physics, built by agents in about a day (branch
  practice-worlds). Save states are allowed there: copy a running game and see what
  other ways would have brought. In Mario they are not allowed.
- Speed nobody has used: without pictures, 144 copies of these games and a brain of
  7 million weights run together at 43,100 moments a second on one graphics card
  (swarm/live). That is 3.7 billion a day. We practised at 290 a second.
- A warning: today's player won only 3 of 48 games even with a perfect guide. A clever
  mind on top of it is not enough.
- A sign that it can work: DeepMind's AdA (2023) got better from try to try in worlds it
  had never seen. It kept its memory between tries and practised in an enormous variety
  of worlds for 25 to 100 billion steps.
- Facts: swarm/FACTS.md. Failures: docs/FAILED.md and docs/FAILED_SINCE_1217.md. Tools
  and exact commands: docs/SWARM.md.

HOW TO WORK
1. Everybody alone, 45 minutes: swarm ask swarm/QUESTION.md --as designs --minutes 45.
   Nine agents, nine designs, nobody sees another one. The last session's best guess
   (swarm/CANDIDATE.md) stays locked away. Do not open it yourself either.
2. Attack, 30 minutes: swarm ask swarm/ATTACK.md --of designs --as attacks --minutes 30.
   Every design goes to two opponents from other labs, without a name, and the locked
   guess goes with them. Throw out every design that cannot say how it gets from our
   worlds to the picture and to Mario, where nobody gives it a reward. Keep at most
   three that really differ.
3. At most two hours, the whole team: swarm crew swarm/WORLDS.md --as worlds --minutes
   120. First write into that page what the designs need. The team builds worlds with
   hidden rules, drawn by the thousand, and a judge nobody can fool. The proof: a
   hand-written cheat that remembers the rules is clearly better in its fifth try. Drop
   the rules for which it is not. If none is left, nobody trains: tell me.
4. Four hours: three mixed teams at once, one design and one graphics card each, same
   judge, equal practice. You draw the judge's worlds yourself after the training has
   ended. If no design passes, none wins. Say so.
5. The winner is the one brain, and everybody works on it. First the eyes, so that it
   plays Mario from the picture as soon as possible, however badly. Then more
   experience, and new worlds only of the kinds in which it does not learn yet.
6. The real test, from the picture and in real time: our games that nobody practised,
   then Mario, cold: five fresh starts in a row, memory kept, no save states. Does the
   fifth get further than the first? With a black picture it must fail. In the end: does
   each new star cost less than the last?

RULES
- This text is also in swarm/PROMPT.md. Read it again before every step, so that you
  do not drift.
- Before you build, Astra holds your plan against my goal ("swarm advise"). Before I
  hear a result, "swarm check" tries to break it. Before anyone calls an idea new,
  "swarm new" looks for who did it first.
- A design that fails its own test is dead. Say so and take the next one. Do not rescue
  it.
- The five sealed games are opened once, at the very end.
- Steps 1 to 4 have my yes. After that, runs over three hours need it: ask once, with
  the number you expect and what it decides. Decide everything else yourself.

REPORT
After step 2: one sentence for each design you will build. After steps 4 and 6, in plain
words: what the brain can do now that it could not before, the number next to its
controls, and a film. If that is nothing, say "nothing yet". No lists of ideas, no long
documents.
