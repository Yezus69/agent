# One candidate, to be opened only after everybody has written down a design of their own

Written on the evening of 24 December 2026 by the Claude session that built the harness, twice rewritten: after Astra, Neon and Fable had taken the first version apart, and after a look at the literature. A guess with a test that can kill it. Beat it or build it.

**The claim.** Learning to learn does not need reward by the billion. In worlds whose hidden rules we know, a brain can be shown at every moment what somebody who *knew* the rules would do now. All it gets itself is what it has seen so far. So the only way to do the same is to find the rules out, and no route and no rule learned by heart helps, because both are thrown away after five tries.

**The idea.**
1. **Worlds.** One world maker draws hidden rules (what each button does, what hurts, what opens what, what the goal is and by which signs one sees it was reached) and, for each try, a new layout. Five tries are a series.
2. **The knower.** A net that is given the rules and plays; copies of the running world show it which of many ways on was best. Since nothing is hidden from it, this is ordinary learning and quickly done. It never leaves the workshop. No paid model presses anything.
3. **The finder: the brain itself.** A causal transformer of 7 to 30 million weights over the whole series: what it saw, did, expected, and what came of it. It lives its own lives and is taught at every moment of them, by plain supervision: guess the rules, and press what the knower would press. No reward anywhere.
4. **How it acts.** At the start of a try, and whenever something surprises it, it draws one guess from what it holds possible and plays as if it were true. Wrong guesses fail in telling ways, fewer remain, the fifth try is better than the first. For small tasks it was shown that a transformer taught this way explores without ever having been taught to (Decision-Pretrained Transformer, arXiv 2306.14892).
5. **What an experiment is worth.** Playing a guess never tries something only to find out: pressing every button once, touching a thing to see. For that the copies are asked: which guess, tried now, makes the later tries better? That is taught as well.
6. **What it guesses about.** Not a fixed list of rules but a table: what looks like this does that when touched, this button does that. The key is how a thing looks, as the frozen picture nets see it. In every new game the table is empty.

**Why it carries over.** The rules of a world are gone after five tries, so the weights cannot hold them. What they can hold is how to fill the table from what happens, what to try when a row is empty, and how to act on a full one. Mario with his own looks and goals is then one more world, as far as his rules are of the kinds practised.

**Why it is cheap.** Reward tells a few bits per try. Here every moment teaches: what the rules are, and what to do about them. A card learns from 1.3 million decisions a second; game and brain together live 43,100 a second on one card, 155 million an hour (swarm/live). AdA had 25 to 100 billion moments of reinforcement. The bet is that a hundredth is enough.

**What kills it.**
- A cheat written by hand that remembers the rules has to be clearly better in the fifth try. If not, mend the worlds.
- The knower has to beat somebody who knows nothing by far. If not, the rules do not matter in these worlds.
- 30 minutes on three hidden rules (one button, one thing that hurts, one that opens): the fifth try has to close a third of the gap between the first try and the knower, and nothing of it with its memory wiped or with another world's.
- Then 10, 100 and 1,000 sets of rules with equal practice: the gain has to rise.

**Where it is weak.** The brain can be no better than the knower. Rules of a kind that no world had stay unseen. From drawn worlds to a bought game and from rays to pictures are two bridges nobody here has crossed. And its parts are known (teaching by one who knows more, posterior sampling, DREAM, arXiv 2008.02790, for the worth of an experiment); new would be the table by looks, the scale, and Mario.
