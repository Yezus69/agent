# The first sign that experience makes the next world cheaper (24 December 2026)

A tiny world of symbols, written by one of the nine while it was designing (`voi.py`). No picture, no body, no game. Eight things with looks never seen before, four acts; hidden: which thing with which act wins, which thing hurts, which thing tells the winner. Five tries of eight experiments each, the things shuffled every time. The brain is a small transformer that keeps everything it has seen over the five tries. No reward: at every moment it is taught what each experiment is worth, worked out from all the rule books that still fit what it has seen.

Repeated by the session that leads with another seed and equal practice (1.4 to 1.6 million experiments, 40 seconds on one card each), 2,048 worlds never seen:

| Different worlds lived in | wins in try 1 | try 2 | try 5 | try 5, memory wiped |
| --- | --- | --- | --- | --- |
| 10 | .15 | .20 | .17 | .15 |
| 100 | .28 | .52 | .59 | .26 |
| 1,000 | .49 | .93 | .99 | .45 |

`python voi.py voi 1000 1 40` (method, looks, rule books for each look, seconds). `rl` instead of `voi` learns from reward alone: in this small case it gets there too, with about twice the experiments and ten times the time.

What it does not show: anything with a body, a picture, timing or a goal that has to be recognised. And it is the smallest world there is: ten worlds can simply be learned by heart in it. In the harder worlds of hidden machines that the nine built an hour later, a rise from 10 to 100 machines was small and from 100 to 1,000 there was none (2.21, 2.35, 2.34 wins of 5, two seeds; see swarm/THEORY.md). More of the same kind stops paying; what kind goes on paying is the open question.
