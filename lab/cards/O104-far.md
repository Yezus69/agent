---
id: O104-far
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
diagnostic: oracle
hypothesis: A critic that is not linear in the frozen trunk state (couch/agent/far.py - three layers of 1,024 on the standardized state and the life's own record so far, two-hot values at 10-, 33- and 200-s horizons, fit by lambda-returns on recorded held-pad play) sees minutes ahead where the best linear critic does not - told the true climb as pay (a life's own record of height on the mountain, a diagnostic that pays nothing live), on held-out arms it explains more of the 200-s return, and its credit per held decision ranks with the height the life truly gains in the next minute
falsifier: on the held-out arms the deep critic's explained variance of the 200-s return is not above the best linear critic's by 0.05, or its per-decision credit does not rank with the true gain of the next 60 s better than the linear critic's and than credit without a critic (Spearman, course and mountain decisions); or an instrument failure (a non-finite loss, dead last layer above half, values flat with spread under a tenth of the return's)
primary: held-out explained variance of the return by horizon (10, 33, 200 s), deep vs best linear (ridge on the same inputs); Spearman of per-decision credit (the learner's own trace, 0.8 per decision) with the true height gained in the next 60 s, deep vs linear vs no critic; model surgery (per-layer gradient, update size, dead units)
base_rate: R529 - the 200-s linear critic's values spread 0.035 across states while one coin pays 0.1; reach did not rise
base_rate_source: R529
max_hours: 1
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned end
command: |
  R=/home/yezus/agent/runs/lab/O103-dump/20261110-043217
  ~/venvs/gpu/bin/python scripts/far_fit.py --train $R/b09a $R/b09b $R/b09c $R/b33a $R/b67a --test $R/b09d $R/b09e $R/b33b $R/b67b --steps 3000 --pay oracle --extra both --device cuda:1 --out $LAB_RUN/fit
---
11-10, owner override D063. Offline on O103-dump's recorded play; no game time, 0 Codex.

Oracle, quarantined (H1, D004): the pay here is true height on the mountain from telemetry. It answers one question - can
a critic on the agent's own trunk state see the climb minutes ahead when the outcome is told truly - and its weights are
never a parent, input, baseline or pay of anything else. Nothing here passes a rung.

Amended after the interim fit at 22 minutes of recording (deep 0.05-0.47 of the held-out 200-s return against the best
linear critic's -0.34-0.26, but its credit no closer to the true next-minute gain than credit without a critic - and that
measure was mine and wrong: an advantage is the return less what the state already promised, so it must rank with the
surprise, not the gain). Two changes: the critic also reads the pay sense now, beside the life's record on it, so it can
see how far below its record the body is; and the read that decides is the one the pooled learner itself uses - does the
credit-weighted policy gradient of independent groups of held-out bodies agree (mean pairwise cosine over 16 groups),
deep vs linear vs no critic, with a bodies-shuffled twin of each as the zero.

Launches: a plumbing pass on the first minutes of the recording (two train arms, 300 steps); an interim fit at about 22
minutes of recording; the full fit on the whole hour when O103-dump has ended. Train arms b09a b09b b09c b33a b67a, held-out
arms b09d b09e b33b b67b.
