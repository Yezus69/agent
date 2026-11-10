---
id: O105-spot
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: A place sense fit from the agent's own pads keeps place and drops the camera - frames of one stretch in which the stick stayed still are one place whatever the camera buttons did, and are told from still frames of the same life at least 30 s away - where senses fit on time alone lost place (R505 and R518 - a fast mover's frames 3 s apart were matched)
falsifier: on held-out arms the fitted sense's near-far place AUC across lives (under 300 vs over 1,500 units apart, telemetry for evaluation only) is below the pooled tokens' ('where', 0.91-0.94 in R519), or it does not tell a camera press on the spot from 300 units of travel better than the pooled tokens do (AUC of the two cosines); or an instrument failure (a non-finite loss, fewer than 10,000 still pairs)
primary: held-out near-far place AUC across lives, fitted vs untrained vs pooled tokens; median cosine across a camera press on the spot vs across 300 units of travel in 3 s, and the AUC between the two
base_rate: R519 - pooled tokens near-far AUC 0.935/0.910, first-person view +0.54 SD of rarity beside place; R518 - a sense fit on time alone fell to 0.74-0.77
base_rate_source: R519
max_hours: 1
codex_budget_pct: 0
p_success: 0.4
stop: instrument failures only; the planned end
command: |
  R=/home/yezus/agent/runs/lab/O103-dump/20261110-043217
  ~/venvs/gpu/bin/python scripts/spot_fit.py --train $R/b09a $R/b09b $R/b33a --test $R/b09d $R/b33b --steps 3000 --lr 1e-3 --device cuda:2 --out $LAB_RUN/fit
---
11-10, owner override D063. Offline on O103-dump's recorded play; no game time, 0 Codex, no telemetry in the fit.

Why. R530: the pay the pooled learner had does not see the climb, so a critic of it sees nothing however far it looks. Every
rarity sense read so far puts a first-person or turned view beside a new place (R518, R519), and the learner found the
camera each time (R526, R529). The agent itself knows one thing no encoder does: when its stick stayed still its body
stayed put, so whatever changed on the screen then is view, not place.

What is fit (scripts/spot_fit.py): a small conv net on the frame tokens to a 128-d unit vector; anchor and positive from one
still stretch (stick centred, 0.5 s settled, up to 6 s apart), eight negatives from other still stretches of the same life
at least 30 s away - the same life, so the HUD cannot tell them apart, only the place can.

Prior art: `lab.py prior` on reachability, temporal distance, depth, place - R505 and R518 (time-only positives destroy
place), R200/R201 (arrival-time depth is a clock; R530's concept read agrees), R020 (temporal-distance novelty unfarmable
but undirected). What is different: the positives come from the agent's own stillness, not from closeness in time.

Amended after the interim fits (the conv net fit by gradient steps drops the camera, 0.93 against the pooled tokens' 0.88,
but loses place across lives, 0.82-0.86 against 0.90 - it solves its task inside a life). Added a closed-form sense
(couch/agent/far.py Still): eight pooled statistics of the frame's tokens (512 numbers), whitened by the scatter between
anchor and positive of still stretches and kept along the 64 directions where still frames of the same life at least 30 s
apart differ most. Nothing iterated, nothing to overfit. Both are read; the conv net for 1,000 steps only.

Launches: a plumbing pass, two interim fits while O103-dump was recording, the full fit on the whole hour (R533).

Second amendment, after R533 and O107-seen's minute 60 (the pooled learner paid by this sense learned to press C-up and
stand; offline a first-person look reads as new ground). The stillness rule covers a camera press but not a look-around,
where the stick turns the view and the body stays. Added without telemetry: when two still stretches of one life within
15 s read as the same place (cosine 0.9 or more in the first fit), every still stretch between them is that place too -
those pairs join the within-place scatter at half its weight (still2). New read on held-out arms: cosine between a
first-person frame and a third-person frame of the same body within 50 units and 10 s (telemetry names the first-person
frames for evaluation only), and its AUC against 300 units of travel; near-far place AUC must not fall. Three train arms
and two held-out arms, so it fits beside the running pools; the conv net is not refit.

Third amendment, after R536 (enclosing by still stretches found 278 pairs and closed nothing) and O108-new's minute 30
(C-up 0.17 to 0.25 of course decisions under the new-ground pay). The body cannot teleport: when a frame and one up to
15 s later read as the same view (cosine 0.95 or more in the first fit), the body was back where it was, and every frame
between them - whatever it shows - was seen from within a few seconds of that place. Frames in between that read as
somewhere else (cosine 0.7 or less) join the within-place scatter as pairs with the first frame, at half its weight.
No telemetry, no rule about which button does what. Same reads as the second amendment.

Fourth amendment (the frame-level rule found 787,020 pairs and lifted place across lives to 0.948, but the first-person
cosine only from 0.28 to 0.31: a linear whitening cannot fold an arbitrary look-around into one place). A small net on the
same pooled statistics (couch/agent/far.py Place, 512-512-64) is fit to copy the linear sense's cosine between random
frames - so place across lives is kept by construction - except on still pairs and on the enclosed pairs, where its
cosine is pulled to one. 3,000 steps; read on the held-out arms beside both linear senses. The conv net is retired.

Fifth amendment (the net reads place across lives at 0.98 and a first-person look at cosine 0.70-0.77 from 0.28, level
with 300 units of travel, AUC 0.49 - half closed). One more round: at step 1,500 of 4,000 the fitted sense itself looks
for returns to the same place (cosine 0.98 or more within 15 s, now across camera states) and the frames between that
still read as elsewhere (0.9 or less) join its pairs.

Sixth amendment (the second round pulled real nearby travel as much as the look: first-person against travel stayed at
AUC 0.49-0.51, camera fell to 0.91; dropped). Instead of pulling pairs together against a loss that keeps every other
cosine, each frame is fit to the linear sense's reading of its own anchor - itself, or, for a frame between two readings
of the same view, the first of them. A look-around frame is then taught the very place it returned to. The read adds
how many held-out first-person frames the rule ties to a return at all (telemetry names them, evaluation only).
