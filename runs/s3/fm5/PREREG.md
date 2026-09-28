# FM5: FM4 data + the post-practice films b6/b7 (Sight fix) and b8/b9 (pound Z-timing variants) (pre-registered 2026-09-28 13:02 CDT, before b8/b9 end)

Asked by the main session at 12:55: b6/b7 practice pounds landed beside the post (17 within 300 units, telemetry) but never on it (the pound
programs pressed Z 6 ticks after the jump); b8 (GPU 1, --pound-z 3,4,6,8) and b9 (GPU 2, --pound-z 3,4,6,8 --explore-act 0.5 --explore-near 90)
practise with timing variants. FM5 = reused FM4 data (b1..b5) + b6 + b7 + b8 + b9, the FM4 sampler with --act 40, 20 epochs, held out envs 20-23
of every run, control = shuffled chunks. Runs unattended from runs/s3/fm5/chain.sh (extraction on GPU 2 after each collection ends, per-file
sample parts, fit on GPU 2); tables land in runs/s3/fm5/tables.md.
Measures: held-out errors as FM4; the act-attempt table on held-out b3..b9 split by run, verb, Sight and Z delay of the played pound
(pound_zN = Z edge N ticks after the A edge); the paired bootstrap AUC difference FM5 - FM3 and FM5 - FM4; and, as a data statistic over all b6-b9
films, how many Sight pounds landed within 20 px of the post's top point (runs/s3/fm5/post_all.json, "sight" and "pound_zN" rows).
Expected: FM5 no worse than FM4 on b3/b4 goal queries (within 0.5 px); on b6-b9 held-out attempts AUC above FM3's. Landed pounds on the post
top: few or none (the telemetry count from the main session is the reference; "landed" here is a 20-px screen criterion on a flow-tracked point).
Kill: none needed (offline); if any stage fails the chain stops and tables.md is incomplete.

STOPPED 13:06 CDT by the owner's stop of all runs, before any b8/b9 sample was built; no FM5 exists.
