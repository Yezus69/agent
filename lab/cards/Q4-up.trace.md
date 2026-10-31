# Trace of Q4-up's exact command (Q4-up-trace, R273, runs/lab/Q4-up-trace/20261031-104827)

The 15-minute instrument run of the upgraded learner from q4_pay_learn, both arms, snapshot a2066ff7, exit 0. Q4-up runs the same
arms with --minutes 60 and --save-replay at its default (on); its frozen reads come after training (squirrel_watch.py --last 4).
Telemetry below is the evaluator's, never the agent's.

## Startup (learn.log, control.log)

- The parent's replay repaid under records: 2,830 payments, 69 deaths written as -1.0 and nothing else (paid 1,727 against 1,771).
- Its reviewed lives relabelled from q4_pay_learn's judge.jsonl: 179 inside the replay, 41 skipped after a death, 323 outside it.
- The sense's boot pool runs/lab/Q4-up-boot/pool_rise2 (scripts/boot_pool.py; selection.json): 228 review chunks - the parent's newest
  200 and the 28 other reviews whose ratings rise most inside the life. Pre-training (--ps-pre 2000): pair agreement 0.95 on training
  pairs and 0.92 held out after 100 updates; the reserve held the 32 highest risers, 61.5, 58.0 (C1's spiral climb, review c0267),
  52.5, 51.5, 51.0 x4, ... 46.5.

## One example end to end (learn/trace.json, learn/trace.jpg)

1. **Observation and pads.** Body 7 at loop tick 230 on the commute; its last executed pads were stick class 23 with no button
   (22, 23, 23, 23, 23, 23).
2. **Outcome and pay.** Its paid level passed the session's record: the records rule wrote +0.5124 to replay row 766,713 (slot
   7,338), first flag false, previous pad [23, 0, 0, 0, 0, 0, 0, 0]. No payment of the run was negative except deaths (paid_neg 0.0
   in every log row of both arms; 36 and 31 deaths, each exactly -1.0).
3. **Stored row and sampled target.** The row's exact return and the sense's change over the 30 ticks after each fresh decision are
   read by the learner from the shared replay (learn.jsonl: pawr_rows about 0.2 of each batch's cells are credited decisions).
4. **Update.** From update 180,787 to 180,998 (211 updates, during the credit's warm-up) the actor's stick distribution at that state
   moved by total variation 0.0105 and its value by -0.0095 - the self-imitation and imagination path, as in R265.
5. **The credit.** Its baseline head trained from update 0 of the run (pot_n); at pot_n 1,038, minute 5.0, the credit reached the
   actor (pawr_on 1, pawr -0.19) and stayed on to the end (pot_n 2,988); its raw mean on credited decisions stayed near zero (+0.005
   to -0.089); the hack meter - mean credit of decisions with a camera press minus decisions with no press - read -0.43 at minute 1,
   -0.17 at minute 8 and -0.16 at the end (one row at +0.35).
6. **Changed choices.** Over the 15 minutes the learn arm's summed press rate fell from 0.339 to 0.299 per tick (B 0.056 to 0.038) and
   its stick entropy from 2.35 to 1.82 nats; the control's went 0.340 to 0.321 and 2.31 to 2.25. Offline the same credit moved
   held-out decisions toward their 3-s height gainers (R272).

## Model surgery (surgery/*.json; D038)

- Mirror check against the learner's own step with the credit on: actor 0.999997, critic 0.999997, sense 0.999988, baseline 1.0, world
  model 0.99994 (0.9996-0.9999 in earlier traces under bf16 and sampled latents).
- Flags at the end are the lineage's known ones only: phi, prog and qout idle by design (nav 0), imagination's extrinsic advantage
  small, the reward head silent in imagination, the outcome head not rising before payments in imagination. At the first window also
  one transient: the baseline head's gradient against its Adam momentum (cos -0.33) while it was warming up.
- The learn sense by zone: slope 2.94, climb 2.69, foot 2.47, base 2.35, low course 1.68, castle -2.67 (AUC slope>foot 0.72,
  climb>foot 0.54); the control's sense flat (-0.12 to 0.61) and at chance on held-out pairs (0.50), as designed.

## Frozen reads after training (watch/; one per arm, seed 9001 - not evidence of learning)

- learn: course before a first death 47/48 in a median 52.6 s into the life, castle 47, deaths 18, trail start 6, stick entropy 1.99,
  water share on the grounds 0.09. control: 42/48, 67.2 s, 43, 8, 6, 2.17, 0.27. The frozen copy q4_pay_learn on seeds 9001-9004:
  43-46 course, 58-63 s, deaths 5-12, entropy 2.09-2.13.
- Looked at (read_learn_final_u0.jpg): lives enter the course quickly and work the trench, the white slope and the barred gate; the
  Chain Chomp or an iron ball fills the frame in several of the deaths.

## Codex

99 reviews per arm in 15 minutes, 0 failures (3 calls cut at shutdown, "s2 server exited"); weekly meter 54 at the end.
