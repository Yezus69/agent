# State (core, 2026-11-09 14:40, handoff): target Big Bob-omb on the Summit (D061). A learner paid for rarity of place reaches the mountain's foot on its own but has not climbed (R510-R513). RUNNING: O90-gen1 (to ~15:20) and O91-extra (to ~16:00), six rarity-paid learners; next = pool them into generation 2

## The owner's binding direction (his words in the transcripts)

- No LLM, no judge, no teacher, no cheating (H1-H7; 11-07/08). Coins are not progress: "a star does". Same code must beat all of
  SM64 and Bloodborne: no hand-written behaviour for one kind of goal. "No game change, sm64 is the game you need to figure out."
- 11-09 (D061): "get Big Bob-omb on the Summit star without cheating"; "i want over 50% odds of summit star, we are after beating
  the whole fucking game"; "your goal is to increase the odds. it needs to get a star and not just reach Bob-omb's mountain".
  He wants work and results, not explanations: lead with the result, failures in one line, never stop and wait idle.
- Odds given and kept (11-09): Summit star this week about 1 percent; basis: no body has ever been above ~1,760 after landing
  (summit 4,193), the climb has not been broken by anything tried, and the boss (grab from behind, throw 3 times) is untouched.
- Q4 (Terra-paid, 10-30) is outdated; cards since O50 run as instruments under owner overrides (D061 for today's).

## Where the system stands

- **Distance to the bar:** 1 of 120 stars ('Behind Chain Chomp's Gate', ~1 per 100 body-h, never learned); no rung passed.
- **Learns from its own HUD:** closed-form actor-critic (scripts/one.py Writer): coins +26-39 percent (R473/R474), stars never.
- **The climb (climb_read.py, after landing):** 204 course body-h of frozen play max 1,382; every arm today saturates at
  1,600-1,800 200-unit cells; ~7 percent of lives reach the mountain's foot (<5,500 from the summit), top height there ~500.
- **Place sense:** the trunk state standardized by net.fast_mu/fast_sd tells near from far ground across lives at AUC 0.92 (R505).
  The LLM-named place head is unreliable on BoB; a temporal InfoNCE embedding destroyed place (0.54).

## Day 11-09 (all evidence in runs/lab, sheets and maps in runs/lab/arrow-2026-11-09)

- R503 VN arrow-of-time sense: own stars yes (0.92), Chomp release no (0.60), pound no.
- R508/R509 VN: steering a frozen policy's practice engine by rarity (view or place) does not reach the mountain - the frozen policy
  caps the ground, whatever the goal choice.
- R510/R511 PP: rarity-of-place pay (--novelty-reward 0.001 --novelty-space state) takes the learner to ground its write-shuffled
  twin does not reach, two seeds: +10 percent cells, 217 learner-only cells (53 within 5,000 of the summit), 4.5x time near the
  mountain, closest 4,435 vs 5,486; contact sheet O85_learn_closest.png = Mario at the white rock slopes of the foot. No climb.
- R512 VN: the same learner continued with all state does not climb; R513 VN: its frozen weights without the pay do not explore -
  the effect lives in learning while paid. At the foot the policy change sits at its trust-region cap (logit RMS 1.0).
- Infrastructure: 2 of ~17 arms died on "SM64 shard did not answer in 300 s" after a failed game restart (two processes per GPU);
  rerun the arm (O88-shuf did). Saved state (net.pt, writer.pt, novelty.pt, frontier.npz) is written every ~15 min.

## Running now and exactly what to do next

- O90-gen1 (runs/lab/O90-gen1/20261109-133559): pre-merged O89 learn + O86 learn + O86 full (merge_write.py over O56's writer,
  merge_novelty.py) into start/; learn1 = 0.001 pay, learn2 = 0.003 pay + --write-cap 2.0, learn3 = 0.001 + rarity steering;
  100 live min; at the end it merges itself into merged/ and writes climb.json. At 48 min: no climb yet, healthy.
- O91-extra (runs/lab/O91-extra/20261109-141536): from O90's start/; x1 = 0.003 + cap 2.0 + steering, x2 = 0.01 + cap 3.0,
  x3 = x1 + --practise 60; 100 min; climb.json only (no merge). Camera presses 0.64-0.72 (farming line 0.85).
- When both end: record O90 and O91 (scripts/lab.py result); compare the six learners on lives above 1,600, closest summit
  approach and new cells; build generation 2 by merging all six over O90's start/writer.pt (merge_write.py <out>
  <O90>/start/writer.pt <six run dirs>; merge_novelty.py <out> <six run dirs>), each learner keeping its own frontier.npz
  lineage (O90-gen1.md is the template), with the winning lever in more arms; frozen read of each generation's merged net.pt vs
  the start and a shuffled lineage (O87-read.md is the template).
- If nothing climbs after two generations: the foot needs a capability, not more time - look at what the learner does there
  (high_sheet.py style sheets of the closest moments) before building; Q4's frontier found the spiral path once in 680 lives.

## How to run

- Every card: --frozen 1, --ev-pay 0 --write-progress 0 --death-cost 0; learners --write 1000 --write-from <writer.pt> --ckpt
  <its net.pt>; continuation adds --novelty-from <novelty.pt> --front-from <frontier.npz>. Instrument cards: max_hours <= 2.
- Lock-step uses all three GPUs; two processes per GPU run at 70-100 ms per tick (limit 150). Keep "scripts/one.py" out of
  inline python and sed commands (the charter guard blocks them); write cards with the editor.
- Climb: climb_read.py (after landing, load frames and entry fall excluded); post read: post_read.py; sheets: high_sheet.py.

## Weights

- Start network: runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt (trained with Terra on 11-05; allowed by H7).
- Coin learner, merged three learners: runs/lab/O56-three/20261108-013218/merged (base of every 11-09 learner).
- Rarity learners: O85-learn/20261109-095333/learn (to minute 82), O89-cont/20261109-114511/learn, O90-gen1 start/ and merged/.

## Code (380 tests pass on CPU, adapter tests deselected; test_novelty.py covers the rarity plumbing)

- scripts/one.py: Writer, StarSense, Population, History, Precursor, Novelty (--novelty-progress/-reward/-space/-yoke/-from,
  --front-from). Offline fits: precursor.py, precursor_jump.py, arrow.py, place_fit.py. Merges: merge_write.py, merge_novelty.py.

## Still true

- Post funnel (11-06): near the post 7,452 lives -> on top 342 -> pound 105 -> release 11 -> star 5.
- gamma 0.997 = 33-s horizon; actor credit about 1 s (write_lam 0.9); imagination ignores presses (R449-R452).
