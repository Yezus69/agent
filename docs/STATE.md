# State (branch `core`, 2026-10-25)

Read `AGENTS.md` (the charter) first, then `lab/QUESTION.md`. The full history is in `runs/review_2026-10-25/`: `REPORT.md`
covers why nothing learned, and `CATALOGUE.md` lists all 50 architectures. The last long state file is
`s4-int:docs/STATE.md` at 664f96d (830 lines). Keep this file under 80 lines. Results go to `lab/results.jsonl`, not here.

## Where the project stands

- No learned policy has taken a star. Learning from own experience worked only for frequent, self-sensed events (R001-R010).
  Every precise act at the Chain Chomp post came from authored code (R012, R013).
- The protected question is Q1 (rung B0): what blocks learning a precise, object-relative act. It is proposed and waits for
  the owner's ratification.

## What exists and is measured (use it; do not rebuild it)

- **Fleets.** Headless lock-step SM64 fleet: about 8,600 env-steps/s bare, about 1,100/s per GPU with the encoder. Real-time
  fleet (protocol v5). ViZDoom adapter (`couch/adapter/doom.py`), never trained on.
- **Perception.** Frozen DINOv3 ViT-B/16 tokens (PCA-64). Position is decodable from one frame; raw retrieval is view-bound
  (R011).
- **Controls.** Dyn f5 (baseline `f5_dyn`): walking learned by experiment (R008); a random-shooting planner over coherent chunks.
  Land-button permissions were repaired on 10-23 but are unverified on a launch command (Q1 C0).
- **World model.** JEPA v2 (baseline `jepa_v2`) is action-conditioned at 1-2 s (R010). Its live planner wiring never steered
  (R022).
- **Senses an agent may load** (no telemetry in labels, thresholds or selection): the lives reader (0.963 / 0.981), coins (39/40
  by eye; `runs/s5/loopon/VERIFY.md`), Dyn's air/stand from its foot head (it marks the ground under an elevated body, not the
  feet).
- **Not loadable until rebuilt as in `runs/s5/PROVENANCE.md`:**
  - self-sensed deaths (precision 1.0, recall 0.96-0.99), because the stored bits were admitted by telemetry precision;
  - hits (student.pt from local-Qwen labels, precision 0.83, recall 0.73), because the live decoder defaults were tuned on
    telemetry; revert to the pre-tune settings;
  - relative height (Spearman 0.79), because it was measured with the diagnostic-only avatar.npz and the run43 prototype.
- **Excluded as telemetry-contaminated** (`runs/s5/PROVENANCE.md`): crl_F, hurt8, the hit-decoder defaults, the run43 prototype,
  and the WM2 lineage trained on placed starts.
- **Stores.** About 1.65 TB of own play. The clean list is `runs/s5/learner/CLEAN_STORES.json` (13 stores, 732k rows, 740
  body-hours).
- **Thinker.** Codex CLI (Sol, Astra, Luna), about 8 s per answer, rate-limited. The local vLLM on the PRO 5000 is shut off; do
  not restart it.

## Open defects (fix before relying on the measurement)

- The route scorer's `before_death` counts blank level-transition frames as deaths (`scripts/drive.py:42`; R026).
- Real-time replay logs the chosen pads, not the acknowledged ones; real-time learning needs acks or a delay model.
- Every result before 10-02 rests on documents only; the raw data is gone.
- `scripts/lab.py` guard defects found after the hooks went live. Each fix needs the owner's logged go-ahead, because lab.py is
  protected:
  1. `remind` logs system notifications (subagent results) as owner prompts, so text planted in a subagent's output could pass
     the quote check. Skip prompts that start with `<task-notification>`, `<system-reminder>`, `<side-sessions-event>` or
     `<ci-monitor-event>`, or that contain `[SYSTEM NOTIFICATION`.
  2. A move of a protected file to `/tmp` is not blocked. Block `mv`, `rm` and `cp` with a protected file as the source.
  3. The words "git stash" anywhere in a command are blocked, including the read-only `git stash list` and quoted text. Match
     only a real `git stash` segment that is not `list` or `show`.

## Lessons with evidence (run `scripts/lab.py prior` before contradicting one)

- Value and consequence heads trained on logged play learn the scene, not the choice, unless the outcome is frequent in that
  play (FAILED.md, "The rule these entries teach").
- Harm-only objectives buy avoidance, not progress (R015).
- Appearance novelty is farmed through the camera (R019). Temporal-distance novelty is not farmed, but it is undirected (R020).
- Per-tick sampling at temperature 1 destroys behaviour the policy's mode holds. Use coherent chunks (FAILED.md, "Dithering").
- Drowning respawns Mario at the castle door, so score door-before-death, with the fixed scorer.
- One VLM "yes" over a candidate stream that is 99% wrong is not identity (FAILED.md, run41 identify looks).
- On-policy fine-tuning on a narrow target overwrote unpaid skills (R014; FAILED.md, "PPO on the one network").
