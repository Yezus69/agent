# COUCH

Read these two documents before changing the agent:

1. `docs/COUCH_HANDOFF.md` — the user's current mandate, diagnosis, retained learning state, operating procedures and run ledger.
2. `docs/COUCH_agent_architecture.md` — the complete original architecture and its data flow, numbers, milestones and gradient-ownership reference.

The user wants an intelligent learner implemented and demonstrated, not another assessment or a sequence of isolated bug fixes. The immediate behavioral sequence is castle entry, painting/course entry, boss completion and a Power Star, with evidence that practice improves behavior retained in student weights. Movement-only diagnostics are intermediate checks, not a substitute for that objective.

The user explicitly authorizes first-principles changes beyond the spec. Reuse the useful implementation; do not assume either that the existing design must work or that wiring is the only remaining problem. The spec is a preserved design reference, not proof of learnability or a prohibition on redesign. Keep that document intact and record intentional departures, mechanisms and measured outcomes in the canonical handoff. Original Appendix A/defaults and Appendix D are the baseline for checking changed behavior and gradients.

Constraints: frames, controller and brief only; no human gameplay demonstrations/routes, privileged-state training inputs or game savestates. The same architecture must learn different games through adapters; trained weights need not transfer between games. Two RTX 4090s, 10 Hz interaction, useful learning in hours. Pretrained open models and working memory are allowed; learned competence must live in weights. Owner telemetry is evaluation-only.

Build and validate complete paths from observation through action, credit, optimization, publication and subsequent behavior. Use bounded, meaningful checks and review before live runs. Do not equate nonzero gradients, low losses, teacher agreement, map-node completions or passing unit tests with learned gameplay. Do not silently discard learned state between experiments.

Use bash for tooling. Windows Python is `C:/Program Files/Python310/python.exe` (`/c/Program Files/Python310/python.exe` from bash). Set CUDA selection inside the Windows child environment; never use the 2080 Ti as a third learning GPU. The handoff contains the verified hardware map and launch paths. Do not run GPU tests beside the live actor/learner.

Keep changes small and direct: delete before adding, no unnecessary abstractions, no comments/docstrings in code. `rg` is unavailable on this installation; use the available fallback. Update `docs/COUCH_HANDOFF.md` instead of creating another competing handoff. Ignored `runs/learning_loop_20260914/` holds only the retained learning state listed in handoff section 5; older history is in git and in `C:/Users/Asav/couch_removed_20260915/`, not active instructions. `CLAUDE.md` delegates here.
