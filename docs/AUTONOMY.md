# Unattended research on the workstation

The research line lives in `~/.codex/worktrees/research-loop/agent`, branch `codex/research-loop`. The supervisor runs from `~/agent`. Only the research branch advances. The owner decides when to integrate and push. Keep the main checkout on a revision with the reviewed supervisor. Do not edit the research worktree or run a competing game or timing test during a cycle.

## See or interrupt work

From `~/agent` use `python3 scripts/lab_cycle.py status`. The [status](../runs/lab/autonomy/status.json) points to the current folder. The [latest digest](../runs/lab/autonomy/latest.md) appears after the first completed decision. Each folder keeps the assignment, peer advice, stage logs and usage, evidence, audit and director's summary. The current scientific question is in the research worktree's RESEARCH.md.

- To pause after the active cycle, run `touch runs/lab/autonomy/PAUSE`.
- To resume from a voluntary pause, run `rm runs/lab/autonomy/PAUSE` then `systemctl --user start agent-research.service`.
- To disable new starts, run `systemctl --user disable --now agent-research.timer`. To halt the running cycle as well, stop only `agent-research.service`. This interrupts its own process group and leaves its evidence for inspection.
- For startup problems see `journalctl --user -u agent-research.service -n 40`. An interrupted or held cycle blocks replay. Inspect its last state, logs, active PIDs, budget and uncommitted changes before intervening. Preserve every attempt. Never reset the checkout to make the check pass. After deliberate recovery, record a recovery note and the reconciled commit in that cycle's state.json and mark its stage complete. Check both ledgers before re-enabling the timer.

## How work advances

Each cycle begins from the committed assignment. Google Neon Extra High challenges the ML hypothesis and Claude Opus 5.5 challenges causal attribution. They see the short research brief only. They cannot issue controller commands, coach gameplay or write code. If a peer is unavailable the cycle records why and proceeds with the independent audit. Their advice cannot change a locked endpoint.

GPT-6.3 Astra Ultra starts in three fresh CLI sessions. The implementer locks the test, edits code, runs the experiment and preserves evidence. A read-only auditor checks films, recomputes results and challenges the interpretation. The director records a result and decision, and writes one bounded next assignment. The supervisor checks the branch, files, code hashes and append-only ledger changes before committing locally. A clean scientific negative is a valid result. A safety or integrity hold requires investigation. No automatic model promotion or push.

The timer checks again ten minutes after the service exits. The initial policy allows six starts in any 24 hours and 28 in seven days, conditional on idle GPUs, no native game detected, at least 400 GB free, a clean dedicated checkout and a shared OpenAI weekly meter below 75% used. Meter checks between Codex stages reserve room for completion. Google needs at least 25% in both reported buckets. These are admission checks. They cannot enforce a provider-side spending limit during inference. The supervisor never supplies API keys, buys credits or retries with paid APIs. Keep account-level paid fallback and automatic reload disabled. The Claude CLI reports overage status after the request. The account controls when it switches to overage.

The service has a three-hour wall cap and 88 GB memory ceiling under runs.slice. Each experiment gets the smaller of its own budget and 12.8 simulated plus real body-hours, including pilots. The implementer and auditor account for body-hours from evidence. This is a protocol limit, not a kernel-enforced meter. The lease serializes this service only. No cleanup of existing evidence is automatic. Colab is outside this loop. Preserve controlled real-time evaluation on the workstation.

The local command tools use Landlock and seccomp on this Linux workstation. Generic Codex shell access is disabled. A worker can access the dedicated workspace, existing run evidence and installed dependencies. Writes are limited to its worktree, fresh evidence, private scratch and required device access. The auditor has scratch only. The sandbox permits the game and controller to communicate over local sockets. It is a guard against accidental damage, not a hostile-code security boundary. Keep untrusted repositories and downloads out. Real-time reports must include any timing cost of the supervised environment.

## Research throughput

Optimize for independent, interpretable decisions that improve the learner. Track frozen saved awards, retention, body-hours to competence, failed hypotheses retired, cost per decision and how often a human supplied a missing choice. Never claim progress from agent count, code volume, quota consumption or a larger number of trials. A stopped measurement must explain what observation changes the next design.
