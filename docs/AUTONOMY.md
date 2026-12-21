# Unattended research on the workstation

The [blank-save campaign](RESEARCH_TEAMS.md) runs from this checkout through
[star_watch.py](../scripts/star_watch.py). See [campaign operations](RESEARCH_TEAMS.md#operations)
for controls. The earlier cycle supervisor and travel study have separate records.

## Live dashboard

Open [Couch Research on the workstation](http://100.126.86.116:8765/) from a Tailscale device on the same account, or [localhost](http://127.0.0.1:8765/) on the workstation. The read-only service listens on loopback and the workstation’s Tailscale interface. It checks the tailnet user and source address. It has no public listener, write route or job controls. Keep the laptop connected to Tailscale. The service runs independently of the research timer. Check it with `systemctl --user status agent-dashboard.service` and stop it with `systemctl --user disable --now agent-dashboard.service`.

- **Activity** follows the newest cycle, including the active role, public updates and case for the current test. Open a role for its full report. The owner can see progress. Every new research session is told to report its objective, uncertainty, observations and next test. Model deliberation and raw tool input and output stay off the dashboard.
- **Evidence** opens the original assignment at the base commit, protocol, latest written report, films, contact sheets, critiques and independent audit. Arrows browse the gallery and clicking an image zooms. A local judge score is provisional. The independent audit and committed record determine how to interpret it.
- **History** opens earlier cycles. Use **Return to latest** to resume live tracking. The assignment and recorded result come from the corresponding commits. Workstation resources always describe the present machine.

The activity feed refreshes every eight seconds on visible pages. The gallery lists up to 500 recent images and videos per cycle. CPU and RAM refresh every two seconds. The core grid groups Linux threads by physical core. The research line shows equivalent logical CPUs used since the previous sample and total CPU seconds for the supervised job, including its children. One busy thread on this machine is about 0.78% of host capacity. Remote inference can leave the workstation idle. Select a cell to see the thread IDs and their mean busy fraction. RAM use is total less available memory. GPU readings are cached for up to 24 seconds. Counts are derived from supported launch and completion records, never from video length or planned assignments. Unknown means no recognized measurement. Body-hours can be partial until the record closes. See **Sources** for coverage. A timer check is an opportunity to run, subject to the lease and resource guards. The dashboard flags missing or changed protocols, inconclusive audits, budget overruns, stalled reporting, stopped services and holds. It cannot infer that a hypothesis is true or detect every form of drift.

For a new installation, place the dashboard unit in `~/.config/systemd/user/`, reload the user manager and enable it. On a machine without Tailscale, omit `--tailnet` from the dashboard command to use loopback only.

## Earlier research cycles on codex/research-loop

These commands apply only to the earlier timer and its separate research worktree. The D157 audit hold remains in place.

From `~/agent` use `python3 scripts/lab_cycle.py status`. The [status](../runs/lab/autonomy/status.json) points to the current folder. The [latest digest](../runs/lab/autonomy/latest.md) appears after the first completed decision. Each folder keeps the assignment, peer advice, stage logs and usage, evidence, audit and director's summary. The current scientific question is in the research worktree's RESEARCH.md.

- To pause after the active cycle, run `touch runs/lab/autonomy/PAUSE`.
- To resume from a voluntary pause, run `rm runs/lab/autonomy/PAUSE` then `systemctl --user start agent-research.service`.
- To disable new starts, run `systemctl --user disable --now agent-research.timer`. To halt the running cycle as well, stop only `agent-research.service`. This interrupts its own process group and leaves its evidence for inspection.
- For startup problems see `journalctl --user -u agent-research.service -n 40`. An interrupted or held cycle blocks replay. Inspect its last state, logs, active PIDs, budget and uncommitted changes before intervening. Preserve every attempt. Never reset the checkout to make the check pass. After deliberate recovery, record a recovery note and the reconciled commit in that cycle's state.json and mark its stage complete. Check both ledgers before re-enabling the timer.

## How the earlier supervisor handled a cycle

An interrupted preparation can continue in the same cycle only after manual review confirms zero game launches, no lock, no sealed source, no active worker and a complete methods review. Preserve the original inputs, partial drafts, CLI logs, state and entire evidence directory under `interrupted/` in that cycle. Leave the original methods critique in place and provide the correction in `prelock.md`. Record the reason, zero starts, current draft and review hashes in the cycle state's `recovery` record. The explicit `resume preparation` stage invokes the eligibility checks and [verification](../scripts/lab_cycle.py) before a fresh implementation session on the same draft with empty evidence storage. It never occurs automatically on failure. Preserve and report both sessions and all costs. Once locked or launched, a study is ineligible.

The live roster is recorded per cycle. Earlier cycles retain their original assignments. Starting with D157, two independent scientists read the same evidence in parallel with the implementation. A separate auditor and director follow.

| Role | Provider | Responsibility |
|---|---|---|
| Experimenter | Gemini 4 Neon Extra High | Sole code writer. Inspect real play, lock the experiment, collect data, learn, run frozen comparisons, preserve evidence and report misses. |
| Alternative hypothesis | Gemini 4 Neon High | Reframe the question, propose a rival and give a different measurable prediction. Separate tool-free Antigravity session with credit fallback disabled. |
| Methods reviewer | Claude Opus 5.5 via Claude Code | One short critique of the plan and the last result. No tools. Runs concurrently with implementation. |
| Evidence auditor | Claude Opus 5.5 Extra High | Fresh, read-only session. Reconstruct results and inspect actual gameplay before reading the experimenter's interpretation or the initial review. |
| Research director | GPT-6.3 Astra Ultra | Decide what the evidence supports, update the five research records and fund one study or close the line. No experiment code. |

The D157 rival review had already completed on Hydrogen when the owner specified Neon for all Google research roles. Its original attribution is preserved. Future Google research calls use separate Neon sessions with different questions. Reserve Hydrogen for potential player-side work during training. Such work requires a declared experiment with costs, a comparison without its help and a frozen test without paid calls. No remote model controls evaluated play.

Before locking, the implementer checks for both critiques and records how they affect the design. The director compares their predictions to the evidence and preserves unresolved alternatives for the next cycle. Late objections can affect interpretation only. Any extra guidance in a cycle’s postlock.md is visible on the dashboard. Reviews cannot change a locked endpoint.

Astra is the backup read-only auditor when an Opus audit cannot be obtained. The supervisor preserves the incomplete artifacts and records the switch in the roster. A completed negative, inconclusive or hold verdict never triggers rejudgment. There is no Astra implementation fallback. Fable is reserved for exceptional, separately considered scientific questions. No routine Fable calls.

If Claude's subscription protection cannot be verified, the supervisor records the incident in `runs/lab/autonomy/CLAUDE_HOLD`. While present, the long Claude audit is disabled and the signed-in read-only Astra auditor is used. No review of the held experiment is repeated. Archive that marker only after verifying subscription coverage and disabled overage. A quota reset alone cannot verify protection.

The owner's explicit request to use the Claude subscription is recorded separately in `CLAUDE_PLAN_REVIEW`. With this opt-in, the short reviewer uses one standard-speed, tool-free Claude Code turn on the signed-in Max or Ultra plan. Before each call the CLI must expose the local /usage panel with less than 75% used on the weekly window and any displayed session window. A missing reading skips the role. After the call the CLI must identify the requested model and confirm that no overage was used. Unexpected responses suspend future short calls via `CLAUDE_REVIEW_HOLD`. There is no API key or purchase. This preflight is a reserve check, not a provider-side spending cap. Usage credits can be enabled at the account even when a request was included. Disabling usage credits in Claude settings is the stronger account-level guarantee. Removing the opt-in restores the original methods-review rules. A short review never clears either hold.

For an older cycle held during an incomplete Opus audit, preserve the held state and inspect the branch, source, evidence seal and role files under the lease. Only if the original seal matches, no verdict or usage record exists and Claude is held, set the interrupted cycle's stage to `resume audit` in its state and status files. Keep its original base, error and failed stage. The supervisor verifies the seal again, archives the incomplete audit, and starts the read-only fallback and director. It skips implementation, gameplay and the methods review. A failed fallback, changed evidence or recorded verdict requires review.

The supervisor checks the branch, files, code hashes and append-only ledger changes before committing locally. A clean negative is a valid result. A safety or integrity hold requires investigation. No automatic model promotion or push.

### What warrants more play

Starting with D142, the audit records credibility on its first line. Only an explicit `GAIN` on line two of an `ACCEPT` audit credits an advantage in frozen gameplay with matched controls and retention. Missing proof defaults to no verified gain. The result, gain flag and funding decision are separate in the cycle state and digest. None measures learning speed by itself.

The director appends a `funding` object to the decision row. Include `kind`, `evidence`, `mechanism`, `player` (what the player learns to decide), `rival` and `falsifier`. Use `extend` after a verified gain, `repair` for a worthwhile inconclusive comparison or `redirect` to change the mechanism that failed. A `hold` needs only `kind` and `evidence`. It commits the result without requiring a replacement assignment and blocks the handoff and timer. A review of a failed study can justify stopping the line. The supervisor checks eligibility and rejects a redirect with the same mechanism name. The reviewer and director must judge whether the proposed change is substantive.

For a deliberate redirect between cycles, pause dispatch, verify the lease is free and the research checkout clean, then replace the assignment and append one sequential decision with `funding.kind` set to `redirect` in the same research commit. Leave the prior cycle intact. A held cycle requires an explicit recovery review. Preserve its original state, verdict and audit. When later records have been integrated, the operator can record an independent reviewed redirect under `runs/lab/autonomy/redirects/<held-cycle>.json`. Bind the original state and audit hashes to the integrated descendant and the exact next commit. Only a new assignment with a single funding redirect at that commit is eligible. The reviewed study stays held. There is no automatic release, replay or reset. See the D157 record under `runs/lab/autonomy/supervision/research-20261220`. From the supervisor checkout verify the exact base and question before resuming.

```sh
PYTHONPATH=scripts python3 -B -c 'import json, lab_cycle as l; p=max(l.LAB.glob("cycle-*/state.json")); s=json.loads(p.read_text()); print(l.reviewed_redirect(p,s) or l.admission(s), l.assignment().splitlines()[0])'
```

A clean service exit emits an `OnSuccess` event. The handoff unit checks for a completed decision, matching commit, clean research checkout, enabled timer and no pause. It claims the decision once via the cycle's `handoff.json`, then dispatches the next eligibility check. If a cycle failed or was held there is no immediate rerun. The timer remains a fallback after ten minutes of inactivity for resource limits, missed dispatch or restart. A waiting check cannot trigger another check by itself. Use `journalctl --user -u agent-research-handoff.service` to verify dispatch. Install the service, handoff service and timer from `scripts/systemd/` together.

Admission depends on the available allowances and resources. Prior completed cycles do not consume launch slots. Require idle GPUs, no native game detected, at least 400 GB free, a clean dedicated checkout and a shared OpenAI weekly meter below 75% used. The supervisor rechecks OpenAI capacity before audit and direction. Neon needs at least 25% remaining in both weekly and five-hour Gemini buckets before a cycle is admitted. Unavailable quota data delays admission. The Claude review and audit use separate limits on turns and estimated usage. The auditor verifies the actual subscription mode and requires both image and command use. These are admission checks. They cannot enforce a provider-side spending limit during inference. The supervisor never supplies API keys, buys credits or retries with paid APIs. Keep account-level paid fallback and automatic reload disabled. The Claude CLI reports overage status after the request. The account controls when it switches to overage.

The service runs under runs.slice with an 88 GB memory ceiling. Neon, the auditor and the director can finish long studies without a cumulative wall deadline. Two hours of silence on a role's CLI event stream trips an inactivity guard. The single-turn methods review has two hours and receives the charter, the full assignment and the latest result and decision. Individual lab commands still have a 1,500-second ceiling. Split long collections into checkpointed batches before locking. Never retry an interrupted start.

Each experiment gets the smaller of its own budget and 12.8 simulated plus real body-hours, including pilots and partials. The implementer and auditor reconstruct this from evidence. Account separately for elapsed time including review and scoring. The lease serializes this service only. No cleanup of existing evidence is automatic. Colab is outside this loop. Preserve controlled real-time evaluation on the workstation.

The local command tools use Landlock and seccomp on this Linux workstation. Providers use the signed-in CLIs. Native command and edit tools are disabled. Neon uses an isolated CLI workspace and views only staged copies of images exported from the lab. Its progress tool sends public updates to the dashboard. Raw model streams are never published. A worker can access the dedicated workspace, existing run evidence and installed dependencies. Writes are limited to its worktree, fresh evidence, private scratch and required device access. The auditor has scratch only. The director can update only the five existing research records and scratch. The supervisor compares source, protocol and report hashes, the audit digest and evidence file metadata before allowing a local commit. Metadata checks on large files do not verify their contents. The sandbox permits the game and controller to communicate over local sockets. It is a guard against accidental damage, not a hostile-code security boundary. Keep untrusted repositories and downloads out. Real-time reports must include any timing cost of the supervised environment.

## Research throughput

Optimize for independent, interpretable decisions that improve the learner. Track frozen saved awards, retention, body-hours to competence, failed hypotheses retired, cost per decision and how often a human supplied a missing choice. Never claim progress from agent count, code volume, quota consumption or a larger number of trials. A stopped measurement must explain what observation changes the next design. Compare each lock with its assignment. Extra diagnostic checks cannot become new stopping conditions just because they seem prudent. Document genuine technical dependencies before collecting data and retain unfavorable outcomes.

## What would transfer

The scientific test is a reduction in the cost of acquiring an unfamiliar task through own experience, with earlier capabilities retained. Compare the same objective, match starting skills, count failed returns and show the advantage survives removing the teacher. Explicitly separate approach, intervention, follow-up and saved outcome. If two consecutive decisions hit the same obstacle, the director must justify a different mechanism or cheaper falsifier.

Games can test perception, prediction, experimentation, memory and recovery. They cannot establish physical transfer. In a later robot study, define useful work at the task boundary and measure force along displacement, for example lifting a known mass through a measured height. Record work in joules, total energy used, success, acquisition time and human interventions separately. Motion alone, holding a load still, and energy expenditure are different measurements. Do not reward the agent for doing more unnecessary work.

### Scientific oversight during a draft

Use a fresh `review-NN.md` in the cycle directory for a specific methodological problem while the protocol is still open. The implementation worker receives a pointer on its next command or progress call. It sees no automatic suggestions for controls or routes. Keep the original reviews and preserve investigator contributions. After the protocol hash exists the worker receives no further notices. Use the existing post-lock review path for the director only. The assignment and outcome definitions stay fixed.

A completed HOLD audit can stop a cycle before a result commit exists. Leave the original cycle and status intact. Under the lease, verify the original snapshot, preserve the sealed source byte for byte and record one result and one hold decision in a direct child of the study base. To bind a later reviewed redirect to that record, include the full archive commit as `archive` and the hash of the original `integrity.json` as `integrity` in the review. The supervisor checks the ancestry, append-only records, source bytes, report, protocol and inventory. An interrupted experiment, a failed audit without a verdict and a changed seal remain ineligible.

## Six-hour workstation review · 20–21 December 2026

The travel study finished its six scheduled reviews. Its launcher and timer definitions are
archived at commit `6e926fe7`. The [dashboard reader](../scripts/lab_shift.py) still reads the
[original reports and receipts](../runs/lab/situated/20261220/travel/).

The field pilot stopped after its three batches when memory was exhausted. The original evidence remains incomplete. An [independent audit](../runs/lab/situated/20261220/travel/field-audit/README.md), a [separate diagnostic](../runs/lab/situated/20261220/travel/incident/closeout.md) and an explicit review by the lead closed the failure. Only that exact sealed record and a finished, separately authorized joint2 successor allow further field work. No other failure inherits this exception.

The dashboard publishes a critique only with a matching model and an allowed subscription receipt that confirms no overage. “Review posted” means a pointer was written for the assigned analyst. Check that analyst's report for evidence of use. The next lead sees assignments added after dispatch, the verified critiques, and independent checks in `incident/field-review.md`. Compare predictions with results. Treat an after-the-fact analysis as exploratory and preserve the original experiment and its outcome definitions.

## Current research and cycle history

With the private `briefing/teams` marker present, the dashboard root and `/api` open the research overview. The field card uses validated totals from the active study ledger. It labels automatic sixth-star detections as candidates. The dashboard reads current worker services, the review timer, reports and published gameplay independently of the earlier cycle supervisor. Each explicit `/api/cycle-…` request opens a historical record, including the most recent held cycle. Its warnings remain available through History.

The team map connects the independent Claude critiques with the Neon investigations and the subsequent tests. Open a team for its prediction, updates, findings and outstanding question. Short editorial summaries in `briefing/summaries.json` are keyed by team or check number and pinned to the SHA-256 of the corresponding findings or lead review. If the file changes the dashboard falls back to the report. The paired results expose aggregate counts only. The last of the six hourly reviews is report-only. Workers can still be finishing their assigned studies when the timer expires.

## Continuous blank-save campaign

The current dashboard reads [blank01](../runs/lab/stars/blank01) alongside the archived travel study. The only prior experience available to the new workers is the clean [effect learner](INDEPENDENT_LEARNING.md), its three randomized blank practice batches and their descriptions. The lab tool sandbox separates these files from the assisted histories, prior save files and examination records. The original travel audit that ended without a final message has a separate [sealed closeout](../runs/lab/situated/20261220/travel/incident/effect5-review/brief.md). It remains incomplete.

From Round 7 the [research teams](RESEARCH_TEAMS.md) compare competing architectures. The
[supervisor](../scripts/star_watch.py) checks independent jobs locally about every 30 seconds.
The previous serial rounds are read-only. Their original reviews remain available as evidence.
Only the integrator can run the game. The research guide covers operator controls, subscription
guards, recovery and independent review.

The first batch uses empty power-ons. The [collector](../scripts/star_practice.py) hashes the final ordinary battery files and rechecks the parent receipts, wire commands and images before another ordinary boot. File contents never supply labels. The [receipt counter](../scripts/star_evidence.py) separates provisional counts from independently reviewed saved stars. A verified save requires an actual pickup confirmed on video, a linked ordinary reboot and a completed independent audit. Counts across parallel bodies never add together. A reviewed save is a research milestone. General competence requires a separate comparison on fresh frozen real-time starts with retention and timing. The terminal review must also confirm the game's ending before the campaign closes.
