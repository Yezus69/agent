# Autonomous research director

Give a program one objective and a finite allocation. The director can change mechanism, stop a
study, repair an invalid comparison, order an independent replication or leave compute unused.
It does not merge code or promote a checkpoint. All work stays under `runs/lab/director/NAME`.

## Operating the program

Use the system interpreter for supervision. It has the terminal library used for Claude quota
checks. The restricted experiment shell uses the GPU Python environment. Run from the checkout root.

```bash
/usr/bin/python3 -B -Es scripts/research_director.py init general --board brain \
    --calls 16 --pilot-minutes 20 --gpu-minutes 60
/usr/bin/python3 -B -Es scripts/research_director.py status general
```

Initialization is local. Do it once per name. The default goal comes from AGENTS.md.
Use `--goal` or `--goal-file` for another objective. Omit `--board` to work without the local
swarm. With it, the director reads proposed ideas and open questions from the named board.
They can suggest investigations. No source run is resumed. The director uses the tracked
learner at the recorded Git commit and the strict game adapter. The local `swarm build play`
benchmark uses placement and is ineligible under H4.

**Running uses subscription allowances and can start training and gameplay.** This command
keeps the supervisor running after disconnect and returns the terminal immediately.

```bash
systemd-run --user --collect --same-dir --unit=research-general \
    /usr/bin/python3 -u -B -Es scripts/research_director.py run general
```

For a foreground single decision, use `/usr/bin/python3 -B -Es scripts/research_director.py run general --once`.
The unrestricted loop retries temporary resource waits every minute. A single decision returns
on a wait. Both resume recorded steps without resending delivered requests.

```bash
/usr/bin/python3 -B -Es scripts/research_director.py status general
/usr/bin/python3 -B -Es scripts/research_director.py stop general
```

Stop takes effect at the next provider boundary. An active step can run until its deadline.
To resume after your own stop, move the program's STOP file to a dated name and run again.
The lab-wide `runs/lab/autonomy/PAUSE` and `runs/lab/director/STOP` also prevent new dispatches.
Respect holds set by other sessions. A scientific stop records a reason and ends the program.
When funding runs out, `fund general --calls 8 --gpu-minutes 30` on the same CLI adds an
allocation without changing the goal or losing the record. It never starts workers.

## What happens in a round

1. **Codex chooses.** A fresh read-only session sees the goal, available resources, prior decisions,
   failures, current code, allowed replay and previous experiment artifacts. It selects a concrete
   change to what the learner can do, names the rival and states what would disprove its prediction.
   The supervisor locks this in `round-NNNNNN/contract.json`.
2. **Claude challenges.** A tool-free review receives the proposed mechanism, related precedents
   retrieved from FAILED.md and both ledgers, and the current directions. It can reject a relabeled
   idea, a proxy, an impossible experiment or a weak control before any GPU reservation.
3. **Gemini implements and tests.** The worker gets an isolated copy of the source, a private
   evidence directory, and the approved CPU, single GPU or single GPU plus strict game grant.
   Earlier code and artifacts are read-only. No automatic merging means the worker must explicitly
   carry forward the relevant improvements. The program records a separate reservation for every
   provider step, even if interrupted.
4. **Fresh Codex audits.** The auditor gets the contract and raw artifacts without the author's
   final narrative. It checks the control, exposure, transmissions, images and later outcomes.
   `decision.json` records the result, cost and what would change the decision. The next round can
   switch direction without an operator.

| Observation | Spending decision |
|---|---|
| No eligible exposure, broken measurement or inconclusive sample | Repair the prerequisite or switch. The mechanism remains unresolved. |
| A valid test contradicts the prediction | Retire this setup. Reopening it requires an explicit changed test and independent review. |
| Offline improvement or diagnostic signal | Another pilot at most. |
| Audited behavioral advantage | Replicate on fresh paired starts within the pilot ceiling. |
| The replication also holds | A larger independent comparison of the same mechanism is eligible within the remaining budget. |

The distinction matters. [808 attempts](FAILED.md#L615) produced no eligible test of one intervention.
[A better prediction](FAILED.md#L523) coincided with worse gameplay. An [earlier research loop](FAILED.md#L660)
spent five hours for 93 gradient updates. Track the cost of acquiring and retaining an unfamiliar
ability, including failed returns. Do not credit the director for producing paperwork.

## Limits and evidence

- A call is a provider session, potentially many model turns. Sixteen calls allow four full rounds.
  Four calls must remain to open a new round. A veto costs two. CPU steps and initial experiments
  use the pilot time limit per step. GPU minutes are full wall-time reservations for the single
  allocated device, including setup. Unused time on a dispatched job is not returned. The user service
  bounds each worker tree and applies an 80 GB memory limit. Quota preflight is separate from billing.
- The supervisor waits on conflicting leases, GPU processes, the native game and known swarm build
  services before GPU dispatch. Other launchers may not honor those locks. Keep timed benchmarks
  separate from live play. Raw material remains local except for the evidence provided to the signed-in
  research models. No paid model belongs in the deployed controller.
- For larger funding, the auditor must inspect a cited gameplay image. The supervisor checks
  `comparison.json` against the reserved seed set, binary outcomes for all starts, gains over both
  controls, demonstrated retention, reported rate of at least 10 Hz, latency, body-hours and zero paid
  test calls. See [the contract and validation](../scripts/director_decisions.py).
  These checks cannot establish authenticity, statistical power, novelty or genuine learning.
  Review the recordings, actual controls, trial independence and learning curve before a claim.
- The [agenda](SWARM_AGENDA.md) and [director](../scripts/research_director.py) can share questions.
  The director keeps its own evidence and uses sequential decisions so a reviewer can veto expensive
  work. It never starts the untracked swarm harness, rewrites the old campaign or edits the lab ledgers.
