# Choosing the next investigation

Run from the repository root. The [agenda](../scripts/swarm_agenda.py) adds a work queue to
the workstation's existing `swarm.build` team. The CLI reads earlier runs without changing them.
For example, see how a reviewer caught interference between two experimental conditions.

```bash
~/venvs/gpu/bin/python -B -m scripts.swarm_agenda brain --find glyphperm
```

In [the original exchange](../runs/lab/swarm/brain/open/record.jsonl#L430), Gemini changed
the control so that it could no longer overwrite the real component. Codex then noticed
that skipping those cases might give the control fewer opportunities to learn. The useful
next question is whether the two versions still differ when both see the same observations.
The original run predates the queue. No outstanding tasks have been inferred from its chat.

## How work moves

The operator chooses a problem and a time budget. Workers propose explanations independently.
The existing lead reads the proposals, measurements and outstanding questions, then assigns
the initial jobs and cross-provider partners. Workers receive the queue protocol with those jobs.
When available, each chooses the cheapest test likely to change a decision. A question can
come from a failed test, contradictory measurements or an unresolved review.

The host creates `./task` beside `./tell` and `./board` in each worker's room. Only the host
writes `open/record.jsonl`. It identifies the sender by inbox, checks ownership and appends
each accepted action under the existing lock. Changes appear in the board and ordinary news.
Resources, code review, experiment locking and promotion stay with the original harness.

These example commands run **inside worker rooms**. The numbers illustrate a hypothetical
continuation. Replace them with line numbers from the team's own record.

```bash
# Codex finds an unresolved review and opens a task. Suppose the host returns #620.
./task find glyphperm
./task open 436 "Do both versions see the same history?" "Compare the eligible observations before each decision."

# Claude claims it and cites a measured run.
./task take 620
./task report 620 651 "The control skipped updates when both components were active."

# Gemini claims the review and refers to a separate check.
./task take 620
./task confirm 620 677 "The second trace reproduces the missing updates."
```

Use `./task dispute 620 677 "what contradicts the finding"` to reopen an investigation or
`./task release 620 "what is missing"` to return a claim. One worker can hold one task.
Claims expire at round boundaries. Questions, reports, objections and resolutions persist.
Search for `task 620` to recover the history. A different provider and a separate citation
are required to close a question. They cannot establish that the citation supports the claim.
Read the source. No task changes the player or grants permission to run an experiment.

## Trying it

The offline tests use simulated workers and temporary records. With the local harness present
they also exercise its real request, inbox, log and reply code.

```bash
~/venvs/gpu/bin/python -B -m pytest -q scripts/test_swarm_agenda*.py
```

Only `--build` starts a team. It uses the locally installed `swarm/` source, existing provider
logins and the problem's judge. The following optional rehearsal uses the existing CPU exercise.
It consumes provider quota. The original wrapper's memory cap is included here explicitly.

```bash
~/.local/bin/capped --max 80G --name swarm-agenda \
  ~/venvs/gpu/bin/python -B -m scripts.swarm_agenda queue-pilot \
  --build toy --rounds 1 --minutes 25 --settle 0 --each 1 --cards 0
```

One worker per provider is the default. Lead, restart, review and summary calls are additional.
Minutes limit the working round. Startup, evaluation and summaries can take longer. The
harness estimates subscription usage. It does not guarantee a billing ceiling.

```bash
~/venvs/gpu/bin/python -B -m scripts.swarm_agenda queue-pilot
swarm status queue-pilot
swarm stop queue-pilot
```

Use the agenda launcher with the same name for additional rounds after normal completion.
The launcher respects a run's STOP file and the lab PAUSE at startup. It refuses to adopt
ordinary runs. Its workstation lock covers agenda launches only. Avoid concurrent native
builds that use the same GPUs or data. Ordinary `swarm build` has no agenda extension.

Use a judge consistent with [the charter](../AGENTS.md) for player research. The current
`play` brief describes placement in practice worlds, which conflicts with H4. A queue
rehearsal measures coordination only. To assess research value, compare with independent
workers at equal total cost, tracking reproduced findings, false alarms, elapsed time and
which experiments changed. Only frozen real-time play can establish a better player.
