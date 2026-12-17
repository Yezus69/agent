# Handoff for the first research director session

Prepared 17 December 2026 against `e24b8c4e`. This is a snapshot of the owner's intent and the evidence available at that commit. The next session owns the scientific recommendation and the first edition of `RESEARCH.md` at the repository root. Check for newer results before deciding.

## What the owner is trying to build

Build one agent that can pick up an unfamiliar video game, learn through its own play from pixels, controls and a manual, and eventually outperform people. The eight-year-old analogy is about the useful knowledge a child brings on day one and how quickly they revise their understanding. A child can encounter an unfamiliar enemy, predict what will happen, get hit, work out what to change, try again and reuse that lesson elsewhere. The entire sequence is valuable training experience.

The long-term motivation is a humanoid that can learn new work even where nobody has demonstrated the task. Games make perception, spatial reasoning, experimentation, strategic planning and fast feedback inexpensive to study. Explain which capabilities might carry over. Physical contact, sensing and real-world learning remain separate empirical questions.

SM64 is the sole testbed now. Keep real campaign progression and ultimately all 120 stars in view. Stress-test proposed assumptions on paper against unfamiliar boss combat, changing human opponents in a battle royale, long open-world tasks and a robot in a new home. Do not add other games or toy environments during this phase.

The owner wants the strongest available general priors, including modern visual, video, language and embodied models. The agent should outgrow its teachers. Paid training help is acceptable when its value and falling cost are measured. Read [AGENTS.md](../AGENTS.md) for H1–H7, evaluation, preservation and hardware constraints. The owner's skepticism about sparse rewards and novelty reflects repeated failures here. Treat general claims about what can work as hypotheses.

Earlier discussions included OpenAI Skydive for streaming execution, Physical Intelligence π₁ for joint action and perception, SIMA 2 for improvement from experience, AdA for learning to adapt, and Lumine 2 and NitroGen for gaming priors. Look for newer and contrary evidence. Check training overlap before making claims about unfamiliar games. The [Lumine folder audit](../runs/lab/A27-lumine2/h2_contamination_audit.json) lists Elden Ring and PUBG. R1135 reports SM64 in a NitroGen data shard.

## The question to organize the program around

**Does experience on earlier objectives reduce the cost of independently mastering an unfamiliar objective while retaining earlier competence?**

Distinguish four results. An agent can start stronger, reach the decision more often, improve faster once there, or solve a task another learner never solves. Report which happened. Compare learners on the same withheld objective at equal additional budgets and measure their starting levels. Include the cost of getting back to the decision. Track saved progress, retention, elapsed time, body-hours, compute and teacher use. A comparison between two stars of different difficulty cannot establish a learning curve.

Name who chose the objective, recognized failure, proposed each alternative, evaluated the result and decided what to try next. Work performed by a coding agent or a researcher is part of the experimental method. Identify what the player has independently learned to do. The owner should be able to delegate the next investigation without supplying its solution.

## Evidence worth reading first

The [state history](STATE.md) is newest first. Search by result ID. Read [SCALING.md](SCALING.md), the relevant sections of [FAILED.md](FAILED.md) and the linked evidence. Check [results](../lab/results.jsonl) and [decisions](../lab/decisions.jsonl) for newer entries and contradicting evidence. Inspect actual play. Some older films were removed before this handoff.

| Result | What it supports and where it stops |
|---|---|
| R561, R1102, R1116 | A historical census recorded 99 pickups of one star in 15,232 mixed body-hours. An assisted campaign later reached three familiar awards from blank in 6/32 files. One unattended extension reached a higher field in 18/36 versus 0/36 parent and 7/36 shifted actions. The next extension failed. |
| R1140–R1141 | Local steering repairs and a stopping decision transferred in limited conditions. [One indoor attempt](../runs/lab/agency/20261217/one-attempt.mp4) produced 12/12 sign closures versus 0/12 from one outdoor attempt. The parent knew the approaches. Both used the same button. Transfer alone can leave no room to measure faster adaptation. |
| R1142 | [Continuous requests](../runs/lab/wide/20261217/continuous.mp4) improved from 72/156 initial to 106/156 on replication, with 92/156 for practiced fixed timing. Exact hidden delay recognition was 9/78 in both sequences. Visual feedback governed movement initiation. Most of each movement remained timed. |
| R1143 | [Reassigning earlier outcomes](../runs/lab/inquiry/20261217/corrected/visits.mp4) changed later decisions. Active selection, greedy selection, reassigned feedback and the parent each earned 0/12 new saves. Check whether any available experiment could have exposed a better choice. |
| R1144 | [Fourth award](../runs/lab/explain/20261217/real/audit/trained-clips.mp4) in 8/12 continuations from an earned three-star file, using an already learned award. [Race](../runs/lab/explain/20261217/real/audit/next-objective.mp4) started in 12/12 and won in 0/12 from four stars. All 12 race command streams were identical. The [deployed actor](../couch/brain/reconsider.py) selected among timed programs. The [investigator](../runs/lab/explain/20261217/ORIGIN.md) still designed and staged much of the search. |

The race is a useful candidate because the player can reach it reliably. It is open whether the problem is generating viable alternatives, perceiving their effects, choosing between them, recovering during execution, or something else. Do not assume a new strategy is necessary until the evidence distinguishes these explanations. A hardcoded race solution would defeat the purpose.

## What a useful first edition of RESEARCH.md should do

- Give a clear, revisable answer about where to concentrate the next month of effort. State what to keep, what to stop funding and which observation would reverse the recommendation.
- Compare genuinely different explanations using the same criteria. Include the strongest simple alternative. Check current primary research and its assumptions about data, resets, rewards, demonstrations, model access and scale. Explain what this workstation can actually test.
- Describe how information moves from an intended effect through action, observation, memory and revision into shared weights and subsequent play. Identify where every learning signal comes from, especially when the game supplies no reward.
- Connect the first discriminating experiment to an unfamiliar saved award and then to a second withheld objective. Specify comparable starting conditions, controls, a cost cap, success, failure and what a zero in every arm would leave unresolved. Include one short implementation assignment a fresh session can execute.
- Keep the document readable in one sitting. Link to the ledger for detail. After each consequential result, update the current belief, evidence for or against it, and next decision. Keep permanent constraints in the charter and experimental history in the existing logs.

No particular architecture, paper, model or prior session's recommendation is binding. The user wants independent scientific judgment, candor about uncertainty and a durable direction that survives context loss.
