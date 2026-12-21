# When does another mind improve the decision?

Start with the decision the learner is about to make. Ask what observation could reverse it, who has access to that observation and when it will be too late. Let the answer determine how the team communicates. Keep the user's goal fixed while the organization changes.

## Why separate contexts can help

In [the interview](https://www.youtube.com/watch?v=Ghu6Od2nCuA&t=3450s), Katelyn Lesse starts with reliable cooperation and accountability. Boris Cherny distinguishes finishing parallel work sooner from solving something a single agent could not solve with as much effort. He identifies independently formed judgments as a second possible source of improvement [around 1:00:54](https://www.youtube.com/watch?v=Ghu6Od2nCuA&t=3654s). Lesse explains [at 1:01:45](https://www.youtube.com/watch?v=Ghu6Od2nCuA&t=3705s) why different evidence, capabilities and working memories can extend the scope of a broad investigation. In [the final discussion](https://www.youtube.com/watch?v=Ghu6Od2nCuA&t=3911s), Lex Fridman frames communication as allocating attention and the guests consider allowing the model to organize its own helpers. These are design hypotheses. An attention analogy does not establish an equivalence to a trained transformer or an increase in intelligence.

## The experiment decides who talks to whom

1. One owner records the immediate choice, current strongest answer, rival, budget and result that would change the choice. Operational failures and missing observations take precedence over proxy rankings.
2. If the problem is narrow, a single investigator may be sufficient. Where errors may be correlated, form separate predictions on the same raw evidence before sharing conclusions. Where knowledge is distributed, send a question to someone with the missing context. Allow access to original observations. Include uncertainty and provenance.
3. Ask one experimenter to test predictions where they disagree. A single game lease serializes physical comparisons. A new role cannot give itself new permissions. Locked studies cannot change hypotheses or outcomes in response to later suggestions.
4. Record who got which evidence, which prediction changed and what happened under matched interventions. Give other investigators the contradictory evidence, including failures. If two agents would always make the same choice, consider spending the next budget on creating a missing option or finding an observation that might distinguish them.
5. Test the integrated decision against an equally resourced individual, the best contributor and simple pooling. Charge all observations, new attempts, compute and reviewer calls. A change that only lowers latency can still be economically useful. Report latency separately from decision quality.

[Routing](../scripts/lab_routes.py) implements the lead's choice of zero or more fresh investigations or targeted consultations with active ones. The seats enforce real resource limits and isolate writes. A fresh analyst can inspect every relevant record. The initial packet avoids priming them with the lead's favored answer. Independent prediction is a process instruction, not a guarantee of statistical independence. A bounded [hourly supervisor](../scripts/lab_shift.py) records the requests and deliveries and checks the lease, lock, spending reserve and evidence. It does not automatically retry failed studies.

## Applying it to a single player

In a new kitchen, the decision could be whether to start heating a pan. A family constraint may require clarification. A missing ingredient may require opening the fridge. A slowly setting omelette needs timely sensor feedback. The same uncertainty can require very different evidence depending on what action is still reversible. In a boss encounter, a cue needs to arrive before the commitment. Against an adaptive opponent, asking for evidence can itself expose the player. The person, request, physics and uncertainty determine the needed computation.

The deployed player has one fast action loop. Possible additional neural computation includes recalling a fact that has left the screen, predicting what a proposed interaction would enable, or reconsidering the current plan. The test of an additional context is whether a later useful outcome becomes more likely when its message arrives on time. Measure alongside no message, an equally costly unrelated message, always using the extra context, and one strong model with all the same data. Keep the fast loop independent of slow inference. No paid model drives an evaluated episode.

For the research team, a useful counterexample was the [equal-count study](../runs/lab/situated/20261220/resources/confirmation/README.md). Even knowing the future could not beat the best single option over those eight starts. More communication about which option to take could not help that menu. The next problem was creating an option or obtaining information earlier. This is why the single learner must also be able to initiate experiments on its own.

## Evidence from an actual dispute

The [interrupted pilot](../runs/lab/situated/20261220/travel/field-audit/README.md) had severe inactivity. One analyst suspected a recurrent state mismatch. Another implicated sharpening the action distribution. A [new, separately locked comparison](../runs/lab/situated/20261220/travel/context/protocol.md) varied both using the same weights and paired starts. On the original trajectories, shortening memory increased the estimated chance of a noncenter stick request by roughly 0.05 percentage points. Removing sharpening increased it by 2.44 points. The behavioral differences compounded in actual play.

| Policy variant | Noncenter requests in 46,800 decisions | Sustained new award |
|---|---:|---:|
| Original | 883 | 0/13 |
| Latest 16 recurrent inputs | 958 | 0/13 |
| Unscaled logits | 18,120 | 0/13 |
| Both changes | 17,982 | 0/13 |

All four conditions used the same 13 exposed training starts. [Integrated results](../runs/lab/situated/20261220/travel/context/summary.md) and [real gameplay](../runs/lab/situated/20261220/travel/context/matched.mp4). This changes where to spend the next investigation. Restoring motion did not establish purposeful control. It says nothing yet about the success of a higher-level architecture.

The [research panel protocol](../runs/lab/situated/20261220/travel/panel/protocol.md) compares extended individual analysis with cross-model synthesis on the sealed answers to this question. The experimenter knew the outcomes. The panel received all earlier evidence and no results of the intervention. Equal call counts do not imply equal token expenditure. One forecast exercise cannot settle which organization works best on an open research programme.

## The first topology test did not show a gain

On [the twelve paired forecasts](../runs/lab/situated/20261220/travel/panel/README.md), Fable and Neon already agreed on direction in every case. Discussion changed none. Mean squared probability error was 0.18135 after mixing their answers, 0.18096 after separate extended reviews and 0.17982 when simply averaging the two first judgments. Lower is better. Both mixed and serial paths cost three calls each, with unequal token use. These are correlated predictions from one experiment.

The shared error was more valuable than the votes. Both models slightly favored shorter memory for the amount of motion using ordinary sampling. At identical inputs and identical random draws, the short memory produced more noncenter requests on average. When the policies acted, the full memory produced more on 9/13 starts. The [follow-up](../runs/lab/situated/20261220/travel/context/path_check.json) reconstructs each actual stick draw and compares both memory variants on both sets of observed histories. The average fixed-history difference was 348 requests in favor of shorter memory, while whole-game behavior differed by 138 in favor of full memory. The observed histories accounted for the reversal in this decomposition. It does not establish why they diverged or a gain in the game.

The lead now asks for the observation that could overturn shared assumptions. A researcher predicting the next action and one predicting its further consequences can be useful even with identical raw evidence. A second vote about the same next action bought little here.

## What changed after the separate reviews

The [methods analyst](../runs/lab/situated/20261220/travel/rival4/evidence/findings.md) recorded a prediction before seeing [Opus’s critique](../runs/lab/situated/20261220/travel/council/methods.md). The analyst adopted a common starting point for credit. Compare both trajectories starting at the same observed difficulty, including the cases where the player never escapes. The analyst also tested the reviewer’s assumptions. All 13 disturbed pairs had matching visual inputs and sent controls through that point. One proposed success criterion credited a coin even though the player died inside the same 30 seconds.

In the retrospective comparison, 26 pairs reused 13 seeds. The two players never differed on the 30-second progress indicator across the 16 pairs with a spatial trigger. Of 122 interventions in the recovery arm, 121 were confirmation taps. The sole directional escape ended in a fall. This gives little information about whether a competent spatial correction would help. See the [recorded cases](../runs/lab/situated/20261220/travel/rival4/evidence/audit_key_cases.jpg). No new star was demonstrated.

A second check used the [sealed detector on earlier gameplay](../runs/lab/situated/20261220/travel/incident/replay4/controls.json). The initial validator had read zero events. Replaying the 130 starts through the deployed detection code gave the following results. Each column uses identical time windows across rows.

| Recorded input changed | Interruptions with any activation, out of 40 | Activation on 36,156 interruption ticks | Activation on 104,677 moving ticks |
| --- | --- | --- | --- |
| None | 39 | 91.36% | 0.10% |
| Replace images with black | 14 | 28.36% | 65.38% |
| Substitute images from the next seed | 33 | 46.78% | 30.73% |
| Substitute controls from the next seed | 39 | 89.14% | 0.095% |

The movement comparison selects frames with both view motion and stick activity. It misses prolonged inactivity. The detector also fired on 111,370 of 163,495 [other passive stall ticks](../runs/lab/situated/20261220/travel/incident/replay4/coverage.json). Substituting controls barely changed the rates. These diagnostics support dependence on the current image stream, with little evidence that the detector identifies what action failed. The agent did not act on the altered histories. Establishing that it corrects an error requires a separate closed-loop comparison.

## First round with the shared interaction handler

The [new practice ledger](../runs/lab/situated/20261220/travel/joint4/evidence/ledger.json) recorded 0 sustained sixth stars and 0 post-escape progress events for each player over 13 starts each. Both players received the same sequence of images up to and including the first different command in every pair. The [first trigger images](../runs/lab/situated/20261220/travel/incident/replay4/inputs-at-trigger.png) show three title screens and a pause screen. The recovery system could still affect menu use. The earliest change was 17.3 seconds into the second start.

[Checking the visible star counts](../runs/lab/situated/20261220/travel/incident/replay4/counts.png) found zero stars in start 11 on both sides and in start 6 for recovery. Two of those starts passed the automatic check, which relies on HUD visibility or progress. Keep all 26 starts. Conditioning on successful file selection could hide a failure caused by the intervention. These observations concern the first training round only.

## Feedback, choice and survival

The [independent replay](../runs/lab/situated/20261220/travel/incident/study3-clip/shared-trigger.json) examined 52 Study 3A pairs from 13 reused practice seeds. In 47 pairs the recovery system fired, with identical controls before the first trigger and identical images through it. The comparison includes a trigger that left the command unchanged. In the other five pairs there was no trigger. The trigger could occur in a menu or during ordinary play.

| After the first trigger | Control gained coins without a life lost | Recovery gained coins without a life lost |
| --- | --- | --- |
| 30 seconds | 1/47 | 0/47 |
| 60 seconds | 0/47 | 0/47 |

This is an exploratory comparison using screen-derived counts. [The selected video](../runs/lab/situated/20261220/travel/incident/study3-clip/study3.mp4) shows two examples of progress later in the attempts. Neither establishes that the earlier intervention caused it. The [later score check](../runs/lab/situated/20261220/travel/incident/study3-clip/Study%203B%20-%20last%2030%20coin%20and%20star%20readings.png) found that Study 3B round 4, start 9 recorded zero coins for recovery even though the screen showed three coins for the last 24 frames. Preserve the original score and audit the measurement separately.

Three follow-ups have distinct jobs. Study5 reproduces what can be predicted from the first half-second following an action. Peer5 holds the options and random draws constant and tests whether the learner picks a different continuation when that feedback is withheld or exchanged. Effect5 independently checks later outcomes against video. A changed choice alone cannot show it was better. On histories where only one continuation was played, the outcome of another action remains unknown.

## One player after the blank-start experiment

The [blank campaign](../runs/lab/stars/blank01) has one field team. The motor team learns which effects are attainable. The planning team tests when an action provides useful evidence or enables a later choice. The independent audit team checks the controller, action records and original pictures. The useful connection between them is a decision about the same ongoing policy. In an unfamiliar kitchen the robot needs to distinguish a tool that failed from one it has never tried. In a boss fight or against other players, changing opponents and delayed feedback make that distinction harder.

Two concrete checks changed the first experiment. [Fable's critique](../runs/lab/stars/blank01/round-0001/critique/advice.md) questioned whether staying active gave the player a reason to choose any particular action. On the training split, [46 of 49 controls](../runs/lab/stars/blank01/round-0001/critique/saturation.json) had an estimated chance above 90% of keeping active play. With ideal bindings, the original sampler moved that estimate from 92.4% to 94.0%. This was a model diagnostic. A separate source inspection caught a cursor sweep that depended on the batch index. The field team removed that routine before the first game batch and kept the original observer and action-effect memory on the live decision path.

[Experiment 01](../runs/lab/stars/blank01/round-0001/field/evidence/lock_exp01.json) comprised three conditions of 13 blank starts on previously charged training seeds. The [wire audit](../runs/lab/stars/blank01/round-0001/lead/wire_check.json) found zero simultaneous stick and button inputs out of 31,200 decisions on the expanded player. All 64 new combinations went untried. The prior training data had no demonstrations of those combinations. The next distinction to test is whether the learner suppresses unfamiliar actions as if they had failed. The first comparison also derived policy randomness from game seeds. Separate those draws before interpreting replication. This is unpaced practice. There is no verified first star in this comparison.
