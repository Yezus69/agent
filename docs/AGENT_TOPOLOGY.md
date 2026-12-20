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
