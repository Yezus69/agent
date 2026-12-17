# What would justify scaling to 120 stars?

Treat this as a research plan. The general agent does not exist yet. Keep SM64 as the only game until the code can discover a new objective, recover under visual feedback and keep earlier skills without an operator supplying actions. A second game will be a transfer test.

## The immediate bottleneck

The [spatial experiments](STATE.md) recovered a few useful interactions from the independent opening. The longer search still replays a prefix on every branch. When an encounter changes, the same prefix may no longer return the agent to the place it meant to investigate. The visual controller can recognize familiar transitions and still have no idea which way to turn after displacement.

Separate two questions. Can the player reach a specified visual goal from an unfamiliar approach? Can it choose a useful intermediate goal when the destination is out of view? First compare a goal-conditioned imitation policy and a goal-conditioned value learner with the same experience, perception and budget. Include other goals in the same scene. Hold out entire approach families. Test free movement on real games with fresh seeds, delays and signed heading errors. Count failures to begin moving. Only then test planning over edges that have been successfully traversed in both training and fresh games.

These questions are related to [GameBoyWorlds](https://arxiv.org/abs/2609.32093), which tests learning from experience on held-out games, and [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235), which studies how prediction horizon affects action selection. The results in those settings do not establish transfer to this game. The most useful comparison here is whether a learned model can outperform equally expensive control exploration using simple displacement assumptions.

## Learning without an expert in the loop

The [motor practice experiment](../scripts/learn_access.py) separates two uses of a model. It can adjust the timing of a movement during a game. It can also judge where to spend more training effort. These need separate evidence. In R1103 the sensor recognized 45/48 imposed delays at the first eligible movement, but the controller saved 14/48, equal to the parent. It made harmful changes when deployed more broadly.

The second use turns timing recognition into a source of training goals. Start with random actions. Given short clips of visual change, try to infer when a command began. Find a period when commands affect a substantial part of the scene more than passive observation and their timing is predictable. Try removing earlier actions one at a time. Then try the survivors together, paying for a fresh start each time. If control survives, learn when to issue those actions from scenes where withholding them prevented progress. This can expose the steps needed to reach a controllable context without knowing what the context is called.

The design is related to several research directions. [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) reuses outcomes from attempts that missed their original goals. [TACO](https://arxiv.org/abs/2306.13229) learns from how actions and observations relate across time. [Task-agnostic pretraining](https://arxiv.org/abs/2607.02466) separates movement learning from task supervision. [Go-Explore](https://arxiv.org/abs/1901.10995) motivates returning to a useful situation before exploring further. Here the agent has to return through the controller. No gameplay or robot model from these papers was used. Generalization of this implementation remains untested.

The next hard case is a controllable area that offers no useful progress. A player can stay in one location turning the camera or moving a cursor. A useful extension would require the new skill to make a second, independently chosen interaction easier on fresh attempts. Measure whether removing the first skill makes that later outcome disappear. Compare against simple alternatives under the same total cost. Only verified awards can establish progress in the actual game.

## What this machine has established

The [frozen comparisons](STATE.md) separate two learnable decisions. The first model chose *which action sequence* to attempt using observations before the alternatives diverged. The second learned *when to finish a movement* from the final frames of earlier successes. The second problem supplies a label at every earlier frame in the movement, even when no game reward occurs there. This is a useful source of supervision for short skills. The experiments used different checkpoints, and both depended on previously successful episodes.

The main cost was getting back to the decision. The ten-way training comparison alone took 80.84 simulated body-hours for a single choice. Repeating this independently for every decision of every objective would spend most of the budget repeating known behavior. The learning target should shift toward predicting a short, visible effect, verifying the effect in play, and reusing that skill across objectives. The return trip still counts. In training, a model can imagine alternatives from a remembered frame and discard implausible ones cheaply. Periodically try rejected actions in real play as a check on the model.

## The unit to learn

A useful part of a success has an entry condition visible in a short clip, several actions the agent can take, an observable effect, and a way to recover if the effect is missing. The player should be able to learn that part again from another angle, speed or location. A full successful episode provides examples of all four, but a single episode rarely identifies which alternatives would work.

Separate three questions on the same starts.

1. **Could changing the action help?** Repeat from ordinary power-on under controlled training conditions. Try several edits to the agent’s own actions and record which later effects occurred. The best single edit is the fixed control. Counting starts on which *any* edit worked gives an optimistic ceiling for that particular library. It assumes hindsight. The gap to the fixed control tells us how much could be gained by choosing correctly. Where there is no common seeding, randomize actions across comparable histories and report uncertainty.
2. **Was there enough information to choose?** Train on the observations up to the first differing action. Hold out whole starts, grouping repeats. At deployment compare to the fixed control and send the candidate’s pad stream to a different game on the same schedule. This preserves the action frequencies. An advantage over the parent alone could come from finding a better timed sequence. An advantage over both controls is evidence for feedback. Repeat across independent groups. If nothing predicts the best edit, delay the choice, learn to move the camera to get information, or prefer the most robust fixed behavior.
3. **Did it recover after an error?** Keep the intended and delivered inputs, frames and delays separate. Vary the effect of a motion without announcing it to the controller. Check whether *the same weights* take a different action after seeing the deviation, regain the intended result and finish the objective. Check unperturbed play for regressions. Distinguish tolerating a delay, correcting direction, recovering after a fall and replanning from another area. They need different evidence.

## How discovery can start without a victory

Use the existing earned save in normal gameplay. Hold out an entire objective from successful training data and any task-specific teacher intervention. Supply the same manual and a goal description. A local slow model can read the agent’s own images and propose observable outcomes to investigate, including text changes, HUD changes and interactions. This is a proposed use of the model. The [earlier judge failure](FAILED.md) makes its opinion alone a poor training target. The current goal hash cannot interpret a new objective.

For a first implementation, use the following loop.

1. Learn an encoder from short, overlapping own-play clips. Predict several possible future observations conditioned on executed pads. Include prior observations and actions to distinguish motion from appearance. Use competing continuations of a common observation to learn which parts of a scene are controllable.
2. Turn every attempt into training examples for reaching the outcomes it actually achieved. Condition a short-horizon policy on a target clip. Include action alternatives that failed, adverse effects and the cost of returning. Keep multiple successful actions separate where averaging would give the wrong action.
3. Use earlier skills to reach the last reproducible outcome. Propose variations from the policy, from uncertain predictions and from the manual’s controls. Spend more trials where the action changes what happens and the uncertainty can be reduced. Pay the entire cost of reaching the situation. Never jump to it by restoring game state.
4. Verify a proposed effect by repeating it and continuing to a later independent outcome. A camera turn and a reversible menu transition are cheap ways to change pixels. Neither proves progress. Retain uncertain experiments for exploration until their usefulness can be checked.
5. Train on short successful and failed alternatives, stop signals and recoveries, mixing earlier games and objectives. Replace the phase clock with repeated visual decisions about when to advance, retry, abandon or choose a new target. The deployed actor needs only current play, a manual and weights. Keep training trajectories, search and external guidance out of frozen play.

These pieces address different bottlenecks. A larger world model helps only if its preferred actions cause better outcomes in real play. A language model can propose an experiment without knowing how to carry it out. Neither can reliably infer an arbitrary hidden objective from pixels alone. An informative brief or observable consequence is necessary.

## What the fourth goal taught us

The [tower result](STATE.md) extended the two-star file and reused an old skill even though the start changed. It also exposed two bottlenecks. The new policy committed to one movement sequence at 51.4 seconds, long before the tower. Both wins used the best fixed timing. Gathering trials for the last few seconds required replaying almost three minutes every time. I still had to judge intermediate landings during training.

One concrete next experiment is to withhold the outcome labels of a complete group of tower attempts, including their descendants. Learn to predict which visually distinct endpoints permit a successful next move using other groups. Then give the same trial budget to the learned selector, uniform selection and selection by the strongest fixed action. Let each continue from its own selected episodes by playing from power-on. Compare the cost of reaching a new, reproducible effect, then freeze each learner and compare named awards. Treat offline accuracy as diagnostic. This directly targets the remaining training assistance.

## Continuing after an award

[R1098](STATE.md) is a first step on sequential play. One objective and the same frozen weights produced two saved stars from blank on 2/24 files over five power-ons. The second movement succeeded on only 2/81 attempts. The experiment did not test uninterrupted play or a previously unseen objective. Even perfect selection would still be limited to the options already acquired.

[R1099](STATE.md) found a later visual choice and a two-input repair from the agent’s own failures. The same repair failed to help on a second objective. The next step is to test proposed edits in the receiving context before incorporating them. Compare returning from a miss within a running game against restarting, counting the full interaction cost of each. Check the outcome of each short correction before making another decision. The two discovered changes were over 100 seconds apart, yet the agent committed to both at the first change. The more demanding test below must still hold out the entire new objective.

## When does a retry become useful?

[R1100](STATE.md) acquired a return movement from a failed attempt. Two starts earned Chip after falling. On the tower objective the same weights made 75 returns without a subsequent win. Every one selected an earlier mission. Verify that the intended objective is still active across transitions, even when the next screen is familiar. A useful return also has to change what the agent can learn on the next attempt.

The [visual audit](../runs/lab/S7-recover/20261212/downstream.json) gives a way to look for the next experiment. On these two objectives the retry usually resembled the first approach until the moving obstacles came into view. Most clips then drifted before the learned steering decision. Find where this happens in **training** by comparing each short clip to the same agent's previous approaches. Locate the first sustained divergence across attempts. In a new game those times must come from play. Do not copy timings from an evaluation.

Use the return movement during training to try different actions *before* that divergence. Keep identical-action retries to estimate how often the scene changes enough to succeed by chance. Learn from which interventions improve the next observable outcome and which lose it again later. Compare equal body-hours of such in-game practice and cold starts, including time spent regaining the decision. Count distinct successful corrections, cost per saved award, and earlier skills retained. The decisive comparison is whether frozen play changes the failed action before the error and finishes more often on fresh starts.

## The next unseen objective

The [R1102 campaign](STATE.md) reached three stars from blank on 6/32 files. At three stars the controller chose its third behavior again on all three subsequent starts. Its predecessor did the same on two. The next experiment needs a way to create an alternative when the actor runs out of known choices. In training, contrast the agent's own pre-award and post-award menus, branch its actions from a fresh boot at a decision that has changed visibly, and keep candidates that reach a distinct, repeatable interaction. Compare the number of new awards per training hour against repeating the known choices and against uniform action variations. The old campaign remains the retention check.

Start with the [earned three-star campaign file](../runs/core/saves/s7_campaign/sm64_save_file.bin). Define the objective as earning and saving any previously unrecorded star. For evaluation, exclude all previously documented awards even if missing from this file. The player gets the manual and on-screen information. Only the independent evaluator inspects the saved result. The agent must leave the file-select screen, choose an objective, experiment and save via the controller. A repeated old award is still useful experience, with zero credit toward the new objective.

Run two learners from the same ordinary game file with matched budgets. Both have the same general pretrained models and manual. Only the warm learner gets weights and own-play experience from the previous objectives. No one supplies a winning trace, picks a shortlist, marks a failure time or chooses a route. Record all intervention proposals and the evidence for accepting or rejecting each one. Freeze snapshots at predetermined body-hour budgets and score them on new starts. Do not train on those evaluations.

If both learners fail to reach a new situation, investigate exploration and reliable return. If they reach one and fail to affect it, investigate action proposals and control. If they earn the award during learning but fail after freezing, investigate the handoff to the fast policy. If the warm agent needs as many attempts as the fresh one, there is no demonstrated reuse. Repeat on a second withheld objective before claiming a learning-speed advantage.

## Decisions about compute

| Milestone | Evidence worth paying for | What a failure means |
|---|---|---|
| Feedback | Replicated paired advantage over the best fixed choice and shuffled decisions, with named saves and earlier skills retained | If the alternatives rarely work, improve search. If they work under hindsight but vision cannot choose, improve the timing or content of observations. |
| Reuse | A withheld objective earned on new starts with zero goal-specific operator decisions after launch | If it requires another complete success supplied during training, the acquisition loop is still missing. |
| Sequential play | Two further distinct awards on one continuing in-game file with no operator choosing when to switch skills | A collection of independent victories can hide unsolved task selection and restart failures. |
| Scaling | A warm learner beats the same learner from its original initialization at equal cost on several held-out objectives. Measure the curve as body-hours double. | If the gap disappears after counting failed starts and failed searches, the experience is buying little transfer. |
| Generality | Freeze the learning code and hyperparameters, change the adapter and brief, and repeat the same comparison on a new game | A new game-specific reward, route, detector or teacher script invalidates the comparison. |

Record body-hours to first *replicated frozen* win, successful distinct objectives per body-hour, median and worst retention, operator decisions, new paid calls and cost per body-hour, frame-to-pad latency and missed deadlines. Count censored objectives that have no win at budget exhaustion. Use held-out seeds and a fresh comparison after any tuning. Report fresh-save and continuing-save results separately. Reserve more hardware for a measured bottleneck after a warm-start advantage is visible. A claim of superhuman play would also require a defined human comparison under comparable conditions.

## Can the player learn to design a useful intervention?

[R1143](STATE.md) separated reading an observation from deciding to collect it. The first was useful on an offline visual task. An experiment chosen without seeing the earlier outcomes worked about as well as the informed one. More of the same data would be expensive. In 256 launches, 134,608 of 152,528 controller ticks preceded the variation. The survey also found an intervention family in which every alternative led to the same failure.

A missing condition for deliberate investigation is a choice whose best answer depends on the result of a test. The data should contain situations where similar past actions require different follow-ups, and where the player can observe which situation it is in. In a single nearly deterministic approach, covering the action space may be as effective as any adaptive strategy.

Before another large collection, ask whether earlier evidence changes which experiment will help. From the player's own alternatives, reserve the same untried final actions for each comparison. Use a training-only observer to record what two competing explanations predict about the same visible consequence. Hide the proposed explanation and controls from the outcome reader. Include an unmodified continuation. On independent attempts ask whether the predicted difference actually occurred and made a later decision more successful. Keep unsuccessful returns and ambiguous observations in the budget. If the result is indistinguishable from random collection with the same final decision rule, keep the simpler collector.

The decisive trial remains earning a previously undocumented award in frozen play and retaining prior competence. Test acquisition on the next unfamiliar objective at equal cost, with the same motor initialization and the learned experiment rule reset in one arm. A policy that simply preserves earlier sequences has yet to demonstrate forward transfer.

## Explain a failure with observations that would change a decision

[R1144](STATE.md) distinguished an obsolete target from execution failure by seeking the same pickup under two prior progress conditions. That explanation predicted a different outcome even when the local pictures were identical. The cheapest useful representation of this distinction included an observation from before the attempt. A model receiving only the final scene could never distinguish those two pairs.

For further experiments, train on histories containing the precondition, expected observable change, intervention, contrary evidence and next action. Let each explanation assign probabilities to the results of alternative actions. If two explanations always suggest the same follow-up, there may be no practical reason to distinguish them. Rank tests by the expected benefit of choosing differently after the observation. Include the full cost of returning, uninformative results and the chance that no explanation fits. Check whether a cheaper method learns the same thing by just varying the action.

The present player's main limitation shows up after the race starts. All twelve frozen players chose the same subsequent movement. Compare the same course entered for different objectives. Can the player notice when the familiar behavior stops serving the current goal, propose a different strategy from observable evidence, and improve on a subsequent attempt? A timer appearing or the same wrong trajectory executed faster provides no new award. Hold the learning code fixed, use separate acquisition runs and test previous awards before claiming that later objectives cost less.
