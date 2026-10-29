# Biological learning and a persistent game agent

Research and repository audit for the owner, 2026-10-26. Scientific claims below are tied to primary sources; the proposed software is an engineering hypothesis. This report does not change the charter, Q3, or an experiment card.

**The useful common thread is a continuing loop: act, sense consequences, update specific predictions and choices, retain useful changes, and use the improved controller to acquire better experience.** Biological systems implement different parts of this loop with several kinds of plasticity and memory. They do not provide one discovered algorithm that we can copy to obtain general intelligence.

The strongest direction for this project is to make its shared controller learn directly from its own accurately timed sensory consequences, while preserving its learning state across a lifetime. A learned world model and search remain central. The slow thinker can contribute goals, hypotheses, and memory without being the source of every motor-learning signal. Whether this produces exceptionally efficient learning is an experimental question.

## What neuroscience can actually tell us

There is no complete account of everything a nervous system knows, how it acquired every skill, and how to reproduce that lifelong learning in software. Even excellent cellular studies usually explain one preparation or behavior. A complete anatomical wiring diagram does not supply all connection strengths, receptor states, neuromodulation, ongoing activity, developmental history, or rules for changing them.

The adult female fly brain reconstruction contains 139,255 neurons and approximately 54.5 million synapses. It is an extraordinary anatomical resource, not an executable specification of a learning fly. The 2025 MICrONS dataset adds functional recordings to dense anatomy in part of mouse visual cortex; it is not a complete mouse brain. [Dorkenwald et al., 2024](https://www.nature.com/articles/s41586-024-07558-y), [MICrONS Consortium, 2025](https://www.nature.com/articles/s41586-025-08790-w).

The June 2026 fly brain-and-cord study extends anatomy to distributed body control. It identifies local sensory–effector loops connected through ascending and descending pathways, with learning/navigation regions positioned to supervise them. Its structural influence calculation is not a measurement of all signed causal gains or a recovered learning algorithm. [Distributed control circuits across a brain-and-cord connectome, 2026](https://www.nature.com/articles/s41586-026-10735-w).

Four kinds of evidence need to remain separate:

| Evidence | What it establishes | What it does not establish |
| --- | --- | --- |
| Behavioral learning with appropriate controls | Experience changed a measured behavior | Which synapses changed, or a general reasoning algorithm |
| Neural activity correlated with learning | A candidate representation or learning signal | Necessity or sufficiency |
| Perturbations of cells, receptors, or pathways | A causal contribution in the tested preparation | The complete mechanism, or universal applicability |
| A computational model fitting experiments | One possible implementation and predictions | That the animal implements that exact model |

This is a broad, mechanism-oriented map of major research organisms, not an exhaustive inventory of every species ever studied. The map deliberately includes animals with excellent circuit anatomy but limited learning mechanisms, and animals with impressive behavior but less cellular access. Calling all of them understood in extreme detail would be false.

## Why the squirrel example matters

Hunt and colleagues tested free-ranging fox squirrels on unfamiliar compliant supports. Five squirrels improved their landing performance over five trials, adjusting launch velocity. The paper explicitly treats this as recalibration of an existing motor policy. It demonstrates rapid adaptation without language, with substantial prior competence and a capable body. It does not demonstrate acquiring physics or locomotion from a blank start. [Hunt et al., Science, 2021](https://polypedal.berkeley.edu/wp-content/uploads/697.full_.pdf).

The engineering distinction is between **learning a useful response to a local mismatch** and solving an entire task from scratch. A controller that already perceives motion, produces coordinated movements, and recovers from small errors can use each attempt to refine a small part of its behavior. Our controller currently spends many observations without obtaining similarly useful evidence about its own decisive actions.

Language is not required for this local learning. A nervous system can change a prediction or motor command without describing the change. Language can help communicate goals and preserve abstract knowledge, but it need not lie between a sensory error and a motor update.

The animal nevertheless has feedback. Body motion, contact, visual flow, internal physiology, and consequences of actions provide information. In worms, pathogenic feeding changes odor preferences through identified serotonergic mechanisms. That is experience supplying an internal teaching signal without a human assigning a score. [Zhang, Lu and Bargmann, 2005](https://pubmed.ncbi.nlm.nih.gov/16281027/).

Animals also inherit substantial organization. For the silicon system, architecture, permitted pretrained perception, and the initial objective are priors. They should be declared. Neither inherited biological structure nor pretrained artificial structure should be counted as learning acquired during the five most recent attempts.

Many animal experiments use researcher-delivered food, shocks, or distorted feedback. These experiments reveal mechanisms; they do not by themselves demonstrate autonomous goal discovery. Songbirds provide evidence for evaluating performance against internal targets, but their vocal development also involves experience with song. They are not evidence that all learning arises without environmental or social structure. [Gadagkar et al., 2016](https://pubmed.ncbi.nlm.nih.gov/27940871/).

## Species and preparations worth studying

### Small nervous systems and invertebrates

| Organism or preparation | What is well established | Relevance and limit |
| --- | --- | --- |
| Box jellyfish, *Tripedalia cystophora* | Visual and mechanical experience changes obstacle avoidance; isolated rhopalia localize a learning contribution. [Bielecki et al., 2023](https://pubmed.ncbi.nlm.nih.gov/37741280/) | Associative learning does not require a mammalian brain. This is not a complete molecular account. |
| Sea anemone, *Nematostella vectensis* | Paired light/shock training produced a conditioned response with comparison conditions. [Botton-Amiot et al., 2023](https://pubmed.ncbi.nlm.nih.gov/36940325/) | A nerve net can support association. The algorithm and synaptic implementation remain much less resolved than in flies. |
| Nematode, *Caenorhabditis elegans* | Identified sensory-to-motor circuits distinguish naive and learned odor preferences. [Ha et al., 2010](https://pubmed.ncbi.nlm.nih.gov/21172617/) | A compact system for connecting internal state, experience, and changed action selection. A connectome alone does not predict every learned behavior. |
| Sea hare, *Aplysia* | Identified sensory/motor synapses, sensitization, short/long facilitation, and transcription-dependent consolidation. [Dash et al., 1990](https://pubmed.ncbi.nlm.nih.gov/2141668/) | Among the clearest molecular bridges from experience to persistent synaptic change. Withdrawal learning is a restricted behavior. |
| Pond snail, *Lymnaea stagnalis* | Removing one identified neuron's soma selectively prevents formation of long-term memory while leaving intermediate memory and relevant behavior possible. [Scheibenstock et al., 2002](https://pubmed.ncbi.nlm.nih.gov/12364489/) | Separates mechanisms for immediate performance, learning, and consolidation. |
| Nudibranch, *Tritonia diomedea* | Experimentally studied long-term habituation in an identified escape/swim system. [Long-term habituation in Tritonia](https://pubmed.ncbi.nlm.nih.gov/16801497/) | Useful for simple motor circuit plasticity; not a model of open-ended general intelligence. |
| Common octopus, *Octopus vulgaris* | Vertical-lobe pathway perturbations alter learning rate and next-day recall; LTP is implicated in long-term acquisition. [Shomrat et al., 2008](https://pubmed.ncbi.nlm.nih.gov/18328706/) | Similar memory functions can arise in very different anatomy. The whole animal's learning system is not reverse engineered. |
| Squid giant axon | Quantitative membrane-current dynamics explain action-potential generation. [Hodgkin and Huxley, 1952](https://pubmed.ncbi.nlm.nih.gov/12991237/) | Exceptional knowledge of electrical signaling, not a complete account of learning. Detailed ion-channel simulation is not automatically useful for this project. |
| Leech, *Hirudo medicinalis* | Cutting a specific S-cell connection removes sensitization without removing the underlying shortening response; regeneration restores it. [Modney et al., 1997](https://pubmed.ncbi.nlm.nih.gov/9236255/) | Behavior and learned modification can have distinguishable circuit requirements. |
| Marine annelid, *Platynereis dumerilii* larva | Whole-body connectomics links sensory, neural, glandular, ciliary, and muscular systems. [Verasztó et al., 2025](https://elifesciences.org/articles/97964) | Strong resource for embodied coordination, not evidence of an understood general learning rule. |
| Ascidians, *Ciona* larvae | Quantified locomotor repertoires and context-dependent behavior in a compact chordate. [Automated behavioral analysis, 2019](https://www.nature.com/articles/s41598-019-38791-5) | A small sensorimotor system; the cited behavioral catalog does not establish an associative-learning mechanism. |
| Fruit fly, *Drosophila melanogaster*, larva and adult | Sparse sensory representations, compartmentalized mushroom-body plasticity, recurrent modulation, genetic perturbations, and large connectomes. [Eschbach et al., 2020](https://www.nature.com/articles/s41593-020-0607-9) | The best small-brain bridge between circuit structure, associative learning, and candidate algorithms. Different stages and tasks must not be conflated. |
| Honeybee, *Apis mellifera* | An identified neuron can mediate the reinforcing stimulus in odor learning. [Hammer, 1993](https://www.nature.com/articles/366059a0) | Internal reinforcement circuitry; does not imply reinforcement chemistry is identical across insects. |
| Cricket, *Gryllus bimaculatus* | Dop1 receptor knockout impairs aversive but not appetitive learning in the tested protocols. [Awata et al., 2015](https://pubmed.ncbi.nlm.nih.gov/26521965/) | A direct warning against treating dopamine as one universal scalar reward channel. |
| Moth, *Manduca sexta* | Sparse Kenyon-cell spikes can end before effective reinforcement arrives. [Ito et al., 2008](https://pubmed.ncbi.nlm.nih.gov/18794840/) | Coincident spike timing alone cannot explain this association; an intervening state or trace is needed. |
| Locust olfactory system | Sparse coding is experimentally characterized; plasticity models explain candidate transformations into mushroom-body activity. [Finelli et al., 2008](https://pubmed.ncbi.nlm.nih.gov/18421373/) | The cited learning-rule result is a model prediction, not a fully demonstrated biological algorithm. |
| Desert ant, *Cataglyphis noda* | Structured learning walks and experience-dependent changes in navigation centers. [Grob et al., 2017](https://pubmed.ncbi.nlm.nih.gov/29184487/) | Active sensing and calibration matter. Do not import an ant-specific navigation routine as a universal controller. |
| Cockroach, *Periplaneta americana* | Controlled odor conditioning and memory lasting days. [Watanabe et al., 2003](https://pubmed.ncbi.nlm.nih.gov/14709809/) | Broadens evidence for durable association in insects; behavior alone leaves detailed implementation unresolved. |
| Mosquito, *Aedes aegypti* | Odor learning, dopamine receptor interventions, and changed antennal-lobe responses. [Vinauger et al., 2018](https://pubmed.ncbi.nlm.nih.gov/29395917/) | Ecologically relevant learned preferences still have stimulus-specific limits. |
| Crab, *Neohelice granulata* | Context-dependent changes in candidate memory-center responses after training. [Maza et al., 2016](https://pubmed.ncbi.nlm.nih.gov/27856766/) | Context participates in memory; a response trace is not a complete causal learning model. |
| Crayfish | Operant experience changes phototactic orientation in marbled crayfish. [Aversive operant conditioning, 2021](https://pubmed.ncbi.nlm.nih.gov/33536310/) | Useful behavioral learning preparation; less complete cellular explanation than the principal models above. |
| Crustacean stomatogastric circuits | Extensively characterized rhythmic circuitry; models show similar outputs from very different parameter combinations. [Prinz, Bucher and Marder, 2004](https://pubmed.ncbi.nlm.nih.gov/15558066/) | Exact biological parameter copying may be unnecessary. The cited result is computational, not a demonstration of a general learner. |

### Vertebrates

| Organism or preparation | What is well established | Relevance and limit |
| --- | --- | --- |
| Larval zebrafish, *Danio rerio* | Whole-brain measurements and perturbations reveal how failed expected movement recruits neuromodulators and astrocytes to change behavioral state. [Mu et al., 2019](https://pubmed.ncbi.nlm.nih.gov/31230713/) | A concrete action-consequence loop and evidence accumulation; passivity is not necessarily useful exploration. |
| Mormyrid electric fish | Motor-related signals support prediction and cancellation of expected sensory consequences; timing-sensitive plasticity is measured. [Bell et al., 1997](https://pubmed.ncbi.nlm.nih.gov/9153391/) | Learn the sensory effects of one's own actions. This does not establish a complete explicit physics simulator. |
| River lamprey | D1/D2 receptor expression and modulation of striatal pathways support deep conservation of action-selection organization. [Ericsson et al., 2013](https://pubmed.ncbi.nlm.nih.gov/23637194/) | Conserved circuitry is evidence about organization, not proof that one RL algorithm describes every vertebrate. |
| *Xenopus* tadpoles | Visual conditioning changes behavior and tectal synaptic/structural plasticity; acute CPEB synthesis is causally required in the tested preparation. [Shen et al., 2014](https://pubmed.ncbi.nlm.nih.gov/24529705/) | Experience changes representations and circuitry together. |
| Domestic chicks | A critical-period visual circuit is strengthened/refined by imprinting; NMDA receptor involvement is experimentally tested. [Nakamori et al., 2010](https://pubmed.ncbi.nlm.nih.gov/20335483/) | Development changes what can be learned and when. It is not evidence for effortless lifelong plasticity. |
| Zebra finches, *Taeniopygia guttata* | Dopamine responses track manipulated song-performance errors relative to expectations. [Gadagkar et al., 2016](https://pubmed.ncbi.nlm.nih.gov/27940871/) | Internal performance evaluation can teach a motor behavior without a food reward on each action. |
| Pigeons, *Columba livia* | Forebrain neurons encode information about cues, actions, and outcomes in trained tasks. [Starosta et al., 2013](https://pubmed.ncbi.nlm.nih.gov/23437383/) | Useful evidence for non-mammalian action-outcome representation; some response interpretations remain ambiguous. |
| Rats | Synaptic timing, reward learning, spatial sequences, replay disruption, and motor adaptation have rich experimental foundations. [Bi and Poo, 1998](https://pubmed.ncbi.nlm.nih.gov/9852584/), [Girardeau et al., 2009](https://pubmed.ncbi.nlm.nih.gov/19749750/) | Deep local mechanisms; no complete rat learning algorithm. |
| Mice | Dendritic plasticity, rapid place-field formation, cerebellar instruction, genetics, and functional connectomics. [Bittner et al., 2017](https://pubmed.ncbi.nlm.nih.gov/28883072/), [Silva et al., 2024](https://pubmed.ncbi.nlm.nih.gov/38565684/) | Strong causal access to distinct learning mechanisms, which should not be collapsed into a single rule. |
| Fox squirrels, *Sciurus niger* | Rapid adaptation of launch and landing behavior. [Hunt et al., 2021](https://polypedal.berkeley.edu/wp-content/uploads/697.full_.pdf) | Especially relevant behavioral target; far less mechanistically mapped than mouse or fly learning. |
| Flying bats | Hippocampal cells encode three-dimensional positions during flight. [Yartsev and Ulanovsky, 2013](https://pubmed.ncbi.nlm.nih.gov/23599496/) | Rich spatial representations; recordings alone do not establish how those representations are learned. |
| Monkeys | Reward-related dopamine recordings motivated quantitative prediction-error accounts. [Schultz, Dayan and Montague, 1997](https://pubmed.ncbi.nlm.nih.gov/9054347/) | Strong link between theory and neural signals; dopamine has broader functions than that account. |
| Humans | Motor adaptation produces aftereffects and transfer outside the practiced region. [Shadmehr and Mussa-Ivaldi, 1994](https://pubmed.ncbi.nlm.nih.gov/8182467/) | Shows learned predictive compensation and generalization. Human cognition additionally uses language, culture, and extensive prior experience. |

Other valuable preparations include goldfish, rabbits, cats, ferrets, turtles, songbird species beyond zebra finches, corvids, parrots, bumblebees, cuttlefish, spiders, and planarians. They deserve targeted reading when they answer a specific unresolved mechanism. This report does not claim to have traced their literatures comprehensively. Hydra and comb-jelly work also matters for nervous-system organization, but anatomy, stimulus adaptation, habituation, and associative learning must be distinguished. Plants and slime molds lack neurons; their adaptive behavior is not evidence about a shared neural-network implementation.

## Mechanisms with a useful route into software

### Selective plasticity rather than a global grade

Bi and Poo found that the timing of pre- and postsynaptic spikes changes the sign of synaptic modification in cultured rat hippocampal neurons. The effect depends on cell type and initial synaptic strength as well as timing. This is a specific experimental learning rule, not a universal instruction to strengthen every recently active connection. [Bi and Poo, 1998](https://pubmed.ncbi.nlm.nih.gov/9852584/).

Fly mushroom bodies provide a complementary picture: sensory activity is sparse, reinforcement is compartmentalized, and plasticity alters selected sensory-output connections. Recurrent circuitry feeds information about earlier learning back into modulatory pathways. Some proposed computational roles of these motifs come from constrained circuit models rather than direct behavioral proof. [Eschbach et al., 2020](https://www.nature.com/articles/s41593-020-0607-9).

A particularly relevant 2026 result concerns the muscarinic receptor mAChR-B. Its voltage dependence helps suppress plasticity in inactive Kenyon cells while permitting it in active ones during fly odor learning. The software inference is to restrict an update to representations and actions relevant to the event. The study does not solve long-delay causal credit or establish this receptor mechanism in all species. [Manoim Wolkovitz et al., 2026](https://pubmed.ncbi.nlm.nih.gov/41643673/).

For this project, copying a final yes/no judgement onto every chunk in a long attempt is the opposite of this selectivity. The action trace must retain which local decisions were eligible for which observed consequence. Merely adding a learned gate does not establish that its selected decisions caused the event.

### Eligibility across different timescales

An eligibility trace is a temporary record that a connection or action may be updated if a relevant signal arrives later. In a striatal preparation, dopamine promoted spine enlargement when delivered approximately 0.3–2 seconds after glutamatergic input, with a biochemical timing mechanism. This is unusually close to the project's motor-learning timescale, but it is not a universal window to hardcode into every game. [Yagishita et al., 2014](https://pubmed.ncbi.nlm.nih.gov/25258080/).

Hippocampal behavioral-timescale synaptic plasticity is different: calcium plateau events can associate inputs over seconds and produce a place field in one trial. Inputs need not coincide with postsynaptic spikes, and the measured window includes inputs before and after the event. This stores a temporal association; it does not identify the cause of a successful action. [Bittner et al., 2017](https://pubmed.ncbi.nlm.nih.gov/28883072/).

Moth conditioning supplies an important counterexample to an overly simple explanation: effective reinforcement can arrive after the relevant Kenyon-cell spiking has ended. Coincident spike timing alone is insufficient in that preparation. [Ito et al., 2008](https://pubmed.ncbi.nlm.nih.gov/18794840/).

The engineering implication is to retain temporally structured experience at several resolutions, including executed action sequences. A recurrent state or short replay sequence can implement the useful function without simulating molecular chemistry. The system must learn or validate which history resolves prediction and control, and distinguish correlation from causal action credit.

### Prediction errors have different jobs

A sensory prediction error compares expected and observed consequences. A reward prediction error compares expected and received value. A motor-performance error compares an intended outcome with what happened. These can share representations while training different functions.

In rats, temporally precise optogenetic dopamine activation changed cue-reward learning in blocking and extinction experiments, establishing a causal contribution to that learning. This supports a reward-error mechanism in those conditions; it does not imply that every dopamine neuron reports the same number. [Steinberg et al., 2013](https://pubmed.ncbi.nlm.nih.gov/23708143/).

In mice, perturbing climbing-fiber signaling interfered with learning to natural stimuli in delay eyeblink conditioning. Cerebellar instruction is another experimentally accessible route from event timing to changed motor behavior. [Silva et al., 2024](https://pubmed.ncbi.nlm.nih.gov/38565684/).

The common computational requirement is an informative discrepancy that reaches an appropriate plastic mechanism. The software should keep world-prediction loss, goal achievement, and preference/value learning distinguishable. Predicting a camera animation well is not equivalent to choosing an action that advances the game.

### Fast memory and slower consolidation

In Aplysia preparations, a brief serotonin application and repeated applications produce different persistence of synaptic facilitation. Disrupting CRE-dependent transcription selectively blocks the long-term effect. Fast biochemical change and slower gene-dependent stabilization are separable. [Dash et al., 1990](https://pubmed.ncbi.nlm.nih.gov/2141668/).

In Lymnaea, the soma of an identified neuron is necessary for long-term memory formation but not for every shorter-lived change or subsequent access to an already consolidated memory. [Scheibenstock et al., 2002](https://pubmed.ncbi.nlm.nih.gov/12364489/).

Synaptic-tagging experiments show that the persistence of a local hippocampal change can depend on activity elsewhere in the same neuronal population and on synthesis of plasticity-related proteins. A local mark and a broader consolidation process can cooperate. [Frey and Morris, 1997](https://pubmed.ncbi.nlm.nih.gov/9020359/).

A practical translation is a fast experience memory plus a shared, gradually updated model and controller. Retrieval can improve an immediate decision before enough examples exist for reliable weight updates. Consolidation should convert repeated, useful regularities into shared competence. Neither an ever-growing lookup table nor a notebook alone demonstrates a broadly learned skill.

### Replay and prospective computation

Suppressing hippocampal sharp-wave ripples after training impaired spatial-memory performance in rats. That establishes a causal role for these events in the tested memory process, without proving that every ripple performs the same computation. [Girardeau et al., 2009](https://pubmed.ncbi.nlm.nih.gov/19749750/).

Other rat recordings found short hippocampal sequences biased toward paths from the animal's current location to remembered goals, including novel start/goal combinations. This supports prospective sequence computation; it does not show that all animal planning is Monte Carlo tree search. [Pfeiffer and Foster, 2013](https://pubmed.ncbi.nlm.nih.gov/23594744/).

Replaying one's own experience and imagining continuations are reasonable software implementations of these functions. Imagined experience does not add independent environmental evidence. A biased model can repeatedly reinforce the same mistake, so imagined trajectories need horizons and uncertainty limits tied to real predictive performance.

### Maintaining stability while remaining adaptable

Activity-dependent synaptic scaling in cortical cultures adjusts input strengths when activity is chronically increased or suppressed. This provides a mechanism for preventing runaway or silent activity while retaining relative differences among connections. It is distinct from task-specific Hebbian association. [Turrigiano et al., 1998](https://pubmed.ncbi.nlm.nih.gov/9495341/).

The artificial analog is not automatically batch normalization or weight decay. Those are candidate implementations to test. The required function is to preserve useful features and their ability to change, while avoiding saturation, collapse, and destructive interference.

Retention and plasticity are different measurements. A model may remember old tasks but become slow to learn new ones; it may remain adaptable while forgetting old skills. Both must be checked. Ordinary continued gradient descent is not an assurance of lifelong improvement: controlled artificial-network experiments demonstrate loss of plasticity in several continual-learning settings. [Dohare et al., 2024](https://www.nature.com/articles/s41586-024-07711-7).

### The body and internal state participate in learning

Electric-fish circuits learn to subtract predictable sensory effects associated with their own activity. Distinguishing self-produced change from external change is useful before an organism can treat every surprising image as an external event. [Bell et al., 1997](https://pubmed.ncbi.nlm.nih.gov/9153391/).

In zebrafish, repeated swimming without expected visual feedback recruits noradrenergic signaling and astrocytes, which accumulate evidence and help switch the animal into passivity. This shows that relevant state and computation extend beyond a diagram of ordinary neuron-to-neuron weights. It does not prescribe making our agent stop whenever it struggles. [Mu et al., 2019](https://pubmed.ncbi.nlm.nih.gov/31230713/).

For a game agent, the accessible body is its controller and the screen's consequences. It must infer motion, contact, and capability from that interface. Real animals' proprioception, vestibular signals, and mechanically stabilizing bodies are advantages our pixels-only test does not automatically provide. The fair translation is to learn an appropriate sensorimotor state, not to smuggle equivalent signals from game RAM.

## The common thread and its boundaries

The cross-species evidence supports a family of computational requirements. It does not establish that every species implements every row below, or that the same molecular mechanism underlies them.

| Recurring function | Why it helps learning | Software requirement |
| --- | --- | --- |
| Close the action–sensation loop | Each attempt supplies information about the organism's capabilities | Accurate observation/action/outcome timing and a controller that continues reacting |
| Keep a state beyond the current stimulus | Similar images can require different actions after different histories | Recurrent belief state and retrievable experience |
| Make updates selective | A broad outcome should not rewrite unrelated associations | Action-specific credit, relevant sensory features, calibrated confidence |
| Use several forms of discrepancy | Prediction, task value, and movement accuracy are different problems | Distinguishable predictive and control objectives |
| Store quickly and consolidate gradually | One event can matter before it becomes a statistical regularity | Fast memory plus slower shared weights |
| Reuse experience | Real encounters are expensive | Own replay and tested, bounded imagination |
| Regulate learning and activity | Useful learning must not destroy competence or exhaust adaptability | Retention checks, plasticity checks, stable updates |
| Select useful experience | Learning depends on what the organism encounters | A learned practice policy, with exposure and retry cost measured |

A useful abstraction for one class of plasticity is:

```text
eligibility_i(t) = decayed_history_i(t) + relevant_activity_i(t)
weight_change_i(t) = learning_rate_i(t) * teaching_signal_i(t) * eligibility_i(t)
```

This is a design abstraction, not a recovered equation for all brains. The difficult terms are not the multiplication. They are what makes activity relevant, how the teaching signal is obtained, which timescale applies, and whether changing the weights actually improves action selection. A global scalar multiplied by every recent activation can retain the same credit defect as a delayed clip grade.

Nor is ordinary Hebbian learning sufficient by itself. It can strengthen correlation without establishing useful action, and needs stabilizing mechanisms. Reinforcement learning alone does not specify perception or an exploration curriculum. Prediction alone does not specify preferences. Memory alone does not guarantee transfer. A working agent must make these functions cooperate under the actual observation and action constraints.

## How learning can begin without a human judge

The apparent chicken-and-egg problem disappears for a limited but important reason: **an action does not have to be good to produce a supervised prediction target.** The next observed frame supplies a target for predicting consequences of the preceding action. Repeating this yields experience about what the controller can and cannot affect.

That does not solve every bootstrap problem. Early actions may be uninformative, the world may hide relevant state, useful outcomes may be rare, and an encoder can discard the evidence needed for precise control. Those are empirical difficulties, not a logical requirement for a human to label each event.

Keep three sources of information distinct:

1. **Self-supervision:** what the agent actually observes after its own actions. This can teach dynamics and memory without a score.
2. **Endogenous evaluation:** whether an attempted prediction, self-selected goal, or sensed objective was fulfilled. This must be grounded in reliable senses; the agent's confidence is not automatically truth.
3. **Task preference:** what should count as desirable. The initial text brief and the game's visible consequences can provide this. A learner cannot infer uniquely from unlabeled pixels that collecting all stars is preferable to repeatedly returning to the title screen.

The project already permits a detailed brief, general pretrained models, and internally generated notes and judgements. Autonomous learning therefore need not mean no initialization or no objective. The relevant target is continued acquisition of new competence without humans providing demonstrations, routes, corrective action labels, or per-attempt verdicts.

Self-generated subgoals should eventually serve the task. Novelty, controllability, survival, and prediction improvement are candidate ways to acquire competence, not definitions of winning. An agent can become exceptionally good at manipulating its camera and remain useless at the game. The final objective, including earned stars, must remain in what it learns to achieve.

## A concrete silicon design to investigate

The proposal is one persistent agent with shared representations, dynamics, memory, and a controller. These may be modules in a single accumulating system; one agent need not mean one undifferentiated tensor. Components should earn their presence by improving the protected measurement.

### The online loop

The controller sees the latest frame, its own executed pad history, recent timing, a recurrent state, and a goal representation. It emits a pad at least every 100 ms, updating its decision from new observations. It never waits for training or the slow thinker.

The slow thinker works asynchronously on its own recent experience and notebook. It can choose goals, propose hypotheses, and use the tools allowed by H3. Its written controllers remain tools whose benefit must be distinguished from competence absorbed into shared weights. This research does not introduce a restriction on the thinker or remove it from the standing architecture.

A compact recurrent visual state should preserve information needed to distinguish motion, contact, impending failure, and whether a target persists across a camera change. Frozen pretrained visual features are a reasonable starting prior. They are not guaranteed to preserve the variables needed for motor learning. Adaptation of the temporal representation is a candidate only if an instrument identifies that bottleneck.

The learned world model predicts distributions over future observations or useful learned features conditional on executed action sequences. It must represent uncertainty and distinguish an unpredictable observation from a predictable consequence of a specific action. A deterministic next-image decoder is not the required product.

### One observation traced through learning

```text
observe frame and timing
update recurrent state using the previously executed pad
choose a pad from the shared controller and bounded search
record what was actually executed, when, and with what sampling probability
observe subsequent frames and any reliable own-sensed events
store the contiguous history without evaluator fields
update predictions from the observed future
update action values or the controller only from valid action-dependent targets
replay earlier experience to retain useful behavior
publish a new inference snapshot without blocking the controller
```

The adapter should expose evidence that the pad was executed. If it only records a requested pad, that limitation must be resolved or reflected in the trace. The repository already records an acknowledgement/logging defect; a more elaborate neural architecture cannot correct an incorrectly aligned action label.

The world-prediction objective can be expressed schematically as:

```text
state_t = encoder_with_memory(frames_up_to_t, executed_pads_before_t)
future_distribution = world_model(state_t, executed_pads_t_to_t+k)
prediction_loss = score(future_distribution, actually_observed_future)
```

Targets should not be allowed to collapse to a constant or encode only an easy background. A stable target encoder, reconstruction, or explicit anti-collapse constraint are candidate implementations. Each has costs; the test is whether the representation retains information that improves action choice, including the decisive buttons and short transitions.

### Obtaining action-dependent information

Observational correlations are inadequate when the existing policy chooses nearly the same action in every relevant state. The agent needs some variation whose selection probabilities are known. Variation must be temporally coherent enough to produce an interpretable consequence rather than per-tick dithering.

This does not require restoring an identical state. Comparable situations can be reached through ordinary play, with state/history differences retained in the analysis. Randomized action selection within the available situation helps identify an average action effect, subject to coverage and the quality of the inferred state. With no restores, two episodes are not exact counterfactual copies.

In particular, compare predictions after changing the candidate action while holding the preceding observed history fixed. Then evaluate on real held-out executions. A model that can decode a pad from its input, or classify a future it was already shown, has not passed this test. Neither has a model that distinguishes unrelated action/state pairs by spotting a familiar scene.

The controller should learn which action changes a relevant consequence, not just which consequence is likely at that location. This is the project's central unresolved issue. Hindsight can label a goal actually achieved in a recorded trajectory, but it cannot label what an unexecuted action would have done.

### Goals and practice from the agent's own experience

Short-term goals can be learned representations of reachable outcomes in the agent's own history. Candidate event classes can arise from recurring changes in its own sensory stream or the thinker's descriptions of its own play. The developer should not specify a catalog of game objects, star-specific outcomes, or routes.

Goal discovery and goal usefulness are separate. A visually distinctive screen transition may be a death, a camera movement, or a genuine accomplishment. Reaching a remembered image is not enough if multiple underlying situations produce that image. The agent must relate a goal to consequences, capability, and the objective supplied in its brief.

A practice selector could prefer outcomes whose mastery is improving, whose uncertainty is reducible, and whose acquisition expands useful future choices. That is an engineering hypothesis. Prediction error alone is unsafe as an intrinsic reward because stochastic pixels and camera effects can remain surprising indefinitely. Ensemble disagreement is only an imperfect uncertainty estimate, not a guaranteed solution.

At first, keep the current goal-selection and practice regime fixed while measuring a change to motor credit. Adding goal discovery, a new world model, a new memory system, and a new intrinsic reward simultaneously would make a null result hard to interpret. Biological richness is not a reason to build every component at once.

### Search and shared skill acquisition

Search should compare short continuations under the learned model and act on the latest observation. Extend a planning horizon only where real data establishes useful action-conditional predictions. R010's deterioration between one and five seconds is a reason to measure this horizon rather than assume it.

The controller can learn from decisions and successful experience generated by its own search. It can also learn from its own thinker-created tools under the charter. Transfer with those tools disabled is what distinguishes acquired shared skill from outsourcing the solution to code written for one scenario.

Search, replay, and model learning should share the agent's accumulated experience. Imagining from a remembered moment is allowed; restoring the emulator to that moment is not. Search must not request extra real game steps or rely on pausing the world, so the same architecture remains meaningful for online games.

### A lifetime that actually persists

Persistence must cover model parameters, optimizer states, target networks, normalizers, replay contents and indices, update counters, random-number states, memory, notebooks, objective history, and the game save. Online transient state may need principled reinitialization after a natural game restart; this differs from reinitializing learned weights.

A frozen checkpoint is an evaluation copy. Evaluation should not corrupt the continuing learner or silently become its parent. Retention and new learning should be measured after additional experience from the same lineage.

Dohare and colleagues demonstrate useful artificial-network remedies involving selective reinitialization. That is evidence about a computational problem, not permission to silently reset this project's learned network. Begin with approaches compatible with the standing lifetime requirement, and explicitly resolve any proposed exception before using it. [Dohare et al., 2024](https://www.nature.com/articles/s41586-024-07711-7).

## What existing artificial learning research contributes

**Dreamer supplies a serious implementation reference for learned dynamics, replay, and imagined policy improvement.** Its 2025 paper reports broad performance with one algorithm configuration. That is different from demonstrating one continuously retained network learning all those environments throughout a lifetime. [Hafner et al., 2025](https://www.nature.com/articles/s41586-025-08744-2).

Its Minecraft environment also illustrates why interfaces must be inspected. The official environment supplies inventory, equipment, breath, health, and hunger observations alongside images; it includes abstract crafting actions and rewards for twelve item milestones. Importing that setup would violate this project's constraints. Its success is evidence for the algorithm family under its actual interface, not a solution to our pixels/pad-only objective. [Official Diamond Env specification](https://github.com/danijar/diamond_env/blob/main/README.md).

**Differentiable plasticity and evolutionary learning-to-learn demonstrate that adaptation rules themselves can be optimized.** Miconi and colleagues learned plastic connections in recurrent networks; later work evolved plastic, modulated networks that acquired held-out simple cognitive tasks from stimuli and rewards. These are useful demonstrations of multiple learning timescales. Their task distributions, rewards, and outer-loop computation remain part of the training cost. They do not establish superhuman general motor learning from a blank pixel interface. [Miconi et al., 2018](https://proceedings.mlr.press/v80/miconi18a.html), [Miconi, 2023](https://proceedings.mlr.press/v202/miconi23a.html).

**Continual-learning research exposes a separate failure mode from forgetting.** A network can lose the ability to acquire new behavior even if it is repeatedly trained. The relevant diagnostic here is whether learning speed on new experience declines as the agent ages, alongside retention of old skills. Mechanisms should be compared under a fixed lifetime and compute budget. [Dohare et al., 2024](https://www.nature.com/articles/s41586-024-07711-7).

**The Era of Experience is a research direction, not a delivered architecture.** Silver and Sutton argue for persistent streams, grounded action and reward, and reasoning over experience. This agrees with the owner's objective. It does not supply the missing proof that a particular world model, memory, or reward rule will learn efficiently under these constraints. [Silver and Sutton, 2025](https://storage.googleapis.com/deepmind-media/Era-of-Experience%20/The%20Era%20of%20Experience%20Paper.pdf).

## What is materially different from the failed ideas here

The repository's prior-art search found extensive previous world-model, replay, novelty, and consequence-head attempts. Those mechanisms are not new to this project. The difference must be a measured repair to a failed link, not a biological name.

| Existing evidence | Consequence for this proposal |
| --- | --- |
| R001: own-event learning improved castle entry, 37/96 versus 6/96 with shuffled labels; decisions were 1 Hz | Own experience can improve behavior here. This does not meet the present real-time or precise-act bar. |
| R010: action-conditioned prediction AUC 0.843 at 1 s, 0.772 at 2 s, 0.607 at 5 s; useful live control did not follow | A good prediction metric is insufficient. Require the changed action choice and subsequent frozen gameplay effect. |
| R019: appearance novelty was exploited through camera behavior | Do not pay raw visual novelty and call it curiosity. |
| R020: temporal novelty increased coverage but was undirected; the result was underpowered | Avoid calling broader exploration task progress or a valid negative on every novelty method. |
| R052: the own-foot foothold critic's action-swap advantage was uncertain and it ignored the decisive jump button | Forced chunks and hindsight already exist. Merely repeating them is not a new design. Test whether the representation and loss preserve the necessary action-conditioned transition. |
| R073: delayed step grades gave no reliable within-decision credit in 18 body-hours per arm; the outcome gate stayed shut | Shorter labels must actually be more informative. An eligibility trace multiplying the same uninformative grade is not a repair. The run was stopped before its planned exposure, so retain UP. |
| R074: live pointer hit 0.204; permuting phrases scored 0.209 | The pipeline is present, but this measurement does not demonstrate word grounding or improved play. |

Source: [results.jsonl](/home/yezus/agent/lab/results.jsonl), [FAILED.md](/home/yezus/agent/docs/FAILED.md), and [STATE.md](/home/yezus/agent/docs/STATE.md). No new gameplay verdict was generated by this research.

The narrow candidate is **better temporally resolved, action-specific credit using the existing interaction loop**, with persistence fixed as a prerequisite. If available own-sensed outcomes contain no resolvable information about different actions, another critic architecture is unlikely to help. Establish what is missing before choosing whether to change the representation, the experience distribution, the outcome sense, or the credit mechanism. Change the identified component first.

## A test that could refute the proposal

This is a measurement specification for a future card, not a launch authorization or a completed power calculation. Q3 remains proposed; no active run was found during this audit.

**Question:** given comparable own experience, does repairing the identified local credit bottleneck make a shared controller acquire a frequent, self-sensed action outcome faster than its frozen parent and a shuffled-control learner, while retaining an earlier skill?

For B1, the outcome classes must come from the agent's own play and senses or thinker. A developer-selected landing task would remain a B0 diagnostic. The first task should expose the credit problem frequently enough to measure; it must not encode a route or a per-star solution.

Before a learning run, the exact pipeline needs one traced example. Preserve the preceding observation, executed pad and timing, subsequent outcome, stored row, update, and changed choice. Tests should fail under the known bug classes: a one-tick alignment shift, future-frame leakage into the current state, a masked decisive button, or a learner that ignores the action. These tests are instruments, not proof of gameplay learning.

Then compare the learning arm against a frozen parent and a matched shuffled control. Keep architecture, data budget, update count, permitted priors, and interface comparable. The control's definition must match the changed component; shuffling only a scalar reward does not control a separate self-supervised dynamics update. Report differences in exposure caused by the policies themselves.

Measure frozen checkpoints from natural power-on play on new seeds, paced in real time. Report success per attempt/visit, attempts per body-hour, time alive, time to regain an opportunity, and one earlier skill. Include the thinker and thinker-written-code ablations required by the charter whenever those components can affect the primary. Look at contact sheets before accepting the counts.

Size the run from its measured base rate and a prespecified effect, with dependence clustered by body. Twenty expected events per arm is only a floor. The present research cannot honestly supply an exposure number without the chosen sensor's validated rate and opportunity distribution. Loss improvements, AUC, and passed tests remain diagnostics.

The informative outcomes are distinct:

| Observation | Interpretation |
| --- | --- |
| Outcomes cannot be sensed reliably at the required timescale | The learning signal is not ready; diagnose the instrument before interpreting a learner null. |
| Outcomes are sensed, but candidate actions have negligible identifiable differences in the available data | Improve the experience distribution or representation; another value head alone is unsupported. |
| Predictive action dependence improves, but frozen behavior stays flat at adequate exposure | Prediction-to-control conversion failed. |
| More opportunities, but the same success rate per opportunity | Retry economics improved; precise skill acquisition has not been established. |
| Performance improves only with the thinker's scenario-specific code enabled | A useful tool exists; shared-controller learning remains unproved. |
| The learning curve rises against both controls and preserves the earlier skill | Evidence for the current rung; transfer and another game remain separate tests. |

The full design contains several hypotheses. A positive test of one repair does not validate every biological analogy. A negative test should narrow the failed link, rather than trigger another unmeasured whole-agent redesign.

## What sample efficiency must mean

Count real interactions, attempts, and elapsed experience separately from internal computation. Replaying a transition one hundred times is still one environmental transition and one hundred training uses. An imagined transition is model computation, not an additional observation of reality.

For each task, record the number of real interactions needed to cross a fixed competency threshold and the area under the frozen learning curve over a fixed experience budget. Also report training compute, planning compute, model calls, and all earlier experience used to establish the starting competence. A larger amount of internal computation may improve sample efficiency while worsening wall-clock efficiency; both matter here.

Across a lifetime, measure whether previously acquired competence reduces the experience required for a new skill. Distinguish positive transfer, retention, and preserved capacity to learn. A high score after reinitializing on each new game does not establish the owner's objective.

Saying the agent surpasses human learning efficiency requires an actual comparable human reference: matched novelty, sensory/action access, success criterion, prior experience accounting, and interaction budget. An animal's short adaptation phase and an artificial learner's entire development are not comparable sample counts. Human evaluation aggregates can serve as a reference without importing human action demonstrations into training; absent a matched reference, report improvement over the frozen agent instead.

## Modern silicon is sufficient for a meaningful test

The two RTX 4090s and the 72 GB RTX PRO 5000 in this workspace are sufficient resources to investigate a compact recurrent controller, online dynamics learning, own replay, and bounded planning. This is an engineering feasibility judgement, not a measured throughput claim or a prediction that the final bar can be reached on this box.

Reuse the measured fast adapter/encoder/planner path. Put learning and slow model calls off the action thread; publish inference snapshots asynchronously. Choose fleet size, network size, replay ratio, and search width from an instrument run on the exact command. Report capture-to-pad latency under concurrent training and thinker activity.

There is no evidential reason to begin with a molecular brain simulator, a copied connectome, or new neuromorphic hardware. Conventional tensor operations can implement recurrent state, local eligibility-like memory, sparse activation, multiple update timescales, and learning from prediction errors. Spiking implementations are another possible research variable, but biological resemblance alone does not establish better learning per observation or better performance on these GPUs.

An outer evolutionary or meta-learning loop could eventually tune the agent's update rules from its own task experience. It should come after an inner loop demonstrably learns. Otherwise it multiplies the cost of an unresolved measurement and objective problem. Any outer-loop experience and selection cost belongs in the efficiency accounting.

## What to retain from this repository

The audit found **2,753,297,559,552 allocated bytes in `runs/`**, approximately **2.50 TiB**. The display from `du -h` rounds this to 2.6T. Source code is a negligible fraction of that footprint. A static transitive dependency analysis of the current launcher plus its dynamically selected body found 26 local modules totaling 472,425 source bytes; this is not proof that every runtime dependency has been enumerated.

| Material | Use for the superlearner | Disposition |
| --- | --- | --- |
| Frame/pad adapters, real-time fleet, strict game binary | Provide the allowed interface and natural experience | Retain and reuse |
| Visual encoder and learned dynamics/planner | Existing priors and measured short-horizon capability | Retain as baselines; replace only a demonstrated bottleneck |
| Own-experience stores and replay machinery | Learn without demonstrations and measure retention | Retain provenance; admit data explicitly |
| HUD/own-sense components | Potential endogenous outcome signals | Reuse only within their measured scope |
| Async thinker and notebook interfaces | Slow reasoning and persistent hypotheses | Retain; separate their contribution from controller learning |
| Baseline checkpoints, saves, ledgers, cards and forensic review | Reproducibility, retained competence, and avoiding repeated failures | Preserve |
| Contaminated or incompatible historical runs | Evidence about previous failures and constraint breaches | Keep out of learner inputs; preserve as evidence |
| Unreferenced scaffolding | No presumption of usefulness | Remove only after dependency and uncommitted-work checks |
| Rebuildable caches | No learned state | Disposable, but only a few MiB were identified |

All four baseline checkpoint hashes matched [baselines.json](/home/yezus/agent/lab/baselines.json). The existing [clean-store manifest](/home/yezus/agent/runs/s5/learner/CLEAN_STORES.json) lists 13 admitted stores occupying 513,122,111,488 allocated bytes, approximately 478 GiB. That is the ledger's existing admission decision, not a fresh verification of every stored row. Its evaluation-field exclusions must remain intact.

That manifest already excludes specific contaminated sources, including `runs/s4/lantern`, `runs/s4/lantern2`, `runs/motor/worth/diag`, and descendants of the `crl_F/hurt8/run43` prototype. Preserve the distinction between stored evidence and admissible training experience. Do not move paths casually: cards, checkpoints, and baseline manifests refer to them.

The largest run groups, rounded from allocated storage, were:

| Directory | Approximate size |
| --- | ---: |
| `runs/s4` | 493 GiB |
| `runs/s3` | 488 GiB |
| `runs/s5` | 373 GiB |
| `runs/lab` | 362 GiB |
| `runs/rl` | 276 GiB |
| `runs/motor` | 208 GiB |
| `runs/hands` | 206 GiB |
| `runs/vrl` | 120 GiB |

These sizes are an inventory, not a deletion list. A failed experiment may contain reusable experience, a required baseline, or the only evidence explaining why an approach failed.

Deleting modules called legacy would currently break imports. The active dependency closure includes `two.py`, `climb.py`, `land.py`, `policy.py`, `wm.py`, `novelty.py`, and `replay.py`. Some modules outside this closure still support retained baselines and analysis. Source simplification requires a concrete dependency refactor; filenames do not establish disuse.

The only demonstrated regenerable candidates were `.pytest_cache`, `.ruff_cache`, and Python bytecode caches under `couch/` and `scripts/`, totaling 4,063,232 allocated bytes, about 3.88 MiB. Removing them would not meaningfully address the storage problem.

There are also 82 old worktrees, about 165 MiB: 53 clean and 29 dirty. Two contain substantive uncommitted material, including an untracked result file. Blanket removal could erase evidence. In particular, preserve `/home/yezus/agent/.claude/worktrees/agent-aece8d5b10cfe753b` and `/home/yezus/agent/.claude/worktrees/wf_7ab30fc1-131-1` pending a dedicated content check.

The owner clarified during this research: **delete only paths the owner specifies with an override.** No paths were specified; nothing was deleted. This is an operational instruction for the requested cleanup, not a change to the charter.

## Concrete implementation gaps exposed by the audit

1. **Training continuation was missing; repaired on 2026-10-27 (R076, instrument).** [body.py](/home/yezus/agent/couch/agent/body.py) now saves and restores the live and published weights, optimizers, mature replay, word vectors and IDs, pointer state, random streams, counters and gates. All 58 instrument/regression cases passed, including exact deterministic CPU continuation under the same update schedule. This repairs persistence; it does not demonstrate useful gameplay learning. The first run was recorded BR (R075) despite 55 passing tests because review found a concurrent word-snapshot race and a missing recorded restart boundary; both now have regression tests.
2. **The main live entry is game-specific.** [drive.py](/home/yezus/agent/scripts/drive.py:278) loads `sm64` directly and chooses SM64 fleets and buttons. A generic adapter factory exists, but the live path has not yet established the same-code property across games.
3. **Acknowledged-action credit repaired and bounded on 2026-10-27 (R091/R106, instruments).** Body uses the latest acknowledged pad in its history. The opt-in local motor path records actual 1/2/3/9-pad prefixes and interruptions, excludes abandoned suffixes, and retains invalid-window evidence. The strict v6 real-time bridge now additionally records every native applied pad with actual application and capture times, independently of image consumption; the live loop retains complete interval segments. R106 recovered all58 submitted sequences across193 native iterations, including135 held iterations and a21-frame observation gap. An independent raw decoder reconstructed all54 complete intervals. The fixed-duration motor path still rejects variable or mixed intervals; complete recording does not make that learner duration-aware or establish concurrent fleet latency.
4. **Useful action credit remains unproved; diagnosed further on 2026-10-27 (R087, instrument).** A retained-checkpoint audit found that consequence and reach prediction losses have no gradient path into the action chooser, while its command/description heads receive broad step labels. In 33,196 labelled decisions, the median delay to the declared outcome was 5.8 seconds; 2,916 step verdicts supplied those labels. All 344 held-out randomized binary-labelled decisions executed the selected first ten pads, but none executed all twenty scored pads. State-and-command-only prediction loss was 0.5164; adding the selected action gave 0.5206. Two held-out bodies do not establish a powered causal null or a sole cause. A tied-rank AUC bug was repaired: corrected action ranking remains 0.4815 versus 0.5293 for the shuffled-label head. Four falsifier tests and the independent integration read passed, without new gameplay, training updates or thinker calls. [Audit and source hashes](/home/yezus/agent/runs/lab/Q3-motor-audit/20261027-092327/audit.json).

Continuation uses the full `learner.pt` or `body/final.pt` in the original run directory, with matching configuration and devices. A new launch card can use the existing run and `--resume 1`; it retains the current notebook, ordinary game saves and existing spending cap. It never restores an emulator state. Completed replay survives; unfinished physical outcome windows are censored across restart. Routine `body/ckpt_*.pt` snapshots remain inference-only to avoid repeated full replay copies. Older checkpoints did not save the missing state and cannot provide an exact continuation; they remain frozen-readable. Notebook and game saves remain external continuing files: a historical frozen evaluation must explicitly supply a sealed notebook copy from that checkpoint's time, rather than its now-newer notebook. The body still stops admitting replay at 400,000 decisions and the pointer at 8,000 frames, so indefinite adaptation remains unresolved. Large-replay real-time latency and CUDA continuation equivalence were not measured by this instrument.

Repairing the third item is directly relevant to a valid learner trace. Generalizing the entry path matters before a second-game claim. None of these persistence or instrumentation repairs establishes the fourth. A proposed change must identify the measured gameplay failure it repairs, the action-to-outcome link it changes, and a frozen gameplay comparison that can reject it. Prediction gains alone remain insufficient, as the matched Dyn continuation and R073 already showed.

**Follow-through, R088/R091 (2026-10-27).** An added local consequence head, initialized from the existing consequence head while preserving all prior learned state, now directly scores action prefixes by predicted target-relative position. Its synthetic instrument improves choices from 50% to 100% while an action-shuffled copy stays at 50%; populated-state continuation and 52 checks pass. This is not evidence of better play. Before fitting real labels, exact saved-frame triplets exposed switched or absent pointer targets and inaccurate body anchors: even an optimistic reading gives only 3/12 valid triplets against the registered 10/12 requirement. The new real-data update and control paths remain disabled. A valid visual outcome sense and complete real-time action history are the remaining prerequisites; neither is supplied by a green synthetic test. [Instrument and limits](/home/yezus/agent/runs/lab/Q3-motor-credit/20261027-101036/review.json), [visual failure evidence](/home/yezus/agent/runs/lab/Q3-motor-sense/20261027-095148/sensors/review.json).

**Further sensory validation, R105/R106 (2026-10-27).** Visible body boxes and distinctive stationary scene references, checked by bidirectional local image correspondence and photometric agreement, supplied50 accepted clips from192 fresh full-resolution clips across four bodies. Independent review found49/50 plausible, counting one uncertain stationary texture against precision, with no accepted absent/switched reference or invented body projection. All12 identical-image controls reported zero relative motion. Median measured motion was28.07px at0.3s and55.21px at1s. Earlier failed sensing cards remain failed; the larger card used measured yield to size exposure. These retrospective labels support a restricted screen-dynamics diagnostic. They do not validate contact, physical progress, an online target sensor, or precision below the roughly12px audit resolution. All50 model labels remain unchanged; reviewer geometry never enters replay. [Visual audit](/home/yezus/agent/runs/lab/Q3-sense-supply/20261027-112023/sensors/reviewer_review.json), [native history audit](/home/yezus/agent/runs/lab/Q3-action-native/20261027-114008/native/reviewer_review.json).

**Real motor consequence test, R107 VN (2026-10-27).** From40 training clips and10 held clips on a withheld body, the head received320 updates at each of three fixed optimizer seeds. Mean held error was57.019px frozen,58.086px learned and58.590px action-shuffled. Learned training error fell to6.555px, and19/20 hypothetical held choices changed per seed, but every registered improvement criterion failed. An independent complete rerun reproduces all six checkpoint trees; a real first-update trace establishes the sensory-row/update/changed-choice path. The current fit does not generalize in this small diagnostic. It does not identify whether more experience or a different representation is necessary, and one held body does not support a powered causal or gameplay null. Original weights, optimizers, replay, notebook and saves remain unchanged; diagnostic states are preserved with control/sensor gates off. No learner fleet followed. [Independent result](/home/yezus/agent/runs/lab/Q3-motor-local/20261027-114414/reviewer_review.json), [real trace](/home/yezus/agent/lab/cards/Q3-motor-local.trace.md).

## What would change the recommendation

If precise own-sensed outcomes are reliable but the current representation cannot distinguish their causes, change the representation. If representation and actions are informative but updates do not change choices appropriately, change the credit/control update. If the system learns a skill but cannot regain opportunities, address retry economics. If it learns and then forgets, address consolidation and stability. If it retains skills but becomes slow to acquire new ones, address plasticity.

The evidence supports investigating a persistent, embodied learner with several interacting forms of memory and plasticity. It does not justify a promise of superhuman learning speed, a universal brain equation, or learning without any preference or feedback. The decisive result remains rising competence from the agent's own experience, preserved across a continuing lifetime and transferred beyond the situations that supplied it.

## Scope and verification record

Research date: 2026-10-26, using the owner's local date. Sources include foundational primary experiments and relevant 2024–2026 connectomics/plasticity work. Searches covered the principal model taxa, synaptic and circuit mechanisms, sensorimotor adaptation, internal feedback, consolidation, continual learning, and software precedents. Primary articles and official author/code sources support the substantive claims. Publisher full text and author manuscripts were inspected where accessible; PubMed abstracts were retrieved through Europe PMC when publisher/browser access failed. Full-text inspection was not achieved for every item in the species map.

One builder and one reviewer contributed. The reviewer audited dependencies/storage and challenged the distinction between anatomical maps and algorithms, the scope of the fly findings, squirrel adaptation versus initial learning, causal credit without restores, and the B1 measurement requirements. No game, network training, or timing benchmark was run. No new gameplay result, charter change, protected-question change, or deletion was made.


## Executed motion learning and its limit, 2026-10-27

R130/R131/R132 close the operational loop: the measured adjacent-motion weights now select an actual next pad every tick, including during frozen inference; current pixels provide context while updates and replay writes run in the background. The continuing R128 lifetime retains weights, sufficient statistics, optimizers, replay, partial batches, goal repertoire and random streams across ordinary game restarts. No human or model grades enter the new learning loop. Fifty-six integration/falsifier checks and independent native source reconstruction pass.

R133, clarified by R134, is a **partial positive control instrument, not useful gameplay evidence**. After twelve additional body-minutes, frozen eight-body five-minute reads reduce realized remembered-motion MSE from0.0450157 at the parent to0.0400416, versus0.0518833 for a matched action-shuffled learner. That is11.0percent below parent and22.8percent below shuffled. The earlier seven-minute checkpoint is already0.0393015; the final-minus-earlier95percent interval crosses zero. The registered35percent and continuing-gain criterion fails. All16,581retained rows and445newshuffled batches were independently reconstructed;776common complete attempts preserve the modest contrast. The number of rows includes two correlated horizons per observation and excludes the substantial inherited f5 experience from any new-sample claim.

Useful gameplay remains unestablished. The final controller has6water exits in8.965water minutes, versus the parent's5in4.797minutes and the earlier navigation controller's28in20.062minutes. All motion arms enter the castle0/8times; the earlier controller does so2/8times, both after a death, and reaches a painting room1/8times. No arm earns a star. These event counts are sparse, and no gameplay or retention pass is warranted. Motion mode samples old sensory outcomes and bypasses the prior navigation planner; it does not yet select goals according to the brief or HUD objective.

The motion objective also has a weak-reference limitation: a mathematically zero flow field has lower mean goal error than the final controller, though that reference was not executed as a policy. Increased realized motion energy and slightly reduced camera use rule out explaining the small parent contrast merely as quiescence or extra camera input. Better prediction, changed control, local control improvement and useful gameplay remain distinct claims. The eight-body reads average10Hz with native capture-to-send p99 at most68.95ms in the logged windows, but maxima190.82ms and occasional held intervals preclude claiming perfect deadline compliance. The percentile windows cover roughly four of five minutes; full-run counters record16held controller intervals out of24,016per motion arm. R134 clarifies that the earlier28.37ms figure starts at host frame receipt rather than native capture.

[Registered test](/home/yezus/agent/lab/cards/Q3-motion-control-curve.md), [executed trace](/home/yezus/agent/lab/cards/Q3-motion-control-curve.trace.md), [full frozen read](/home/yezus/agent/runs/lab/Q3-motion-control-curve/20261027-155635/report.json), [learning curve](/home/yezus/agent/runs/lab/Q3-motion-control-curve/20261027-155635/control_and_gameplay.png). All states, ordinary saves and evidence remain preserved; no experiment remains active.

## Executed goal learning and feedback supply, 2026-10-27

R137 connects an additional loop: the thinker proposes independent immediately attemptable goals, a persistent contextual scorer selects one with recorded random exploration, the existing learned pointer and planner execute it, and the thinker observes the exact attempt's start, middle and end images. Its separate objective-progress observation updates real and matched shuffled scorers. A later actual choice changes from the prior's preferred alternative to a learned alternative and reaches the native pad. The original navigation weights, optimizer, replay, notebook and game save persist; goal replay, pending updates and random streams survive a natural restart. This instrument uses the existing pointer navigator, not the separate motion-practice controller.

The measured shortage is informative feedback. Across 241 choices and 210 graded attempts, the thinker reports 183 unknown progress, 25 unchanged, two backward and no forward or completed objective. Four live greedy preferences change and three are executed. The two negative examples come from one body. R144 finishes eleven pending neutral examples, bringing the total fitted observations to 27. Completing that solver work is not additional experience or proof that more compute improves gameplay. The same 210 attempts contain 59 completion=yes grades, but completion and usefulness are different quantities: several completed goals merely ask movement toward something. A future estimate of executability would need to retain that distinction and pass a new gameplay comparison.

The owner's permitted alternatives were actually exercised. Local Qwen3.8-27B-FP8 loaded about 28.5 GiB on the RTX GPU and reconsidered 32 exact own clips, but some confident progress grades invented a pit, death or arrival. Claude Haiku5.5 evaluated eight goal-blind image pairs with reversed and identical controls; six of eight reversal pairs were consistent, with no objective event found. Neither probe supplied training labels. The production thinker now supports asynchronous Claude and local inference, records the actual provider/model and preserves it across continuation. Those are resource and persistence improvements, not evidence of a better internal reward sense.

R150 is a valid negative for the registered joint 50% gameplay-gain target. In eight-body, twenty-minute frozen reads, water exits per exposed water-hour are 88.72 prior, 92.68 middle, 95.66 final and 98.27 shuffled, from 162/114/146/165 events over 1.826/1.230/1.526/1.679 water-hours. Final versus shuffled is −2.61/hour with body-bootstrap 95% interval [−34.00,+26.58]; the rate-ratio interval [0.710,1.308] excludes the target. Later versus middle is +2.98 [−21.08,+27.69], so the rising point estimates do not establish a learning curve. Every arm earns zero stars; only shuffled reaches a course, on one of eight bodies. Middle never overrides the first proposal. Final changes five choices, four of which ground a target; one change attributable to the later update is independently traced into a native applied pad. This proves changed control without useful progress.

All six frozen arms retain exact learned-state and notebook hashes. Logged post-warmup capture-to-pad p99 stays below 56.17 ms and fleet p99 below 89.15 ms; complete counters show no further held boundaries after startup. The last-minute percentile summary is absent in each arm. The five-minute thinker-off pair has different water rates despite identical effective policies, so it supplies no retention pass and exposes variability not fully represented by the conditional body bootstrap. It is not evidence of forgetting. Terra training to Haiku evaluation and sequential windows remain limitations; small effects are unresolved. The first star remains unestablished. [Full gameplay read](/home/yezus/agent/runs/lab/Q3-goal-gameplay-read/20261027-180748/report.json), [curve](/home/yezus/agent/runs/lab/Q3-goal-gameplay-read/20261027-180748/goal_gameplay.png). [Goal trace](/home/yezus/agent/lab/cards/Q3-goal-control-native.trace.md), [registered gameplay read](/home/yezus/agent/lab/cards/Q3-goal-gameplay-read.md), [completion-clip audit](/home/yezus/agent/runs/lab/Q3-goal-control-native/20261027-171118/completion_audit/read.json).


R152 also rejects the tested reuse path for completion labels. A leave-one-body-out ridge probe on all 185 clear own yes/no attempts has equal-body Brier error 0.298, worse than context alone (0.277), mean shuffled feedback (0.275) and a training-frequency constant (0.219). Full versus half-data error changes by +0.018 [−0.023,+0.065]. No diagnostic weight enters the lifetime. These labels may contain information another representation can use; this estimator has not demonstrated it. Exact source copies, all predictions, permutations and fitted diagnostic states remain in the [probe record](/home/yezus/agent/runs/lab/Q3-goal-completion-probe/20261027-185838/probe/report.json).

R151 repairs an independent objective-credit defect: a new objective claim with visible changed-frame evidence can pay even when the broader progress judgment is unknown. Nondeath fades may offer their exact preboundary images regardless of scene novelty; arrival alone never pays, and death/reset/unresolved boundaries, identical images and contradictory grades remain excluded. A first eligible objective can trigger a partial background update, and its replay survives later death and continuation. Fifty-five checks include injected ignored-event and frozen-update failures. This establishes wiring, not a reliable objective sense: no actual positive objective was observed.

R153 continues the same lifetime through two natural two-minute legs with Claude, and inherits that provider on the second restart. The learner retains 54 goal observations, 43 fitted and 11 pending, while all prior navigation weights, optimizers, replay and pointer state remain exact. The 27 new readable observations are neutral. One background update changes a later goal preference and an independently traced native pad; no positive objective appears. These later weights have not had another frozen gameplay comparison. The current checkpoint, notebook, ordinary save, all earlier checkpoints and the separate motion-learning lifetime are retained. No experiment remains active; the latest Codex meter is 72% against the owner's 80% ceiling. [Continuation audit](/home/yezus/agent/runs/lab/Q3-goal-claude-resume/20261027-190102/reviewer_final.json), [current handoff](/home/yezus/agent/docs/STATE.md).

## Motor preparation and the current control path, 2026-10-29

The owner's supplied video explains how recurrent population activity can prepare a movement without immediately changing
muscle output. With a linear readout `u = W h`, changes in `ker(W)` leave the instantaneous output unchanged. This is a useful
description of internal state, not a plasticity rule or a method for deciding which skill is useful. Kaufman and colleagues
measured preparatory population activity preferentially in output-null dimensions in trained macaques; they did not derive
a general sample-efficient learner. [Kaufman et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC3955357/).

The video's fully autonomous release is a simplifying model, not a requirement to stop sensing during execution. Preparation
can occur briefly even without an imposed delay, and computational work on sequential reaches studies successive preparation
while executing movement. Keeping sensory feedback and allowing the next action to be prepared while the current one runs
is the relevant engineering inference. Neither a literal null-space projection nor a new recurrent layer supplies the missing
learning objective. [Lara et al., 2018](https://elifesciences.org/articles/31826),
[Schimel et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11421851/).

There is also direct counterevidence to treating motor cortex as an isolated generator after a go cue: in a mouse reaching
task, inactivating thalamus disrupted cortical activity and movement during execution. The relevant dynamics were distributed
across interacting regions. This does not invalidate output-null preparation; it limits the stronger autonomous-cortex
interpretation. [Sauerbrei et al., 2020](https://pubmed.ncbi.nlm.nih.gov/31875851/).

The concrete biological analogy is feedback without a human teacher, not learning without feedback. In this project, several
signals must have distinct destinations: observed consequences update action-conditioned predictions; completed attempts
teach reproducible control; failed attempts must change action choice; and observed later progress teaches which prerequisites
were useful. Predicting an arbitrary sensory change cannot substitute for the last two. A local attainment also has to change
the active execution state so that its own continuation does not undo it. This is a design requirement, not a solved algorithm.

The retained R189/R190 audit finds three breaks in this path. Of245training rows,21are positive, and only positive sequences
directly train the motor. A negative example has no gradient to any motor parameter; apparent motor changes on its admission
come from replayed positives. In R190's final arm647/775windows bypass the sequence scorer. On868known new-body windows with
64positive judgments, that scorer's AUC is0.6676 with actual actions and0.6696 with matched-length actions exchanged across
bodies; action-advantage AUC is0.49595. This does not establish useful action discrimination. Increasing the scorer's control
or repeating more updates is unsupported by this evidence. These are post-hoc diagnostics using own judgments, not an
independent gameplay claim. [Audit](/home/yezus/agent/runs/reviewer_20261029/experience/action_dependence.json).

Finally, confirmed local success only entered memory; it did not retire the active goal. Two visually inspected exits were
followed by73.2s and141.4s of the same goal. The current repair assigns each adoption an identity, ends a matching goal when
its admissible completion arrives, and invalidates plans prepared before that completion. A delayed old outcome cannot retire
a new adoption with the same wording. The retained navigator runs while a new plan is prepared. This repairs lifecycle only:
the judge still arrives seconds later, and useful fast termination, causal skill learning and reliable composition remain
unestablished. The exact frozen comparison is registered in
[Q3-experience-retire](/home/yezus/agent/lab/cards/Q3-experience-retire.md). It changes no learned weights and cannot demonstrate
learning speed, a first star or a super-learner.

R191 recorded a broken first comparison: a null judge reply poisoned later plan-memory formatting. The corrected complete
comparison, R192, ended with castle entries before first death 3/8 retirement, 2/8 continuation, 3/8 programs-on and 6/8 retained
navigator. All stars were zero. Fourteen completed-goal retirements executed correctly, but reports arrived after some
achievements were already undone. No useful-player or learning claim follows. Small differences remain unresolved; no new
training was launched. [Complete read](/home/yezus/agent/runs/lab/Q3-experience-retire2/20261029-024439/read.json).
