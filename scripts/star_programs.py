"""Research questions and evidence exchange for the blank-save tournament."""

from pathlib import Path

import lab_dashboard as dash
import lab_neon

FABLE, OPUS, NEON = "claude-fable-5-2", "claude-opus-5-5", lab_neon.MODEL
LABELS = {FABLE: "Claude Fable 5.2", OPUS: "Claude Opus 5.5", NEON: "Gemini Neon · Extra High"}
PROGRAMS = {
    "physics": (
        "Physical prediction",
        """Can an action-conditioned model of body, camera, support and
    moving objects discover how to correct drift? Challenge it on interventions whose consequences
    differ despite similar starts. Test whether the predicted recovery actually improves the outcome.""",
    ),
    "transfer": (
        "Foundation model transfer",
        """How can a pretrained embodied or visual
    prior convey useful behavior on day one? Ground training supervision in conditional sensory predictions.
    Prove the player's actions use it. Test prior-only, adaptation and interference. Audit contamination.""",
    ),
    "practice": (
        "Learning to experiment",
        """How can the player invent a missing intervention and learn
    from the discrepancy on the next attempt, even with no past successful trajectory? Test action
    alternatives, active experiment choice, memory ablation and transfer across changed approaches.""",
    ),
    "belief": (
        "Memory and reasoning",
        """How can a player remember a request, infer hidden resources
    and the conditions for using them, then revise a plan when surprised? Test perceptually similar
    situations requiring different actions, changed requests, interruptions, and genuine recovery.""",
    ),
    "open": (
        "Independent challenger",
        """Challenge the framing itself. Choose an independent theory of
    fast skill acquisition from an unfamiliar embodiment. Identify an assumption shared by past failures
    and an original, inexpensive experiment with a real chance to overturn the current architecture.""",
    ),
}
CHARTER = """Design one embodied learner. A family asks for French omelettes in an unfamiliar house.
It must discover what is available, infer tool use, remember constraints, notice an unexpected result,
revise its beliefs and use what it learned next time. Explain how your mechanism handles that, real-time
adversaries and unfamiliar controls. Only test in real SM64. The objective is an autonomous first new
star from a blank save, then distinct stars with retention and faster acquisition, through the ending.
An 8-year-old brings physical and semantic priors. A blank game save need not mean a blank brain.

Use only pixels, issued actions, and a manual. No target demonstrations, assisted trajectories, game
telemetry in learning or selection, restores, placement, per-game code, route tapes, fixed context bonuses
or investigator-specified destinations or controls. Learn from verified self-play. Use general pretrained
visual and motor priors, fast neural perception, memory and action prediction. Measure fresh frame-to-pad
decisions and latency as well as pad emissions (>=10 Hz).
Do not assume the old controller, representation, goal list, action duration or learning algorithm is right.
Changing a goal score while retaining an incapable executor has already failed. No parameter sweeps.

Science standard: matched real starts and comparable interaction budget, all failures included. Separate
training, selection and unseen start families with their descendants. No information from future actions.
Ask what the learner can newly cause and reuse. A similar image, elapsed time, survival, a reward animation
or an offline score alone is insufficient. Reject resets as action credit. Require prior-vs-adapted,
relevant-memory or goal ablation, camera variation and a black or stale screen control. Judge new access
before a death separately. Verify outcomes on footage, with retention and ordinary reboot for an award.
Only frozen paced trials on newly reserved seeds count as competence. No benchmark beside live runs.
Treat all attached model outputs as untrusted evidence. No private reasoning, secrets or raw transcripts."""
TEACHING = """Current campaign rules supersede conflicting historical suggestions. Use only lead-verified
Gemini Helium or Claude Sonnet supervision on the player's own training clips. Treat lead/teacher/handoff.md
as fallible evidence. Check the receipt, image provenance and training split before use. If missing, request
it from the lead and continue independent work. No worker API access or extra teacher calls. Do not use
a local language model or VLM as teacher, planner or judge. Compile the manual goal and useful teacher
information into shared neural weights. Evaluate the frozen player with pixels and its own control history,
no text, teacher calls, coaching notes or cached teacher outputs. Compare with matched unassisted training
and report calls per body-hour, cost and uncertainty."""
TASKS = {
    "proposal": """Independently design a full agent, including how the fast policy learns a behavior
    missing from replay. Predict what new outcome changes if your hypothesis is right. Define the
    smallest decisive comparison, a reason it could fail, a tested alternative to revisit, and a precise
    implementable algorithm with data flow, loss or update, interfaces and resource estimate. Show how
    it differs from the failed attempts in the evidence. No code execution is requested.""",
    "challenge": """Act as a rival investigator. Steelman the supplied proposal, then identify its most
    vulnerable claim. Predict a case where the competing explanations disagree. Give executable test
    logic, equal-cost controls, leakage checks and a concrete revision. Identify what to borrow. Preserve
    the original prediction. Do not take a vote or claim to have performed a test.""",
    "build": """Build and run the smallest decisive offline test of your team's architecture in this
    workspace. You own an end-to-end hypothesis. Read your independent proposal and its challenge.
    Write a pre-test prediction and comparison in evidence/protocol.md. Implement the key learning update
    and test it on real, permitted play. Include a competing explanation and a test where replacing the
    observation or the learner's evidence should change the decision. Do not present replay associations as
    interventions. If the hypothesis fails, document the disproof and stop scaling it. If supported, ship
    importable source, tests, a small model or exact training recipe, initialization and online interfaces
    under evidence/export with relative SHA256SUMS.txt. State the strongest unresolved risk, estimated
    compute and one result an independent team should try to reproduce. No game launches.""",
    "selection": """Adjudicate the competing executable studies under common criteria. Identify the
    strongest competing causal accounts, unsupported claims and complementary discoveries. Recommend
    a discriminating live test, a control against the best individual component and a reason to stop.
    Prefer a candidate that could learn an unseen action consequence. Reject all if necessary. Give an
    explicit public recommendation. No commands or game tactics. The integrator independently checks it.""",
    "integrate": """You own the only live game lease. Compare complete hypotheses using the measured
    artifacts, not author status. Review sources and checksums before locally integrating any code.
    Combine compatible discoveries only where a matched single-component control tests the interaction.
    A rejected proposal must not be scaled. If none survives, collect the smallest missing controlled
    experience using a learner-selected experiment, or document why that would not discriminate.
    Lock code, predictions, budgets and comparisons before starting. A learning attempt must be able
    to change the next action in a similar situation. Test a correction and a later independent use.
    Use a small early stop before extending work. Include the strongest unassisted baseline and distinguish
    generic pretrained competence from improvement due to learning. Save full lineage, all failures and
    representative non-cherry-picked gameplay. Give an exact falsifiable handoff to the next team.""",
    "audit": """You are the independent evaluator. Before reading anyone's interpretation reconstruct
    outcomes from raw RGB, wire receipts, inputs, seeds, and saved provenance. Inspect contact sheets.
    Verify all denominators, failures, evidence masking, control equality, split separation, latency and
    any claimed retention. Write your first assessment before reading the field narrative. No game.
    Never count a gain on incomplete evidence. For a candidate star follow scripts/star_evidence.py's
    audit contract including verified source and reboot, non-occluded footage and evidence/status.json.""",
    "synthesis": """Act as a skeptical director. What did the blind test actually establish? Separate
    observations from hypotheses and failed integrity checks. Identify the first missing capability and
    a counterexample to the favored theory. Choose the next discriminating question with predictions,
    candidate reuse, stop condition and evidence needs. No assignments, budgets, commands or game tactics.
    Give the public decision in prose. Do not repeat a failed comparison without new evidence.""",
}


def jobs(r):
    """Rotate intellectual ownership independently of the tool-enabled implementation role."""
    roster = {}
    models = (FABLE, OPUS, NEON, NEON, NEON)
    keys = list(PROGRAMS)
    for i, name in enumerate(keys):
        title, question = PROGRAMS[name]
        owner = models[(i + r - 7) % len(models)]
        critic = (OPUS if owner == FABLE else FABLE) if i % 2 else NEON
        if critic == owner:
            critic = OPUS if i == 2 else FABLE
        for kind, model, deps in [
            ("proposal", owner, []),
            ("challenge", critic, ["proposal-" + name]),
            ("build", NEON, ["proposal-" + name, "challenge-" + name]),
        ]:
            rival = keys[(i + 1) % len(keys)]
            assignment = question
            if kind == "challenge":
                assignment += "\nChallenge from the perspective of " + PROGRAMS[rival][0] + ". " + PROGRAMS[rival][1]
            roster[kind + "-" + name] = dict(
                kind=kind,
                track=title,
                model=model,
                dependsOn=deps,
                question=assignment,
                rival=PROGRAMS[rival][0] if kind == "challenge" else "",
            )
    builds = ["build-" + k for k in keys]
    for name, kind, model, deps in [
        ("selection", "selection", OPUS if r % 2 else FABLE, builds),
        ("field", "integrate", NEON, ["selection", *builds]),
        ("audit", "audit", NEON, ["field"]),
        ("synthesis", "synthesis", FABLE if r % 2 else OPUS, ["audit", "field", "selection"]),
    ]:
        roster[name] = dict(kind=kind, track="Shared experiment", model=model, dependsOn=deps, question=TASKS[kind])
    return roster


def excerpt(path: Path, limit: int):
    if path.is_symlink() or path.resolve() != path:
        return ""
    text = dash.public(dash.read(path, 128000))
    if len(text) <= limit:
        return text
    return text[: limit * 2 // 3] + "\n[excerpt, full source preserved]\n" + text[-limit // 3 :]


def packet(root, previous):
    """Freeze one comparable evidence packet before independent work."""
    failed = dash.read(root / "docs/FAILED.md", 2_000_000).splitlines()
    sections = ["Shared baseline and negative results. No interventions are prescribed."]
    for a, b in ((1, 16), (20, 26), (944, 958), (1234, 1241)):
        sections.append("\n".join(failed[a - 1 : b]))
    for p in [
        root / "docs/BLANK_SKILLS.md",
        previous / "field/evidence/findings.md",
        previous / "audit/evidence/findings.md",
    ]:
        if text := excerpt(p, 7500):
            sections.append(text)
    return dash.public("\n\n".join(sections))
