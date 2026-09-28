# E5: the Chain Chomp star through the general loop, frozen, new seed, System 2 on and off, with controls (draft 12:10 CDT)

Question: does the one architecture (System 2's knowledge distilled into System 1's sight + a planner over a forward model learned from own
play and own practice, no per-star code) take a Power Star in Bob-omb Battlefield, and does live System 2 add to it?
Nothing star-specific in code: the Sight spec (runs/s3/sight_chomp.json) is System 2's star entry (post: pound onto its top; star: touch);
the heads were trained on Luna's verified labels of the agent's own frames; the planner is general (walk to an object's ground point, act onto
its surface point, touch floating targets).

Arms (lock-step, seed 17001, 48 x 6,000-tick episodes from power-on, 24 envs, films of envs 0-7; runs/s3/e5.sh; the forward model is
FM4 if its offline test passes, else FM3; stars persist in the game's own save per env slot, scored as an increase within the episode):
- S2OFF: r5a habits + Sight goals executed by the planner (no live System 2).
- S2ON: S2OFF + the live Director with System 2's own task text and --verify (whole-frame ringed check).
- DECOY: S2OFF with the planner steering to decoy points (the network sees the decoys too), Sight still decides when.
- BASE: r5a alone.
Primary: episodes with a star gained, S2OFF > DECOY and S2OFF > BASE (Fisher exact, one-sided p < 0.05).
Secondary: pounds on the post, releases (telemetry, runs/s2/score_post.py), S2ON vs S2OFF, stars per GPU-hour (stars / arm GPU-hours),
distinct stars per env slot (star_events positions + the final save files), deaths.
Expected (my odds, before FM4's result): a pound on the post in S2OFF 50%; a release 25%; a star 12%; S2ON > S2OFF not detectable.
Kill: an arm crashes twice; Luna failures > 20% in S2ON; disk < 30 GB.
Look: every star episode and 8 random pound attempts per arm on contact sheets before any claim.
