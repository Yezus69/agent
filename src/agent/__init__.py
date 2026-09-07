"""AGENT: a learner that plays 3D games from the screen with a controller.

Eyes (a frozen visual embedding), a body (the navigator: carried screen targets, a servo, reflexes, controller
experiments), a pilot (a goal-conditioned policy trained by hindsight from the body's own motion) and a mind
(a vision-language model that keeps a notebook of goal, plan and lessons, picks visible targets and judges
consequences). One code path for every game; the adapter supplies frames, a pad and a one-sentence brief.
"""
