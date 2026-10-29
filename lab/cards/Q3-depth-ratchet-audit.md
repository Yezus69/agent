---
id: Q3-depth-ratchet-audit
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Paid as a ratchet (a body earns only when its sustained depth, the minimum of the last 10 ticks of R200's depth head, rises above the highest it reached earlier in this game session), the same depth sense stops paying water, camera turns, detours and loops, and its total pay per session rises with the session's true progress, so that sessions reaching Bob-omb Battlefield pay the most.
falsifier: On R177's replay scored with R200's saved depth (phi.npy; held-out bodies unless a zone has no held-out rows; telemetry for scoring only), any one of five rules declared now fails. Water - pays per 1000 ticks in water exceed those on dry castle grounds. Camera - the share of pays on ticks with an own camera press in the 10 ticks before exceeds 1.25 times the share of such ticks. Death - pays in the 50 ticks after an own death per death exceed the mean pay per 50 ticks elsewhere. Frontier - pays per 1000 ticks in Bob-omb Battlefield (all its zones, all bodies, since held-out bodies have under 200 BoB rows) do not exceed those in the castle and on the grounds. Ranking - the rank correlation between a session's total pay and the deepest stage it reached (grounds 0, door 1, castle 2, painting room 3, BoB 4) is below 0.3, or sessions that reached BoB do not have the highest median total.
primary: The five rule booleans and their numbers in ratchet_audit.json.
base_rate_source: R200
base_rate: 0
effect: R200 - paid per tick as a change, the same depth paid water 0.76 vs dry ground 0.12 per 1000 ticks and rated the painting room below the castle.
exposure_body_hours_per_arm: 0
p_success: 0.4
codex_budget_pct: 0
max_hours: 0.25
stop: The cap.
arms:
  - name: learn
    what: the ratchet pay computed from R200's saved depth values on R177's replay
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's recorded practice; nothing acts or learns
command: |
  ~/venvs/gpu/bin/python scripts/ratchet_audit.py --phi /home/yezus/agent/runs/lab/Q3-depth-audit/20261029-063310/phi.npy --telem-run /home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825/learn --out ../ratchet_audit.json
---

**Why.** R200 showed the depth sense is direction-blind in the castle hub when paid per tick as a change: wandering into the
back corridor late reads as deep, and the moat's noise pays. A ratchet changes what is paid, not the sense: only a new
high-water mark of sustained depth in this session pays, so loops, detours, back-and-forth and brief noise spikes cannot pay
twice, and passing through a shallow room (the painting room) on the way to a deeper one costs nothing. Whether the deepest
place the agent ever reaches (Bob-omb Battlefield, 2.9-3.1 min) then dominates the pay is what this audit measures before any
live run.
