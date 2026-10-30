# Trace: Q3-upgrade, one real example end to end (10-30)

Run: runs/lab/Q3-upgrade-trace3/20261030-055737/learn (card Q3-upgrade-trace3, R231: the up arm's exact command for 10 live
minutes - R226's learn arm resumed, old rows re-paid, the change of the 20-s median paid, a death costs 1.0). The earlier traces:
R229 (NR, stopped while loading: it cleared the replay's rewards), R230 (BR: the held best paid a zone's view spread).

1. **Re-pay (repay.json).** 28,125 replay rows per body re-paid from their own stored payments: R226's old rows held +14,920 and
   -14,094 (net 826); under the median rule they carry 6,661 writes, +2,280 and -1,529 (net 751), and 37 death writes.
2. **Observation and pad (trace.jpg, looked at).** Body 20, 21 s after power-on: Mario runs along the sand path on the castle
   grounds; executed pads in trace.json (stick bins, no buttons).
3. **Outcome and stored row.** The 20-s median of the smoothed sense rose 0.515 above the life's last paid level; the reward was
   written at row 414,434 (slot 20,684), stored reward 0.515, not a first row.
4. **Update.** 223 learner updates later (100,356 -> 100,579) the critic's value of that state rose from -0.747 to -0.029, the
   reward prediction moved 0.063 -> 0.005 (the payment is a change of level, not a property of the state), the stick distribution
   moved by total variation 0.068.
5. **Live payments (log.jsonl).** +715 and -445 in 9 minutes: 127.6 gross and 28.7 net per minute (R226: about 1,018 gross and 27
   net). Paid per life by deepest zone, evaluation only: grounds 0.56, castle 2.33, painting room 3.45, course 8.12.
6. **Deaths (lives.jsonl).** 9 deaths, each writing minus the life's positive paid progress minus 1.0 at the sensed death row.
7. **Learner and judge.** Sense held-out accuracy 0.81 on the judged pairs; one live round, 16 of 16 answers kept as a chunk.
