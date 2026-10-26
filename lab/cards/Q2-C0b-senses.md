---
id: Q2-C0b-senses
question: Q2
kind: instrument
author: claude-opus-5-5 (session b16d96a9, Q2 C0'-b)
charter: e33685e62074
hypothesis: The own-sense rules declared below, run on the stored reader_v8 count column and the stored tokens, sense level changes as fades, deaths as a fade then a lives drop, and new arrival scenes by one constant fixed from own arrivals, closely enough to pay Q2's learner without paying its deaths.
falsifier: Any of these on the scored set. Under 0.95 of level changes fade (the fade rule fails). Under 0.90 of health deaths or of exit deaths called death, under 0.90 of own deaths at a true death, more than 2 percent of true deaths paid as arrivals, or a call on the 12-death sheet that the film contradicts (the death rule fails). A scene-rule miss above 0.30, read with the cap when the leak is above 0.25 (the scene rule fails). Any false star rise keeps the star rule off without failing the card.
primary: share of level changes that fade; death recall (health and exit deaths) and precision; true deaths paid as arrivals; the scene rule's leak and miss; false star rises
effect: none (an instrument; evaluation only)
base_rate: lab/QUESTION.md pre-check on 73 body-h (635 of 635 level changes fade; a lives drop follows 40 of 40 deaths and 0 of 607 other fades)
base_rate_source: none (the pre-check has no result row)
exposure_body_hours_per_arm: 0
max_hours: 1
codex_budget_pct: 0
arms:
  - name: scored set
    what: R032 (runs/lab/Q1-C2a-hands/20261025-183633/b12), runs/s5/pilot/clean/run and runs/s5/loop/run40 to run46, about 322 body-h; the Q1-C2a-trace stores are not used
p_success: 0.3
stop: runs to completion (CPU)
trace: the run log under runs/lab/Q2-C0b-senses/
command: |
  ~/venvs/gpu/bin/python scripts/senses.py score --c 0.1252 /home/yezus/agent/runs/lab/Q1-C2a-hands/20261025-183633/b12 /home/yezus/agent/runs/s5/pilot/clean/run /home/yezus/agent/runs/s5/loop/run40/run /home/yezus/agent/runs/s5/loop/run41/run /home/yezus/agent/runs/s5/loop/run42/run /home/yezus/agent/runs/s5/loop/run43/run /home/yezus/agent/runs/s5/loop/run44/run /home/yezus/agent/runs/s5/loop/run45/run /home/yezus/agent/runs/s5/loop/run46/run --out ..
---

## The rules, declared before any telemetry is opened (scripts/senses.py `own`)

Per body, on the stored count column (reader_v8; coins, stars, lives, health) and the stored int8 tokens. No telemetry, no
place, object or star name.

- **Dark row:** all four count values are -1. drive.py writes -1 exactly when the frame's mean luminance is below 24 or above
  250 (Hud.read's test).
- **Fade:** at least 3 consecutive dark rows, from its first dark row a to its first light row b.
- **Reference lives:** the modal value of the last 10 valid lives readings (column 2 at least 0) in the 600 rows before a.
- **Death:** at least 3 consecutive valid lives readings below the reference in rows b to b + 60, cut at the next fade's start.
  - R031's own rows put the drop at the first readable row, 2-3 rows after b, after grounds deaths.
  - The game lowers lives only when Mario lands from the death exit (`act_death_exit`, `act_falling_death_exit` in
    `src/game/mario_actions_cutscene.c`). So the window allows a fall of about 5 s.
  - The window ends at the next fade, so a later death is not charged to this fade.
- **Unread:** no valid reading before the fade, or fewer than 3 in the window. An unread fade neither pays nor cuts credit.
- **Arrival:** any other fade.
- **Life:** begins at row 0, at each death's b, and at each game restart (store flag bit 1 after row 0).
- **Scene:** the stored tokens averaged over patches and over the light rows from b + 5 to the earlier of b + 25 and the next
  dark row, unit-normalised. If fewer than 5 light rows follow b, the average starts at b. The life's start scene is taken the
  same way at its first light row.
- **Paid arrival:** an arrival whose scene lies at a cosine distance above c from every scene visited in this life. The life's
  start scene counts as visited, and a new scene counts as visited once seen. If the leak is above 0.25, at most 2 arrivals pay
  per life; the capped numbers come from the same run.
- **c = 0.1252**, fixed before this card from own arrivals only (`scripts/senses.py constant`). It is the lower threshold of
  three-class Otsu on the pooled pairwise cosine distances between the 178 arrival scenes in Q2-C0e-restarts' lock-step stores
  (f5_free, 2 x 16 bodies, 53.6 game body-h, not in the scored set; 193 fades there read as deaths, 2 unread).
  - Two-class Otsu, tried first, gave 0.319. On the groups sheet it merged different castle rooms: the grey stone room and the
    wooden room lie 0.17-0.23 apart. So the rule takes the lower of the three-class thresholds (upper 0.364).
  - At c the 178 arrivals form 12 groups, each one place on the sheet (`runs/lab/Q2-C0b-senses/constant/`).
- **Star:** a valid stars reading (column 1) that holds for 5 consecutive valid readings and is above the last value that held
  5.

## Every constant and where it came from

| name | value | source |
| --- | --- | --- |
| DARK | 3 rows | lab/QUESTION.md ("at least 3 dark ticks at 10 Hz") |
| WIN | 60 rows | the drop's timing is measured on own film and count rows: in R031's stores (Q1-C0-supply b16 and b8) all 6 fades followed by a drop show it at the first readable row, 2-3 rows after the fade, and their film (`fades_b16.jpg`) shows drownings and respawns on the grounds; in Q2-C0e-restarts' own rows the first reading below the reference comes a median 3 rows after the fade (195 of 203 within 30 rows, 200 within 60). The margin up to 60 rows is set by hand from the game's code (lives drop when Mario lands from the death exit), because own film holds no course death yet |
| PRE | 10 readings | by hand: the reference is the mode of the last 10 valid readings |
| LOOK | 600 rows | by hand: those readings are looked for up to 60 s back, across unread screens |
| RUN | 3 readings | by hand: a drop must hold 3 valid readings, so a one-row misread is not a death |
| SETTLE | 5 rows | by hand: a scene is read from 0.5 s after the fade |
| SPAN | 25 rows | by hand: until 2.5 s after the fade, or the next dark row |
| STABLE | 5 readings | by hand: a stars value must hold 5 valid readings |
| c | 0.1252 | `scripts/senses.py constant` on own stores only (Q2-C0e-restarts' lock-step ls_a and ls_b, f5_free): the lower threshold of three-class Otsu on the pooled pairwise cosine distances of their arrival scenes; two-class Otsu (0.319) merged different rooms on the sheet |
| EXIT | 600 ticks | truth side, by hand: a course exit within 60 s after a star rise is a star exit |
| DEATH_LAG | 150 ticks | truth side, by hand: a health death's fade starts within 15 s; a course exit within 300 ticks after it is the same death |
| MATCH | 30 ticks | truth side, by hand: a level change within 3 s of a fade is that fade's |
| HUBS | levels 6, 16, 26 | truth side: the castle's levels (inside, grounds, courtyard) |

## Looked at before scoring (own rows only, no telemetry)

reader_v8 misreads the lives digit 1. On Q2-C0e-restarts' respawns in front of the castle (groups sheet, group 6: Mario lying on
the paving, the HUD showing one life), it reads a steady 2 before the fade and then a mix of 4, 7, 3 and 1, so no 3 low readings
line up and the death is read as an arrival. Deaths that leave one life are therefore expected to be missed with this stored
column. The scorer reports death recall by the lives count before the fade, which measures the size of the problem. The remedy is
D016's fresh Sol-labelled lives head, not a retuned rule.

## The truth (telemetry, evaluation only; opened only by this card's command)

- **Level change:** the level id changes between consecutive frames with a nonzero action.
- **Health death:** health crosses below 0x100 with a nonzero action (the ladder's rule).
- **Exit death:** a level change from a course (not 6, 16 or 26) to 6, 16 or 26, with no star rise in the 600 ticks before
  and no health death in the 300 before. A pit death lowers lives without lowering health (`WARP_OP_WARP_FLOOR` to
  `WARP_NODE_DEATH` in `src/game/level_update.c`), so the health rule alone misses it.
- **Matching:**
  - a fade is at a level change or an exit death when the change lies within 30 ticks of the fade;
  - it is at a health death when the fade starts 0-150 ticks after it.
- **Lobby to painting room:** Route stage 2 to 3 inside level 6.
- **New scene:** the level id at the first frame with a nonzero action within 100 ticks after b + 5. It is new if not yet seen
  in this own-sense life, where the life's start level counts as seen. Area is not stored, so moves between the castle's floors
  score as not new.
- **Leak:** paid arrivals that are not new, over paid arrivals. **Miss:** new arrivals not paid, over new arrivals.

## Reported

- Precision and recall of deaths (health and exit) and of arrivals (non-death level changes), and death recall by the lives
  count before the fade.
- True deaths paid as arrivals, with a 12-death sheet: 2 s before the death, the fade's start, 0.5 s and 2.5 s after its end.
- Which level transitions fade, the lobby-to-painting-room door included.
- The scene rule's leak and miss, uncapped and capped.
- Own and false star rises.
- Two more sheets: 12 own deaths with no true death, and 12 own arrivals at no level change.
- The numbers per run.

A failed rule is revised from the sheets and rescored once on fresh play, never iterated against telemetry (lab/QUESTION.md).

## What it cannot show

- **The fresh lives head** (D016): Sol labels the lives digit on own frames, and the death rule is rescored with it before C1.
  That is the next piece of C0'-b. This card scores reader_v8's stored column only.
- **Live use:** the rules run here on stored rows. C0'-f traces them live.
