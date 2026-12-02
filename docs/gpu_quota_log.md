# L4x4 Quota Ledger

Budget: 30.0 h weekly GPU quota = 15.0 h L4x4 wall-clock (L4x4 burns 2x).
Hard stop for training at <= 1.0 h L4x4 remaining (reserved for final holdout eval + smoke test).

| # | Kernel slug | Purpose | Start (UTC) | End (UTC) | Wall-clock min | L4x4 h used (cum) | L4x4 h remaining |
|---|-------------|---------|-------------|-----------|----------------|-------------------|------------------|
| 0a | amezon/g4e4b-p1-calib | v1 NvidiaL4X4 - deleted while QUEUED (never ran) | 2026-12-01T19:15:31Z | 2026-12-01T19:20Z | 0 | 0.00 | 15.00 |
| 0b | amezon/g4e4b-p1-calib-l4 v1-v2 | failed in seconds (log() bug; py3.13 image vs cp312 wheels) | 19:20:53Z / 19:21:32Z | +<1 min each | ~0 | 0.00 | 15.00 |
| 1 | amezon/g4e4b-p1-calib-l4 v3 | Phase 1 calibration A/B/C on 48 dev (C stalled after ~72m; 10 C runs invalid) | 2026-12-01T19:22:37Z (ran 19:24:28Z) | ~20:51:40Z (log end 5221s) | 88 | 1.47 | 13.53 |
| 2 | amezon/g4e4b-run2-rescue v1 | Run 2: A_t0 vs R_rescue_t0 (gate v2), dev_eval 48 x 2 reps, stall watchdog | 2026-12-02T04:32:37Z | 2026-12-02T~06:35Z | ~123 min (2.05h) | 3.52h | 11.48h |
| 3 | amezon/g4e4b-run3-loc-3stage v1 | Run 3: R_loc_rescue_t0 (3A) vs R_3stage_t0 (3B), dev_eval 48 x 2 reps, first-turn probe, 32 calls / 8.0 min | 2026-12-02T07:28:25Z | 2026-12-02T~09:22Z | ~115 min (1.92h) | 5.44h | 9.56h |
| 4 | amezon/g4e4b-run4-temp-prompt v1 | Run 4: R_rescue_v1 (t0.2) vs R_rescue_greedy (t0.0) vs Base_min_greedy (organizer prompt, t0.0), dev_eval 48 x 2 reps, /health fix, 88 min/rep guard | 2026-12-02T09:36:20Z | 2026-12-02T~12:14Z | ~158 min (2.63h) | 8.07h | 6.93h |
| 5 | amezon/g4e4b-run5-unseen v1 | Run 5: Base_min_greedy vs Base_min_rescue_greedy, train (unseen) 79 x 2 reps, 100 min/rep guard | 2026-12-02T13:46:18Z | 2026-12-02T~15:55Z | ~129 min (2.15h) | 10.22h | 4.78h |
| 6 | amezon/g4e4b-run6-gate v1 | Run 6: Base_min_gate_greedy only, dev_eval+train 127 x 2 reps, 75 min/rep guard | 2026-12-02T17:07:42Z | 2026-12-02T~19:05Z | ~116 min (1.93h) | 12.15h | 2.85h |
| 7 | amezon/g4e4b-smoke v1 | Smoke: Base_min_greedy exact zip f89d1397, 5 tasks x 1 rep, 25 min guard | 2026-12-02T19:16:43Z | 2026-12-02T~19:27Z | ~11 min (0.18h) | 12.33h | 2.67h |
