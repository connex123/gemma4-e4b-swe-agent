# Experiment log

**Splits**, locked in [`splits.json`](../splits.json) before any GPU run:
- `dev_eval`: 48 tasks, used for every comparison;
- `train`: 79 tasks, held back as *unseen* until Run 5.

Each arm ran the same tasks twice ("2 repeats"). **Solved** counts tasks whose hidden tests pass. Per-run CSVs are in [`results/`](../results/), and GPU time is in [`gpu_quota_log.md`](gpu_quota_log.md).

## Phase 1: calibration (48 dev, 1 repeat)
| Arm | Solved |
|---|---|
| `A_t0`: single agent, my long prompt, temperature 0.2 | 5 |
| `B_t768`: same, with a 768-token thinking budget | 3 |
| `C_skills_t0`: plus custom search/verify skills | 4 (stalled; 10 runs invalid) |

**Outcome:** thinking and custom skills did not help, so `A_t0` became the baseline.

## Run 2: add a reviewer sub-agent (48 dev × 2)
| Arm | Solved per repeat | Mean |
|---|---|---|
| `A_t0` | 5 / 4 | 4.5 |
| `R_rescue_t0`: coder + "rescue" reviewer running `gate.py` | 5 / 6 | 5.5 |

**Outcome:** +1, within noise but promising. The reviewer sometimes wrote its tool calls as plain text instead of making real calls, so a first-turn probe was added for Run 3.

## Run 3: localization (48 dev × 2)
| Arm | Solved per repeat | Mean |
|---|---|---|
| `R_loc_rescue_t0`: rescue + a `locate.py` skill | 3 / 6 | 4.5 |
| `R_3stage_t0`: localizer → coder → reviewer | 1 / 3 | 2.0 |

**Outcome:** more stages made things worse. Each handoff loses context, which a 4B model can't afford.

## Run 4: sampling and prompt (48 dev × 2)
| Arm | Solved per repeat | Mean | Median calls | Edit-loop |
|---|---|---|---|---|
| `R_rescue_v1` (temperature 0.2) | 3 / 6 | 4.5 | 15 | 25% |
| `R_rescue_greedy` (temperature 0.0) | 5 / 4 | 4.5 | 14.5 | 28% |
| `Base_min_greedy`: organizers' sample prompt + 3 hygiene rules | 6 / 5 | **5.5** | 10 | 24% |

**Outcome:** temperature made no difference. The minimal prompt matched or beat every multi-agent design at 2/3 of the cost.

**Audit of `Base_min_greedy`'s failures:**
- **10 empty patches.** In 7 of them every edit failed but the agent submitted anyway. In 2 it edited only the protected `pyproject.toml`. In 1 its edit calls were missing a required argument.
- **14 broken patches.** 10 were syntax or indentation errors, mostly over-escaped strings and bad indentation.

## Run 5: unseen tasks (79 train × 2)
| Arm | Solved per repeat | Mean | Empty | Broken | Median calls |
|---|---|---|---|---|---|
| `Base_min_greedy` | 13 / 15 | 14.0 | 10.8% | 10.8% | 9 |
| `Base_min_rescue_greedy` | 15 / 13 | 14.0 | 4.4% | 13.3% | 13.5 |

**Outcome:** a dead heat. The reviewer cut empty patches but added broken ones and cost 50% more tool calls.

## Run 6: in-agent gate on all 127 tasks (× 2)
The rule was set beforehand: ship the gate variant only if its mean was ≥ 22.0, its projected runtime < 6.5 h, *and* it made real gate calls.

| Arm | Solved per repeat | Mean | Gate coverage | Gate flagged → solved |
|---|---|---|---|---|
| `Base_min_greedy` (Runs 4 + 5) | 19 / 20 | 19.5 | n/a | n/a |
| `Base_min_gate_greedy` | 19 / 21 | 20.0 | 94% | 61 → 7 |

**Outcome:** the gate was called correctly (no text calls), but +0.5 is far below the bar, so **`Base_min_greedy` was locked.**

## Smoke test and submission
The exact zip (SHA-256 `f89d1397…c500`) ran on 5 tasks on an L4 and passed (2/5 solved, no errors). It was uploaded on 2026-12-02 at 19:32 UTC and scored **0.05 public / 0.05 private**, against 15.4% locally.

## What I'd try next
- **Edit reliability.** A `replace_lines` tool or an automatic `py_compile` after each edit would target the largest failure modes directly.
- **Fine-tuning.** `levers/rft/` holds an unused rejection-sampling fine-tuning (LoRA) pipeline, built to train on passing trajectories from the `train` split.
