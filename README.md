# A 4B Gemma agent that fixes real GitHub issues

My entry to Kaggle's **Google – The Gemma 4 Developer Agent Competition** (Small Model track): an [ADK](https://google.github.io/adk-docs/) agent that reads a real Python repository and a GitHub issue, edits the code, and submits a patch, which hidden tests then grade. It runs on **`gemma-4-e4b-it-qat-w4a16-ct`**, a 4-billion-parameter model quantized to 4-bit.

Everything was built and evaluated in about 25 hours on **free Kaggle L4 GPUs**, within a 15 GPU-hour budget (12.3 h used, every run logged in [`docs/gpu_quota_log.md`](docs/gpu_quota_log.md)).

| | |
|---|---|
| **Shipped agent** | `Base_min_greedy`: one agent, a short instruction prompt plus 3 hygiene rules, greedy decoding, at most 28 tool calls / 7.5 min per task |
| **Local score** | **19.5 / 127 tasks (15.4%)**, mean of 2 repeats (19, 20) on the full local task set |
| **Leaderboard** | **0.05** public / **0.05** private (hidden tasks): about the median of E4B entries on the Small Model leaderboard (snapshot of Dec 1), well behind the 31B-model entries on the main board (top: 0.25) |
| **Bundle** | [`submission/`](submission/): 4 files, 2.7 KB, SHA-256 `f89d1397…c500` |

## What I learned

1. **The simplest agent won.** I tried a separate reviewer agent ("rescue"), a reviewer script the agent runs before submitting ("gate"), a localize → code → review pipeline, and custom search skills. None beat a single agent with a short prompt by more than run-to-run noise, and most were slower.
2. **A 4B model's failures are mechanical, not reasoning failures.** About 12% of runs left broken code (bad indentation, over-escaped strings), about 22% edited the wrong file, and about 10% submitted an empty patch after every edit failed. Extra review steps did not fix this: the gate flagged problems in 61 runs and only 7 of those ended up solved.
3. **Noise is large, so decision rules came first.** Two repeats of the same agent varied by ±2–3 solves on 48 tasks. Before each comparison I wrote down the threshold a challenger had to clear, tested finalists on 79 *unseen* tasks, and kept a locked held-out split ([`splits.json`](splits.json)) that was never used for tuning.
4. **My local sandbox was too optimistic.** The agent solved 15.4% of tasks locally but only 5% of the hidden leaderboard tasks. Local tasks and their environments are not a stand-in for the hidden set: next time I'd hold out a check that matches it more closely, or treat local scores as relative only.
5. **Temperature barely mattered.** Greedy decoding and temperature 0.2 scored the same. vLLM with greedy decoding is still not deterministic across repeats.

The full story, run by run, is in [`docs/experiment-log.md`](docs/experiment-log.md).

## Results

| Agent design | Tasks | Solved per repeat | Mean | Note |
|---|---|---|---|---|
| **`Base_min_greedy` (shipped)** | 127 | 19 / 20 | **19.5** | 9–10 median tool calls, fastest |
| `Base_min_gate_greedy` | 127 | 19 / 21 | 20.0 | +0.5 is noise; slower, 5% timeouts |
| `Base_min_rescue_greedy` | 79 unseen | 15 / 13 | 14.0 | ties the shipped agent's 14.0 on the same 79 tasks |
| `R_rescue_v1` / `R_rescue_greedy` | 48 dev | 3/6, 5/4 | 4.5 | coder + reviewer sub-agent |
| `R_loc_rescue_t0` / `R_3stage_t0` | 48 dev | 3/6, 1/3 | 4.5 / 2.0 | localize, then code, then review |

Per-run CSVs are in [`results/`](results/).

## How it works

```
bundle/, levers/        agent variants ("arms"): prompts, sub-agents, skills, sampling configs
tools/build_arms.py     assembles + validates each arm with the official adk_submission checker
tools/pack_kernel.py    packs arms + a job spec into a single-file Kaggle kernel
kernels/eval/run.py     the L4 harness: vLLM server + scorer-like sandbox, 8 tasks in parallel,
                        health-checked restarts, per-repeat deadlines, smoke-test mode
tools/analyze.py        solve rate, failure modes (broken / wrong file / empty / timeout), runtime projection
tools/gate_metrics.py   edit-loop rate, reviewer coverage and how often its verdicts led to fixes
tools/make_smoke.py     5-task L4 smoke test of the exact submission zip before uploading
```

**The evaluation harness.** The competition grades agents on hidden infrastructure. `kernels/eval/run.py` imitates it on one L4 GPU:
- it serves the model with vLLM;
- it runs each task in an isolated copy of the repository, using the sandbox setup published by Zbigniew Kirchner, which builds 127 of the 129 tasks (made safe for parallel runs with a per-task `ContextVar`);
- it grades the patch with the task's tests.

For the job specs, see `kernels/jobs/`.

**Shipping safely.** The competition allowed one submission a day, so before the upload the *exact* zip was:
- validated with the official `validate_directory` and `compile_submission` checks;
- smoke-tested on 5 real tasks on an L4 (`SMOKE PASS`, 2/5 solved);
- checked by SHA-256 at every step.

## Reproducing

The competition data and the organizers' harness packages are not redistributed here. Download them from the competition page into `recon/` and `data/`, which are git-ignored. Then:

```bash
python3 tools/build_arms.py --validate          # build + validate all arms
python3 tools/pack_kernel.py kernels/eval/run.py kernels/run6_build g4e4b-run6-gate "g4e4b run6" kernels/jobs/run6_gate.json
kaggle kernels push -p kernels/run6_build       # Kaggle L4, pinned image: see docs/working-rules.md
```

The Kaggle kernel ID prefix in `tools/` is my username (`amezon`); change it to yours.

## License

MIT. Competition data and the organizers' code belong to their owners and are not included.
