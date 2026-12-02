# Gemma 4 Developer Agent sprint - working rules

## Kaggle kernels (every GPU run)
- `machine_shape: "NvidiaL4"` (NOT "NvidiaL4X4"). One L4 kernel at a time. Log every run in `quota_log.md`.
- Pin `docker_image: gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461`
  (the default image is Python 3.13; the official vLLM wheelhouse is cp312 and fails to install).
- `model_sources: ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"]`
- `dataset_sources`: `metric/gemma-4-developer-agent-wheelhouse`, `zbigniewkirchner/gemma-4-agent-local-eval-wheels`,
  `zbigniewkirchner/gemma-4-agent-local-eval-pythons`
- Build with `tools/pack_kernel.py` (embeds arms + splits, writes metadata). Lint with pyflakes before pushing.
- Live logs: `kaggle kernels logs <slug>`; no cancel command (delete a QUEUED kernel to cancel it).

## Submission bundle rules
- Model: `gemma-4-e4b-it-qat-w4a16-ct` only. Skill names must be lowercase kebab-case (`skills/swe-kit`).
- Validate every bundle with `tools/build_arms.py --validate` (validate_directory + compile_submission) using the
  local venv (adk_submission installed).
- Skill scripts run with cwd = a temp dir; find the repo via /workspace or PYTHONPATH/PWD. run_skill_script costs a tool call.
- write_file('/tmp/x') lands in /workspace/tmp/x (in the patch). Scratch files only via run_command heredocs.

## Eval
- Scorer-like sandbox = Kirchner 127/129 hook (`kernels/p1_calib/run.py`), ContextVar task id for concurrency.
- Locked splits in `splits.json` (dev_eval 48 / train 79). Never train on dev_eval.
