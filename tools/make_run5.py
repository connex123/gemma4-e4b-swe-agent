"""make_run5.py <arm_a> <arm_b> [reps=2] [deadline_min=100]
Writes kernels/jobs/run5_unseen.json: 2 finalists x 79 train tasks (never used for any GPU run or tuning) x reps.
Arms must exist in tools/build_arms.py. Then pack with:
  python3 tools/pack_kernel.py kernels/eval/run.py kernels/run5_build g4e4b-run5-unseen "g4e4b run5 unseen" kernels/jobs/run5_unseen.json
"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
a, b = sys.argv[1:3]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
dl = int(sys.argv[4]) if len(sys.argv) > 4 else 100
known = set(re.findall(r"build(?:_rescue)?\(out, '([^']+)'", (ROOT / 'tools/build_arms.py').read_text()))
assert a in known and b in known and a != b, (a, b, sorted(known))
s = json.loads((ROOT / 'splits.json').read_text())
assert len(s['train']) == 79 and not set(s['train']) & set(s['dev_eval'])
job = {"capture": False, "probe": False,
       "jobs": [{"arms": [a, b], "split": "train", "reps": reps, "rep_offset": 0, "deadline_min": dl}]}
p = ROOT / 'kernels/jobs/run5_unseen.json'
p.write_text(json.dumps(job) + '\n')
n = 2 * 79 * reps
print(f'wrote {p}: {n} runs; est {n * 0.5 / 60 + 0.25:.1f}h L4 at 0.5 min/run (Run 3 rate, concurrency 8) + boot/restarts')
