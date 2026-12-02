"""make_smoke.py <arm> [out_dir=kernels/smoke_build] : 5-task L4 smoke test of the EXACT submission zip.
1. tools/pack_submission.py builds <arm>'s submission.zip (deterministic; static checks, validate+compile, round trip)
2. the zip is extracted fresh and becomes the only arm in the kernel (no build_arms copy is used)
3. kernels/eval/run.py runs 5 real tasks (2 fastapi, 1 rich, 1 requests, the 1 httpx), 1 rep; the kernel logs
   SMOKE PASS only if every run finished with LLM calls, tool calls, no exception and no infra flag (out/smoke.json).
Push only after approval:  kaggle kernels push -p kernels/smoke_build
"""
import base64, hashlib, io, json, shutil, subprocess, sys, tarfile, tempfile, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SCR = Path(__file__).resolve().parents[1] / 'build'
PY = str(SCR / 'venv/bin/python')
SMOKE = ['fastapi_14492', 'fastapi_14791', 'rich_3006', 'requests_6629', 'httpx_3672']
arm = sys.argv[1]
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'kernels/smoke_build'
arms = SCR / 'arms_smoke_src'
shutil.rmtree(arms, ignore_errors=True)
subprocess.run([PY, str(ROOT / 'tools/build_arms.py'), str(arms)], check=True, capture_output=True)
zp = SCR / 'zips' / f'{arm}.zip'
subprocess.run([PY, str(ROOT / 'tools/pack_submission.py'), str(arms / arm), str(zp)], check=True, capture_output=True)
sha = hashlib.sha256(zp.read_bytes()).hexdigest()
stage = Path(tempfile.mkdtemp())
with zipfile.ZipFile(zp) as z:
    z.extractall(stage / arm)
tasks = {json.loads(l)['instance_id'] for l in open(ROOT / 'recon/tasks.jsonl')}
assert set(SMOKE) <= tasks, set(SMOKE) - tasks
(stage / 'splits.json').write_text(json.dumps({'smoke': SMOKE}))
(stage / 'SUBMISSION_SHA256').write_text(sha)
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode='w:gz') as t:
    for p in sorted(stage.iterdir()):
        t.add(p, arcname=p.name)
jobs = {"capture": False, "probe": False, "smoke": True,
        "jobs": [{"arms": [arm], "split": "smoke", "reps": 1, "rep_offset": 0, "deadline_min": 25}]}
code = ((ROOT / 'kernels/eval/run.py').read_text().replace('__ARMS_B64__', base64.b64encode(buf.getvalue()).decode())
        .replace('__JOBS_JSON__', json.dumps(jobs)))
compile(code, 'run.py', 'exec')
out.mkdir(parents=True, exist_ok=True)
(out / 'run.py').write_text(code)
meta = json.loads((ROOT / 'kernels/run5_build/kernel-metadata.json').read_text())
meta.update(id='amezon/g4e4b-smoke', title='g4e4b smoke')
assert meta['machine_shape'] == 'NvidiaL4' and meta['enable_gpu']
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print(f'smoke kernel -> {out}: arm {arm}, zip sha256 {sha}, tasks {SMOKE}')
