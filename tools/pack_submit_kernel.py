"""pack_submit_kernel.py <arm_name> [out_dir=kernels/submit] : build the final CPU-only submission kernel.
1. builds all arms (tools/build_arms.py) and takes <arm_name>
2. tools/pack_submission.py -> deterministic submission.zip (static checks, validate+compile, round trip)
3. embeds the zip bytes + sha256 + packer into kernels/submit/run.py; writes CPU-only kernel-metadata.json
Push only after the user approves:  kaggle kernels push -p kernels/submit
"""
import base64, hashlib, json, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SCR = Path(__file__).resolve().parents[1] / 'build'
PY = str(SCR / 'venv/bin/python')
arm = sys.argv[1]
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'kernels/submit'
arms = SCR / 'arms_submit'
shutil.rmtree(arms, ignore_errors=True)
subprocess.run([PY, str(ROOT / 'tools/build_arms.py'), str(arms)], check=True, capture_output=True)
src = arms / arm
assert (src / 'agent.yaml').is_file(), f'unknown arm {arm}'
zp = SCR / 'zips' / f'{arm}.zip'
subprocess.run([PY, str(ROOT / 'tools/pack_submission.py'), str(src), str(zp)], check=True)
data = zp.read_bytes()
sha = hashlib.sha256(data).hexdigest()
code = (ROOT / 'kernels/submit/run_template.py').read_text()
code = (code.replace('__ARM__', arm).replace('__ZIP_SHA__', sha)
        .replace('__PACKER_B64__', base64.b64encode((ROOT / 'tools/pack_submission.py').read_bytes()).decode())
        .replace('__ZIP_B64__', base64.b64encode(data).decode()))
compile(code, 'run.py', 'exec')
out.mkdir(parents=True, exist_ok=True)
(out / 'run.py').write_text(code)
meta = {"id": "amezon/g4e4b-final-submission", "title": "g4e4b final submission", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
        "competition_sources": ["gemma-4-developer-agent"],
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"],
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"}
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print(f'{arm}: zip {len(data)} bytes sha256 {sha}\nkernel -> {out}/run.py ({len(code)} chars)')
