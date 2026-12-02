"""pack_kernel.py <src_run.py> <out_dir> <slug> <title> : embed arms+splits, write kernel-metadata.json"""
import base64, io, json, shutil, subprocess, sys, tarfile, ast
from pathlib import Path
src, out, slug, title = sys.argv[1:5]
jobs = Path(sys.argv[5]).read_text() if len(sys.argv) > 5 else None
ROOT = Path(__file__).resolve().parent.parent
arms = Path(__file__).resolve().parents[1] / 'build' / 'arms_pack'
shutil.rmtree(arms, ignore_errors=True)
subprocess.run([sys.executable, str(ROOT / 'tools/build_arms.py'), str(arms)], check=True)
shutil.copy(ROOT / 'splits.json', arms / 'splits.json')
if (ROOT / 'kernels/jobs/probe').is_dir():
    shutil.copytree(ROOT / 'kernels/jobs/probe', arms / 'probe')
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode='w:gz') as t:
    for p in sorted(arms.iterdir()):
        t.add(p, arcname=p.name, filter=lambda ti: None if ('__pycache__' in ti.name or ti.name.endswith('.pyc')) else ti)
b64 = base64.b64encode(buf.getvalue()).decode()
code = Path(src).read_text().replace('__ARMS_B64__', b64)
if jobs is not None:
    json.loads(jobs)
    code = code.replace('__JOBS_JSON__', jobs)
ast.parse(code)
o = Path(out); o.mkdir(parents=True, exist_ok=True)
(o / 'run.py').write_text(code)
meta = {"id": f"amezon/{slug}", "title": title, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaL4",
        "competition_sources": ["gemma-4-developer-agent"],
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", "zbigniewkirchner/gemma-4-agent-local-eval-wheels",
                            "zbigniewkirchner/gemma-4-agent-local-eval-pythons"],
        "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"}
(o / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print('packed', len(b64), 'b64 chars ->', o)
