# CPU-only final submission kernel: writes the exact locally-validated bundle to /kaggle/working/submission.zip,
# checks its SHA-256, then re-validates (static checks + adk_submission validate_directory + compile_submission).
import base64, glob, hashlib, os, subprocess, sys, tempfile, zipfile
from pathlib import Path

ARM = '__ARM__'
ZIP_SHA = '__ZIP_SHA__'
ZIP_B64 = '__ZIP_B64__'
PACKER_B64 = '__PACKER_B64__'
OUT = Path('/kaggle/working/submission.zip')


def log(*a):
    print('[submit]', *a, flush=True)


# 1. write the exact bytes, check the hash
OUT.parent.mkdir(parents=True, exist_ok=True)
data = base64.b64decode(ZIP_B64)
OUT.write_bytes(data)
got = hashlib.sha256(OUT.read_bytes()).hexdigest()
assert got == ZIP_SHA, f'sha mismatch {got} != {ZIP_SHA}'
log(f'wrote {OUT} ({len(data)} bytes) arm={ARM} sha256={got}')

# 2. stdlib structure checks (no installs needed)
ALLOWED = {'.json', '.md', '.py', '.safetensors', '.txt', '.yaml', '.yml'}
with zipfile.ZipFile(OUT) as zf:
    names = [i.filename for i in zf.infolist() if not i.is_dir()]
    assert 'agent.yaml' in names, names
    assert all(Path(n).suffix.lower() in ALLOWED for n in names), names
    assert sum(i.file_size for i in zf.infolist()) < 3 * 1024 ** 3
    assert not any(n.startswith('/') or '..' in n for n in names)
log('zip structure ok:', len(names), 'files')

# 3. offline install of the official harness wheels (same pinned image as the eval kernels)
WHEELHOUSE = Path(glob.glob('/kaggle/input/**/adk_submission-*.whl', recursive=True)[0]).parent
for pth in glob.glob('/usr/local/lib/python*/*-packages/*cutlass*.pth'):
    os.unlink(pth)
tmpw = Path('/tmp/wheelhouse'); tmpw.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmpw / name).exists():
        os.symlink(w, tmpw / name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall',
                *map(str, tmpw.glob('*.whl'))], check=True)
log('harness installed')

# 4. extract + static checks + validate_directory + compile_submission (same code as tools/pack_submission.py)
pk = Path(tempfile.mkdtemp()) / 'pack_submission.py'
pk.write_bytes(base64.b64decode(PACKER_B64))
sys.path.insert(0, str(pk.parent))
import pack_submission as P  # noqa: E402
d = Path(tempfile.mkdtemp()) / 'sub'
with zipfile.ZipFile(OUT) as zf:
    zf.extractall(d)
P.static_checks(d)
P.validate_and_compile(d)
for f in Path('/kaggle/working').iterdir():
    log('working/', f.name)
log('READY: /kaggle/working/submission.zip', ZIP_SHA)
