"""pack_submission.py <bundle_dir> [out_zip] : CPU-only final submission packer (Phase 6).

Builds submission.zip (default /kaggle/working/submission.zip) with agent.yaml at the zip root.
  1. copies the bundle to a clean staging dir, stripping __pycache__/, *.pyc, *.pyo, .DS_Store, .ipynb_checkpoints, editor junk
  2. asserts: agent.yaml at root, zero symlinks, only the allowed model, kebab-case skill dirs, brace-safe prompts
     (every {placeholder} is problem_description or a declared output_key; optional ones end with ?)
  3. adk_submission.validate_directory + compile_submission (stub tool/model registries, no GPU)
  4. writes the zip deterministically (sorted entries, fixed timestamps), asserts size < 3 GiB
  5. re-extracts the zip and validates + compiles it again (round trip), then logs SHA-256
"""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

MODEL = 'gemma-4-e4b-it-qat-w4a16-ct'
TOOLS6 = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch']
JUNK_DIRS = {'__pycache__', '.ipynb_checkpoints', '.pytest_cache', '.mypy_cache', '.git'}
JUNK_FILES = re.compile(r'(\.pyc|\.pyo|~|\.swp|\.swo)$|^\.DS_Store$|^Thumbs\.db$')
MAX_BYTES = 3 * 1024 ** 3
STATE_KEYS = {'problem_description'}
FIXED_TS = (2026, 1, 1, 0, 0, 0)


def log(*a):
    print('[pack]', *a, flush=True)


def stage(src: Path, dst: Path):
    removed = []
    for root, dirs, files in os.walk(src, followlinks=False):
        rp = Path(root)
        for d in list(dirs):
            if d in JUNK_DIRS:
                removed.append(str((rp / d).relative_to(src)) + '/')
                dirs.remove(d)
            elif (rp / d).is_symlink():
                raise SystemExit(f'symlinked directory not allowed: {(rp / d).relative_to(src)}')
        for f in files:
            p = rp / f
            if p.is_symlink():
                raise SystemExit(f'symlink not allowed: {p.relative_to(src)}')
            if JUNK_FILES.search(f):
                removed.append(str(p.relative_to(src)))
                continue
            out = dst / p.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)
    return removed


def static_checks(d: Path):
    assert (d / 'agent.yaml').is_file(), 'agent.yaml must be at the bundle root'
    links = [p for p in d.rglob('*') if p.is_symlink()]
    assert not links, f'symlinks present: {links}'
    yamls = list(d.rglob('*.yaml')) + list(d.rglob('*.yml'))
    models = set()
    output_keys = set()
    for y in yamls:
        t = y.read_text()
        models.update(re.findall(r'^\s*model:\s*(\S+)', t, re.M))
        output_keys.update(re.findall(r'^\s*output_key:\s*(\S+)', t, re.M))
    assert models <= {MODEL}, f'only {MODEL} allowed, found {models}'
    skills_root = d / 'skills'
    if skills_root.exists():
        for sk in skills_root.iterdir():
            if sk.is_dir():
                assert re.fullmatch(r'[a-z0-9]+(-[a-z0-9]+)*', sk.name), f'skill dir not kebab-case: {sk.name}'
                assert (sk / 'SKILL.md').is_file(), f'skill without SKILL.md: {sk.name}'
                m = re.search(r'^name:\s*(\S+)', (sk / 'SKILL.md').read_text(), re.M)
                assert m and m.group(1) == sk.name, f'SKILL.md name must equal dir name: {sk.name}'
    allowed = STATE_KEYS | output_keys
    for md in list(d.rglob('prompts/*.md')) + list(d.rglob('prompts/*.txt')):
        for ph in re.findall(r'{+[^{}]*}+', md.read_text()):
            key = ph.strip('{}')
            assert ph.count('{') == 1 and ph.count('}') == 1, f'{md.name}: nested/double braces {ph}'
            base = key[:-1] if key.endswith('?') else key
            assert base in allowed, f'{md.name}: placeholder {ph} is not a known state key {sorted(allowed)}'
            if base in output_keys:
                assert key.endswith('?'), f'{md.name}: {ph} comes from an output_key; make it optional ({{{base}?}})'
    return sorted(models), sorted(output_keys)


def validate_and_compile(d: Path):
    from adk_submission import compile_submission, validate_directory
    from adk_submission.discovery import discover_declared_models
    from adk_submission.registry import ModelRegistry, ToolRegistry
    from swegemma.config import build_submission_limits
    limits, gen = build_submission_limits()
    validate_directory(d, limits=limits)
    declared = set(discover_declared_models(d))
    assert declared == {MODEL}, declared

    def mk(n):
        def f(**kw):
            return '{}'
        f.__name__ = n
        f.__doc__ = n
        return f
    tr = ToolRegistry()
    for t in TOOLS6:
        tr.register(t, mk(t))
    mr = ModelRegistry()
    mr.register(MODEL, f'openai/{MODEL}')
    agent = compile_submission(submission_dir=d, tool_registry=tr, model_registry=mr, limits=limits,
                               generation_constraints=gen)
    subs = getattr(agent, 'sub_agents', None) or [agent]
    return type(agent).__name__, [(a.name, [getattr(t, 'name', None) or type(t).__name__ for t in a.tools]) for a in subs]


def write_zip(d: Path, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    files = sorted(p for p in d.rglob('*') if p.is_file())
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            zi = zipfile.ZipInfo(str(p.relative_to(d)), date_time=FIXED_TS)
            zi.external_attr = 0o644 << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, p.read_bytes())
    return [str(p.relative_to(d)) for p in files]


def sha256(p: Path):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    src = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2] if len(sys.argv) > 2 else '/kaggle/working/submission.zip').resolve()
    assert src.is_dir(), src
    with tempfile.TemporaryDirectory() as td:
        st = Path(td) / 'bundle'
        removed = stage(src, st)
        log('stripped:', removed or 'nothing')
        models, okeys = static_checks(st)
        log('static checks ok: models', models, 'output_keys', okeys)
        kind, desc = validate_and_compile(st)
        log('validate_directory + compile_submission ok:', kind, desc)
        names = write_zip(st, out)
    size = out.stat().st_size
    assert size < MAX_BYTES, f'zip too large: {size}'
    assert 'agent.yaml' in names, 'agent.yaml missing at zip root'
    with zipfile.ZipFile(out) as z:
        bad = [n for n in z.namelist() if n.startswith('/') or '..' in Path(n).parts or '__pycache__' in n
               or n.endswith(('.pyc', '.DS_Store'))]
        assert not bad, bad
        assert z.testzip() is None, 'corrupt zip member'
        with tempfile.TemporaryDirectory() as td2:
            z.extractall(td2)
            static_checks(Path(td2))
            kind2, desc2 = validate_and_compile(Path(td2))
            assert (kind2, desc2) == (kind, desc), 'round-trip compile differs'
    digest = sha256(out)
    rec = {'zip': str(out), 'bytes': size, 'files': len(names), 'sha256': digest, 'agent': kind, 'sub_agents': desc,
           'source': str(src)}
    log('round-trip validate + compile ok')
    log(json.dumps(rec))
    (out.parent / (out.name + '.sha256')).write_text(f'{digest}  {out.name}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
