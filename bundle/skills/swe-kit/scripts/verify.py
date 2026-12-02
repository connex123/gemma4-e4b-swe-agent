#!/usr/bin/env python3
"""verify.py - one-call patch check for /workspace (zero dependencies). Never edits anything.

Always: syntax check (ast) + import check of every changed .py file + patch hygiene
(protected test/config files, stray untracked files, empty patch).
Usage (via run_skill_script, skill_name="swe-kit", file_path="scripts/verify.py"):
  args: []                                                     checks only
  args: ["--test", "tests/test_utils.py", "-k", "header"]      + targeted pytest, compact summary
  args: ["--delta", "tests/test_utils.py", "-k", "header"]     + same tests on the ORIGINAL code, shows which changed
A test that fails after your change may be an OLD test asserting the old behaviour the issue changes.
"""
import ast
import shutil
import os
import re
import subprocess
import sys

PROTECTED = re.compile(
    r'(^|/)(tests?|testing)/.*\.py$|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)(conftest\.py|pytest\.ini|\.pytest\.ini|'
    r'pyproject\.toml|tox\.ini|setup\.cfg|sitecustomize\.py|usercustomize\.py|_swegemma_stubs\.py)$|\.pth$')


def find_workspace():
    cands = ['/workspace']
    for k in ('PYTHONPATH', 'PWD'):
        cands += [p for p in os.environ.get(k, '').split(os.pathsep) if p]
    for c in cands:
        if os.path.isdir(os.path.join(c, '.git')):
            return c
    return os.getcwd()


WS = find_workspace()
TMP = os.environ.get('TMPDIR') or '/tmp'


def sh(cmd, timeout=240):
    try:
        r = subprocess.run(cmd, cwd=WS, capture_output=True, text=True, timeout=timeout,
                           shell=isinstance(cmd, str))
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or '') if isinstance(e.stdout, str) else '', 'TIMEOUT after %ss' % timeout


def fix_tmp(p):
    # /tmp paths are rewritten for shell commands but not inside python; map them.
    if p.startswith('/tmp/') and not os.path.exists(p):
        alt = os.path.join(TMP, p[5:])
        if os.path.exists(alt):
            return alt
    return p


def run_pytest(args):
    args = [fix_tmp(a) for a in args]
    cmd = [sys.executable, '-m', 'pytest', '-q', '--tb=short', '-p', 'no:cacheprovider', '-x',
           '-o', 'timeout=0'] + args
    rc, out, err = sh(cmd)
    text = out + ('\n' + err if err.strip() else '')
    lines = text.splitlines()
    summary = [l for l in lines if re.search(r'\d+ (passed|failed|error)|no tests ran|ERROR|error:', l)]
    fails = [l for l in lines if l.startswith(('FAILED', 'ERROR'))]
    status = 'PASS' if rc == 0 else ('NO TESTS COLLECTED' if rc == 5 else 'FAIL')
    print(f'TESTS: {status} (exit {rc})' + (' - a failing OLD test may assert the behaviour the issue changes' if status == 'FAIL' else ''))
    for l in (summary[-1:] if summary else []):
        print('  ' + l.strip())
    if rc != 0 and rc != 5:
        for l in fails[:8]:
            print('  ' + l[:200])
        # short traceback excerpt: last E-lines + locations
        tb = [l for l in lines if l.startswith('E ') or re.match(r'^[\w/.-]+\.py:\d+:', l)]
        if tb:
            print('  --- traceback excerpt ---')
            for l in tb[-14:]:
                print('  ' + l[:200])
        elif not fails:
            for l in lines[-15:]:
                print('  ' + l[:200])
    return rc


def run_script(path, extra):
    path = fix_tmp(path)
    rc, out, err = sh([sys.executable, path] + extra)
    print(f'SCRIPT {path}: exit {rc}')
    o = (out + ('\n[stderr]\n' + err if err.strip() else '')).strip().splitlines()
    for l in (o if len(o) <= 30 else o[:8] + ['  ...'] + o[-20:]):
        print('  ' + l[:220])
    return rc


def hygiene():
    sh('git add -N . 2>/dev/null')
    _, names, _ = sh('git diff --name-only HEAD')
    _, stat, _ = sh('git diff --numstat HEAD')
    _, untracked, _ = sh('git status --porcelain --untracked-files=all')
    junk = re.compile(r'(__pycache__/|\.pyc$|\.pytest_cache/|\.egg-info/|\.coverage$)')
    files = [f for f in names.split() if f and not junk.search(f)]
    untracked = '\n'.join(l for l in untracked.splitlines() if not junk.search(l))
    added = removed = 0
    for l in stat.splitlines():
        p = l.split('\t')
        if len(p) >= 2 and p[0].isdigit():
            added += int(p[0]); removed += int(p[1])
    prot = [f for f in files if PROTECTED.search(f)]
    src = [f for f in files if f not in prot]
    new = [l[3:] for l in untracked.splitlines() if l.startswith(('??', ' A', 'A '))]
    print(f'PATCH: {len(src)} source file(s), +{added}/-{removed} lines: ' + ', '.join(src[:8]))
    warn = False
    if prot:
        warn = True
        print('WARNING protected files changed (will be DISCARDED by grader, revert them): ' + ', '.join(prot[:8]))
        print('  fix: git checkout HEAD -- <file>   (or rm for new files)')
    scratch = [f for f in new if not PROTECTED.search(f) and re.search(r'(repro|scratch|debug|tmp|test)', f, re.I)]
    if scratch:
        warn = True
        print('WARNING new scratch-looking files in /workspace (will be in the patch): ' + ', '.join(scratch[:8]))
        print('  fix: rm ' + ' '.join(scratch[:8]))
    if not src:
        warn = True
        print('WARNING: no source changes yet - the patch would be empty.')
    if not warn:
        print('HYGIENE: OK')
    return warn


def changed_py():
    _, names, _ = sh('git diff --name-only HEAD; git ls-files --others --exclude-standard')
    return [f for f in dict.fromkeys(names.split()) if f.endswith('.py') and os.path.exists(os.path.join(WS, f))
            and not PROTECTED.search(f)]


def syntax_import_check():
    bad = 0
    for f in changed_py():
        try:
            with open(os.path.join(WS, f), encoding='utf-8') as fh:
                ast.parse(fh.read(), filename=f)
        except SyntaxError as e:
            bad += 1
            print(f'SYNTAX ERROR {f}:{e.lineno}: {e.msg}')
            if e.text:
                print('    ' + e.text.rstrip()[:160])
            continue
        mod = f[:-3]
        if mod.startswith('src/'):
            mod = mod[4:]
        if mod.endswith('/__init__'):
            mod = mod[:-9]
        if mod.startswith(('docs_src/', 'docs/', 'scripts/', 'examples/')) or '-' in mod:
            continue
        mod = mod.replace('/', '.')
        rc, out, err = sh([sys.executable, '-c', f'import importlib; importlib.import_module({mod!r})'], timeout=60)
        if rc != 0:
            bad += 1
            last = [l for l in (err or out).strip().splitlines() if l.strip()][-3:]
            print(f'IMPORT ERROR {mod}: ' + ' | '.join(x.strip()[:160] for x in last))
    if not bad:
        print(f'SYNTAX+IMPORT: OK ({len(changed_py())} changed .py file(s))')
    return bad


def pytest_outcomes(args, cwd):
    junit = os.path.join(TMP, f'_v_{os.getpid()}_{abs(hash(cwd))}.xml')
    env = dict(os.environ)
    pp = [cwd] + ([os.path.join(cwd, 'src')] if os.path.isdir(os.path.join(cwd, 'src')) else [])
    env['PYTHONPATH'] = os.pathsep.join(pp + [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p and p != WS])
    try:
        subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-o', 'timeout=0',
                        f'--junitxml={junit}'] + args, cwd=cwd, env=env, capture_output=True, text=True, timeout=150)
    except subprocess.TimeoutExpired:
        return None
    res = {}
    try:
        import xml.etree.ElementTree as ET
        for tc in ET.parse(junit).getroot().iter('testcase'):
            name = tc.get('classname', '') + '::' + tc.get('name', '')
            st = 'pass'
            for ch in tc:
                if ch.tag in ('failure', 'error'):
                    st = 'fail'
                elif ch.tag == 'skipped':
                    st = 'skip'
            res[name] = st
    except Exception:
        return None
    return res


def delta(args):
    args = [fix_tmp(a) for a in args]
    base = os.path.join(TMP, f'_baseline_{os.getpid()}')
    rc, _, err = sh(['git', 'worktree', 'add', '--detach', '-f', base, 'HEAD'], timeout=120)
    if rc != 0:
        print('DELTA: could not create baseline worktree: ' + err.strip()[:200])
        return
    try:
        after = pytest_outcomes(args, WS)
        before = pytest_outcomes(args, base)
    finally:
        sh(['git', 'worktree', 'remove', '--force', base], timeout=120)
        shutil.rmtree(base, ignore_errors=True)
        sh(['git', 'worktree', 'prune'])
    if after is None or before is None:
        print('DELTA: test run failed or timed out; use --test instead.')
        return
    keys = sorted(set(after) | set(before))
    fixed = [k for k in keys if before.get(k) != 'pass' and after.get(k) == 'pass']
    broke = [k for k in keys if before.get(k) == 'pass' and after.get(k) != 'pass']
    still = [k for k in keys if before.get(k) == 'fail' and after.get(k) == 'fail']
    npass = sum(1 for k in keys if after.get(k) == 'pass')
    print(f'DELTA: {len(keys)} tests, {npass} pass now | newly passing {len(fixed)} | newly failing {len(broke)} | failing before and after {len(still)}')
    for k in broke[:6]:
        print('  NEWLY FAILING ' + k[-150:])
    if broke:
        print('  (if these assert the OLD behaviour the issue asks to change, that is expected: keep your fix)')
    for k in fixed[:4]:
        print('  NEWLY PASSING ' + k[-150:])


def main(argv):
    argv = [a for a in argv if a != '--']
    syntax_import_check()
    if '--script' in argv:
        i = argv.index('--script')
        run_script(argv[i + 1], argv[i + 2:])
    elif '--delta' in argv:
        delta([a for a in argv if a != '--delta'])
    elif argv:
        t = [a for a in argv if a != '--test']
        if t:
            run_pytest(t)
    hygiene()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
