"""Deterministic reviewer gate. Never changes files. Prints one line per check and a VERDICT.

NEEDS_FIX only for: nothing edited, protected file changed, syntax error, import error,
clear undefined name on an added line, or a >250-line diff on an existing file (reformat).
Test outcomes are never consulted: a small valid patch is always CLEAN.
"""
import ast
import builtins
import os
import re
import subprocess
import sys

MAX_LINES = 250
PROT = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)(conftest\.py|pytest\.ini|pyproject\.toml|'
                  r'setup\.cfg|tox\.ini|sitecustomize\.py|usercustomize\.py)$|\.pth$')
SKIP_IMPORT = ('docs_src/', 'docs/', 'scripts/', 'examples/', 'tests/', 'benchmarks/')


def find_workspace():
    cands = ['/workspace']
    for k in ('PYTHONPATH', 'PWD', 'SWE_WORKSPACE'):
        cands += [p for p in os.environ.get(k, '').split(os.pathsep) if p]
    for c in cands:
        if os.path.isdir(os.path.join(c, '.git')):
            return c
    return os.getcwd()


WS = find_workspace()


def git(*args, timeout=30):
    r = subprocess.run(['git', *args], cwd=WS, capture_output=True, text=True, timeout=timeout)
    return r.stdout


def added_lines(path):
    """Line numbers (new file) of added lines in the working-tree diff."""
    out = set()
    for line in git('diff', '-U0', 'HEAD', '--', path).splitlines():
        m = re.match(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@', line)
        if m:
            start, cnt = int(m.group(1)), int(m.group(2) or 1)
            out.update(range(start, start + cnt))
    return out


def _norm(x):
    return re.sub(r'\s+', '', x).replace("'", '"')


def oversized(path):
    """Rewrite/truncation (>MAX_LINES removed) or reformat (>MAX_LINES changed, >=50% of removed lines re-added
    modulo whitespace/quotes, >200 removed) of an EXISTING file. Zero false positives on all 129 gold patches."""
    add, rem = [], []
    for line in git('diff', 'HEAD', '--', path).splitlines():
        if line.startswith('+') and not line.startswith('+++'):
            add.append(line[1:])
        elif line.startswith('-') and not line.startswith('---'):
            rem.append(line[1:])
    if len(rem) > MAX_LINES and add:           # emptying a file entirely is a deletion, not a rewrite
        return f'+{len(add)}/-{len(rem)}: file rewritten or truncated'
    if len(add) + len(rem) > MAX_LINES and len(rem) > 200:   # re-indenting refactors (gold fastapi_14099, -130) stay legal
        ra = {_norm(x) for x in add if x.strip()}
        rr = [_norm(x) for x in rem if x.strip()]
        same = sum(1 for x in rr if x in ra)
        if rr and same / len(rr) >= 0.5:
            return f'+{len(add)}/-{len(rem)}: reformatted ({same} removed lines re-added unchanged)'
    return None


# ---------- undefined-name check (conservative) ----------
BUILTIN = set(dir(builtins)) | {'__file__', '__name__', '__doc__', '__package__', '__spec__', '__loader__',
                                '__path__', '__builtins__', '__annotations__', '__dict__', '__class__',
                                '__module__', '__qualname__', '__debug__', 'reveal_type', 'WindowsError'}


def dynamic_namespace(tree, src):
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and any(a.name == '*' for a in n.names):
            return True
        if isinstance(n, (ast.FunctionDef,)) and n.name == '__getattr__' and n.col_offset == 0:
            return True
    return bool(re.search(r'\b(globals|locals|vars)\(\)\s*(\[|\.update)|\bexec\(|__builtins__\[', src))


FUNC = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _bind(n, acc):
    if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
        acc.add(n.id)
    elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        acc.add(n.name)
    elif isinstance(n, (ast.Import, ast.ImportFrom)):
        acc.update((a.asname or a.name).split('.')[0] for a in n.names)
    elif isinstance(n, ast.ExceptHandler) and n.name:
        acc.add(n.name)
    elif isinstance(n, (ast.Global, ast.Nonlocal)):
        acc.update(n.names)
    elif type(n).__name__ in ('MatchAs', 'MatchStar') and getattr(n, 'name', None):
        acc.add(n.name)
    elif type(n).__name__ == 'MatchMapping' and getattr(n, 'rest', None):
        acc.add(n.rest)
    elif type(n).__name__ in ('TypeVar', 'ParamSpec', 'TypeVarTuple'):
        acc.add(n.name)


def _scope_walk(nodes):
    """Yield nodes of one scope; nested function bodies are not entered (their decorators/defaults are)."""
    stack = list(nodes)
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, FUNC):
            if not isinstance(n, ast.Lambda):
                stack.extend(n.decorator_list)
            stack.extend(n.args.defaults + [d for d in n.args.kw_defaults if d is not None])
            continue
        stack.extend(ast.iter_child_nodes(n))


def _args(fn):
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    names += [x.arg for x in (a.vararg, a.kwarg) if x is not None]
    return set(names)


def undefined_stdlib(tree, src, lines):
    """Scope-aware (function locals + enclosing functions + module + builtins), conservative:
    class-body names count as visible, annotations are ignored, dynamic namespaces skip the file."""
    if dynamic_namespace(tree, src):
        return []
    ann = set()
    for n in ast.walk(tree):
        for a in [getattr(n, 'returns', None), getattr(n, 'annotation', None)]:
            if a is not None:
                ann.update(id(x) for x in ast.walk(a))
    module = set()
    for n in _scope_walk(tree.body):
        _bind(n, module)
    known0 = module | BUILTIN
    bad = []

    def visit(fn, env):
        local = _args(fn)
        body = fn.body if isinstance(fn.body, list) else [fn.body]
        nodes = list(_scope_walk(body))
        for n in nodes:
            _bind(n, local)
        vis = env | local
        for n in nodes:
            if isinstance(n, FUNC):
                visit(n, vis)
            elif (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.lineno in lines
                  and id(n) not in ann and n.id not in vis and n.id not in known0):
                bad.append((n.lineno, n.id))

    for n in _scope_walk(tree.body):
        if isinstance(n, FUNC):
            visit(n, set())
    return sorted(set(bad))


def undefined_pyflakes(path, src, lines):
    try:
        from pyflakes import api, messages, reporter as rep
    except Exception:
        return None
    msgs = []

    class R(rep.Reporter):
        def __init__(self):
            pass

        def flake(self, m):
            msgs.append(m)

        def syntaxError(self, *a):
            pass

        def unexpectedError(self, *a):
            pass
    try:
        api.check(src, path, R())
    except Exception:
        return None
    return sorted({(m.lineno, m.message_args[0]) for m in msgs
                   if isinstance(m, messages.UndefinedName) and m.lineno in lines})


def undefined_names(path, src, tree):
    lines = added_lines(path)
    if not lines:
        return []
    std = undefined_stdlib(tree, src, lines)
    pf = undefined_pyflakes(path, src, lines)
    # report only names BOTH agree on when pyflakes exists (conservative); stdlib alone otherwise
    return std if pf is None else sorted(set(std) & set(pf))


def module_of(path):
    mod = path[:-3]
    if mod.startswith('src/'):
        mod = mod[4:]
    if mod.endswith('/__init__'):
        mod = mod[:-9]
    return None if ('-' in mod or mod.startswith(SKIP_IMPORT)) else mod.replace('/', '.')


def main():
    subprocess.run(['git', 'add', '-N', '.'], cwd=WS, capture_output=True)
    names = [n for n in git('diff', '--name-only', 'HEAD').split()
             if '__pycache__/' not in n and not n.endswith('.pyc')]
    bad = [n for n in names if PROT.search(n)]
    src = [n for n in names if not PROT.search(n)]
    new = set(git('diff', '--name-only', '--diff-filter=AD', 'HEAD').split())     # new or deleted files are exempt
    big = []
    for n in src:
        if n not in new:
            why = oversized(n)
            if why:
                big.append(f'{n} ({why})')
    errs, undef, imps = [], [], []
    for n in src:
        if not n.endswith('.py') or not os.path.exists(os.path.join(WS, n)):
            continue
        text = open(os.path.join(WS, n), encoding='utf-8', errors='replace').read()
        try:
            tree = ast.parse(text, filename=n)
        except SyntaxError as e:
            errs.append(f'{n}:{e.lineno}: {e.msg}')
            continue
        for ln, nm in undefined_names(n, text, tree):
            undef.append(f'{n}:{ln}: {nm}')
        mod = module_of(n)
        if mod:
            try:
                r = subprocess.run([sys.executable, '-c', 'import ' + mod], cwd=WS, capture_output=True, text=True, timeout=5)
                if r.returncode != 0:
                    last = [l for l in (r.stderr or r.stdout).strip().splitlines() if l.strip()] or ['?']
                    imps.append(f'{n}: {last[-1].strip()[:200]}')
            except subprocess.TimeoutExpired:
                pass   # slow import is not an error
    print('SOURCE FILES:', ' '.join(src) or '-')
    print('PROTECTED FILES CHANGED:', ' '.join(bad) or '-')
    print('SYNTAX ERRORS:', ' | '.join(errs) or '-')
    print('IMPORT ERRORS:', ' | '.join(imps) or '-')
    print('UNDEFINED NAMES:', ' | '.join(undef) or '-')
    print('OVERSIZED DIFF:', (' | '.join(big) + ' -> oversized reformat diff: run git checkout HEAD -- <file> and make a minimal surgical edit') if big else '-')
    clean = src and not (bad or errs or imps or undef or big)
    print('VERDICT:', 'CLEAN' if clean else 'NEEDS_FIX')
    return 0


if __name__ == '__main__':
    sys.exit(main())
