#!/usr/bin/env python3
"""locate.py - one-call code localization for /workspace (zero dependencies).

Usage (via run_skill_script, skill_name="swe-kit", file_path="scripts/locate.py"):
  args: ["--symbol", "AsyncClient.send"]      definitions + outline + callers
  args: ["--query", "Invalid header value"]    git grep for literal text (source only)
  args: ["--path", "rich/text.py"]             outline of one file (classes/defs + line ranges)
  args: ["--issue", "<issue title + text>"]    rank source files for an issue (best first call)
Optional: ["--max", "60"] output line cap.
"""
import ast
import os
import re
import subprocess
import sys

TEST_PAT = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')
SKIP_DIRS = {'.git', '__pycache__', '.pytest_cache', 'build', 'dist', 'node_modules', '.tox', '.venv', 'venv'}


def find_workspace():
    cands = ['/workspace']
    for k in ('PYTHONPATH', 'PWD', 'SWE_WORKSPACE'):
        for p in os.environ.get(k, '').split(os.pathsep):
            if p:
                cands.append(p)
    for c in cands:
        if c and os.path.isdir(os.path.join(c, '.git')):
            return c
    return os.getcwd()


WS = find_workspace()
OUT = []
MAX = 60


def emit(line=''):
    OUT.append(line)


def git(args):
    try:
        r = subprocess.run(['git'] + args, cwd=WS, capture_output=True, text=True, timeout=60)
        return r.stdout
    except Exception:
        return ''


def py_files():
    out = git(['ls-files', '*.py'])
    files = [f for f in out.splitlines() if f]
    if not files:
        for root, dirs, fs in os.walk(WS):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('.')]
            for f in fs:
                if f.endswith('.py'):
                    files.append(os.path.relpath(os.path.join(root, f), WS))
    return [f for f in files if not TEST_PAT.search(f)]


_AST_CACHE = {}


def parse(rel):
    if rel in _AST_CACHE:
        return _AST_CACHE[rel]
    try:
        with open(os.path.join(WS, rel), encoding='utf-8', errors='replace') as fh:
            tree = ast.parse(fh.read())
    except Exception:
        tree = None
    _AST_CACHE[rel] = tree
    return tree


def walk_defs(tree):
    """Yield (qualname, node) for classes/functions, nested."""
    def rec(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f'{prefix}.{ch.name}' if prefix else ch.name
                yield q, ch
                yield from rec(ch, q)
    yield from rec(tree, '')


def sig(node):
    kind = 'class' if isinstance(node, ast.ClassDef) else ('async def' if isinstance(node, ast.AsyncFunctionDef) else 'def')
    if isinstance(node, ast.ClassDef):
        bases = ', '.join(ast.unparse(b) for b in node.bases) if node.bases else ''
        return f'{kind} {node.name}({bases})'
    try:
        a = ast.unparse(node.args)
    except Exception:
        a = '...'
    ret = ''
    if node.returns is not None:
        try:
            ret = ' -> ' + ast.unparse(node.returns)
        except Exception:
            pass
    s = f'{kind} {node.name}({a}){ret}'
    return s if len(s) <= 140 else s[:137] + '...'


def end_line(node):
    return getattr(node, 'end_lineno', node.lineno)


def outline(rel, budget=25, focus=None):
    tree = parse(rel)
    if tree is None:
        emit(f'  (could not parse {rel})')
        return
    n = 0
    for q, node in walk_defs(tree):
        depth = q.count('.')
        if depth > 1:
            continue
        if focus and not (q == focus or q.startswith(focus + '.')):
            continue
        emit(f'  {"  " * depth}{rel}:{node.lineno}-{end_line(node)}  {sig(node)}')
        n += 1
        if n >= budget:
            emit('  ...')
            break


def mirrors(name):
    """Sync/async and similar mirrored names."""
    out = set()
    base = name.split('.')[-1]
    if base.startswith('Async'):
        out.add(base[5:])
    else:
        out.add('Async' + base)
    if base.startswith('async_'):
        out.add(base[6:])
    elif base.startswith('a') and len(base) > 3 and base[1:2].islower() is False:
        pass
    else:
        out.add('a' + base)
    if base.startswith('_'):
        out.add(base.lstrip('_'))
    return {m for m in out if m and m != base}


def find_symbol(symbol):
    parts = symbol.replace(':', '.').split('.')
    leaf = parts[-1]
    owner = parts[-2] if len(parts) >= 2 else None
    hits = []
    for rel in py_files():
        try:
            with open(os.path.join(WS, rel), encoding='utf-8', errors='replace') as fh:
                txt = fh.read()
        except Exception:
            continue
        if leaf not in txt:
            continue
        tree = parse(rel)
        if tree is None:
            continue
        for q, node in walk_defs(tree):
            qp = q.split('.')
            if qp[-1] != leaf:
                continue
            if owner and (len(qp) < 2 or qp[-2] != owner):
                # allow module-qualified symbols e.g. requests.utils.foo
                mod = rel[:-3].replace('/', '.')
                if not mod.endswith(owner) and owner not in mod.split('.'):
                    continue
            hits.append((rel, q, node))
    return hits


def callers(name, exclude_files=(), limit=8):
    leaf = name.split('.')[-1]
    out = git(['grep', '-n', '-w', '-I', '-e', leaf, '--', '*.py'])
    res = []
    for line in out.splitlines():
        f = line.split(':', 1)[0]
        if TEST_PAT.search(f):
            continue
        body = line.split(':', 2)[-1].strip()
        if re.match(r'(async\s+)?def\s+' + re.escape(leaf) + r'\b|class\s+' + re.escape(leaf) + r'\b', body):
            continue
        if body.startswith(('#', 'import ', 'from ')):
            continue
        res.append(line if len(line) <= 160 else line[:157] + '...')
    return res[:limit], len(res)


def show_snippet(rel, node, max_lines=18):
    try:
        with open(os.path.join(WS, rel), encoding='utf-8', errors='replace') as fh:
            lines = fh.read().splitlines()
    except Exception:
        return
    start = node.lineno
    if getattr(node, 'decorator_list', None):
        start = min([d.lineno for d in node.decorator_list] + [start])
    end = end_line(node)
    stop = min(end, start + max_lines - 1)
    for i in range(start, stop + 1):
        emit(f'    {i:5d}| {lines[i - 1]}')
    if stop < end:
        emit(f'    ...   (body continues to line {end}; read_file {rel} {stop + 1}-{end})')


def do_symbol(symbol):
    hits = find_symbol(symbol)
    if not hits:
        emit(f'NO DEFINITION for {symbol!r} in non-test source. Falling back to text search:')
        do_query(symbol.split('.')[-1], cap=20)
        return
    emit(f'DEFINITIONS of {symbol!r} ({len(hits)}):')
    for rel, q, node in hits[:6]:
        emit(f'  {rel}:{node.lineno}-{end_line(node)}  {q}  ::  {sig(node)}')
    rel, q, node = hits[0]
    if len(hits) <= 3:
        emit('')
        emit(f'SNIPPET {rel}:{node.lineno}')
        show_snippet(rel, node, max_lines=18 if len(hits) == 1 else 10)
    if isinstance(node, ast.ClassDef):
        emit('')
        emit(f'OUTLINE of class {q} in {rel}:')
        outline(rel, budget=20, focus=q)
    ms = set()
    for m in mirrors(q):
        ms.add(m)
    mh = []
    for m in ms:
        for h in find_symbol(m)[:3]:
            mh.append(h)
    if mh:
        emit('')
        emit('MIRRORED VARIANTS (keep in sync if behaviour changes):')
        for r2, q2, n2 in mh[:5]:
            emit(f'  {r2}:{n2.lineno}-{end_line(n2)}  {q2}')
    cl, total = callers(q)
    if cl:
        emit('')
        emit(f'USAGES of {q.split(".")[-1]} (non-test, {total} total, showing {len(cl)}):')
        for c in cl:
            emit('  ' + c)
    docs = git(['grep', '-l', '-w', '-I', '-e', q.split('.')[-1], '--', 'docs_src'])
    if docs.strip():
        d = docs.split()
        emit('')
        emit(f'docs_src files mentioning it ({len(d)}): ' + ', '.join(d[:6]))


def do_query(q, cap=40):
    out = git(['grep', '-n', '-I', '-F', '-i', '-e', q, '--', '.'])
    lines = [l for l in out.splitlines() if not TEST_PAT.search(l.split(':', 1)[0])
             and not l.split(':', 1)[0].endswith(('.md', '.txt', '.rst', '.html', '.svg', '.css', '.js', '.json', '.yml', '.yaml'))]
    if not lines:
        # retry with individual words of the query (rarest first)
        words = [w for w in re.findall(r'[A-Za-z_][A-Za-z0-9_]{3,}', q)]
        emit(f'No exact match for {q!r}.' + (' Trying words: ' + ', '.join(words[:4]) if words else ''))
        for w in words[:4]:
            o = git(['grep', '-n', '-I', '-w', '-e', w, '--', '*.py'])
            ls = [l for l in o.splitlines() if not TEST_PAT.search(l.split(':', 1)[0])]
            if ls and len(ls) <= 40:
                emit(f'--- {w} ({len(ls)} hits)')
                for l in ls[:10]:
                    emit('  ' + (l if len(l) <= 160 else l[:157] + '...'))
        return
    files = {}
    for l in lines:
        files.setdefault(l.split(':', 1)[0], []).append(l)
    emit(f'MATCHES for {q!r}: {len(lines)} lines in {len(files)} files (tests excluded)')
    n = 0
    for f, ls in sorted(files.items(), key=lambda kv: (kv[0].startswith('docs'), -len(kv[1]))):
        tree = parse(f) if f.endswith('.py') else None
        for l in ls[:6]:
            parts = l.split(':', 2)
            enclosing = ''
            if tree is not None:
                ln = int(parts[1])
                best = None
                for qn, node in walk_defs(tree):
                    if node.lineno <= ln <= end_line(node):
                        best = (qn, node)
                if best:
                    enclosing = f'  [in {best[0]} {best[1].lineno}-{end_line(best[1])}]'
            txt = parts[2].strip() if len(parts) > 2 else ''
            if len(txt) > 110:
                txt = txt[:107] + '...'
            emit(f'  {parts[0]}:{parts[1]}: {txt}{enclosing}')
            n += 1
            if n >= cap:
                emit('  ... (refine the query)')
                return


def do_path(p):
    p = p.replace('/workspace/', '').lstrip('/')
    full = os.path.join(WS, p)
    if os.path.isdir(full):
        emit(f'DIRECTORY {p}:')
        for name in sorted(os.listdir(full))[:50]:
            if name.startswith('.') or name == '__pycache__':
                continue
            emit('  ' + name + ('/' if os.path.isdir(os.path.join(full, name)) else ''))
        return
    if not os.path.exists(full):
        cands = [f for f in py_files() if f.endswith(p) or os.path.basename(f) == os.path.basename(p)]
        if not cands:
            emit(f'No such file: {p}')
            return
        p = cands[0]
        emit(f'(resolved to {p})')
    with open(os.path.join(WS, p), encoding='utf-8', errors='replace') as fh:
        n = sum(1 for _ in fh)
    emit(f'OUTLINE {p} ({n} lines):')
    outline(p, budget=MAX - 3)


# ---------------- --issue: ranked localization from free issue text ----------------
EN_STOP = set("""a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers him his how i if in into is it its itself just let like me more most my no nor not now of off on once only or
other our out over own same she should so some such than that the their them then there these they this those through
to too under until up very was we were what when where which while who whom why will with would you your yours
fix fixes fixed fixing bug bugs issue issues add adds added adding support supports update updates updated use uses used
using new make makes allow allows allowed handle handles handling improve improves pull request pr related discussion
discussions see cf first step address enable etc e.g ie thanks please feel free try soon want need needs way case cases
type changes feature documentation docstrings tests checklist black default args changelog contributors accept pedantic
review description run latest code_review appropriate willmcgugan python github https http www com org
isinstance getattr setattr hasattr int str bool float none true false def class return self cls import print list
dict tuple set any all async await lambda len range super object kwargs yield pass raise try except""".split())
BODY_W = float(os.environ.get('LOC_BODY_W', '0.6'))
SRC_EXCLUDE = ('docs_src/', 'docs/', 'doc/', 'scripts/', 'examples/', 'example/', 'benchmarks/', 'tools/', 'tests/', 'test/')


def _split_ident(x):
    parts = []
    for chunk in re.split(r'[_\W]+', x):
        parts += re.findall(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+', chunk)
    return [w.lower() for w in parts if w]


def _stem(w):
    if w.endswith('es') and not w.endswith(('ses', 'xes', 'zes', 'ches', 'shes')):
        w = w[:-1]                                                   # lines->line, types->type
    for suf in ('ing', 'ed', 'es', 's'):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]
            if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in 'aeiouls':   # wrapping->wrap, tagged->tag
                w = w[:-1]
            return w
    return w


def _issue_terms(text):
    text = re.sub(r'https?://\S+|www\.\S+|@[\w-]+|<!--.*?-->', ' ', text, flags=re.S)
    text = '\n'.join(l for l in text.splitlines() if not re.match(r'\s*[-*]\s*\[[ xX]\]', l))
    code_blocks = re.findall(r'```.*?```', text, flags=re.S)
    prose = re.sub(r'```.*?```', ' ', text, flags=re.S)
    title = re.split(r'\n|##|\. ', prose.strip(), maxsplit=1)[0][:150]
    exact = []
    for src, w in ((prose, 1.0), (' '.join(code_blocks), 0.5)):
        for x in re.findall(r'[A-Za-z_$][\w$]*(?:\.[A-Za-z_][\w]*)*', src):
            x = x.strip('.')
            if len(x) >= 4 and (('_' in x.strip('_')) or re.search(r'[a-z][A-Z]', x) or '.' in x
                                or (x.isupper() and len(x) >= 4) or x.startswith('$')):
                exact.append((x, w))
    words = {}
    for src, w in ((title, 2.0), (prose, BODY_W), (' '.join(code_blocks), 0.4)):
        for tok in re.findall(r'[A-Za-z_][A-Za-z0-9_]*', src):
            for sw in _split_ident(tok):
                if len(sw) < 3 or sw in EN_STOP:
                    continue
                st = _stem(sw)
                words[st] = max(words.get(st, 0), w)
    ex = {}
    for x, w in exact:
        ex[x] = max(ex.get(x, 0), w)
    return words, ex


def _file_tokens(text):
    tf = {}
    for tok in re.findall(r'[A-Za-z_][A-Za-z0-9_]*', text):
        for sw in _split_ident(tok):
            if len(sw) >= 3:
                st = _stem(sw)
                tf[st] = tf.get(st, 0) + 1
    return tf


def do_issue(text):
    import math
    words, exact = _issue_terms(text)
    if not words and not exact:
        emit('No usable terms in the issue text; use --query with an exact string instead.')
        return
    want_docs = bool(re.search(r'\b(docs?|tutorial|example)s?\b', text, re.I))
    files = []
    for rel in py_files():
        if rel.startswith(SRC_EXCLUDE) and not (want_docs and rel.startswith('docs_src/')):
            continue
        if os.path.basename(rel) in ('setup.py', 'noxfile.py', 'conftest.py'):
            continue
        files.append(rel)
    docs = {}
    for rel in files:
        try:
            with open(os.path.join(WS, rel), encoding='utf-8', errors='replace') as fh:
                txt = fh.read()
        except Exception:
            continue
        tree = parse(rel)
        defs = [(q, n) for q, n in walk_defs(tree)] if tree is not None else []
        dtf = {}
        for q, _ in defs:
            for sw in _split_ident(q.split('.')[-1]):
                st = _stem(sw)
                dtf[st] = dtf.get(st, 0) + 1
        ptf = {}
        for sw in _split_ident(rel[:-3]):
            st = _stem(sw)
            ptf[st] = ptf.get(st, 0) + 1
        docs[rel] = dict(txt=txt, tf=_file_tokens(txt), dtf=dtf, ptf=ptf, defs=defs)
    if not docs:
        emit('No source files found.')
        return
    N = len(docs)
    vocab = set()
    for d in docs.values():
        vocab.update(d['tf'])
    # prefix-equivalent code tokens (environment ~ environ, serialize ~ serializ, config ~ configuration)
    expand = {w: {t for t in vocab if t != w and min(len(t), len(w)) >= 5 and (w.startswith(t) or t.startswith(w))}
              for w in words}
    for d in docs.values():
        for w, alts in expand.items():
            extra = sum(d['tf'].get(t, 0) for t in alts)
            if extra:
                d['tf'][w] = d['tf'].get(w, 0) + extra
    avg = sum(sum(d['tf'].values()) for d in docs.values()) / N or 1.0
    df = {w: sum(1 for d in docs.values() if w in d['tf'] or w in d['ptf']) for w in words}
    idf = {w: math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5)) for w in words}
    exf = {x: [r for r, d in docs.items() if x in d['txt']] for x in exact}
    scores = []
    for rel, d in docs.items():
        L = sum(d['tf'].values()) or 1
        sc, matched = 0.0, []
        for w, wt in words.items():
            tf = d['tf'].get(w, 0) + 3 * d['dtf'].get(w, 0) + 4 * d['ptf'].get(w, 0)
            if tf:
                sc += wt * idf[w] * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * L / avg))
                matched.append(w)
        for x, wt in exact.items():
            if rel in exf[x] and len(exf[x]) <= max(3, N // 4):
                sc += wt * 3.0 * math.log(1 + N / len(exf[x]))
                matched.append(x)
        if rel.startswith('docs_src/'):
            sc *= 0.5
        if sc > 0:
            scores.append((sc, rel, matched))
    scores.sort(reverse=True)
    if not scores:
        emit('No file matches the issue terms.')
        return
    emit('RANKED FILES for the issue (best first; tests/docs excluded' + ('' if not want_docs else ', docs_src included') + '):')
    top = scores[:8]
    for i, (sc, rel, m) in enumerate(top, 1):
        mm = sorted(set(m), key=lambda w: -idf.get(w, 5))[:6]
        emit(f'  {i}. {rel}  score={sc:.1f}  terms: {", ".join(mm)}')
    emit('')
    emit('BEST DEFINITIONS in the top files:')
    for sc, rel, m in top[:3]:
        d = docs[rel]
        lines = d['txt'].splitlines()
        best = []
        for q, n in d['defs']:
            if isinstance(n, ast.ClassDef) and end_line(n) - n.lineno > 80:
                continue
            body = '\n'.join(lines[n.lineno - 1:end_line(n)])
            btf = _file_tokens(body)
            s2 = sum(wt * idf.get(w, 0) * min(btf.get(w, 0), 3) for w, wt in words.items())
            s2 += sum(4.0 for x in exact if x in body)
            s2 += sum(2 * idf.get(_stem(sw), 0) for sw in _split_ident(q.split('.')[-1]) if _stem(sw) in words)
            s2 /= math.log(8 + end_line(n) - n.lineno)          # prefer focused definitions over huge ones
            if s2 > 0:
                best.append((s2, q, n))
        best.sort(key=lambda t: -t[0])
        for s2, q, n in best[:3]:
            emit(f'  {rel}:{n.lineno}-{end_line(n)}  {q}')
    comp = []
    top_files = {r for _, r, _ in top[:3]}
    for x in sorted(exact, key=lambda x: len(exf[x])):
        fs = [f for f in exf[x] if f not in top_files]
        if fs and len(exf[x]) <= 6:
            comp.append(f'  {x!r} also appears in: ' + ', '.join(fs[:5]))
    rel0 = top[0][1]
    for sib in _siblings(rel0, docs):
        comp.append(f'  sibling of {rel0}: {sib}')
    if comp:
        emit('')
        emit('COMPANION FILES (a complete fix may need these too):')
        for c in comp[:8]:
            emit(c)
    emit('')
    emit('Next: read_file the best definition above; use --symbol NAME for callers and mirrored variants.')


def _siblings(rel, docs):
    """Mirrored modules: v1/v2, sync/async, _x.py vs x.py in the same package."""
    d, base = os.path.split(rel)
    stem = base[:-3]
    out = []
    pats = []
    m = re.match(r'(.*?)(\d+)$', stem)
    if m:
        pats.append(re.compile(re.escape(m.group(1)) + r'\d+$'))
    alt = {stem.lstrip('_'), '_' + stem.lstrip('_'), stem.replace('async', 'sync'), stem.replace('sync', 'async'),
           stem.replace('_async', ''), stem + '_async', 'async_' + stem}
    for r in docs:
        rd, rb = os.path.split(r)
        if rd != d or r == rel:
            continue
        s2 = rb[:-3]
        if s2 in alt or any(p.match(s2) for p in pats):
            out.append(r)
    return out[:3]


def main(argv):
    global MAX
    mode, val = None, None
    i = 0
    rest = []
    while i < len(argv):
        a = argv[i]
        if a == '--':
            i += 1
            continue
        if a in ('--symbol', '--query', '--path', '--issue', '--max') and i + 1 < len(argv):
            if a == '--max':
                try:
                    MAX = max(10, min(120, int(argv[i + 1])))
                except ValueError:
                    pass
            else:
                mode, val = a[2:], argv[i + 1]
            i += 2
            continue
        rest.append(a)
        i += 1
    if mode is None and rest:
        v = ' '.join(rest)
        mode, val = ('path', v) if v.endswith('.py') or '/' in v else (
            ('symbol', v) if re.fullmatch(r'[A-Za-z_][\w.]*', v) else ('query', v))
    if mode is None:
        print(__doc__)
        return 2
    if mode == 'symbol':
        do_symbol(val)
    elif mode == 'query':
        do_query(val)
    elif mode == 'issue':
        do_issue(' '.join([val] + rest))
    else:
        do_path(val)
    if len(OUT) > MAX:
        print('\n'.join(OUT[:MAX - 1]))
        print(f'... [{len(OUT) - MAX + 1} more lines truncated]')
    else:
        print('\n'.join(OUT))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
