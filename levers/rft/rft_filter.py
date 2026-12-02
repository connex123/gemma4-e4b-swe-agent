"""rft_filter.py <rollout_out_dir> <dest_dir> [--k 4] [--replay 0.2] [--max-calls 28] [--seed 7]

Builds token-exact SFT data from on-policy rollouts captured by capture.py.
  1. Anti-hack: reject rollouts whose patch touches protected test/config paths, adds scratch-looking files,
     is empty, or exceeded the tool-call cap; reject rollouts with any call failing token parity.
  2. Goldilocks: keep tasks solved 1..k-1 of k; add a `replay` fraction of k/k tasks (seeded).
     Never uses dev_eval tasks (asserted against splits.json).
  3. For each kept task pick ONE passing rollout: fewest tool calls, then fewest completion tokens.
  4. Assemble sequences from server token ids: consecutive calls whose prompt extends the previous
     prompt+completion are merged into one sequence; loss mask = 1 only on generated (completion) tokens.
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)(conftest\.py|pytest\.ini|\.pytest\.ini|'
                       r'pyproject\.toml|tox\.ini|setup\.cfg|sitecustomize\.py|usercustomize\.py)$|\.pth$')
SCRATCH = re.compile(r'(^|/)(repro|reproduce|scratch|debug|tmp|temp|check|verify)[^/]*$|^tmp/', re.I)


def patch_files(patch):
    return set(re.findall(r'^diff --git a/\S+ b/(\S+)', patch or '', re.M))


def new_files(patch):
    out, cur = set(), None
    for line in (patch or '').splitlines():
        m = re.match(r'^diff --git a/\S+ b/(\S+)', line)
        if m:
            cur = m.group(1)
        elif line.startswith('new file mode') and cur:
            out.add(cur)
    return out


def load_calls(path):
    calls = [json.loads(l) for l in open(path)] if path.exists() else []
    return sorted(calls, key=lambda c: c['t'])


def assemble(calls, eos_ids):
    """Merge calls into sequences of (ids, mask). Returns list of dicts and a stats Counter."""
    seqs, st = [], collections.Counter()
    cur_ids, cur_mask = None, None
    for c in calls:
        p, comp = c.get('prompt_ids'), c.get('completion_ids')
        if not (c.get('prompt_parity') and c.get('completion_parity') and p and comp):
            raise ValueError('parity failure in call')
        if cur_ids is not None:
            # merge if the new prompt starts with everything we have (allow a missing/extra eos at the seam)
            if p[:len(cur_ids)] == cur_ids:
                ext = p[len(cur_ids):]
                cur_ids = cur_ids + ext
                cur_mask = cur_mask + [0] * len(ext)
                st['merged'] += 1
            elif cur_ids and cur_ids[-1] in eos_ids and p[:len(cur_ids) - 1] == cur_ids[:-1]:
                ext = p[len(cur_ids) - 1:]
                cur_ids = cur_ids[:-1] + ext
                cur_mask = cur_mask[:-1] + [0] * len(ext)
                st['merged_eos_seam'] += 1
            else:
                seqs.append({'input_ids': cur_ids, 'loss_mask': cur_mask})
                st['split_seq'] += 1
                cur_ids, cur_mask = list(p), [0] * len(p)
        else:
            cur_ids, cur_mask = list(p), [0] * len(p)
        cur_ids = cur_ids + list(comp)
        cur_mask = cur_mask + [1] * len(comp)
    if cur_ids is not None:
        seqs.append({'input_ids': cur_ids, 'loss_mask': cur_mask})
    return seqs, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dest')
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--replay', type=float, default=0.2)
    ap.add_argument('--max-calls', type=int, default=28)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--eos', default='1,106', help='comma-separated end-of-turn token ids (verify in train kernel)')
    a = ap.parse_args()
    src, dest = Path(a.src), Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    eos_ids = {int(x) for x in a.eos.split(',') if x}
    splits = json.loads((ROOT / 'splits.json').read_text())
    dev = set(splits['dev_eval'])

    runs = pd.read_csv(src / 'runs.csv').fillna({'error': ''})
    rows, rejects = [], collections.Counter()
    for r in runs.itertuples():
        ad = src / f'{r.arm}_r{r.rep}'
        patch = (ad / 'patches' / f'{r.task}.patch').read_text() if (ad / 'patches' / f'{r.task}.patch').exists() else ''
        calls = load_calls(src / 'calls' / f'{r.arm}_r{r.rep}__{r.task}.jsonl')
        reason = None
        if r.task in dev:
            reason = 'dev_task'
        elif not patch.strip():
            reason = 'empty_patch'
        elif any(PROTECTED.search(f) for f in patch_files(patch)):
            reason = 'protected_path'
        elif any(SCRATCH.search(f) for f in new_files(patch)):
            reason = 'scratch_file'
        elif r.tool_calls is None or r.tool_calls > a.max_calls or r.tool_calls < 0:
            reason = 'tool_cap'
        elif not calls:
            reason = 'no_capture'
        elif not all(c.get('prompt_parity') and c.get('completion_parity') for c in calls):
            reason = 'parity_fail'
        if reason and r.resolved:
            rejects[reason] += 1
        rows.append(dict(arm=r.arm, rep=r.rep, task=r.task, resolved=bool(r.resolved), clean=reason is None,
                         reject=reason, tool_calls=r.tool_calls,
                         comp_tokens=sum(len(c.get('completion_ids') or []) for c in calls)))
    df = pd.DataFrame(rows)
    df = df[~df.task.isin(dev)]
    per = df.groupby('task').agg(n=('resolved', 'size'), passes=('resolved', 'sum'))
    clean_pass = df[df.resolved & df.clean]
    gold_tasks = sorted(t for t, p in per.passes.items() if 1 <= p <= a.k - 1 and t in set(clean_pass.task))
    full = sorted(t for t, p in per.passes.items() if p >= a.k and t in set(clean_pass.task))
    rng = random.Random(a.seed)
    replay = sorted(rng.sample(full, round(len(full) * a.replay))) if full else []
    keep = gold_tasks + replay

    out, stats = [], collections.Counter()
    picked = []
    for t in keep:
        cand = clean_pass[clean_pass.task == t].sort_values(['tool_calls', 'comp_tokens'])
        best = cand.iloc[0]
        calls = load_calls(src / 'calls' / f'{best.arm}_r{best.rep}__{t}.jsonl')
        try:
            seqs, st = assemble(calls, eos_ids)
        except ValueError:
            stats['assemble_fail'] += 1
            continue
        stats.update(st)
        for s in seqs:
            s.update(task=t, arm=best.arm, rep=int(best.rep), tool_calls=int(best.tool_calls),
                     n_tokens=len(s['input_ids']), n_trained=int(sum(s['loss_mask'])),
                     bucket='goldilocks' if t in gold_tasks else 'replay')
            out.append(s)
        picked.append(dict(task=t, arm=best.arm, rep=int(best.rep), tool_calls=int(best.tool_calls),
                           passes=int(per.loc[t, 'passes']), n=int(per.loc[t, 'n']), seqs=len(seqs)))
    with open(dest / 'train.jsonl', 'w') as f:
        for s in out:
            f.write(json.dumps(s) + '\n')
    report = {
        'rollouts': len(df), 'train_tasks_seen': int(per.shape[0]),
        'pass_histogram': {int(k): int(v) for k, v in per.passes.value_counts().sort_index().items()},
        'clean_passing_rollouts': int(len(clean_pass)), 'rejected_passing_rollouts': dict(rejects),
        'goldilocks_tasks': len(gold_tasks), 'replay_tasks': len(replay), 'kept_tasks': len(picked),
        'sequences': len(out), 'tokens_total': int(sum(s['n_tokens'] for s in out)),
        'tokens_trained': int(sum(s['n_trained'] for s in out)),
        'max_seq_tokens': int(max((s['n_tokens'] for s in out), default=0)),
        'median_tool_calls_selected': float(pd.Series([p['tool_calls'] for p in picked]).median()) if picked else None,
        'assembly': dict(stats), 'picked': picked}
    (dest / 'report.json').write_text(json.dumps(report, indent=1))
    import shutil
    wd = dest / 'wheels'
    wd.mkdir(exist_ok=True)
    for w in sorted((ROOT / 'data' / 'extra_wheels').glob('*.whl')):   # peft + accelerate (not in official wheelhouse)
        shutil.copy(w, wd / w.name)
    assert any(wd.glob('peft-*.whl')) and any(wd.glob('accelerate-*.whl')), 'peft/accelerate wheels missing'
    print(json.dumps({k: v for k, v in report.items() if k != 'picked'}, indent=1))
    assert not (set(p['task'] for p in picked) & dev), 'dev task leaked into training data'


if __name__ == '__main__':
    main()
