"""analyze.py <out_dir> : per-arm metrics + failure-mode breakdown from runs.csv, traces, patches, test logs."""
import collections
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1])
TASKS = {json.loads(l)['instance_id']: json.loads(l) for l in open(ROOT / 'recon/tasks.jsonl')}


def files_of(patch):
    return set(re.findall(r'^\+\+\+ b/(\S+)', patch or '', re.M)) | set(re.findall(r'^diff --git a/\S+ b/(\S+)', patch or '', re.M))


def trace_info(path):
    info = dict(n_calls=0, first_edit=None, submitted=False, edit_fail=0, cmd_err=0, budget_exceeded=False,
                skill_calls=0, skill_err=0, tool_err_other=0, unknown_tool=0, completion_tokens=0, tools=collections.Counter(),
                llm_s=0.0, tool_s=0.0, verdicts=[], gate_flags=collections.Counter())
    if not path.exists():
        info['missing'] = True
        return info
    d = json.loads(path.read_text())
    steps = d.get('steps', [])
    last_obs_ts = None
    first_ts = None
    for st in steps:
        tcs = st.get('tool_calls') or []
        obs0 = st.get('observation')
        call_ts = next(((tc.get('extra') or {}).get('timestamp') for tc in tcs if (tc.get('extra') or {}).get('timestamp')), None)
        obs_ts = (obs0.get('extra') or {}).get('timestamp') if obs0 else None
        st_ts = (st.get('extra') or {}).get('timestamp')
        if first_ts is None:
            first_ts = st_ts or call_ts
        try:
            if call_ts is not None:
                prev = last_obs_ts if last_obs_ts is not None else first_ts
                if prev is not None and float(call_ts) >= float(prev):
                    info['llm_s'] += float(call_ts) - float(prev)
                if obs_ts is not None and float(obs_ts) >= float(call_ts):
                    info['tool_s'] += float(obs_ts) - float(call_ts)
            if obs_ts is not None:
                last_obs_ts = obs_ts
        except (TypeError, ValueError):
            pass
        for tc in st.get('tool_calls') or []:
            name = tc.get('function_name')
            info['tools'][name] += 1
            if name not in ('get_status', 'submit_patch'):
                info['n_calls'] += 1
            if name in ('edit_file', 'write_file') and info['first_edit'] is None:
                info['first_edit'] = info['n_calls']
            if name == 'submit_patch':
                info['submitted'] = True
            if name in ('run_skill_script', 'load_skill', 'load_skill_resource', 'list_skills'):
                info['skill_calls'] += 1
        m = st.get('metrics') or {}
        info['completion_tokens'] += int(m.get('completion_tokens', 0) or 0)
        obs = st.get('observation')
        if obs:
            c = obs.get('content')
            c = c if isinstance(c, str) else json.dumps(c)
            if 'VERDICT:' in c and 'SOURCE FILES:' in c:
                cc = c.replace('\\n', '\n')
                m = re.search(r'VERDICT: (CLEAN|NEEDS_FIX)', cc)
                if m:
                    info['verdicts'].append(m.group(1))
                    if m.group(1) == 'NEEDS_FIX':
                        for lab in ('PROTECTED FILES CHANGED', 'SYNTAX ERRORS', 'IMPORT ERRORS', 'UNDEFINED NAMES', 'OVERSIZED DIFF'):
                            mm = re.search(lab + r': (.*)', cc)
                            if mm and mm.group(1).strip() not in ('-', ''):
                                info['gate_flags'][lab] += 1
                        if re.search(r'SOURCE FILES: -\s*$', cc, re.M):
                            info['gate_flags']['NOTHING EDITED'] += 1
            tname = (obs.get('extra') or {}).get('tool_name', '')
            if 'BudgetExceeded' in c:
                info['budget_exceeded'] = True
            if 'FileEditError' in c:
                info['edit_fail'] += 1
            elif 'CommandError' in c:
                info['cmd_err'] += 1
            elif tname in ('run_skill_script',) and ('Traceback' in c or '"status": "error"' in c):
                info['skill_err'] += 1
            elif 'not found' in c.lower() and 'tool' in c.lower():
                info['unknown_tool'] += 1
            elif '"status": "error"' in c or "'status': 'error'" in c:
                info['tool_err_other'] += 1
    return info


def classify(row, tinfo, patch, testlog, budget_calls, budget_s):
    if row.resolved:
        return 'resolved'
    if row.error.startswith('EXC'):
        return 'harness_exception'
    if 'apply' in row.error.lower():
        return 'patch_apply_fail'
    gold = files_of(TASKS[row.task]['patch'])
    mine = files_of(patch)
    if not patch.strip():
        if tinfo['budget_exceeded'] or (row.tool_calls or 0) >= budget_calls:
            return 'empty:tool_cap'
        if row.agent_seconds >= budget_s - 10 or row.seconds >= budget_s:
            return 'empty:timeout'
        return 'empty:gave_up'
    tl = re.sub(r'ImportError: cannot import name .*', '', testlog)       # test wants an API the patch never added
    if re.search(r'SyntaxError|IndentationError|ModuleNotFoundError|NameError', tl) or (
            'ImportError while' in tl and 'cannot import name' not in testlog):
        return 'broken_code'
    if not (mine & gold):
        return 'localization_miss'
    if gold - mine:
        return 'partial_files'
    return 'wrong_fix'


def main():
    df = pd.read_csv(OUT / 'runs.csv').fillna({'error': '', 'infra': ''}) if 'infra' in pd.read_csv(OUT / 'runs.csv', nrows=0).columns else pd.read_csv(OUT / 'runs.csv').fillna({'error': ''})
    recs = []
    for r in df.itertuples():
        ad = OUT / f'{r.arm}_r{r.rep}'
        budget_calls, budget_s = 28, 7.5 * 60
        patch = (ad / 'patches' / f'{r.task}.patch').read_text() if (ad / 'patches' / f'{r.task}.patch').exists() else ''
        testlog = (ad / 'test_outputs' / f'{r.task}.log').read_text() if (ad / 'test_outputs' / f'{r.task}.log').exists() else ''
        ti = trace_info(ad / 'traces' / f'trace_{r.task}.json')
        mode = classify(r, ti, patch, testlog, budget_calls, budget_s)
        recs.append(dict(arm=r.arm, rep=r.rep, task=r.task, resolved=r.resolved, mode=mode, tool_calls=r.tool_calls,
                         seconds=r.seconds, empty=int(not patch.strip()), submitted=ti['submitted'],
                         first_edit=ti['first_edit'], edit_fail=ti['edit_fail'], cmd_err=ti['cmd_err'],
                         skill_calls=ti['skill_calls'], skill_err=ti['skill_err'], tool_err_other=ti['tool_err_other'],
                         unknown_tool=ti['unknown_tool'], completion_tokens=ti['completion_tokens'],
                         timeout=int(mode == 'empty:timeout' or r.seconds >= budget_s), capped=int(ti['budget_exceeded']),
                         llm_s=round(ti['llm_s'], 1), tool_s=round(ti['tool_s'], 1),
                         gate_runs=len(ti['verdicts']), gate_first=(ti['verdicts'][0] if ti['verdicts'] else ''),
                         gate_last=(ti['verdicts'][-1] if ti['verdicts'] else ''),
                         gate_flags=';'.join(sorted(ti['gate_flags'])),
                         infra=(getattr(r, 'infra', '') if isinstance(getattr(r, 'infra', ''), str) else '')))
    a = pd.DataFrame(recs)
    a.to_csv(OUT / 'analysis.csv', index=False)
    g = a.groupby('arm')
    summ = pd.DataFrame({
        'n': g.size(), 'solved': g.resolved.sum(), 'pass_rate': g.resolved.mean().round(3),
        'empty_patch_rate': g.empty.mean().round(3), 'timeout_rate': g.timeout.mean().round(3),
        'tool_cap_rate': g.capped.mean().round(3), 'submit_rate': g.submitted.mean().round(3),
        'med_tool_calls': g.tool_calls.median(), 'med_seconds': g.seconds.median().round(0),
        'p90_seconds': g.seconds.quantile(0.9).round(0), 'med_first_edit': g.first_edit.median(),
        'edit_fail_per_task': g.edit_fail.mean().round(2), 'skill_calls_per_task': g.skill_calls.mean().round(2),
        'skill_err_per_task': g.skill_err.mean().round(2), 'med_completion_tok': g.completion_tokens.median(),
        'mean_llm_s': g.llm_s.mean().round(0), 'mean_tool_s': g.tool_s.mean().round(0)})
    a['broken'] = (a['mode'] == 'broken_code').astype(int)
    a['wrong_file'] = (a['mode'] == 'localization_miss').astype(int)
    summ['broken_code_rate'] = g.broken.mean().round(3)
    summ['wrong_file_rate'] = g.wrong_file.mean().round(3)
    summ['infra_tainted'] = g.infra.apply(lambda x: int((x.astype(str) != '').sum()))
    print(summ.to_string())
    print()
    rv = a[a.gate_runs > 0]
    if len(rv):
        print('REVIEWER: runs reaching gate per arm:', rv.groupby('arm').size().to_dict())
        trig = rv[rv.gate_first == 'NEEDS_FIX']
        print('  first verdict NEEDS_FIX:', trig.groupby('arm').size().to_dict(),
              '| converted to CLEAN:', trig[trig.gate_last == 'CLEAN'].groupby('arm').size().to_dict(),
              '| triggered & resolved:', trig[trig.resolved].groupby('arm').size().to_dict())
        print('  first verdict CLEAN:', rv[rv.gate_first == 'CLEAN'].groupby('arm').size().to_dict(),
              '| clean & resolved:', rv[(rv.gate_first == 'CLEAN') & rv.resolved].groupby('arm').size().to_dict())
        print('  NEEDS_FIX reasons:', collections.Counter(f for x in trig.gate_flags for f in str(x).split(';') if f))
    reps = a.groupby(['arm', 'rep']).resolved.sum().unstack()
    print('\nsolved per repeat:\n' + reps.to_string())
    print('mean solved per repeat:', reps.mean(axis=1).round(2).to_dict())
    print()
    print(pd.crosstab(a.arm, a['mode']).to_string())
    print()
    piv = a.pivot_table(index='task', columns='arm', values='resolved', aggfunc='max').fillna(0).astype(int)
    arms = list(piv.columns)
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            x, y = arms[i], arms[j]
            print(f'{x} vs {y}: only {x} {int(((piv[x]==1)&(piv[y]==0)).sum())}, only {y} {int(((piv[y]==1)&(piv[x]==0)).sum())}, both {int(((piv[x]==1)&(piv[y]==1)).sum())}')
    print('\nsolved by any arm:', int((piv.max(axis=1) == 1).sum()), '/', len(piv))
    # time projection for scorer (sequential): mean agent+verify seconds * 116 tasks
    for arm, grp in g:
        print(f'{arm}: 116-task serial projection: wall-based {grp.seconds.mean() * 116 / 3600:.1f} h (inflated by 8-way contention); '
              f'llm+tool-based {(grp.llm_s.mean() + grp.tool_s.mean()) * 116 / 3600:.1f} h + setup/verify overhead')


if __name__ == '__main__':
    main()
