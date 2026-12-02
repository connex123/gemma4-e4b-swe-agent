"""gate_metrics.py <out_dir> [<out_dir> ...] : per-arm edit-loop rate and reviewer conversion from analysis.csv + traces."""
import collections, json, sys
from pathlib import Path
import pandas as pd
for base in map(Path, sys.argv[1:]):
    a = pd.read_csv(base / 'analysis.csv')
    for arm, d in a.groupby('arm'):
        loops = loop_res = 0
        for _, r in d.iterrows():
            try:
                st = json.load(open(base / f'{arm}_r{r.rep}' / 'traces' / f'trace_{r.task}.json'))['steps']
            except Exception:
                continue
            c = collections.Counter()
            for s in st:
                for tc in (s.get('tool_calls') or []):
                    obs = str(s.get('observation'))
                    if tc['function_name'] == 'edit_file' and ('not found' in obs or 'occurs' in obs):
                        c[json.dumps(tc['arguments'], sort_keys=True)] += 1
            if c and max(c.values()) >= 2:
                loops += 1; loop_res += int(r.resolved)
        g = d[d.gate_runs > 0]
        nf = g[g.gate_first == 'NEEDS_FIX']
        conv = nf[nf.gate_last == 'CLEAN']
        print(f'{base.parent.name}/{arm}: n={len(d)} edit_loop={loops}/{len(d)} ({loops/len(d):.1%}, resolved {loop_res}) '
              f'gate_cov={len(g)}/{len(d)} ({len(g)/len(d):.0%}) needs_fix={len(nf)} ->clean {len(conv)} '
              f'({(len(conv)/len(nf) if len(nf) else 0):.0%}) ->resolved {int(nf.resolved.sum())}; '
              f'clean_first={int((g.gate_first=="CLEAN").sum())} resolved {int(g[g.gate_first=="CLEAN"].resolved.sum())}')
