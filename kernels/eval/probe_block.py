# ---------------- first-turn tool-call probe (Run 3) ----------------
PROBE_DIR = ARMS_DIR / 'probe'
PROBE_NUDGE = ('You act only through tool calls. Never type a tool call into your reply text; '
               'plain reply text is only for the final one-word answer.\n\n')


def _probe_compile(folder):
    from adk_submission import compile_submission
    from adk_submission.registry import ToolRegistry

    def mk(n):
        def f(**kw):
            return {'status': 'ok'}
        f.__name__ = n
        f.__doc__ = n
        return f
    tr = ToolRegistry()
    for t in ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch']:
        tr.register(t, mk(t))
    root = compile_submission(submission_dir=folder, tool_registry=tr, model_registry=models, limits=limits,
                              generation_constraints=gen)
    return {a.name: a for a in (getattr(root, 'sub_agents', None) or [root])}


def _classify(txt):
    if '<|tool_call>' in txt or re.search(r'\bcall:\s*\w+\s*[({]', txt) or re.search(r'\b(run_skill_script|submit_patch|run_command|read_file|edit_file)\s*\(', txt):
        return 'text_call'
    return 'text'


async def _first_turn(agent, state, parts):
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types as gt
    agent.parent_agent = None
    ss = InMemorySessionService()
    runner = Runner(app_name='probe', agent=agent, session_service=ss)
    sess = await ss.create_session(app_name='probe', user_id='u', state=state)
    msg = gt.Content(role='user', parts=[gt.Part(text=p) for p in parts])
    agen = runner.run_async(user_id='u', session_id=sess.id, new_message=msg)
    try:
        async for ev in agen:
            if ev.author != agent.name or not ev.content or not ev.content.parts:
                continue
            fcs = ev.get_function_calls()
            if fcs:
                return 'parsed:' + fcs[0].name
            txt = ''.join(p.text or '' for p in ev.content.parts if not p.thought)
            if txt.strip():
                return _classify(txt)
    except Exception as e:  # noqa: BLE001
        return 'error:' + type(e).__name__
    finally:
        await agen.aclose()
    return 'none'


async def run_probe(arms):
    cases = json.loads((PROBE_DIR / 'cases.json').read_text())
    sem = asyncio.Semaphore(16)
    res = {}

    async def one(key, folder, agent_name, state, parts):
        async with sem:
            ag = _probe_compile(folder)[agent_name]
            out = await _first_turn(ag, state, parts)
        res.setdefault(key, []).append(out)

    def variant_dir(arm, tag, text):
        d = Path(tempfile.mkdtemp(prefix=f'probe_{tag}_'))
        shutil.copytree(ARMS_DIR / arm, d / arm)
        (d / arm / 'prompts' / 'rescue.md').write_text(text)
        return d / arm

    cur = (ARMS_DIR / arms[0] / 'prompts' / 'rescue.md').read_text()
    variants = {'v0_run2': (PROBE_DIR / 'rescue_v0.md').read_text(), 'v1_new': cur, 'v2_new_nudge': PROBE_NUDGE + cur}
    vdirs = {k: variant_dir(arms[0], k, v) for k, v in variants.items()}
    coros = []
    for c in cases['reviewer']:
        st = {'problem_description': TASKS[c['task']].problem_statement}
        parts = ['For context:', f"[coder] said: {c['coder_final']}"]
        for k, d in vdirs.items():
            coros.append(one(f'reviewer:{k}', d, 'reviewer', st, parts))
    brief = 'TARGET FILES:\n- none found\nPLAN:\n- locate the code yourself'
    for tid, prompt in cases['task_prompts'].items():
        st = {'problem_description': TASKS[tid].problem_statement}
        for arm in arms:
            names = list(_probe_compile(ARMS_DIR / arm))
            coros.append(one(f'{arm}:{names[0]}', ARMS_DIR / arm, names[0], st, [prompt]))
            if 'localizer' in names:
                coros.append(one(f'{arm}:coder', ARMS_DIR / arm, 'coder', dict(st, localizer_brief=brief),
                                 ['For context:', f'[localizer] said: {brief}']))
    t0 = time.time()
    await asyncio.gather(*coros)
    summ = {}
    for k, v in sorted(res.items()):
        n = len(v)
        summ[k] = {'n': n, 'parsed': sum(x.startswith('parsed') for x in v), 'text_call': v.count('text_call'),
                   'text': v.count('text'), 'other': sum(x.startswith(('error', 'none')) for x in v),
                   'first_tools': dict(collections.Counter(x for x in v if x.startswith('parsed')))}
        log(f'PROBE {k}: parsed {summ[k]["parsed"]}/{n} text_call {summ[k]["text_call"]} text {summ[k]["text"]} other {summ[k]["other"]} {summ[k]["first_tools"]}')
    rate = {k: summ[f'reviewer:{k}']['parsed'] / max(1, summ[f'reviewer:{k}']['n']) for k in variants}
    pick = 'v2_new_nudge' if rate['v2_new_nudge'] > rate['v1_new'] + 0.05 else 'v1_new'
    if pick != 'v1_new':
        for arm in arms:
            (ARMS_DIR / arm / 'prompts' / 'rescue.md').write_text(variants[pick])
    log(f'PROBE reviewer parsed-rate {rate} -> using {pick} ({round(time.time() - t0)}s)')
    json.dump({'summary': summ, 'rate': rate, 'pick': pick}, open(OUT / 'probe.json', 'w'), indent=1)
    return pick


if JOBS.get('probe'):
    try:
        asyncio.run(run_probe(JOBS['jobs'][0]['arms']))
    except Exception as e:  # noqa: BLE001
        log('PROBE failed (continuing with v1 prompts):', repr(e))
