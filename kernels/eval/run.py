# General eval / on-policy rollout kernel. JOBS spec drives arms x splits x reps; optional token-exact call capture.
# Scorer-like sandbox = Kirchner 127/129 setup, made concurrency-safe (ContextVar task id + build lock).
import asyncio, base64, collections, contextvars, glob, io, json, logging, os, re, shutil, subprocess, sys, tarfile, tempfile, threading, time, tomllib, zipfile
from pathlib import Path

T0 = time.time()
ARMS_B64 = '__ARMS_B64__'
JOBS = json.loads(r'''__JOBS_JSON__''')
CONCURRENCY = int(os.environ.get('P1_CONCURRENCY', '8'))
AB_DEADLINE_MIN = 105     # stop launching A/B tasks after this many minutes
C_DEADLINE_MIN = 165      # stop launching C tasks after this
OUT = Path('/kaggle/working/out'); OUT.mkdir(parents=True, exist_ok=True)
ENV = Path('/tmp/kenv'); ENV.mkdir(parents=True, exist_ok=True)


def log(*a, sep=' '):
    print(f'[{(time.time() - T0) / 60:6.1f}m]', sep.join(str(x) for x in a), flush=True)


for k, v in {'TRANSFORMERS_NO_TF': '1', 'TRANSFORMERS_NO_FLAX': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_NO_USAGE_STATS': '1',
             'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'VLLM_ENGINE_READY_TIMEOUT_S': '1200',
             'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1', 'NCCL_DEBUG': 'WARN', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
             'LITELLM_TELEMETRY': 'False', 'LITELLM_LOG': 'WARNING', 'OPENAI_API_KEY': 'EMPTY', 'LOCAL_API_KEY': 'EMPTY',
             'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'OTEL_SDK_DISABLED': 'true', 'OTEL_PYTHON_DISABLED': 'true'}.items():
    os.environ.setdefault(k, v)

# ---------------- unpack arms + splits ----------------
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(ARMS_B64)), mode='r:gz') as t:
    t.extractall('/kaggle/working/arms', filter='data')
ARMS_DIR = Path('/kaggle/working/arms')
SPLITS = json.loads((ARMS_DIR / 'splits.json').read_text())


def split_ids(sp):
    return [t for k in ([sp] if isinstance(sp, str) else sp) for t in SPLITS[k]]
log('arms:', sorted(p.name for p in ARMS_DIR.iterdir() if p.is_dir()))

# ---------------- install harness ----------------
COMP = Path(glob.glob('/kaggle/input/**/tasks.jsonl', recursive=True)[0]).parent
WHEELHOUSE = Path(glob.glob('/kaggle/input/**/adk_submission-*.whl', recursive=True)[0]).parent
EXTRA = Path(glob.glob('/kaggle/input/**/inline_snapshot-*.whl', recursive=True)[0]).parent
PYDS = Path(glob.glob('/kaggle/input/**/cpython-3.13-linux.tgz.bin', recursive=True)[0]).parent
MODEL_NAME = 'gemma-4-e4b-it-qat-w4a16-ct'
MODEL_PATH = Path(glob.glob(f'/kaggle/input/**/{MODEL_NAME}/**/config.json', recursive=True)[0]).parent
log(COMP, WHEELHOUSE, EXTRA, PYDS, MODEL_PATH, sep='\n')
for pth in glob.glob('/usr/local/lib/python*/*-packages/*cutlass*.pth'):
    os.unlink(pth)
tmpw = Path('/tmp/wheelhouse'); tmpw.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmpw / name).exists():
        os.symlink(w, tmpw / name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *map(str, tmpw.glob('*.whl'))], check=True)
log('harness installed')

import litellm, torch
import pandas as pd
from adk_submission import VllmConfig, VllmServer, discover_adapters, validate_directory
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from packaging.requirements import Requirement
from packaging.version import Version
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
from swegemma.sandbox.subprocess import SubprocessManager
import swegemma.harness.verification as verification
import swegemma.harness.agent_runner as agent_runner
import yaml

litellm.drop_params = True

# ---------------- token-exact capture (levers/rft/capture.py) ----------------
import copy, urllib.request
from pathlib import Path

CAPTURE_TASK = contextvars.ContextVar('CAPTURE_TASK', default=None)   # (arm, rep, task_id)
CAPTURE_DIR = Path('/kaggle/working/out/calls')
_CAP_LOCK = threading.Lock()
CAPTURE_STATS = {'calls': 0, 'prompt_parity_ok': 0, 'completion_parity_ok': 0, 'errors': 0}


def _post(url, body, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _jsonable(x):
    try:
        return json.loads(json.dumps(x, default=lambda o: getattr(o, 'model_dump', lambda: str(o))()))
    except Exception:
        return str(x)


def install_capture(base_url='http://127.0.0.1:8000', served_model=None):
    from google.adk.models import lite_llm
    orig = lite_llm.LiteLLMClient.acompletion
    if getattr(orig, '_rft_capture', False):
        return
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

    async def wrapped(self, model, messages, tools, **kwargs):
        key = CAPTURE_TASK.get()
        if key is None:
            return await orig(self, model, messages, tools, **kwargs)
        kwargs = dict(kwargs)
        extra = dict(kwargs.get('extra_body') or {})
        extra['return_tokens_as_token_ids'] = True
        kwargs['extra_body'] = extra
        kwargs['logprobs'] = True
        kwargs['top_logprobs'] = 0
        msgs_snapshot = copy.deepcopy(_jsonable(messages))
        tools_snapshot = _jsonable(tools)
        t0 = time.time()
        resp = await orig(self, model, messages, tools, **kwargs)
        rec = {'arm': key[0], 'rep': key[1], 'task': key[2], 't': round(t0, 3), 'latency': round(time.time() - t0, 3),
               'model': model, 'messages': msgs_snapshot, 'tools': tools_snapshot,
               'extra_body': _jsonable(extra), 'request_kwargs': {k: _jsonable(v) for k, v in kwargs.items()
                                                                  if k not in ('extra_body', 'api_key', 'api_base')}}
        try:
            ch = resp.choices[0]
            msg = ch.message
            rec['finish_reason'] = ch.finish_reason
            rec['response'] = {'content': getattr(msg, 'content', None),
                               'reasoning_content': getattr(msg, 'reasoning_content', None),
                               'tool_calls': _jsonable(getattr(msg, 'tool_calls', None))}
            usage = getattr(resp, 'usage', None)
            rec['usage'] = {'prompt_tokens': getattr(usage, 'prompt_tokens', None),
                            'completion_tokens': getattr(usage, 'completion_tokens', None)}
            lp = getattr(ch, 'logprobs', None)
            content = (lp.get('content') if isinstance(lp, dict) else getattr(lp, 'content', None)) or []
            ids = []
            for tok in content:
                t = tok.get('token') if isinstance(tok, dict) else getattr(tok, 'token', None)
                if isinstance(t, str) and t.startswith('token_id:'):
                    ids.append(int(t.split(':', 1)[1]))
            rec['completion_ids'] = ids
            rec['completion_parity'] = bool(ids) and len(ids) == rec['usage']['completion_tokens']
            # identical request -> vLLM /tokenize (same chat template + tools + chat_template_kwargs)
            tk_body = {'model': served_model or model.split('/', 1)[-1], 'messages': msgs_snapshot,
                       'add_generation_prompt': True}
            if tools_snapshot:
                tk_body['tools'] = tools_snapshot
            if 'chat_template_kwargs' in extra:
                tk_body['chat_template_kwargs'] = extra['chat_template_kwargs']
            try:
                tk = await asyncio.to_thread(_post, f'{base_url}/tokenize', tk_body)
                rec['prompt_ids'] = tk.get('tokens')
                rec['prompt_parity'] = rec['prompt_ids'] is not None and len(rec['prompt_ids']) == rec['usage']['prompt_tokens']
            except Exception as te:
                rec['prompt_ids'] = None
                rec['prompt_parity'] = False
                rec['tokenize_error'] = repr(te)[:300]
        except Exception as e:
            rec['capture_error'] = repr(e)[:300]
        with _CAP_LOCK:
            CAPTURE_STATS['calls'] += 1
            CAPTURE_STATS['prompt_parity_ok'] += int(bool(rec.get('prompt_parity')))
            CAPTURE_STATS['completion_parity_ok'] += int(bool(rec.get('completion_parity')))
            CAPTURE_STATS['errors'] += int('capture_error' in rec or 'tokenize_error' in rec)
            fn = CAPTURE_DIR / f'{key[0]}_r{key[1]}__{key[2]}.jsonl'
            with open(fn, 'a') as f:
                f.write(json.dumps(rec, default=str) + '\n')
        return resp

    wrapped._rft_capture = True
    lite_llm.LiteLLMClient.acompletion = wrapped

logging.getLogger().setLevel(logging.ERROR)
NGPU = torch.cuda.device_count()
log('GPUs:', NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)], 'CPUs:', os.cpu_count())
TP = 4 if NGPU >= 4 else (2 if NGPU >= 2 else 1)

server = VllmServer(VllmConfig(
    model=str(MODEL_PATH), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
    max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
    enable_lora=False, max_loras=1, max_lora_rank=128, scheduler_reserve_full_isl=False,
    tensor_parallel_size=TP, startup_timeout=60 * 20))
server.start()
models = server.create_model_registry(aliases=[MODEL_NAME], model_prefix='openai/', api_key='EMPTY')
log('vLLM ready, tp =', TP)

# ---------------- stall hardening: per-call timeout, watchdog, restart ----------------
import urllib.request as _ur
LLM_TIMEOUT_S = int(os.environ.get('LLM_TIMEOUT_S', '300'))
STALL_S = int(os.environ.get('STALL_S', '240'))
RUN_KEY = contextvars.ContextVar('RUN_KEY', default=None)        # (arm, rep, task)
HLOCK = threading.Lock()
SERVER_OK = threading.Event(); SERVER_OK.set()
HEALTH = {'last_ok': time.time(), 'epoch': 0, 'restarts': 0, 'llm_timeouts': 0, 'llm_errors': 0, 'events': []}
INFLIGHT = {}                                  # RUN_KEY -> start time
RUN_FLAGS = {}                                 # RUN_KEY -> set of infra flags


def flag_run(key, f):
    if key is not None:
        with HLOCK:
            RUN_FLAGS.setdefault(key, set()).add(f)


def install_llm_timeout():
    from google.adk.models import lite_llm
    orig = lite_llm.LiteLLMClient.acompletion
    if getattr(orig, '_llm_timeout', False):
        return

    async def wrapped(self, model, messages, tools, **kwargs):
        key = RUN_KEY.get()
        try:
            r = await asyncio.wait_for(orig(self, model, messages, tools, **kwargs), LLM_TIMEOUT_S)
        except asyncio.TimeoutError:
            with HLOCK:
                HEALTH['llm_timeouts'] += 1
            flag_run(key, 'llm_timeout')
            log('LLM call timeout', key)
            raise
        except Exception:
            with HLOCK:
                HEALTH['llm_errors'] += 1
            flag_run(key, 'llm_error')
            raise
        HEALTH['last_ok'] = time.time()
        return r
    wrapped._llm_timeout = True
    lite_llm.LiteLLMClient.acompletion = wrapped


def _root():
    """server.base_url ends in /v1; health and metrics live at the server root."""
    b = server.base_url.rstrip('/')
    return b[:-3] if b.endswith('/v1') else b


def _get(url, timeout):
    with _ur.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode(errors='replace')


def probe_server():
    """(healthy, detail). /health plus a 1-token completion."""
    try:
        st, _ = _get(f'{_root()}/health', 10)
        if st != 200:
            return False, f'/health {st}'
        _, mj = _get(f'{_root()}/v1/models', 10)
        mid = (json.loads(mj).get('data') or [{}])[0].get('id', MODEL_NAME)    # served id (model path), not the alias
        body = {'model': mid, 'prompt': 'ok', 'max_tokens': 1, 'temperature': 0}
        req = _ur.Request(f'{_root()}/v1/completions', data=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        t = time.time()
        with _ur.urlopen(req, timeout=90) as r:
            r.read()
        return True, f'probe {time.time() - t:.1f}s'
    except Exception as e:
        return False, repr(e)[:200]


def vllm_metrics():
    try:
        _, m = _get(f'{_root()}/metrics', 10)
        keep = [l for l in m.splitlines() if l.startswith(('vllm:num_requests_running', 'vllm:num_requests_waiting',
                                                            'vllm:gpu_cache_usage_perc', 'vllm:kv_cache_usage_perc',
                                                            'vllm:num_preemptions'))]
        return ' | '.join(keep)[:600]
    except Exception as e:
        return 'metrics unavailable ' + repr(e)[:100]


def save_vllm_log(tag):
    try:
        shutil.copy(server.log_path, OUT / f'vllm_{tag}.log')
    except Exception as e:
        log('vllm log copy failed', e)


def gpu_used_mb():
    try:
        o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=20).stdout
        return [int(x) for x in o.split()]
    except Exception:
        return []


def restart_server(reason):
    SERVER_OK.clear()
    with HLOCK:
        HEALTH['epoch'] += 1
        HEALTH['restarts'] += 1
        now = time.time()
        HEALTH['events'].append({'t_min': round((now - T0) / 60, 1), 'reason': reason, 'epoch': HEALTH['epoch']})
        for k in list(INFLIGHT):        # every run alive across a restart is infra-tainted
            RUN_FLAGS.setdefault(k, set()).add('restart')
    log('RESTARTING vLLM:', reason)
    save_vllm_log(f'epoch{HEALTH["epoch"] - 1}')
    try:
        server.stop(timeout=30)
    except Exception as e:
        log('server.stop error', e)
    me = os.getpid()
    for pid in subprocess.run(['pgrep', '-f', 'vllm'], capture_output=True, text=True).stdout.split():
        if int(pid) != me:
            subprocess.run(['kill', '-9', pid], capture_output=True)
    t = time.time()
    while time.time() - t < 180 and any(u > 1500 for u in gpu_used_mb()):
        time.sleep(5)
    log('GPU mem after stop:', gpu_used_mb())
    server.start()
    HEALTH['last_ok'] = time.time()
    SERVER_OK.set()
    log('vLLM back up after', round(time.time() - t), 's')


WD_STOP = threading.Event()


def watchdog():
    while not WD_STOP.wait(30):
        try:
            if not SERVER_OK.is_set() or not INFLIGHT:
                continue
            silent = time.time() - HEALTH['last_ok']
            if silent < STALL_S:
                continue
            ok, detail = probe_server()
            met = vllm_metrics()
            log(f'WATCHDOG: no LLM success for {silent:.0f}s with {len(INFLIGHT)} runs in flight; probe ok={ok} ({detail}); {met}')
            with HLOCK:
                HEALTH['events'].append({'t_min': round((time.time() - T0) / 60, 1), 'silent_s': round(silent),
                                         'probe_ok': ok, 'detail': detail, 'metrics': met})
                for k in list(INFLIGHT):
                    RUN_FLAGS.setdefault(k, set()).add('stall')
            if not ok:
                restart_server(f'stall {silent:.0f}s, probe failed: {detail}')
            else:
                HEALTH['last_ok'] = time.time()   # server answers: client-side stall; per-call timeout will release it
        except Exception as e:
            log('watchdog error', repr(e)[:200])


threading.Thread(target=watchdog, daemon=True).start()

# ---------------- scorer-like sandbox (Kirchner), concurrency-safe ----------------
def wheel_fits(wheel, tag):
    py, abi, plat = wheel.name[:-4].split('-')[-3:]
    if plat != 'any' and 'linux' not in plat:
        return False
    if abi == 'abi3':
        return int(py.split('.')[0][2:]) <= int(tag[2:])
    return any(t.startswith('py3') for t in py.split('.')) or tag in py.split('.')


def norm(name):
    return re.sub(r'[-_.]+', '_', name).lower()


WHEELS = {}
for w in [*(COMP / 'wheels').glob('*.whl'), *EXTRA.glob('*.whl'), *PYDS.glob('*.whl')]:
    name, ver = w.name.split('-')[:2]
    try:
        WHEELS.setdefault(norm(name), []).append((Version(ver), w))
    except Exception:
        pass
OWN = {'fastapi/fastapi': 'fastapi', 'Textualize/rich': 'rich', 'psf/requests': 'requests', 'encode/httpx': 'httpx'}
ONLY_FOR = {'pytest_httpbin': {'psf/requests'}, 'httpbin': {'psf/requests'}, 'flasgger': {'psf/requests'},
            'brotlicffi': {'psf/requests', 'encode/httpx'}, 'brotli': {'encode/httpx'}, 'zstandard': {'encode/httpx'}}
HOST_TAG = f'cp{sys.version_info.major}{sys.version_info.minor}'
PYTHONS = {HOST_TAG: Path(sys.executable)}
LOCK = threading.Lock()


def python_exe(tag):
    with LOCK:
        if tag not in PYTHONS:
            ver = f'{tag[2]}.{tag[3:]}'
            dest = ENV / f'py{tag}'
            if not (dest / 'python' / 'bin' / f'python{ver}').exists():
                with tarfile.open(PYDS / f'cpython-{ver}-linux.tgz.bin', 'r:gz') as t:
                    t.extractall(dest)
            PYTHONS[tag] = dest / 'python' / 'bin' / f'python{ver}'
        return PYTHONS[tag]


IMAGE_FOLDERS = {}


def image_folder(repo, tag):
    py = python_exe(tag)
    with LOCK:
        if (repo, tag) in IMAGE_FOLDERS:
            return IMAGE_FOLDERS[(repo, tag)]
        chosen = {}
        for name, options in WHEELS.items():
            options = [(v, w) for v, w in options if wheel_fits(w, tag)]
            if not options or name == OWN[repo] or (name in ONLY_FOR and repo not in ONLY_FOR[name]):
                continue
            from_comp = [(v, w) for v, w in options if w.parent == COMP / 'wheels']
            if name in ('pytest', 'pytest_timeout'):
                chosen[name] = next(w for v, w in options if str(v) in ('8.4.2', '2.1.0'))
            elif from_comp:
                chosen[name] = max(from_comp)[1]
            elif name != 'pygments':
                chosen[name] = max(options)[1]
        folder = ENV / f'image_{OWN[repo]}_{tag}'
        shutil.rmtree(folder, ignore_errors=True)
        subprocess.run([str(py), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--ignore-requires-python',
                        '--target', str(folder), *map(str, chosen.values())])
        for shim in ('imp.py', 'telnetlib.py'):
            shutil.copy(COMP / 'docker' / shim, folder / shim)
        IMAGE_FOLDERS[(repo, tag)] = (folder, chosen)
        return IMAGE_FOLDERS[(repo, tag)]


CALIBRATION = {
    'rich_3064': {'pygments': '2.15.1'}, 'rich_3130': {'pygments': '2.15.1'}, 'rich_3296': {'pygments': '2.16.1'},
    'rich_3469': {'pygments': '2.18.0'}, 'rich_3782': {'pygments': '2.19.2'}, 'rich_4070': {'pygments': '2.19.2'},
    'rich_4079': {'pygments': '2.20.0'},
    'requests_6589': {'werkzeug': '2.3.8', 'flask': '2.3.3'}, 'requests_6592': {'werkzeug': '2.3.8', 'flask': '2.3.3'},
    'requests_6629': {'werkzeug': '2.3.8', 'flask': '2.3.3'},
}
TASK_PYTHON = {'requests_6757': 'cp312', 'rich_3472': 'cp312'}
ASYNC_TESTS = {'fastapi_15745', 'fastapi_15763', 'fastapi_15785'}
NO_CERT_TIME = {'requests_6757'}
SHIMS = ENV / 'shims'
(SHIMS / 'swe_async_shim-0.1.dist-info').mkdir(parents=True, exist_ok=True)
(SHIMS / 'swe_async_shim-0.1.dist-info' / 'METADATA').write_text('Metadata-Version: 2.1\nName: swe-async-shim\nVersion: 0.1\n')
(SHIMS / 'swe_async_shim-0.1.dist-info' / 'entry_points.txt').write_text('[pytest11]\nswe_async_shim = swe_async_shim\n')
(SHIMS / 'swe_async_shim.py').write_text('''import asyncio, inspect
import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        asyncio.run(pyfuncitem.obj(**{a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}))
        return True
''')
(SHIMS / 'swe_no_cert_time.py').write_text('''import ssl
_new = ssl.SSLContext.__new__


def _new_no_time(cls, *args, **kwargs):
    ctx = _new(cls, *args, **kwargs)
    ctx.verify_flags |= 0x200000
    return ctx


ssl.SSLContext.__new__ = staticmethod(_new_no_time)
''')


def poetry_to_pep440(spec):
    spec = spec if isinstance(spec, str) else spec.get('version', '')
    m = re.fullmatch(r'\^(\d+)(\.\d+)?(\.\d+)?', spec.strip())
    return f'>={spec.strip()[1:]},<{int(m.group(1)) + 1}' if m else ('' if spec.strip() == '*' else spec)


def snapshot_versions(workspace, repo, tag, chosen):
    try:
        data = tomllib.loads(Path(workspace, 'pyproject.toml').read_text())
    except Exception:
        data = {}
    queue = list(data.get('project', {}).get('dependencies', []))
    queue += [n + poetry_to_pep440(s) for n, s in data.get('tool', {}).get('poetry', {}).get('dependencies', {}).items() if n != 'python']
    picks, seen = {}, set()
    while queue:
        try:
            req = Requirement(queue.pop(0))
        except Exception:
            continue
        key = norm(req.name)
        if key in seen or key == OWN.get(repo) or (req.marker and not req.marker.evaluate({'extra': ''})):
            continue
        seen.add(key)
        options = [(v, w) for v, w in WHEELS.get(key, []) if wheel_fits(w, tag) and req.specifier.contains(v, prereleases=True)
                   and not (key in ONLY_FOR and repo not in ONLY_FOR[key])]
        if options:
            best = max(options)[1]
            if best != chosen.get(key):
                picks[key] = best
            with zipfile.ZipFile(best) as z:
                meta = next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))
                queue += [l.split(':', 1)[1].strip() for l in z.read(meta).decode().splitlines() if l.startswith('Requires-Dist:')]
    return picks


CURRENT_TASK = contextvars.ContextVar('CURRENT_TASK', default=None)


def setup_sandbox(docker, sandbox_id, repo='', **kwargs):
    task = CURRENT_TASK.get()
    assert task is not None, 'CURRENT_TASK not set'
    tag = TASK_PYTHON.get(task, HOST_TAG)
    site = Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
    if tag != HOST_TAG:
        venv = site.parents[2]
        subprocess.run([str(python_exe(tag)), '-m', 'venv', '--clear', '--without-pip', str(venv)], check=True)
        site = next(venv.glob('lib/python3*/site-packages'))
    workspace = docker.exec(sandbox_id, 'pwd').stdout.strip()
    folder, chosen = image_folder(repo, tag)
    (site / '00_src.pth').write_text(f'{workspace}/src\n')
    (site / '01_image.pth').write_text(f'{folder}\n')
    (site / 'zz_workspace_paths.pth').write_text('\n'.join(str(p) for p in Path(workspace).iterdir()
                                                           if p.is_dir() and not p.name.startswith('.')) + '\n')
    if task in ASYNC_TESTS:
        (site / '02_async.pth').write_text(f'{SHIMS}\n')
    if task in NO_CERT_TIME:
        (site / '03_no_cert_time.pth').write_text(f'import sys; sys.path.insert(0, {str(SHIMS)!r}); import swe_no_cert_time\n')
    picks = snapshot_versions(workspace, repo, tag, chosen)
    for name, ver in CALIBRATION.get(task, {}).items():
        picks[name] = next(w for v, w in WHEELS[name] if str(v) == ver and wheel_fits(w, tag))
    if picks:
        subprocess.run([str(python_exe(tag)), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--upgrade',
                        '--ignore-requires-python', '--target', str(site), *map(str, picks.values())])


verification.install_test_dependencies = setup_sandbox
agent_runner.install_test_dependencies = setup_sandbox

# ---------------- evaluators ----------------
limits, gen = build_submission_limits()
TASKS = {t.instance_id: t for t in load_tasks(COMP / 'tasks.jsonl')}


def make_evaluator(arm, rep=0):
    folder = ARMS_DIR / arm
    validate_directory(folder, limits=limits)
    budget = yaml.safe_load((folder / 'eval_config.yaml').read_text())['evaluation']
    cfg = EvalConfig(
        tasks_path=COMP / 'tasks.jsonl', snapshots_dir=COMP / 'snapshots', results_dir=OUT / f'{arm}_r{rep}',
        submission_dir=folder, models=models, sandbox='subprocess',
        timeout_seconds=int(budget.get('timeout_seconds', 300)), verification_timeout_seconds=300,
        max_time_minutes=float(budget.get('max_time_minutes', 60)), max_tool_calls=int(budget.get('max_tool_calls', 100)),
        max_turns=budget.get('max_turns'), limits=limits, generation_constraints=gen,
        adapter_manifest=discover_adapters(str(folder), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS),
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
        graph_dir=str(COMP / 'graphs'), embeddings_dir=str(COMP / 'embeddings'), wheels_dir=COMP / 'wheels', display_mode='quiet')
    ev = Evaluator(cfg)
    ev.sandbox = ev.docker = SubprocessManager(timeout_seconds=int(budget.get('timeout_seconds', 300)), system_site_packages=False)
    ev._budget = budget
    return ev


ROWS = []
ROWS_LOCK = threading.Lock()
DISABLED_ARMS = set()


def save_rows():
    with ROWS_LOCK:
        pd.DataFrame(ROWS).to_csv(OUT / 'runs.csv', index=False)


async def run_one(sem, ev, arm, rep, tid, deadline_min):
    async with sem:
        if (time.time() - REP_T0[0]) / 60 > deadline_min:
            return
        if arm in DISABLED_ARMS:
            return
        await asyncio.to_thread(SERVER_OK.wait)
        CURRENT_TASK.set(tid)
        key = (arm, rep, tid)
        RUN_KEY.set(key)
        with HLOCK:
            RUN_FLAGS.pop(key, None)
            INFLIGHT[key] = time.time()
        start = time.time()
        try:
            res = await ev.evaluate_task(task=TASKS[tid])
            patch = res.agent_patch or ''
            row = dict(arm=arm, rep=rep, task=tid, repo=TASKS[tid].repo, resolved=bool(res.resolved),
                       tool_calls=res.tool_calls, seconds=round(time.time() - start, 1),
                       agent_seconds=round(getattr(res, 'duration_seconds', 0) or 0, 1),
                       patch_chars=len(patch), patch_files=len(re.findall(r'^diff --git', patch, re.M)),
                       test_exit=res.test_exit_code, error=(res.error or '')[:300])
            pdir = OUT / f'{arm}_r{rep}' / 'patches'; pdir.mkdir(parents=True, exist_ok=True)
            (pdir / f'{tid}.patch').write_text(patch)
            tdir = OUT / f'{arm}_r{rep}' / 'test_outputs'; tdir.mkdir(parents=True, exist_ok=True)
            (tdir / f'{tid}.log').write_text((res.test_output or '')[-20000:])
            trdir = OUT / f'{arm}_r{rep}' / 'traces'; trdir.mkdir(parents=True, exist_ok=True)
            if getattr(res, 'trace', None) is not None and not (trdir / f'trace_{tid}.json').exists():
                try:
                    res.trace.save(trdir / f'trace_{tid}.json')
                except Exception as te:
                    log('trace save failed', tid, te)
            row['llm_calls'] = getattr(res, 'total_llm_calls', None)
            if arm.startswith('R_'):      # sanity valve: the reviewer gate must actually run in a pipeline arm
                tp = trdir / f'trace_{tid}.json'
                row['gate_seen'] = int(tp.exists() and 'VERDICT:' in tp.read_text(errors='replace'))
                with ROWS_LOCK:
                    seen = [r.get('gate_seen', 0) for r in ROWS if r['arm'] == arm] + [row['gate_seen']]
                if len(seen) >= 8 and sum(seen) == 0:
                    DISABLED_ARMS.add(arm)
                    log(f'!!! {arm}: reviewer gate never ran in {len(seen)} runs -> disabling arm for the rest of this kernel')
        except Exception as e:
            row = dict(arm=arm, rep=rep, task=tid, repo=TASKS[tid].repo, resolved=False, tool_calls=-1,
                       seconds=round(time.time() - start, 1), agent_seconds=0, patch_chars=0, patch_files=0,
                       test_exit=-1, error=('EXC ' + repr(e))[:300])
        with HLOCK:
            INFLIGHT.pop(key, None)
            flags = sorted(RUN_FLAGS.get(key, ()))
        if row.get('llm_calls') == 0 and 'timeout' in row['error'].lower():
            flags.append('zero_llm_calls')
        row['infra'] = ','.join(flags)
        with ROWS_LOCK:
            ROWS[:] = [r for r in ROWS if (r['arm'], r['rep'], r['task']) != key]   # a retry replaces the old row
            ROWS.append(row)
        save_rows()
        done = sum(1 for r in ROWS if r['arm'] == arm and r['rep'] == rep)
        solved = sum(1 for r in ROWS if r['arm'] == arm and r['rep'] == rep and r['resolved'])
        log(f'{arm} r{rep} {tid}: resolved={row["resolved"]} calls={row["tool_calls"]} {row["seconds"]}s '
            f'patch={row["patch_chars"]} infra={row["infra"] or "-"} | {arm} {solved}/{done}')


async def run_arms(arms, tids, deadline_min, rep=0):
    sem = asyncio.Semaphore(CONCURRENCY)
    evs = {a: make_evaluator(a, rep) for a in arms}
    jobs = []
    for tid in tids:              # interleave arms per task so both see the same load
        for a in arms:
            jobs.append(run_one(sem, evs[a], a, rep, tid, deadline_min))
    await asyncio.gather(*jobs)


def summary():
    df = pd.DataFrame(ROWS)
    if df.empty:
        return df
    s = df.groupby('arm').agg(n=('resolved', 'size'), solved=('resolved', 'sum'),
                              empty_patch=('patch_chars', lambda x: int((x == 0).sum())),
                              med_calls=('tool_calls', 'median'), mean_s=('seconds', 'mean'),
                              p90_s=('seconds', lambda x: x.quantile(0.9)))
    return s


# ---------------- jobs ----------------
if JOBS.get('capture'):
    install_capture(served_model=MODEL_NAME)
    log('capture installed')
for repo in sorted({TASKS[t].repo for job in JOBS['jobs'] for t in split_ids(job['split'])}):
    image_folder(repo, HOST_TAG)
log('image folders ready')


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



REP_T0 = [time.time()]


async def run_job(job):
    tids = split_ids(job['split'])[:job.get('limit', 10**6)]
    sem = asyncio.Semaphore(CONCURRENCY)
    for rep in range(job.get('reps', 1)):
        r = rep + job.get('rep_offset', 0)
        if rep > 0 or HEALTH['restarts'] > 0:
            await asyncio.to_thread(restart_server, f'clean restart before rep {r}')
        ok, detail = await asyncio.to_thread(probe_server)
        log(f'rep {r} pre-check: healthy={ok} ({detail})')
        if not ok:
            await asyncio.to_thread(restart_server, f'unhealthy before rep {r}: {detail}')
        REP_T0[0] = time.time()
        evs = {a: make_evaluator(a, r) for a in job['arms']}
        coros = [run_one_cap(sem, evs[a], a, r, tid, job['deadline_min']) for tid in tids for a in job['arms']]
        await asyncio.gather(*coros)
        # retry infra-tainted runs once (stall / restart / zero LLM calls), within the rep deadline + 20 min
        RETRY = {'llm_timeout', 'restart', 'stall', 'zero_llm_calls'}     # llm_error alone is an agent failure, not infra
        bad = [(x['arm'], x['task']) for x in ROWS if x['rep'] == r and RETRY & set(filter(None, x.get('infra', '').split(',')))]
        for a, t in bad:
            for f in (OUT / f'{a}_r{r}' / 'traces' / f'trace_{t}.json',):
                f.unlink(missing_ok=True)
        if bad:
            log(f'rep {r}: retrying {len(bad)} infra-tainted runs', bad)
            ok, detail = await asyncio.to_thread(probe_server)
            if not ok:
                await asyncio.to_thread(restart_server, f'unhealthy before retries: {detail}')
            await asyncio.gather(*[run_one_cap(sem, evs[a], a, r, t, job['deadline_min'] + 20) for a, t in bad])
        save_vllm_log(f'rep{r}_epoch{HEALTH["epoch"]}')
        json.dump(HEALTH, open(OUT / 'health.json', 'w'), indent=1, default=str)


async def run_one_cap(sem, ev, arm, rep, tid, deadline_min):
    CAPTURE_TASK.set((arm, rep, tid))
    await run_one(sem, ev, arm, rep, tid, deadline_min)


install_llm_timeout()          # after capture so the timeout also bounds capture's /tokenize call
try:
    for job in JOBS['jobs']:
        log('JOB', job)
        asyncio.run(run_job(job))
        s = summary(); log('\n' + s.to_string())
        s.to_csv(OUT / 'summary.csv')
        if JOBS.get('capture'):
            log('capture stats', CAPTURE_STATS)
    if JOBS.get('smoke'):
        want = {(a, t) for job in JOBS['jobs'] for a in job['arms'] for t in split_ids(job['split'])}
        got = {(r['arm'], r['task']): r for r in ROWS}
        bad = [f'{k}: missing' for k in sorted(want - set(got))]
        for k, r in sorted(got.items()):
            why = [w for w, c in [('exception', str(r.get('error', '')).startswith('EXC')), ('zero_llm_calls', not r.get('llm_calls')),
                                  ('zero_tool_calls', not r.get('tool_calls')), ('infra:' + str(r.get('infra')), bool(r.get('infra')))] if c]
            if why:
                bad.append(f'{k}: {",".join(why)}')
        json.dump({'pass': not bad, 'problems': bad, 'rows': list(got.values())}, open(OUT / 'smoke.json', 'w'), indent=1, default=str)
        log('SMOKE PASS' if not bad else f'SMOKE FAIL {bad}')
finally:
    WD_STOP.set()
    json.dump(CAPTURE_STATS, open(OUT / 'capture_stats.json', 'w'))
    json.dump(HEALTH, open(OUT / 'health.json', 'w'), indent=1, default=str)
    save_vllm_log('final')
    server.stop()
    log('DONE total minutes', round((time.time() - T0) / 60, 1), 'restarts', HEALTH['restarts'],
        'llm_timeouts', HEALTH['llm_timeouts'])
