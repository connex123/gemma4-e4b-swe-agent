# Token-exact LLM call capture for on-policy RFT rollouts (inlined into rollout kernels).
# Wraps google.adk LiteLLMClient.acompletion: requests generated token ids (logprobs + return_tokens_as_token_ids),
# tokenizes the identical request with vLLM /tokenize, asserts parity with usage counts, appends JSONL per call.
import asyncio, contextvars, copy, json, threading, time, urllib.request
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
