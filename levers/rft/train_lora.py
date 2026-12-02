# LoRA SFT on token-exact on-policy E4B traces (Kaggle 4xL4, offline).
# Data: /kaggle/input/**/rft_data/train.jsonl (from rft_filter.py: input_ids + loss_mask from vLLM token ids).
# Base for training: google/gemma-4/Transformers/gemma-4-e4b-it-qat-q4_0-unquantized (bf16 QAT weights).
# Served model:      google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct (compressed-tensors W4A16 of the same QAT weights).
# Hard gates: tokenizer parity (served vs train), LoRA target names exist in served checkpoint, final vLLM load+generate.
import glob, json, math, os, random, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
CFG = dict(r=16, alpha=32, dropout=0.05, lr=float(os.environ.get('RFT_LR', '1.5e-4')), epochs=int(os.environ.get('RFT_EPOCHS', '2')),
           grad_accum=4, warmup_frac=0.05, max_len=int(os.environ.get('RFT_MAX_LEN', '20480')), seed=7,
           target_regex=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$')
OUT = Path('/kaggle/working'); ADAPTER = OUT / 'adapters' / 'main_lora'


def log(*a):
    print(f'[{(time.time() - T0) / 60:6.1f}m]', ' '.join(str(x) for x in a), flush=True)


for _mod in ('accelerate', 'peft'):   # not in the official wheelhouse: install from our dataset if the image lacks them
    try:
        __import__(_mod)
    except ImportError:
        _w = sorted(glob.glob(f'/kaggle/input/**/rft_data/wheels/{_mod}-*.whl', recursive=True))
        if not _w:
            raise SystemExit(f'{_mod} missing in image and not bundled in rft_data/wheels')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', _w[-1]], check=True)
import peft  # noqa: E402
print('peft', peft.__version__, flush=True)

# ---- install official wheelhouse (vLLM etc.) for the final smoke test; torch/peft come from the image ----
WHEELHOUSE = Path(glob.glob('/kaggle/input/**/adk_submission-*.whl', recursive=True)[0]).parent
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

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
import transformers

TRAIN_DIR = Path(glob.glob('/kaggle/input/**/gemma-4-e4b-it-qat-q4_0-unquantized/**/config.json', recursive=True)[0]).parent
SERVED_DIR = Path(glob.glob('/kaggle/input/**/gemma-4-e4b-it-qat-w4a16-ct/**/config.json', recursive=True)[0]).parent
DATA = Path(glob.glob('/kaggle/input/**/rft_data/train.jsonl', recursive=True)[0])
log('train base', TRAIN_DIR, '| served', SERVED_DIR, '| data', DATA, '| GPUs', torch.cuda.device_count())

# ---------------- gate 1: tokenizer parity ----------------
tok_t = AutoTokenizer.from_pretrained(TRAIN_DIR)
tok_s = AutoTokenizer.from_pretrained(SERVED_DIR)
assert len(tok_t) == len(tok_s), (len(tok_t), len(tok_s))
assert tok_t.get_vocab() == tok_s.get_vocab(), 'vocab mismatch between train base and served model'
for special in ['<|channel>', '<channel|>', '<|tool_call>', '<tool_call|>', '<|turn>', '<turn|>']:
    it, is_ = tok_t.convert_tokens_to_ids(special), tok_s.convert_tokens_to_ids(special)
    log(f'special {special!r}: train={it} served={is_}')
    assert it == is_, special
rows = [json.loads(l) for l in open(DATA)]
random.Random(CFG['seed']).shuffle(rows)
# decode->re-encode round trip on trained spans must be stable (guards against id-space drift)
bad = 0
for r in rows[:50]:
    ids = r['input_ids']
    if tok_s.decode(ids, skip_special_tokens=False) != tok_t.decode(ids, skip_special_tokens=False):
        bad += 1
assert bad == 0, f'{bad} sequences decode differently under train vs served tokenizer'
eos_like = {tok_s.convert_tokens_to_ids(t) for t in ['<turn|>', '<eos>'] if tok_s.convert_tokens_to_ids(t) is not None}
ends = sum(1 for r in rows if r['input_ids'][-1] in eos_like)
log(f'data: {len(rows)} seqs, {sum(len(r["input_ids"]) for r in rows)} tokens, trained {sum(sum(r["loss_mask"]) for r in rows)}; '
    f'{ends}/{len(rows)} end with an end-of-turn id {sorted(eos_like)}')
# thought-tag parity: every trained span that contains a channel-open must also contain its close
ch_open, ch_close = tok_s.convert_tokens_to_ids('<|channel>'), tok_s.convert_tokens_to_ids('<channel|>')
unbalanced = 0
for r in rows:
    span = [i for i, m in zip(r['input_ids'], r['loss_mask']) if m]
    if span.count(ch_open) != span.count(ch_close):
        unbalanced += 1
log('sequences with unbalanced thought tags in trained spans:', unbalanced)
assert unbalanced <= max(1, len(rows) // 20), 'thought-channel tokens unbalanced: capture/template mismatch'

# ---------------- model + LoRA ----------------
from peft import LoraConfig, get_peft_model
cfg = AutoConfig.from_pretrained(TRAIN_DIR)
arch = (cfg.architectures or ['?'])[0]
cls = getattr(transformers, arch, None) or transformers.AutoModelForImageTextToText
log('architecture', arch, '->', cls.__name__)
model = cls.from_pretrained(TRAIN_DIR, torch_dtype=torch.bfloat16, device_map='auto',
                            max_memory={i: '20GiB' for i in range(torch.cuda.device_count())}, attn_implementation='sdpa')
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads()
# ---------------- gate 2: explicit target list = text-decoder projections present in the served checkpoint ----------------
# E4B: KV-shared layers have no own k_proj/v_proj in the served model; PLE / vision / audio linears are never targeted.
import collections, re as _re
served_keys = set()
idx = SERVED_DIR / 'model.safetensors.index.json'
if idx.exists():
    served_keys = set(json.loads(idx.read_text())['weight_map'])
else:
    for f in SERVED_DIR.glob('*.safetensors'):
        with safe_open(f, 'pt') as sf:
            served_keys |= set(sf.keys())
served_prefixes = {k.rsplit('.', 1)[0] for k in served_keys}
PROJ = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
cands, dropped = [], collections.Counter()
for n, m in model.named_modules():
    if not isinstance(m, torch.nn.Linear) or not _re.fullmatch(CFG['target_regex'], n):
        continue
    if any(x in n for x in ('vision', 'audio', 'per_layer', 'embed', 'altup', 'laurel')):
        dropped['non_text_decoder'] += 1
        continue
    if n in served_prefixes:
        cands.append(n)
    else:
        dropped['absent_in_served:' + n.rsplit('.', 1)[-1]] += 1
per_proj = collections.Counter(n.rsplit('.', 1)[-1] for n in cands)
layers = sorted({int(x) for n in cands for x in _re.findall(r'layers\.(\d+)\.', n)})
log('LoRA target audit: per projection', dict(per_proj), '| layers', len(layers), f'({layers[:1]}..{layers[-1:]})', '| dropped', dict(dropped))
assert cands, 'no LoRA targets matched the served checkpoint names (naming mismatch train vs served)'
assert set(per_proj) <= set(PROJ), per_proj
assert per_proj['q_proj'] == per_proj['o_proj'] == per_proj['down_proj'] == len(layers), 'every decoder layer must get q/o/down'
lcfg = LoraConfig(r=CFG['r'], lora_alpha=CFG['alpha'], lora_dropout=CFG['dropout'], target_modules=cands,
                  bias='none', task_type='CAUSAL_LM')
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()

# ---------------- training loop ----------------
dev0 = next(model.parameters()).device
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG['lr'], weight_decay=0.0)
steps_total = math.ceil(len(rows) * CFG['epochs'] / CFG['grad_accum'])
warm = max(1, int(steps_total * CFG['warmup_frac']))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps_total)))))
model.train()
step, micro, hist = 0, 0, []
for ep in range(CFG['epochs']):
    random.Random(CFG['seed'] + ep).shuffle(rows)
    for r in rows:
        ids = r['input_ids'][:CFG['max_len']]
        mask = r['loss_mask'][:CFG['max_len']]
        if sum(mask[1:]) == 0:
            continue
        x = torch.tensor([ids], device=dev0)
        labels = torch.tensor([[t if m else -100 for t, m in zip(ids, mask)]], device=dev0)
        out = model(input_ids=x, labels=labels)
        (out.loss / CFG['grad_accum']).backward()
        hist.append(float(out.loss))
        micro += 1
        if micro % CFG['grad_accum'] == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            log(f'ep {ep} step {step}/{steps_total} loss {sum(hist[-CFG["grad_accum"]:]) / CFG["grad_accum"]:.4f} lr {sched.get_last_lr()[0]:.2e}')
if micro % CFG['grad_accum']:
    opt.step(); opt.zero_grad(set_to_none=True)

ADAPTER.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(ADAPTER), safe_serialization=True)
ac = json.loads((ADAPTER / 'adapter_config.json').read_text())
ac['base_model_name_or_path'] = 'google/gemma-4-e4b-it-qat-w4a16-ct'
(ADAPTER / 'adapter_config.json').write_text(json.dumps(ac, indent=2))
for f in ADAPTER.iterdir():
    if f.name not in ('adapter_config.json', 'adapter_model.safetensors'):
        f.unlink() if f.is_file() else shutil.rmtree(f)
json.dump(dict(cfg=CFG, losses=hist, steps=step), open(OUT / 'train_log.json', 'w'))
log('saved adapter', sorted(p.name for p in ADAPTER.iterdir()), sum(p.stat().st_size for p in ADAPTER.iterdir()) / 1e6, 'MB')
del model, opt
torch.cuda.empty_cache()

# ---------------- gate 3: vLLM loads adapter on the served model and generates ----------------
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
import urllib.request
bundle = Path('/tmp/smoke_bundle'); shutil.rmtree(bundle, ignore_errors=True)
shutil.copytree(OUT / 'adapters', bundle / 'adapters')
adapters = discover_adapters(str(bundle), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
amap = getattr(adapters, 'adapters', None) or {}
ranks = [r for i in amap.values() if (r := getattr(i, 'rank', None))]
log('discovered adapters', list(amap), 'ranks', ranks)
server = VllmServer(VllmConfig(model=str(SERVED_DIR), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
                               max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
                               enable_lora=True, max_loras=1, max_lora_rank=max(ranks) if ranks else 16,
                               scheduler_reserve_full_isl=False, tensor_parallel_size=4, startup_timeout=60 * 20),
                    adapter_manifest=adapters)
server.start()
# Same prompt, base vs adapter, greedy, top-20 logprobs. A misaligned LoRA loads fine but is a silent no-op.
probe = [r for r in rows if sum(r['loss_mask']) > 32][:1]
probe_ids = probe[0]['input_ids'][:probe[0]['loss_mask'].index(1)] if probe else None


def ask(name):
    if probe_ids:   # exact training-distribution prompt (token ids) via the completions endpoint
        body = {'model': name, 'prompt': probe_ids[-8000:], 'max_tokens': 16, 'temperature': 0, 'logprobs': 20}
        url = 'http://127.0.0.1:8000/v1/completions'
    else:
        body = {'model': name, 'messages': [{'role': 'user', 'content': 'Fix the bug in utils.py where parse() drops the last line.'}],
                'max_tokens': 16, 'temperature': 0, 'logprobs': True, 'top_logprobs': 20}
        url = 'http://127.0.0.1:8000/v1/chat/completions'
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
    ch = r['choices'][0]
    if 'text' in ch:
        tops = ch['logprobs']['top_logprobs']
        text = ch['text']
    else:
        tops = [dict((x['token'], x['logprob']) for x in pos['top_logprobs']) for pos in ch['logprobs']['content']]
        text = ch['message'].get('content')
    log(f'{name}: {time.time() - t:.2f}s ->', repr((text or '')[:100]))
    return tops, text


base_tops, base_text = ask('gemma-4-e4b-it-qat-w4a16-ct')
lora_tops, lora_text = ask('main_lora')
server.stop()
max_delta, compared = 0.0, 0
for bt, lt in zip(base_tops, lora_tops):
    for tokn in set(bt) & set(lt):
        max_delta = max(max_delta, abs(bt[tokn] - lt[tokn])); compared += 1
    if set(bt) != set(lt):
        max_delta = max(max_delta, 1.0)   # different top-k sets is itself a large change
log(f'adapter effect: max |delta logprob| = {max_delta:.4f} over {compared} shared top-k entries')
json.dump(dict(base=base_text, lora=lora_text, max_delta=max_delta), open(OUT / 'smoke.json', 'w'))
assert lora_text is not None, 'adapter generated nothing'
assert max_delta > 0.1, f'LoRA is a silent no-op in vLLM (max |delta logprob| {max_delta:.4f} <= 0.1): layer keys misaligned'
log('ALL GATES PASSED')
