"""pack_train.py <data_dataset_slug> <out_dir> <kernel_slug> : training kernel for levers/rft/train_lora.py"""
import json, shutil, sys, ast
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
ds, out, slug = sys.argv[1:4]
o = Path(out); o.mkdir(parents=True, exist_ok=True)
code = (ROOT / 'levers/rft/train_lora.py').read_text(); ast.parse(code)
(o / 'train.py').write_text(code)
meta = {"id": f"amezon/{slug}", "title": slug.replace('-', ' '), "code_file": "train.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "machine_shape": "NvidiaL4", "competition_sources": ["gemma-4-developer-agent"],
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", ds],
        "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2",
                          "google/gemma-4/Transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2"],
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"}
(o / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print('packed', o)
