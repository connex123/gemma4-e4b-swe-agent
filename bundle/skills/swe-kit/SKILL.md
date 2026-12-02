---
name: swe-kit
description: Two fast helper scripts for this repository. locate.py finds where a symbol or text lives (definitions, outline, mirrored sync/async variants, usages). verify.py checks your patch (syntax, imports, protected files, stray files) and can run targeted tests with a before/after delta.
---
# swe-kit

Call the scripts directly with `run_skill_script`; no need to load anything first.

- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/locate.py`, args `["--symbol", "Client.send"]`
- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/locate.py`, args `["--query", "exact error text"]`
- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/locate.py`, args `["--path", "rich/text.py"]`
- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/verify.py`, args `[]`
- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/verify.py`, args `["--delta", "tests/test_x.py", "-k", "keyword"]`

`args` is always a JSON list of strings. Output is capped to about 60 lines.
