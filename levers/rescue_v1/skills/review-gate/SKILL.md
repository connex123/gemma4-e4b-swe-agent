---
name: review-gate
description: Deterministic patch gate for the reviewer. Checks protected files, syntax, imports, undefined names in edited lines and oversized reformat diffs, then prints VERDICT CLEAN or NEEDS_FIX.
---
# review-gate

Run it with no arguments:

run_skill_script tool with skill_name `review-gate`, file_path `scripts/gate.py`, args `[]`
