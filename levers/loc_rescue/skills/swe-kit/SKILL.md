---
name: swe-kit
description: Fast code localization for this repository. locate.py ranks the source files and definitions most relevant to an issue, and shows definitions, callers and mirrored variants of a symbol.
---
# swe-kit

Call the script directly with `run_skill_script`; no need to load anything first. `args` is always a JSON list of strings.

- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/locate.py`, args `["--issue", "issue title and first sentences"]` ranks files and definitions for the issue.
- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/locate.py`, args `["--symbol", "Client.send"]` shows definitions, mirrored variants and callers.
- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/locate.py`, args `["--query", "exact error text"]` finds a literal string in source files.
- run_skill_script tool with skill_name `swe-kit`, file_path `scripts/locate.py`, args `["--path", "rich/text.py"]` outlines one file.

Output is capped to about 60 lines; tests and docs are excluded.
