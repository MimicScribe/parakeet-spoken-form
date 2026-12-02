# Tools

Standalone Python standard-library utilities for English spoken-number vocabulary and form-blind / repeat-count number scoring. They require no third-party packages, keys, or private data.

Every test runs with plain `python3 -I` (no `pytest`): `sh tools/run_tests.sh` runs them all.

| Directory | What it is |
|---|---|
| [`numbers/`](numbers/README.md) | English spoken-number vocabulary (`numvocab.py`), repeat-marker helpers (`marker.py`), form-blind number scorer (`scorer/numscore.py`), exact repeat-count scorer (`scorer/repeatcount.py`), and paired comparison (`scorer/paired.py`). |
