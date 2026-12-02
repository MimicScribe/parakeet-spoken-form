# Number vocabulary and scoring tools

Standalone, zero-dependency Python utilities for English spoken-number vocabulary checks and form-blind / repeat-count number scoring.

| Tool | What it does |
|---|---|
| `numvocab.py` | English spoken-number word vocabulary (`NUMBER_WORDS`, `MULTIPLIERS`, `DIGIT_WORDS`) and `is_number_token` (`"oh"` counts only next to a number word or after `double`/`triple`, never clause-initial `"Oh,"`). `python3 -I numvocab.py` runs its self-tests. |
| `marker.py` | Counted repeat-marker helpers (`strip_marker`, `analyze`, `mark_text`). `python3 -I marker.py` runs its self-tests. |
| `scorer/numscore.py` | Form-blind number scorer: checks whether a hypothesis carries every number value of a reference in order regardless of digits vs. spoken words. `python3 -I scorer/test_numscore.py` runs the suite. |
| `scorer/paired.py` | Paired arm comparison on per-clip verdicts: fixed/broken counts, exact McNemar p-value, and cluster bootstrap CI. |
| `scorer/repeatcount.py` | Exact repeat-count scorer: checks whether every repeated digit or period in the reference survives (`repeat_drop`, `repeat_add`, `repeat_mixed`, `period_drop`, `period_add`, `other_value`, `slot_dropped`) in form-blind mode (`double two` = `two two` = `22`). `python3 -I scorer/test_repeatcount.py` runs 231 golden pairs. |
