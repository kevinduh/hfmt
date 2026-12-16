# OpenCC character tables

`TSCharacters.txt` (Traditional to Simplified) and `STCharacters.txt` (Simplified to Traditional) are
copied unchanged from OpenCC, `data/dictionary/` of https://github.com/BYVoid/OpenCC at commit
`d2d21fda6606efb7b39bcc0225a8d2e567836651` (the `master` branch on 2026-12-15).

OpenCC is licensed under the Apache License 2.0; `LICENSE` is its licence text. The files are data:
`../step.py` reads them to tell which characters exist in one of the two scripts only. Nothing is
converted with them.

To update them, replace both files from the same commit and note the commit here. A change of the
tables changes `target_traditional_only_characters`, `target_simplified_only_characters` and
`target_script`, so recompute the step afterwards (the stored values do not become stale by
themselves: the tables are not part of the step's fingerprint).
