# Commands
- Always: `conda run -n vocalizzazioni-audio --no-capture-output python <file.py> [args]`
  - `conda run` rejects arguments containing newlines: put ad-hoc snippets in a .py file (scratchpad), not `python -c "..."` over several lines.
  - Calling `envs/vocalizzazioni-audio/python.exe` directly fails to load libsndfile; use `conda run`.
- Tests (~20 s): `python tests/test_data.py`
- QC (~15 s): `python run.py qc`. Expected: birds 90 / 142 / 143 (2025-AIA / 2025-PRID / 2026), 78 positives, 14 audio files without labels, 1 unreadable.
- Feature smoke run (~1 min): `python run.py features --limit 5 --jobs 5`, which writes `data/processed/features_smoke.parquet`.
- Full features: ~26 min on all cores. Rerun only when `src/chickvox/features.py` changes. Run it in the background and do not pipe it through `tail`, which hides the joblib progress lines.
- Analysis (~5 min): `python run.py analyze` reads `data/processed/features.parquet` and writes `results/REPORT.md` plus plots.

# Conventions
- The bird key is `bird_uid` (trial + pen + bird). `R<pen>/<bird>` is a pen position that is reused across years for different birds, so never join on it alone.
- Any model evaluation goes through `grouped_cv` (outer and inner CV split by `pen_uid`). Every fitted step (imputation, scaling, selection) lives inside the sklearn Pipeline. v1 fitted these on the full dataset, which leaked.
- Audio results only mean something relative to metadata baseline A (weight, sex, trial), because body weight drives both call pitch and myopathy risk. Report ΔAUC (C − A), not audio AUC alone.
- New audio features need a rationale in `docs/literature_review.md`. Cite only references opened at the source and checked with the `bibcheck-verify` skill.
- `ID_FIXES` in `data.py` stays empty until the data collector confirms the candidate typos.
- Report null or negative results as plainly as positive ones.

# Gotchas
- The dataset lives only on this machine at `../dataset-2526`, outside the repo. Never copy it into the repo or commit it; `--data-root` overrides the path.
- Audio filenames are inconsistent (case, missing zero-padding, trailing spaces, `re37-18`). Match via `parse_id` and never rename raw files.
- `Audio polli 2025/Audio polli AIA 42 giorni/r29-07.WAV` is all zeros with no header; it is dropped on purpose.
- The recording protocol .docx says 48 kHz / 60 s, but every file is 16 kHz / ~2 min. The rate is uniform, so ignore the protocol on this point.
- AIA and PRID are just the data collector's batch names. PRID birds are 35 d old (all others 42 d), so `trial` also encodes age.
- 2026 holds 49 of the 78 positives and is the only trial with females, so trial and sex are confounded with the target.

# Workflow
- Done means: tests pass and qc counts are unchanged. If features or analysis changed, also regenerate `results/REPORT.md` and add a row to `docs/experiments.md`. Show the command output as evidence.
- Multi-session tasks: read `docs/STATE.md` at the start and overwrite it before ending.
- If the user corrects the same thing twice, propose a one-line addition to the right context file. If a context file nears 200 lines, propose what to move out.

# Pointers (read when relevant)
- `docs/literature_review.md`: evidence base and feature rationale
- `docs/experiments.md`: results log
- `docs/decisions/`: why the target, the inclusion of PRID and the pen-grouped CV are the way they are
- `docs/STATE.md`: current handoff
- `docs/ml-intern/`: v1-era planning notes, historical; do not edit
