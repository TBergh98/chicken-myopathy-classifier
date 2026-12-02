# State (overwrite, don't append)

**Goal:** v2 pipeline on 2025 + 2026 data. Branch `v2`, PR to `main` pending user review. User's real scope: audio as cheap barn screening without weighing (see below).
**Last known-good commit:** `9adecd1`. Uncommitted: `screening_scope()`, `target_comparison()`, `run.py analyze --target`, empty-FDR guard; both REPORTs regenerated, experiments rows added (tests pass, qc unchanged).

## Where things stand
- Research question (does audio add to weight/sex/trial?): no. A 0.78, C 0.76, ΔAUC −0.02. Four audio features significant after adjustment and FDR; mfcc7 consistent across trials.
- Screening question (audio as a substitute for weighing, 2026-12-02): weak. Within-trial audio AUC 0.53–0.67. 2026 is inflated by sex (F 51% vs M 17% positives); within 2026 females 0.63, males 0.55. Audio adds +0.01 AUC over sex+trial. Audio does not predict weight within a trial (negative R²).
- Target > 0 (grade 0.5 as positive), asked for by the PhD student 2026-12-02: worse on every audio metric (B 0.64, 0 FDR features, within-trial ≤ 0.62); trained on ≥ 1 ranks severe cases better for all models. ≥ 1 stays primary, decision 0001 unchanged. Report: `results/myopathy_any/` (`run.py analyze --target myopathy_any`). 28 of 54 grade-0.5 birds are 2025-AIA: ask whether scoring was consistent across batches.
- Note: weight itself is a weak individual predictor within trial (AUC 0.54 / 0.72 / 0.43); most of A's 0.78 comes from between-trial prevalence.

## Next steps
1. Pen-level analysis (mean features per pen vs pen prevalence, 84 pens): flock-level monitoring is the realistic barn scenario. Proposed, not run.
2. Replicate mfcc7 / f0_trend on a future batch (pre-registered) and look within one sex/age stratum.
3. Decide whether `diet` belongs in baseline A.
4. New batches: add to `TRIALS` in `src/chickvox/data.py`, rerun qc, features, analyze.

## Open questions for the data collector
- Confirm the candidate ID typos: 2026 `r02-17` → R02/16; 2025-PRID `R35-06` → R35/07 and `R39-21` → R39/12. If confirmed, fill `ID_FIXES`.
- Are recording date, time and station available per bird? They would allow grouping or adjusting by recording session.
- Were WS/WB/SM scored by the same person with the same criteria in all three batches? Grade 0.5 is over-represented in 2025-AIA.
- Could future batches be single-sex, single-age, with more birds per batch? This is the design that tests screening directly.
