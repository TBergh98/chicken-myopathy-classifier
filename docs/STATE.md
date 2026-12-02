# State (overwrite, don't append)

**Goal:** v2 of the pipeline on 2025 + 2026 data. Branch `v2`, PR to `main` pending user review.
**Last known-good commit:** `133fb05` (tests pass, qc counts as expected, REPORT regenerated).

## Where things stand
- v2 is implemented: literature review, harmonised loading, call-level features and pen-grouped analysis. First results are in `docs/experiments.md`.
- Headline: metadata alone (A) gives AUC 0.78. Adding audio (C) does not improve on it (ΔAUC −0.02). Four audio features stay significant after weight, sex and trial adjustment plus FDR. mfcc7 points the same way in all 3 trials.

## Next steps
1. Replicate or stress-test mfcc7 and f0_trend. Candidate approaches: a pre-registered test on a future batch, or per-trial standardisation of the features.
2. Decide whether `diet` belongs in baseline A. It is an experimental factor that may drive myopathy, and its levels differ per trial.
3. If more batches arrive, add them to `TRIALS` in `src/chickvox/data.py`, then rerun qc, features and analyze.

## Open questions for the data collector
- Confirm the candidate ID typos: 2026 `r02-17` → R02/16; 2025-PRID `R35-06` → R35/07 and `R39-21` → R39/12. If confirmed, fill `ID_FIXES`.
- Are recording date, time and station available per bird? They would allow grouping or adjusting by recording session.
