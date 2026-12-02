# chicken-myopathy-classifier

Do individual broiler vocalisations carry information about breast myopathies (white striping, wooden breast, spaghetti meat) beyond what body weight, sex and trial already explain?

- Data: 375 birds with audio and labels from three trials. 2025-AIA has 42-d males. 2025-PRID has 35-d males. 2026 has 42-d males and females. Each bird has one recording of about 2 minutes at 16 kHz, made 2–3 days before slaughter.
- Target: `max(WS, WB, SM) >= 1` (78 positives). The `> 0` threshold is a sensitivity analysis.
- Background and feature rationale: [docs/literature_review.md](docs/literature_review.md). No prior study links vocalisations to these myopathies.

## Setup
```powershell
conda env create -f environment.yml        # env name: vocalizzazioni-audio
```
The dataset is not in the repository. It is expected in `../dataset-2526` next to this folder; pass `--data-root` to use another location.

## Run
```powershell
conda run -n vocalizzazioni-audio --no-capture-output python tests/test_data.py
conda run -n vocalizzazioni-audio --no-capture-output python run.py qc         # counts per trial, dropped files
conda run -n vocalizzazioni-audio --no-capture-output python run.py features   # ~26 min, writes data/processed/features.parquet
conda run -n vocalizzazioni-audio --no-capture-output python run.py analyze    # writes results/REPORT.md + plots
```

## Method in one paragraph
Calls are segmented from each recording by energy threshold after a 500–6000 Hz band-pass. Per call, the pipeline computes duration, pYIN F0 (median and trend), peak frequency, spectral and wavelet entropy, flatness, centroid, bandwidth, level and MFCC 1–13. These are aggregated per bird as median and IQR, plus the call rate. Three L2 logistic regressions are compared: metadata only (A), audio only (B) and both (C). Evaluation uses StratifiedGroupKFold by pen (outer 5 folds × 10 repeats, inner 3 folds), with all preprocessing inside the pipeline. The audio-only model gets a label-permutation test. Univariate effects come from logistic GEE adjusted for weight, sex and trial, clustered by pen, with Benjamini–Hochberg FDR. Results log: [docs/experiments.md](docs/experiments.md).
