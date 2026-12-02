# Experiments

One row per run that changed features, data or evaluation. AUC values are per-fold means unless noted.

| date | commit | data / target | evaluation | result | verdict |
|---|---|---|---|---|---|
| 2026-05 | `37cc8f4` (v1) | 2025 only, 229 birds; WS > 0 | stratified 5×3 CV, not grouped; feature selection on the full data | best: Ridge ROC-AUC 0.688 | optimistic because of leakage and room/age confounding; superseded |
| 2026-12-02 | `befbaa1` | 2025 + 2026, 375 birds, 84 pens; max(WS,WB,SM) ≥ 1, 78 positives; 35 call-level audio features | StratifiedGroupKFold by pen, 5×10 outer, 3 inner; L2 logistic regression | ROC-AUC A 0.782, B 0.682, C 0.762; ΔAUC(C−A) −0.02 (44% of folds > 0); permutation p(B) = 0.005; GEE q < 0.05: f0_trend (OR 1.69/SD), mfcc7 (1.62), mfcc10 (0.67), voiced_call_ratio (1.45) | audio carries signal but adds nothing beyond weight/sex/trial; mfcc7 is consistent across all 3 trials, so worth replicating |
| 2026-12-02 | `befbaa1` | same, excluding 2025-PRID | same | A 0.743, B 0.671, C 0.709 | same conclusion |
| 2026-12-02 | `befbaa1` | same, target > 0 (132 positives) | same | A 0.762, B 0.642, C 0.695 | same conclusion |
