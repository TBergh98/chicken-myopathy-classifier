# 0003: Cross-validation grouped by pen, one row per bird
**Date:** 2026-12-02 · **Status:** accepted

**Context:** In v1, positive rate varied by pen and room (0–80%). Stratified K-fold put pen-mates in both train and test, and feature selection ran outside CV.
**Decision:** Aggregate calls to one row per bird. Split outer (5×10) and inner (3) folds with StratifiedGroupKFold on `pen_uid`. Fit every step inside the Pipeline. Always report metadata baseline A next to audio models.
**Consequences:** AUCs are lower than v1 but honest. Do not "fix" this back to plain StratifiedKFold or to window-level rows without grouping by bird and pen.
