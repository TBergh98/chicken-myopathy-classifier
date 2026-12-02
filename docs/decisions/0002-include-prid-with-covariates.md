# 0002: Keep the 35-day 2025-PRID batch, control for it
**Date:** 2026-12-02 · **Status:** accepted

**Context:** 2025-PRID birds are 35 d old and ~2.5 kg; all other birds are 42 d. Call pitch depends strongly on age and weight (Fontana 2015, 2017).
**Decision:** Include PRID (142 birds). Put weight, sex and trial in every model and GEE. Re-run everything without PRID as a sensitivity analysis.
**Consequences:** `trial` doubles as age; there is no separate age covariate. Dropping PRID loses ~40% of the birds and was rejected.
