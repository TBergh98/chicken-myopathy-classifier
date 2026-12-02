# 0001: Unified binary target, max(WS, WB, SM) >= 1
**Date:** 2026-12-02 · **Status:** accepted

**Context:** Per-myopathy positives are too few for modelling. SM is scored 0/1 in 2025 but 0–2 in 2026. Grade 0.5 is the most subjective call.
**Decision:** `myopathy = max(WS, WB, SM) >= 1` is the primary target (78/375). `myopathy_any` (> 0, 132/375) is a sensitivity analysis only.
**Consequences:** One threshold makes the two SM scales compatible. Do not switch the primary target to > 0 just because it has more positives; that was considered and rejected by the user.
