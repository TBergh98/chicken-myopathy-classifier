"""Pen-grouped evaluation of metadata (A), audio (B) and metadata+audio (C) models, plus adjusted univariate tests.

Leakage rules: one row per bird; outer and inner CV split by pen_uid; every fitted step lives in the Pipeline.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests

from chickvox.features import AUDIO_COLUMNS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

META_NUM, META_CAT = ["live_weight_g"], ["sex", "trial"]  # age is fixed by trial (35 d only in 2025-PRID)
MODELS = {"A_metadata": (META_NUM, META_CAT),
          "B_audio": (AUDIO_COLUMNS, []),
          "C_metadata+audio": (META_NUM + AUDIO_COLUMNS, META_CAT)}


def make_model(num: list[str], cat: list[str]) -> GridSearchCV:
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    pipe = make_pipeline(pre, LogisticRegression(class_weight="balanced", max_iter=5000))
    return GridSearchCV(pipe, {"logisticregression__C": np.logspace(-3, 1, 9)},
                        cv=StratifiedGroupKFold(3), scoring="roc_auc")


def fit_predict(num, cat, train: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    model = make_model(num, cat).fit(train[num + cat], train[target], groups=train["pen_uid"])
    return model.predict_proba(test[num + cat])[:, 1]


def grouped_cv(df: pd.DataFrame, target: str, n_repeats: int, models=MODELS):
    """Same pen-grouped outer splits for every model. Returns per-fold metrics and repeat-0 out-of-fold scores."""
    rows, oof = [], {m: np.full(len(df), np.nan) for m in models}
    for rep in range(n_repeats):
        splits = StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(df, df[target], df["pen_uid"])
        for fold, (tr, te) in enumerate(splits):
            train, test = df.iloc[tr], df.iloc[te]
            if test[target].nunique() < 2:
                continue
            for name, (num, cat) in models.items():
                p = fit_predict(num, cat, train, test, target)
                if rep == 0:
                    oof[name][te] = p
                rows.append({"repeat": rep, "fold": fold, "model": name,
                             "roc_auc": roc_auc_score(test[target], p),
                             "pr_auc": average_precision_score(test[target], p),
                             "balanced_acc": balanced_accuracy_score(test[target], p >= 0.5)})
    return pd.DataFrame(rows), oof


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    s = folds.groupby("model")[["roc_auc", "pr_auc", "balanced_acc"]].agg(["mean", "std"]).round(3)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s


def delta_auc(folds: pd.DataFrame, a: str = "A_metadata", c: str = "C_metadata+audio") -> dict:
    w = folds.pivot_table(index=["repeat", "fold"], columns="model", values="roc_auc")
    d = w[c] - w[a]
    return {"mean": round(d.mean(), 3), "sd": round(d.std(), 3), "share_folds_gt_0": round((d > 0).mean(), 2)}


def permutation_test(df: pd.DataFrame, target: str, num, cat, n_perm: int = 200, seed: int = 0):
    """Free label permutation, fixed pen-grouped splits. Returns observed mean fold AUC, null array, p-value."""
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, df[target], df["pen_uid"]))

    def score(y):
        d = df.assign(**{target: y})
        return np.mean([roc_auc_score(d[target].iloc[te], fit_predict(num, cat, d.iloc[tr], d.iloc[te], target))
                        for tr, te in splits if d[target].iloc[te].nunique() == 2])

    rng = np.random.default_rng(seed)
    observed = score(df[target].values)
    null = np.array(Parallel(n_jobs=-1)(delayed(score)(rng.permutation(df[target].values)) for _ in range(n_perm)))
    return observed, null, (1 + (null >= observed).sum()) / (n_perm + 1)


def leave_one_trial_out(df: pd.DataFrame, target: str) -> pd.DataFrame:
    models = {"A_metadata": (META_NUM, ["sex"]), "B_audio": (AUDIO_COLUMNS, []),
              "C_metadata+audio": (META_NUM + AUDIO_COLUMNS, ["sex"])}
    rows = []
    for held in sorted(df["trial"].unique()):
        train, test = df[df["trial"] != held], df[df["trial"] == held]
        for name, (num, cat) in models.items():
            rows.append({"held_out_trial": held, "model": name, "n": len(test), "positives": int(test[target].sum()),
                         "roc_auc": round(roc_auc_score(test[target], fit_predict(num, cat, train, test, target)), 3)})
    return pd.DataFrame(rows)


SCREENING_MODELS = {"S0_sex+trial": ([], META_CAT), "S1_sex+trial+audio": (AUDIO_COLUMNS, META_CAT)}


def screening_scope(df: pd.DataFrame, target: str, oof_audio: np.ndarray, n_repeats: int) -> dict:
    """Barn screening: no scale available. (1) audio AUC inside each trial, (2) baseline without weight,
    (3) can audio stand in for the scale (audio -> weight)?"""
    # 1a. audio-only model trained and tested inside one trial (pen-grouped)
    within = pd.concat([grouped_cv(d, target, n_repeats, {"B_audio": MODELS["B_audio"]})[0].assign(trial=t)
                        for t, d in df.groupby("trial")])
    within = within.groupby("trial")["roc_auc"].agg(["mean", "std", "size"]).round(3)
    within.columns = ["within_trial_cv_auc_mean", "sd", "n_folds"]
    # 1b. pooled audio model (main CV, repeat 0), its out-of-fold scores ranked within each trial
    within["pooled_model_auc_within_trial"] = [round(roc_auc_score(d[target], oof_audio[d.index]), 3)
                                               for _, d in df.reset_index(drop=True).groupby("trial")]
    # 2. baseline without weight
    folds, _ = grouped_cv(df, target, n_repeats, SCREENING_MODELS)
    no_weight = summarise(folds)
    delta = delta_auc(folds, "S0_sex+trial", "S1_sex+trial+audio")
    # 3. acoustic scale: pen-grouped out-of-fold prediction of live weight
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold, cross_val_predict

    def oof_weight(num, cat):
        pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        reg = make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 4, 13)))
        return cross_val_predict(reg, df[num + cat], df["live_weight_g"], groups=df["pen_uid"], cv=GroupKFold(5))

    w = {"audio": oof_weight(AUDIO_COLUMNS, []), "sex+trial": oof_weight([], META_CAT),
         "sex+trial+audio": oof_weight(AUDIO_COLUMNS, META_CAT)}
    r2 = pd.DataFrame([{"predictors": k, "r2_pooled": round(r2_score(df["live_weight_g"], v), 3),
                        **{f"r2_{t}": round(r2_score(d["live_weight_g"], v[d.index]), 3)
                           for t, d in df.reset_index(drop=True).groupby("trial")}} for k, v in w.items()])
    d0 = df.reset_index(drop=True)
    scale = pd.DataFrame([{"trial": t, "n": len(d), "positives": int(d[target].sum()),
                           "auc_real_weight": round(roc_auc_score(d[target], d["live_weight_g"]), 3),
                           "auc_acoustic_weight": round(roc_auc_score(d[target], w["audio"][d.index]), 3)}
                          for t, d in d0.groupby("trial")])
    return {"within": within, "no_weight": no_weight, "delta": delta, "r2": r2, "scale": scale}


def gee_odds_ratio(df: pd.DataFrame, feature: str, target: str) -> dict:
    """Logistic GEE target ~ z(feature) + z(weight) [+ trial] [+ sex], exchangeable within pen."""
    z = lambda s: (s - s.mean()) / s.std()  # noqa: E731
    d = df.dropna(subset=[feature]).assign(x=lambda t: z(t[feature]), weight_z=lambda t: z(t["live_weight_g"]))
    formula = f"{target} ~ x + weight_z" + "".join(f" + C({c})" for c in ("trial", "sex") if d[c].nunique() > 1)
    for cov in (sm.cov_struct.Exchangeable(), sm.cov_struct.Independence()):  # fallback if it diverges
        res = smf.gee(formula, groups="pen_uid", data=d, family=sm.families.Binomial(), cov_struct=cov).fit()
        if np.isfinite(res.pvalues["x"]):
            break
    lo, hi = res.conf_int().loc["x"]
    return {"feature": feature, "n": len(d), "odds_ratio_per_sd": np.exp(res.params["x"]),
            "ci_low": np.exp(lo), "ci_high": np.exp(hi), "p": res.pvalues["x"], "cov_struct": type(cov).__name__}


def per_trial_consistency(df: pd.DataFrame, target: str, features: list[str]) -> pd.DataFrame:
    """Same GEE within each trial: does the effect point the same way everywhere?"""
    rows = [{"trial": t, **gee_odds_ratio(d, f, target)} for f in features for t, d in df.groupby("trial")]
    cols = ["feature", "trial", "n", "odds_ratio_per_sd", "ci_low", "ci_high"]
    return pd.DataFrame(rows, columns=cols)[cols].round(2)  # empty table when no feature passes FDR


def univariate_gee(df: pd.DataFrame, target: str) -> pd.DataFrame:
    out = pd.DataFrame([gee_odds_ratio(df, f, target) for f in AUDIO_COLUMNS])
    ok = out["p"].notna()
    out.loc[ok, "q_fdr_bh"] = multipletests(out.loc[ok, "p"], method="fdr_bh")[1]
    return out.sort_values("p").round(4)


def md(df: pd.DataFrame) -> str:
    df = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * df.shape[1] + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))


def plot_roc(df, oof, target, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, p in oof.items():
        fpr, tpr, _ = roc_curve(df[target], p)
        ax.plot(fpr, tpr, label=f"{name} (pooled AUC {roc_auc_score(df[target], p):.2f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Out-of-fold ROC (repeat 0)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_forest(uni, path):
    u = uni.sort_values("odds_ratio_per_sd")
    fig, ax = plt.subplots(figsize=(6, 0.25 * len(u) + 1))
    y = np.arange(len(u))
    ax.errorbar(u["odds_ratio_per_sd"], y, xerr=[u["odds_ratio_per_sd"] - u["ci_low"], u["ci_high"] - u["odds_ratio_per_sd"]],
                fmt="o", ms=3, c="k", lw=1)
    ax.axvline(1, c="grey", ls="--", lw=1)
    ax.set(yticks=y, yticklabels=u["feature"], xscale="log", xlabel="Odds ratio per SD (95% CI), adjusted")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


TARGETS = {"myopathy": "max(WS, WB, SM) >= 1", "myopathy_any": "max(WS, WB, SM) > 0 (includes grade 0.5)"}


def target_comparison(df: pd.DataFrame, n_repeats: int) -> pd.DataFrame:
    """Train on each target, score every model against BOTH label sets on the same pen-grouped splits,
    so the two target definitions are compared on identical ground truth."""
    grade = df[["ws", "wb", "sm"]].max(axis=1).clip(upper=1).mul(2).astype(int)  # 0 / 0.5 / >=1 strata
    rows = []
    for rep in range(n_repeats):
        for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep)
                                        .split(df, grade, df["pen_uid"])):
            train, test = df.iloc[tr], df.iloc[te]
            if min(test[t].nunique() for t in TARGETS) < 2:
                continue
            for name, (num, cat) in MODELS.items():
                for trained_on in TARGETS:
                    p = fit_predict(num, cat, train, test, trained_on)
                    rows += [{"model": name, "trained_on": trained_on, "evaluated_on": ev,
                              "roc_auc": roc_auc_score(test[ev], p), "pr_auc": average_precision_score(test[ev], p)}
                             for ev in TARGETS]
    res = pd.DataFrame(rows)
    return res.groupby(["model", "evaluated_on", "trained_on"])[["roc_auc", "pr_auc"]].agg(["mean", "std"]).round(3)


def run_all(df: pd.DataFrame, out: Path, n_repeats: int = 10, n_perm: int = 200, target: str = "myopathy") -> None:
    out.mkdir(parents=True, exist_ok=True)
    other = next(t for t in TARGETS if t != target)
    folds, oof = grouped_cv(df, target, n_repeats)
    folds.to_csv(out / "cv_folds.csv", index=False)
    main, delta = summarise(folds), delta_auc(folds)
    obs, null, p_perm = permutation_test(df, target, *MODELS["B_audio"], n_perm=n_perm)
    uni = univariate_gee(df, target)
    uni.to_csv(out / "univariate_gee.csv", index=False)
    consistency = per_trial_consistency(df, target, uni.loc[uni["q_fdr_bh"] < 0.05, "feature"].tolist())
    no_prid = df[df["trial"] != "2025-PRID"]
    sens = {
        "exclude 2025-PRID (35 d)": summarise(grouped_cv(no_prid, target, n_repeats)[0]),
        f"target {TARGETS[other]}": summarise(grouped_cv(df, other, n_repeats)[0]),
    }
    tcomp = target_comparison(df, n_repeats)
    loto = leave_one_trial_out(df, target)
    scr = screening_scope(df, target, oof["B_audio"], n_repeats)
    plot_roc(df, oof, target, out / "roc.png")
    plot_forest(uni, out / "univariate_forest.png")

    prev = df.groupby("trial")[target].agg(["size", "sum", "mean"]).round(3)
    report = [
        f"# Results: vocalisations vs breast myopathy (target: {TARGETS[target]})",
        f"Birds: {len(df)}, positives: {int(df[target].sum())}, pens: {df['pen_uid'].nunique()}. "
        f"Outer CV: StratifiedGroupKFold(5) by pen x {n_repeats} repeats; inner: StratifiedGroupKFold(3) by pen.",
        "\n## Prevalence by trial\n" + md(prev),
        "\n## Main comparison (per-fold mean ± sd)\n" + md(main),
        f"\nDelta ROC-AUC (C - A), paired per fold: mean {delta['mean']}, sd {delta['sd']}, "
        f"share of folds > 0: {delta['share_folds_gt_0']}.",
        f"\nPermutation test, audio-only model: observed AUC {obs:.3f}, null mean {null.mean():.3f} "
        f"(95% {np.quantile(null, 0.025):.3f}-{np.quantile(null, 0.975):.3f}), p = {p_perm:.4f} ({n_perm} permutations).",
        "\n## Univariate (GEE, adjusted for weight, sex, trial; clustered by pen) - top 10\n" + md(uni.head(10)),
        f"\nFeatures with FDR q < 0.05: {int((uni['q_fdr_bh'] < 0.05).sum())} of {len(uni)}.",
        "\n### Per-trial consistency of FDR-significant features (same GEE within each trial)\n" + md(consistency),
        *[f"\n## Sensitivity: {k}\n" + md(v) for k, v in sens.items()],
        "\n## Target comparison: trained on each target, evaluated on the same labels and splits (mean ± sd)\n"
        "Read within an evaluated_on block: which training target ranks those birds better.\n"
        + md(tcomp.set_axis([f"{a}_{b}" for a, b in tcomp.columns], axis=1)),
        "\n## Leave-one-trial-out (descriptive: prevalence differs strongly by trial)\n" + md(loto),
        "\n## Screening scope (barn use: no scale, only sex/age/batch known)",
        "\n### 1. Audio-only AUC inside each trial\n"
        "within_trial_cv: model trained and tested within the trial (pen-grouped CV). "
        "pooled_model: main CV audio model (repeat 0), out-of-fold scores ranked within the trial.\n" + md(scr["within"]),
        "\n### 2. Baseline without weight (per-fold mean ± sd)\n" + md(scr["no_weight"]),
        f"\nDelta ROC-AUC (S1 - S0), paired per fold: mean {scr['delta']['mean']}, sd {scr['delta']['sd']}, "
        f"share of folds > 0: {scr['delta']['share_folds_gt_0']}.",
        "\n### 3. Acoustic scale: live weight predicted from audio (pen-grouped GroupKFold(5), ridge)\n" + md(scr["r2"]),
        "\nMyopathy AUC within trial: real weight vs audio-predicted weight\n" + md(scr["scale"]),
        "\nPlots: roc.png, univariate_forest.png. Per-fold metrics: cv_folds.csv.",
    ]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
