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
    return pd.DataFrame(rows)[["feature", "trial", "n", "odds_ratio_per_sd", "ci_low", "ci_high"]].round(2)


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


def run_all(df: pd.DataFrame, out: Path, n_repeats: int = 10, n_perm: int = 200) -> None:
    out.mkdir(parents=True, exist_ok=True)
    target = "myopathy"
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
        "target max(WS,WB,SM) > 0": summarise(grouped_cv(df, "myopathy_any", n_repeats)[0]),
    }
    loto = leave_one_trial_out(df, target)
    plot_roc(df, oof, target, out / "roc.png")
    plot_forest(uni, out / "univariate_forest.png")

    prev = df.groupby("trial")[target].agg(["size", "sum", "mean"]).round(3)
    report = [
        "# Results: vocalisations vs breast myopathy (target: max(WS, WB, SM) >= 1)",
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
        "\n## Leave-one-trial-out (descriptive: prevalence differs strongly by trial)\n" + md(loto),
        "\nPlots: roc.png, univariate_forest.png. Per-fold metrics: cv_folds.csv.",
    ]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
