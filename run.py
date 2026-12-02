"""CLI: python run.py {qc,features,analyze} [--data-root PATH]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chickvox.data import DEFAULT_DATA_ROOT, build_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / "data" / "processed" / "features.parquet"
RESULTS = ROOT / "results"


def qc(args):
    df, dropped = build_dataset(args.data_root)
    summary = df.groupby("trial").agg(birds=("bird_uid", "size"), pens=("pen_uid", "nunique"),
                                      myopathy=("myopathy", "sum"), myopathy_any=("myopathy_any", "sum"),
                                      weight_g=("live_weight_g", "mean"), duration_s=("duration_s", "median"))
    print(summary.round(0).to_string(), f"\ntotal birds: {len(df)}, positives (>=1): {df['myopathy'].sum()}\n")
    for name, rows in dropped.items():
        print(f"{name}: {len(rows)}", sorted(rows["file"].dropna()) if "file" in rows else "")


def features(args):
    from chickvox.features import extract_all
    df, _ = build_dataset(args.data_root)
    if args.limit:
        df = df.head(args.limit)
    out = extract_all(df, n_jobs=args.jobs)
    target = FEATURES if not args.limit else FEATURES.with_name("features_smoke.parquet")
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(target)
    print(f"wrote {target} ({len(out)} birds, {out.shape[1]} columns)")


def analyze(args):
    from chickvox.analysis import run_all
    import pandas as pd
    df, _ = build_dataset(args.data_root)
    feats = pd.read_parquet(FEATURES)
    out = RESULTS if args.target == "myopathy" else RESULTS / args.target
    run_all(df.merge(feats, on="bird_uid", validate="1:1"), out, n_repeats=args.repeats, target=args.target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["qc", "features", "analyze"])
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--limit", type=int, default=0, help="features: only the first N birds (smoke run)")
    p.add_argument("--jobs", type=int, default=-1, help="features: parallel workers")
    p.add_argument("--repeats", type=int, default=10, help="analyze: repeats of the grouped CV")
    p.add_argument("--target", choices=["myopathy", "myopathy_any"], default="myopathy",
                   help="analyze: >= 1 (primary, results/) or > 0 incl. grade 0.5 (results/myopathy_any/)")
    args = p.parse_args()
    {"qc": qc, "features": features, "analyze": analyze}[args.command](args)
