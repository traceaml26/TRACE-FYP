"""
TR@CE baseline B1: GFP graph features + XGBoost on AMLworld (e.g. HI-Small).

What it does
  1. Loads the raw Kaggle file (e.g. HI-Small_Trans.csv) and sorts it by time.
  2. Splits it into train / validation / test by whole days, using the same
     rule as the MEGA / Multi-GNN code (closest to 60/20/20), so B1 and the
     GNNs are scored on exactly the same test transactions.
  3. Adds GFP graph-pattern features (fan-in/out, degree, scatter-gather,
     temporal cycles, account statistics) with IBM Snap ML, streamed in time
     order in batches, so each transaction only sees the past.
  4. Trains XGBoost, picks the decision threshold on validation, and reports
     minority-class F1 and PR-AUC on test, once per seed.

Account IDs are never used as model inputs.

Usage
  python train_baseline_xgboost_graph_features.py --csv data/AML/Small-HI/raw/HI-Small_Trans.csv
  python train_baseline_xgboost_graph_features.py --csv ... --no-gfp      # raw-feature B1 (ablation)

Needs: pandas, numpy, scikit-learn, xgboost, and snapml (for GFP; snapml
wheels exist for older Python versions, so use a Python 3.10 environment).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score


# ---------------------------------------------------------------- loading
def load_aml(path):
    df = pd.read_csv(path)
    # Kaggle AMLworld columns: Timestamp, From Bank, Account, To Bank, Account.1,
    # Amount Received, Receiving Currency, Amount Paid, Payment Currency,
    # Payment Format, Is Laundering
    t = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M")
    df["ts"] = ((t - pd.Timestamp("1970-01-01")).dt.total_seconds()).astype("int64")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df["ts"] = df["ts"] - df["ts"].min()

    src = df["From Bank"].astype(str) + "_" + df["Account"].astype(str)
    dst = df["To Bank"].astype(str) + "_" + df["Account.1"].astype(str)
    ids, _ = pd.factorize(pd.concat([src, dst], ignore_index=True))
    df["src"], df["dst"] = ids[: len(df)], ids[len(df):]
    df["tx_id"] = np.arange(len(df))

    for col in ["Receiving Currency", "Payment Currency", "Payment Format"]:
        df[col + "_code"] = pd.factorize(df[col])[0]
    df["log_amount_received"] = np.log1p(df["Amount Received"])
    df["log_amount_paid"] = np.log1p(df["Amount Paid"])
    df["same_currency"] = (df["Receiving Currency"] == df["Payment Currency"]).astype(int)
    df["same_bank"] = (df["From Bank"] == df["To Bank"]).astype(int)
    df["self_transfer"] = (df["src"] == df["dst"]).astype(int)
    hours = (df["ts"] // 3600)
    df["hour_of_day"] = hours % 24
    df["day_of_week"] = (hours // 24) % 7
    df["y"] = df["Is Laundering"].astype(int)
    return df


# ---------------------------------------------------------------- split
def day_split(ts, split_per=(0.6, 0.2, 0.2)):
    """Same rule as the MEGA / Multi-GNN loaders: whole days, cut points
    chosen so the three parts are as close as possible to 60/20/20."""
    day = (ts // (3600 * 24)).astype(int)
    counts = np.bincount(day)
    n = counts.sum()
    best, best_err = None, np.inf
    for i in range(1, len(counts)):
        for j in range(i + 1, len(counts)):
            parts = [counts[:i].sum(), counts[i:j].sum(), counts[j:].sum()]
            err = max(abs(p / n - t) / t for p, t in zip(parts, split_per))
            if err < best_err:
                best, best_err = (i, j), err
    i, j = best
    return np.where(day < i, 0, np.where(day < j, 1, 2))  # 0 train, 1 val, 2 test


# ---------------------------------------------------------------- GFP
def gfp_params(threads):
    day, six_h = 24 * 3600, 6 * 3600
    bins = [2, 3, 4, 5, 6, 8, 12, 16, 32]
    return {
        "num_threads": threads,
        "time_window": day,
        "vertex_stats": True,
        "vertex_stats_cols": [4],                    # column 4 = amount
        "vertex_stats_feats": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "fan": True, "fan_tw": day, "fan_bins": bins,
        "degree": True, "degree_tw": day, "degree_bins": bins,
        "scatter-gather": True, "scatter-gather_tw": six_h, "scatter-gather_bins": bins,
        "temp-cycle": True, "temp-cycle_tw": day, "temp-cycle_bins": bins,
        "lc-cycle": True, "lc-cycle_tw": day, "lc-cycle_len": 10, "lc-cycle_bins": bins,
    }


def add_gfp(df, threads, batch):
    from snapml import GraphFeaturePreprocessor
    gp = GraphFeaturePreprocessor()
    gp.set_params(gfp_params(threads))
    base = df[["tx_id", "src", "dst", "ts", "Amount Received"]].to_numpy(np.float64)
    out = []
    t0 = time.time()
    for start in range(0, len(base), batch):          # stream in time order
        out.append(gp.transform(base[start:start + batch]))
    enriched = np.vstack(out)[:, base.shape[1]:]       # keep only the new columns
    print(f"GFP: {enriched.shape[1]} features in {time.time() - t0:.0f}s")
    cols = [f"gfp_{k}" for k in range(enriched.shape[1])]
    return pd.concat([df, pd.DataFrame(enriched, columns=cols, index=df.index)], axis=1), cols


# ---------------------------------------------------------------- model
RAW_FEATURES = [
    "log_amount_received", "log_amount_paid",
    "Receiving Currency_code", "Payment Currency_code", "Payment Format_code",
    "same_currency", "same_bank", "self_transfer", "hour_of_day", "day_of_week",
]


def train_eval(X, y, part, seed, use_gpu):
    tr, va, te = (part == 0), (part == 1), (part == 2)
    pos_weight = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.05, max_depth=8,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        scale_pos_weight=pos_weight, eval_metric="aucpr",
        early_stopping_rounds=100, tree_method="hist",
        device="cuda" if use_gpu else "cpu", random_state=seed, n_jobs=-1,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)

    # pick the threshold on validation only, then apply it to test once
    p_val = model.predict_proba(X[va])[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    best_t = max(grid, key=lambda t: f1_score(y[va], p_val >= t))
    p_test = model.predict_proba(X[te])[:, 1]
    return {
        "seed": seed,
        "best_iteration": int(model.best_iteration),
        "threshold": float(best_t),
        "val_f1": float(f1_score(y[va], p_val >= best_t)),
        "test_f1": float(f1_score(y[te], p_test >= best_t)),
        "test_pr_auc": float(average_precision_score(y[te], p_test)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-gfp", action="store_true", help="raw features only")
    ap.add_argument("--gfp-batch", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gpu", action="store_true", help="train XGBoost on GPU")
    ap.add_argument("--out", default="b1_results.json")
    args = ap.parse_args()

    df = load_aml(args.csv)
    part = day_split(df["ts"].to_numpy())
    print("rows:", len(df), "| train/val/test:", np.bincount(part).tolist(),
          "| laundering rate:", round(df["y"].mean(), 5))

    features = list(RAW_FEATURES)
    if not args.no_gfp:
        df, gfp_cols = add_gfp(df, args.threads, args.gfp_batch)
        features += gfp_cols

    # Column-wise float32 conversion. Some GFP stats exceed the float32 range
    # (they became inf and XGBoost rejected them): clip to the float32 limits
    # and log which columns were affected. NaN is kept (XGBoost treats it as missing).
    f32 = np.finfo(np.float32).max
    X = np.empty((len(df), len(features)), dtype=np.float32)
    for k, c in enumerate(features):
        col = df[c].to_numpy(np.float64)
        n_big = int((np.abs(col) > f32).sum())
        if n_big:
            print(f"clipped {c}: {n_big} values beyond float32 range (max |x| {np.nanmax(np.abs(col)):.3g})")
        X[:, k] = np.clip(col, -f32, f32)
    print("non-finite values left (NaN):", int((~np.isfinite(X)).sum()))
    y = df["y"].to_numpy()
    runs = []
    for s in args.seeds:
        r = train_eval(X, y, part, s, args.gpu)
        print(json.dumps(r))
        runs.append(r)

    f1s = np.array([r["test_f1"] for r in runs]) * 100
    summary = {
        "model": "XGBoost" + ("" if args.no_gfp else " + GFP"),
        "n_features": len(features),
        "test_f1_mean": round(float(f1s.mean()), 2),
        "test_f1_std": round(float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0, 2),
        "runs": runs,
    }
    print(f"\n{summary['model']}: test F1 = {summary['test_f1_mean']} ± {summary['test_f1_std']}")
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
