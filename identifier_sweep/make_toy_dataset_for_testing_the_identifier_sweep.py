"""Make FAKE MEGA score exports from the real HI-Small CSV, only to test the sweep end to end.

NOT A RESULT. The scores are random numbers drawn from each transfer's own label, so the GNN line
they produce means nothing. Everything else (transfers, patterns, identifier overlay) is real, so
this exercises every step of run_identifier_sweep.py on the full-size data before the real export.

Split: by day from the first transaction, train days 0-5 (1-6 Sep), validation 6-7 (7-8 Sep),
test 8+ (9-18 Sep), as in the E3 explainer. MEGA's own export defines the real split.

  python identifier_sweep/make_toy_dataset_for_testing_the_identifier_sweep.py \\
      --transactions HI-Small_Trans.csv --out-dir /tmp/fake_scores --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["timestamp", "from_bank", "from_account", "to_bank", "to_account", "amount_received",
        "receiving_currency", "amount_paid", "payment_currency", "payment_format", "is_laundering"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transactions", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--unscored-share", type=float, default=0.01, help="transfers left without M, as in MEGA's eval")
    ap.add_argument("--patterns", type=Path, help="with --missed-ring-share: the patterns file")
    ap.add_argument("--missed-ring-share", type=float, default=0.0,
                    help="share of attempts whose laundering transfers get innocent-looking scores, so the fake "
                         "GNN misses whole rings (tests whether L and N rescue them)")
    args = ap.parse_args()

    raw = pd.read_csv(args.transactions, dtype=str, keep_default_na=False, header=0, names=COLS)
    raw.insert(0, "tx_id", np.arange(len(raw)))
    t = pd.to_datetime(raw["timestamp"], format="%Y/%m/%d %H:%M")
    day = ((t - t.min()).dt.total_seconds() // 86400).astype(int)
    raw["split"] = np.where(day >= 8, "test", np.where(day >= 6, "val", "train"))
    raw = raw[raw["split"] != "train"].reset_index(drop=True)
    y = raw["is_laundering"].astype(int).to_numpy()
    attempts = []
    if args.missed_ring_share > 0:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import identifier_sweep_library as lib
        attempts = lib.parse_patterns(args.patterns)
        src = lib.account_keys(raw["from_bank"], raw["from_account"]).to_numpy()
        dst = lib.account_keys(raw["to_bank"], raw["to_account"]).to_numpy()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for s in args.seeds:
        rng = np.random.default_rng(100 + s)
        m = np.where(y == 1, rng.beta(2.0, 1.2, len(y)), rng.beta(0.3, 60.0, len(y)))
        if attempts:
            pick = rng.random(len(attempts)) < args.missed_ring_share
            missed = set().union(*[set(a["src"]) | set(a["dst"]) for a, p in zip(attempts, pick) if p])
            hide = (y == 1) & pd.Series(src).isin(missed).to_numpy() & pd.Series(dst).isin(missed).to_numpy()
            m[hide] = rng.beta(0.3, 60.0, hide.sum())
            print(f"seed {s}: {pick.sum()} attempts hidden from the fake GNN ({hide.sum():,} laundering transfers)")
        m[rng.random(len(y)) < args.unscored_share] = np.nan
        out = raw.assign(M=m, draws_scored=(~np.isnan(m)).astype(int))
        path = args.out_dir / f"FAKE_NOT_A_RESULT_mega_pna_hi_small_seed{s}_edge_scores_val_test.csv.gz"
        out.to_csv(path, index=False, float_format="%.6g")
        print(f"wrote {path}: {len(out):,} rows ({(out['split'] == 'val').sum():,} val, "
              f"{(out['split'] == 'test').sum():,} test)")


if __name__ == "__main__":
    main()
