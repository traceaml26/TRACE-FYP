"""Union check for E3: are the rings B2 linkage finds the same ones the GNN finds?

For each seed and overlap level, on the test attempts:
- which true rings GNN alone finds, which B2 linkage alone finds, both, either (the union = the
  best recall any fusion of the two could reach with these ring sets);
- what simply pooling both sets of predicted rings would cost in ring precision;
- one filtered pool: B2 groups kept only if at least one member is GNN-flagged (M >= theta_M).

theta_M and Leiden gamma come from validation exactly as in run_identifier_sweep.py. Test is only reported.
Diagnostic only: it does not change the E3 results.

python identifier_sweep/check_union_of_b2_linkage_and_gnn_rings.py \
  --scores <seed0.csv.gz> <seed1.csv.gz> <seed2.csv.gz> --overlay-dir <AMLWorld>/overlay \
  --patterns <AMLWorld>/HI-Small_Patterns.txt --out-dir results/<name>
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import identifier_sweep_library as lib  # noqa: E402
from run_identifier_sweep import GRIDS, LEVELS, tune  # noqa: E402

DATASET = "AMLworld"  # set from the patterns file name in main(), e.g. HI-Small or LI-Small


def run_seed(path: Path, seed: int, args, attempts: list) -> dict:
    tx = lib.load_edge_scores(path)
    windows = lib.split_windows(tx, None)
    win = {}
    for name in ("val", "test"):
        t = lib.window_transfers(tx, windows[name])
        view = lib.account_view(t)
        win[name] = {"t": t, "view": view, "active": set(view.index),
                     "laundering": set(view.index[view["y"] == 1]), "rings": lib.true_rings(attempts, windows[name])}
    val, test = win["val"], win["test"]
    theta_m, _ = lib.best_f1_threshold(val["view"]["M"].to_numpy(), val["view"]["y"].to_numpy())
    g_val = lib.FlaggedTransferGraph(val["t"], set(val["view"].index[val["view"]["M"].to_numpy() >= theta_m]))
    gamma, _ = tune([(g_val, val["rings"], val["laundering"])], "leiden")
    flagged = set(test["view"].index[test["view"]["M"].to_numpy() >= theta_m])
    gnn_pred = lib.FlaggedTransferGraph(test["t"], flagged).rings("leiden", gamma)
    truth, laund = test["rings"], test["laundering"]
    gnn = lib.ring_metrics(gnn_pred, truth, laund)
    out = {"seed": seed, "theta_M": theta_m, "gamma": gamma, "true_rings": len(truth), "levels": {}}
    print(f"seed {seed}: theta_M {theta_m:.3f}, gamma {gamma}, GNN finds {gnn['rings_found']}/{len(truth)}", flush=True)
    for lvl in args.levels:
        link = lib.build_linkage(args.overlay_dir / f"identifiers_p{lvl:03d}_s{seed}.csv.gz")
        b2_pred = lib.b2_rings(link, test["active"])
        b2 = lib.ring_metrics(b2_pred, truth, laund)
        fg, fb = gnn["_found"], b2["_found"]
        pooled = lib.ring_metrics(gnn_pred + b2_pred, truth, laund)
        b2_kept = [r for r in b2_pred if r & flagged]
        filtered = lib.ring_metrics(gnn_pred + b2_kept, truth, laund)
        row = {"gnn_found": int(fg.sum()), "b2_found": int(fb.sum()), "both": int((fg & fb).sum()),
               "only_gnn": int((fg & ~fb).sum()), "only_b2": int((~fg & fb).sum()), "neither": int((~fg & ~fb).sum()),
               "union_found": int((fg | fb).sum()),
               "gnn_precision": gnn["ring_precision"], "gnn_predicted_rings": gnn["predicted_rings"],
               "pooled_found": pooled["rings_found"], "pooled_precision": pooled["ring_precision"],
               "pooled_predicted_rings": pooled["predicted_rings"],
               "filtered_found": filtered["rings_found"], "filtered_precision": filtered["ring_precision"],
               "filtered_predicted_rings": filtered["predicted_rings"], "b2_groups_kept_by_filter": len(b2_kept)}
        out["levels"][lvl] = row
        print(f"  level {lvl:3d}%: GNN {row['gnn_found']}, B2 {row['b2_found']}, both {row['both']}, "
              f"only B2 {row['only_b2']}, union {row['union_found']} | pooled {row['pooled_found']} "
              f"(precision {row['pooled_precision']:.3f}) | filtered {row['filtered_found']} "
              f"(precision {row['filtered_precision']:.3f}, {row['filtered_predicted_rings']} rings)", flush=True)
    return out


def summary(runs: list, levels: list) -> str:
    def ms(key, lvl, d=1):
        v = np.array([r["levels"][lvl][key] for r in runs], dtype=float)
        return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"
    n = runs[0]["true_rings"]
    lines = [f"# E3 union check: B2 linkage rings vs GNN rings ({DATASET} test attempts)", "",
             f"Seeds {', '.join(str(r['seed']) for r in runs)} · {n} true test rings · mean ± sd over seeds · "
             "theta_M and Leiden gamma from validation (as in the main sweep).", "",
             "## Which rings each method finds", "",
             "| Level | GNN finds | B2 finds | Both | Only GNN | Only B2 | Neither | Union (ceiling) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for l in levels:
        lines.append(f"| {l}% | " + " | ".join(ms(k, l) for k in
                     ("gnn_found", "b2_found", "both", "only_gnn", "only_b2", "neither", "union_found")) + " |")
    lines += ["", "## What pooling the two ring sets would cost", "",
              "| Level | GNN alone: found / precision / rings | Pool all: found / precision / rings | "
              "Pool, B2 groups with ≥1 flagged member: found / precision / rings |",
              "| --- | --- | --- | --- |"]
    for l in levels:
        lines.append(f"| {l}% | {ms('gnn_found', l)} / {ms('gnn_precision', l, 3)} / {ms('gnn_predicted_rings', l, 0)} | "
                     f"{ms('pooled_found', l)} / {ms('pooled_precision', l, 3)} / {ms('pooled_predicted_rings', l, 0)} | "
                     f"{ms('filtered_found', l)} / {ms('filtered_precision', l, 3)} / {ms('filtered_predicted_rings', l, 0)} |")
    lines += ["", "Diagnostic only; the E3 results are unchanged."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True, type=Path)
    ap.add_argument("--overlay-dir", required=True, type=Path)
    ap.add_argument("--patterns", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--levels", nargs="+", type=int, default=list(LEVELS))
    args = ap.parse_args()
    global DATASET
    DATASET = args.patterns.name.split("_")[0]
    attempts = lib.parse_patterns(args.patterns)
    runs = []
    for p in args.scores:
        m = re.search(r"seed(\d+)", p.name)
        if not m:
            raise SystemExit(f"cannot read the seed from {p.name}")
        runs.append(run_seed(p, int(m.group(1)), args, attempts))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lib.save_json({"inputs": {"scores": [str(p) for p in args.scores], "overlay_dir": str(args.overlay_dir)},
                   "runs": runs}, args.out_dir / "union_check_results.json")
    (args.out_dir / "union_check_summary.md").write_text(summary(runs, args.levels))
    print(summary(runs, args.levels))


if __name__ == "__main__":
    main()
