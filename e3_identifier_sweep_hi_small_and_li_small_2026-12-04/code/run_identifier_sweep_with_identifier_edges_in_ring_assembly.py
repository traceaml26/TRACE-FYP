"""E3, option 1: shared identifiers used in ring assembly instead of (only) in account scoring.

MEGA still never sees identifiers. Per seed and overlap level:
  1. flagged     accounts with M >= theta_M (theta_M from validation, as in GNN alone);
  2. expansion   add active accounts that share a phone, device or email with a flagged account
                 (different owner) and have M >= alpha * theta_M;
  3. graph       transfers between them (weight = count) + shared-identifier edges
                 (weight = w_id * sum over shared values of 1 / (owners holding it - 1));
  4. rings       Leiden CPM with resolution gamma.
alpha, w_id and gamma are tuned on validation ring F1, pooled (mean) over the six levels, like the
fusion in run_identifier_sweep.py. alpha = 1 and w_id = 0 is exactly GNN alone, so it is in the grid.
The test split is only reported. Full TR@CE numbers are read from the main sweep's results JSON.

python identifier_sweep/run_identifier_sweep_with_identifier_edges_in_ring_assembly.py \
  --scores <seed0> <seed1> <seed2> --overlay-dir <AMLWorld>/overlay --patterns <AMLWorld>/HI-Small_Patterns.txt \
  --main-results results/identifier_sweep_e3_hi_small_mega_pna_3_seeds_overlay_v1_1/identifier_sweep_results.json \
  --out-dir results/<name>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import identifier_sweep_library as lib  # noqa: E402
from run_identifier_sweep import GRIDS, LEVELS, tune  # noqa: E402

ALPHAS = (1.0, 0.5, 0.25, 0.0)      # expansion floor = alpha * theta_M (1.0 = no expansion)
W_IDS = (0.0, 1.0, 3.0, 10.0)       # weight of identifier edges (0 = none)
T0 = time.time()
DATASET = "AMLworld"  # set from the patterns file name in main(), e.g. HI-Small or LI-Small


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


def window(tx, w, attempts, groups, wholly=False):
    t = lib.window_transfers(tx, w)
    view = lib.account_view(t)
    out = {"t": t, "view": view, "M": view["M"], "active": set(view.index),
           "laundering": set(view.index[view["y"] == 1]), "attempts": lib.true_rings(attempts, w),
           "groups": lib.true_rings(groups, w)}
    if wholly:
        out["attempts_wholly_in_test"] = lib.true_rings(attempts, w, wholly_inside=True)
    return out


def option1_rings(win, flagged, pairs, theta_m, alpha, w_id, gamma):
    f = lib.expand_flagged(flagged, win["M"], pairs, alpha * theta_m) if alpha < 1 else set(flagged)
    g = lib.FlaggedTransferAndIdentifierGraph(win["t"], f, pairs, w_id)
    return g.rings("leiden", gamma), len(f)


def run_seed(path: Path, seed: int, args, attempts, groups) -> dict:
    tx = lib.load_edge_scores(path)
    windows = lib.split_windows(tx, None)
    val = window(tx, windows["val"], attempts, groups)
    test = window(tx, windows["test"], attempts, groups, wholly=True)
    theta_m, _ = lib.best_f1_threshold(val["view"]["M"].to_numpy(), val["view"]["y"].to_numpy())
    fl_val = set(val["view"].index[val["M"].to_numpy() >= theta_m])
    fl_test = set(test["view"].index[test["M"].to_numpy() >= theta_m])
    gamma_gnn, _ = tune([(lib.FlaggedTransferGraph(val["t"], fl_val), val["attempts"], val["laundering"])], "leiden")
    gnn_pred = lib.FlaggedTransferGraph(test["t"], fl_test).rings("leiden", gamma_gnn)
    gnn = lib.ring_metrics(gnn_pred, test["attempts"], test["laundering"], flagged=len(fl_test))

    # sanity: option 1 with alpha 1, w_id 0 must reproduce GNN alone exactly
    same, _ = option1_rings(test, fl_test, pd.DataFrame({"lo": [], "hi": [], "w": []}), theta_m, 1.0, 0.0, gamma_gnn)
    assert sorted(map(sorted, same)) == sorted(map(sorted, gnn_pred)), "option 1 at alpha 1, w_id 0 differs from GNN alone"
    log(f"seed {seed}: theta_M {theta_m:.3f}, GNN gamma {gamma_gnn}, GNN finds {gnn['rings_found']}/{gnn['true_rings']} "
        "(option 1 with no identifiers reproduces it exactly)")

    pairs, b2 = {}, {}
    for lvl in args.levels:
        link = lib.build_linkage(args.overlay_dir / f"identifiers_p{lvl:03d}_s{seed}.csv.gz")
        pairs[lvl] = {"val": lib.identifier_pairs(link, val["active"]), "test": lib.identifier_pairs(link, test["active"])}
        b2[lvl] = lib.ring_metrics(lib.b2_rings(link, test["active"]), test["attempts"], test["laundering"])
    log(f"seed {seed}: identifier pairs per level (val) " +
        " ".join(f"{l}%:{len(pairs[l]['val']):,}" for l in args.levels))

    grid = []
    for alpha in ALPHAS:
        for w_id in W_IDS:
            graphs = []
            for lvl in args.levels:
                f = lib.expand_flagged(fl_val, val["M"], pairs[lvl]["val"], alpha * theta_m) if alpha < 1 else fl_val
                graphs.append(lib.FlaggedTransferAndIdentifierGraph(val["t"], f, pairs[lvl]["val"], w_id))
            for gamma in GRIDS["leiden"]:
                f1 = [lib.ring_metrics(g.rings("leiden", gamma), val["attempts"], val["laundering"])["ring_f1"]
                      for g in graphs]
                grid.append({"alpha": alpha, "w_id": w_id, "gamma": gamma, "mean_val_ring_f1": float(np.mean(f1)),
                             "val_ring_f1_by_level": dict(zip(args.levels, map(float, f1)))})
    best = max(grid, key=lambda r: r["mean_val_ring_f1"])  # first of equal maxima: simplest setting
    gnn_row = next(r for r in grid if r["alpha"] == 1.0 and r["w_id"] == 0.0 and r["gamma"] == gamma_gnn)
    log(f"seed {seed}: chosen alpha {best['alpha']}, w_id {best['w_id']}, gamma {best['gamma']} "
        f"(val ring F1 {best['mean_val_ring_f1']:.3f} vs GNN-alone setting {gnn_row['mean_val_ring_f1']:.3f})")

    levels = {}
    for lvl in args.levels:
        pred, n_flag = option1_rings(test, fl_test, pairs[lvl]["test"], theta_m, best["alpha"], best["w_id"], best["gamma"])
        levels[lvl] = {"b2": b2[lvl], **{f"option1/{k}": lib.ring_metrics(pred, test[k], test["laundering"], flagged=n_flag)
                                        for k in ("attempts", "groups", "attempts_wholly_in_test")}}
        o = levels[lvl]["option1/attempts"]
        log(f"seed {seed} level {lvl:3d}%: option 1 finds {o['rings_found']}/{o['true_rings']} "
            f"(precision {o['ring_precision']:.3f}, {o['predicted_rings']} rings, {n_flag} accounts) | "
            f"GNN {gnn['rings_found']} | B2 {b2[lvl]['rings_found']}")
    gnn_views = {k: lib.ring_metrics(gnn_pred, test[k], test["laundering"], flagged=len(fl_test))
                 for k in ("groups", "attempts_wholly_in_test")}
    return {"seed": seed, "theta_M": theta_m, "gamma_gnn": gamma_gnn, "chosen": best, "gnn_alone_setting_on_val": gnn_row,
            "tuning_grid": grid, "gnn": gnn, "gnn_views": gnn_views, "levels": levels}


def targets(runs, levels, low_levels, boot=2000):
    hi, lo = max(levels), min(levels)
    F = lambda r, l: r["levels"][l]["option1/attempts"]["_found"]  # noqa: E731
    B = lambda r, l: r["levels"][l]["b2"]["_found"]  # noqa: E731

    def t1(r, idx):
        return F(r, lo)[idx].mean() / F(r, hi)[idx].mean() if F(r, hi)[idx].mean() > 0 else np.nan

    def t2(r, idx):
        v = [(F(r, l)[idx] & ~B(r, l)[idx]).sum() / (~B(r, l)[idx]).sum() for l in low_levels if (~B(r, l)[idx]).any()]
        return np.mean(v) if v else np.nan

    k = len(F(runs[0], hi))
    full = np.arange(k)
    a = [t1(r, full) for r in runs]
    b = [t2(r, full) for r in runs]
    rng = np.random.default_rng(0)
    bs1, bs2 = [], []
    for _ in range(boot):
        idx = rng.integers(0, k, k)
        bs1.append(np.nanmean([t1(r, idx) for r in runs]))
        bs2.append(np.nanmean([t2(r, idx) for r in runs]))
    return {"target_1": {"per_seed": a, "mean": float(np.nanmean(a)), "sd": float(np.nanstd(a, ddof=1)),
                         "ci95": [float(np.nanpercentile(bs1, 2.5)), float(np.nanpercentile(bs1, 97.5))], "pass_if": ">= 0.70"},
            "target_2": {"per_seed": b, "mean": float(np.nanmean(b)), "sd": float(np.nanstd(b, ddof=1)),
                         "ci95": [float(np.nanpercentile(bs2, 2.5)), float(np.nanpercentile(bs2, 97.5))],
                         "levels": low_levels, "pass_if": ">= 0.30"}}


def ms(vals, d=3):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def write_summary(runs, main, levels, tg, out: Path):
    n = runs[0]["gnn"]["true_rings"]
    mr = {r["seed"]: r for r in main["runs"]}

    def full_trace(r, l, key="test/leiden/attempts", m="ring_recall"):
        return mr[r["seed"]]["levels"][str(l)]["full_trace"][key][m]

    L = [f"# E3 option 1: shared identifiers as edges in ring assembly ({DATASET})", "",
         f"Seeds {', '.join(str(r['seed']) for r in runs)} · {n} true test rings · mean ± sd over seeds · "
         "theta_M, alpha, w_id and gamma from validation (pooled over levels); test only reported.", "",
         "## Ring recall on test rings (count = mean rings found)", "",
         "| Level | B2 linkage alone | GNN alone | Full TR@CE (account fusion) | Option 1 (identifier edges) |",
         "| --- | --- | --- | --- | --- |"]
    for l in levels:
        b = [r["levels"][l]["b2"] for r in runs]
        o = [r["levels"][l]["option1/attempts"] for r in runs]
        g = [r["gnn"] for r in runs]
        L.append(f"| {l}% | {ms([x['ring_recall'] for x in b])} ({np.mean([x['rings_found'] for x in b]):.0f}) | "
                 f"{ms([x['ring_recall'] for x in g])} ({np.mean([x['rings_found'] for x in g]):.0f}) | "
                 f"{ms([full_trace(r, l) for r in runs])} ({np.mean([full_trace(r, l, m='rings_found') for r in runs]):.0f}) | "
                 f"**{ms([x['ring_recall'] for x in o])} ({np.mean([x['rings_found'] for x in o]):.0f})** |")
    L += ["", "## Ring precision and size of the case list", "",
          "| Level | GNN alone: precision / rings | Full TR@CE: precision / rings | Option 1: precision / rings / purity |",
          "| --- | --- | --- | --- |"]
    for l in levels:
        o = [r["levels"][l]["option1/attempts"] for r in runs]
        g = [r["gnn"] for r in runs]
        L.append(f"| {l}% | {ms([x['ring_precision'] for x in g])} / {np.mean([x['predicted_rings'] for x in g]):.0f} | "
                 f"{ms([full_trace(r, l, m='ring_precision') for r in runs])} / "
                 f"{np.mean([full_trace(r, l, m='predicted_rings') for r in runs]):.0f} | "
                 f"{ms([x['ring_precision'] for x in o])} / {np.mean([x['predicted_rings'] for x in o]):.0f} / "
                 f"{ms([x['mean_ring_purity'] for x in o])} |")
    L += ["", "## Targets (option 1)", "",
          f"- Target 1, recall at 0% ÷ at 100%: {tg['target_1']['mean']:.3f} ± {tg['target_1']['sd']:.3f}, "
          f"95% interval [{tg['target_1']['ci95'][0]:.3f}, {tg['target_1']['ci95'][1]:.3f}] (pass if ≥ 0.70).",
          f"- Target 2, share of B2-missed rings found (levels {tg['target_2']['levels']}): "
          f"{tg['target_2']['mean']:.3f} ± {tg['target_2']['sd']:.3f}, 95% interval "
          f"[{tg['target_2']['ci95'][0]:.3f}, {tg['target_2']['ci95'][1]:.3f}] (pass if ≥ 0.30).", "",
          "## Extra views: ring recall", "",
          "| Level | Merged groups: GNN / Option 1 | Wholly in test: GNN / Option 1 |", "| --- | --- | --- |"]
    for l in levels:
        L.append(f"| {l}% | {ms([r['gnn_views']['groups']['ring_recall'] for r in runs])} / "
                 f"{ms([r['levels'][l]['option1/groups']['ring_recall'] for r in runs])} | "
                 f"{ms([r['gnn_views']['attempts_wholly_in_test']['ring_recall'] for r in runs])} / "
                 f"{ms([r['levels'][l]['option1/attempts_wholly_in_test']['ring_recall'] for r in runs])} |")
    L += ["", "## Chosen on validation", "", "| Seed | theta_M | alpha (expansion floor = alpha·theta_M) | w_id | gamma | "
          "val ring F1 (chosen) | val ring F1 (GNN-alone setting) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in runs:
        c = r["chosen"]
        L.append(f"| {r['seed']} | {r['theta_M']:.3f} | {c['alpha']} | {c['w_id']} | {c['gamma']} | "
                 f"{c['mean_val_ring_f1']:.3f} | {r['gnn_alone_setting_on_val']['mean_val_ring_f1']:.3f} |")
    L += ["", "Check: with alpha 1 and w_id 0 the code reproduces GNN alone exactly (asserted for every seed)."]
    (out / "identifier_edges_in_ring_assembly_summary.md").write_text("\n".join(L) + "\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True, type=Path)
    ap.add_argument("--overlay-dir", required=True, type=Path)
    ap.add_argument("--patterns", required=True, type=Path)
    ap.add_argument("--main-results", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--levels", nargs="+", type=int, default=list(LEVELS))
    args = ap.parse_args()
    args.levels = sorted(args.levels, reverse=True)
    global DATASET
    DATASET = args.patterns.name.split("_")[0]
    attempts = lib.parse_patterns(args.patterns)
    groups = lib.attach_groups(attempts, args.overlay_dir / "rings.csv")
    report = lib.load_overlay_report(args.overlay_dir / "overlay_report.csv")
    main_res = json.loads(args.main_results.read_text())
    runs = []
    for p in args.scores:
        m = re.search(r"seed(\d+)", p.name)
        if not m:
            raise SystemExit(f"cannot read the seed from {p.name}")
        runs.append(run_seed(p, int(m.group(1)), args, attempts, groups))
    share = report[report["seed"].isin([r["seed"] for r in runs])].groupby("level")["pairs_sharing_an_identifier_pct"].mean()
    low = [l for l in args.levels if l in share.index and share[l] < 50]
    tg = targets(runs, args.levels, low)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def strip(o):
        if isinstance(o, dict):
            return {str(k): strip(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    lib.save_json({"design": __doc__, "grids": {"alpha": ALPHAS, "w_id": W_IDS, "gamma": GRIDS["leiden"]},
                   "inputs": {k: str(v) for k, v in vars(args).items()}, "targets": tg, "runs": strip(runs),
                   "runtime_seconds": time.time() - T0},
                  args.out_dir / "identifier_edges_in_ring_assembly_results.json")
    print(write_summary(runs, main_res, args.levels, tg, args.out_dir))


if __name__ == "__main__":
    main()
