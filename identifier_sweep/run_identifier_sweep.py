"""TR@CE E3, identifier sweep on AMLworld: ring recall as shared identifiers fall from 100% to 0%.

Design: identifier_sweep_E3_explained_v3.pdf (4 Dec 2026). Definitions: identifier_sweep_library.py.

Inputs
  --scores       MEGA score exports, one per seed (export_mega_pna_edge_scores_from_checkpoint.py);
                 MEGA seed i is paired with overlay seed i (seed read from the file name)
  --overlay-dir  identifier overlay v1.1: identifiers_p<level>_s<seed>.csv.gz, rings.csv,
                 overlay_report.csv
  --patterns     HI-Small_Patterns.txt (true rings = the 370 laundering attempts)

What it does, per seed (v3 section 7)
  1. M per account = highest M among its scored transfers, separately for validation and test.
  2. GNN alone: theta_M = best account F1 on validation; Leiden's CPM gamma (and Louvain's
     resolution) by ring F1 on validation; then test. Identical at every level.
  3. Per level: B2 links (shared values across owners), union-find groups, L and N.
  4. Fusion fitted once on validation, pooled over the six levels, with theta_s and gamma
     (mean validation ring F1 over levels); the same without N (ablation). Then frozen.
  5. Test at every level for B2, GNN alone, full TR@CE and the ablation; extra views below.
  Nothing is ever tuned on test.

Outputs (--out-dir)
  identifier_sweep_results.json   everything, per seed, level, method and view
  identifier_sweep_summary.md     the tables to read first

Extra views (v3 section 8, plus two checks from the 4 Dec review)
  merged groups as the ring unit; the attempts wholly inside test; test before 11 September;
  theta = 0.5; fusion fitted per level (check of the pooled fit); bootstrap 95% intervals over
  test rings for both targets.

Example
  python identifier_sweep/run_identifier_sweep.py \\
      --scores scores/mega_pna_hi_small_seed0_epoch39_edge_scores_val_test.csv.gz \\
               scores/mega_pna_hi_small_seed1_epoch27_edge_scores_val_test.csv.gz \\
               scores/mega_pna_hi_small_seed2_epoch35_edge_scores_val_test.csv.gz \\
      --overlay-dir AMLWorld/overlay --patterns AMLWorld/HI-Small_Patterns.txt \\
      --out-dir results/identifier_sweep_e3_hi_small_mega_pna_3_seeds_overlay_v1_1
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import identifier_sweep_library as lib  # noqa: E402

LEVELS = (100, 75, 50, 25, 10, 0)
GRIDS = {"leiden": (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0),  # CPM resolution gamma
         "louvain": (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)}                  # modularity resolution
VARIANTS = {"full_trace": ["M", "L", "logN"], "full_trace_without_N": ["M", "L"]}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


def tune(cases: list, alg: str) -> tuple[float, list]:
    """Resolution with the best mean ring F1 over the validation cases (graph, truth, laundering)."""
    grid = []
    for r in GRIDS[alg]:
        f1 = [lib.ring_metrics(g.rings(alg, r), truth, laund)["ring_f1"] for g, truth, laund in cases]
        grid.append({"resolution": r, "mean_val_ring_f1": float(np.mean(f1))})
    best = max(grid, key=lambda row: row["mean_val_ring_f1"])  # first of equal maxima: the smallest
    return best["resolution"], grid


def evaluate(win: dict, scores: np.ndarray, theta: float, res: dict, truths: list[str], algs=("leiden", "louvain")):
    flagged = set(win["view"].index[scores >= theta])
    g = lib.FlaggedTransferGraph(win["t"], flagged)
    out = {}
    for alg in algs:
        pred = g.rings(alg, res[alg])
        for tname in truths:
            out[f"{alg}/{tname}"] = lib.ring_metrics(pred, win[tname], win["laundering"], flagged=len(flagged))
    return out


def run_seed(score_path: Path, seed: int, args, attempts: list, groups: list, report: pd.DataFrame) -> dict:
    tx = lib.load_edge_scores(score_path)
    windows = lib.split_windows(tx, None if args.test_cut == "none" else args.test_cut)
    win = {}
    for name, w in windows.items():
        t = lib.window_transfers(tx, w)
        view = lib.account_view(t)
        win[name] = {"t": t, "view": view, "active": set(view.index), "laundering": set(view.index[view["y"] == 1]),
                     "attempts": lib.true_rings(attempts, w), "groups": lib.true_rings(groups, w)}
    win["test"]["attempts_wholly_in_test"] = lib.true_rings(attempts, windows["test"], wholly_inside=True)
    truths = {"val": ["attempts"], "test": ["attempts", "groups", "attempts_wholly_in_test"], "test_before_cut": ["attempts"]}
    info = {name: {"start": str(windows[name].start), "end": str(windows[name].end), "transfers": len(win[name]["t"]),
                   "transfers_scored": int(win[name]["t"]["M"].notna().sum()),
                   "active_accounts": len(win[name]["view"]), "laundering_accounts": len(win[name]["laundering"]),
                   **{f"true_rings_{k}": len(win[name][k]) for k in truths[name]}} for name in win}
    log(f"seed {seed}: " + "; ".join(f"{n} {i['transfers']:,} transfers, {i['true_rings_attempts']} rings"
                                     for n, i in info.items()))
    other_windows = [n for n in win if n != "val"]

    # ---- GNN alone (identical at every level)
    val = win["val"]
    theta_m, f1_m = lib.best_f1_threshold(val["view"]["M"].to_numpy(), val["view"]["y"].to_numpy())
    g_val = lib.FlaggedTransferGraph(val["t"], set(val["view"].index[val["view"]["M"].to_numpy() >= theta_m]))
    gnn_res, gnn_grid = {}, {}
    for alg in GRIDS:
        gnn_res[alg], gnn_grid[alg] = tune([(g_val, val["attempts"], val["laundering"])], alg)
    gnn_eval = {}
    for n in other_windows:
        gnn_eval.update({f"{n}/{k}": v for k, v in evaluate(win[n], win[n]["view"]["M"].to_numpy(), theta_m,
                                                            gnn_res, truths[n]).items()})
    gnn_eval.update({f"test/theta_0.5/{k}": v for k, v in evaluate(win["test"], win["test"]["view"]["M"].to_numpy(),
                                                                   0.5, gnn_res, ["attempts"], ("leiden",)).items()})
    log(f"seed {seed}: GNN alone theta_M {theta_m:.3f} (val account F1 {f1_m:.3f}), gamma {gnn_res['leiden']}, "
        f"test ring recall {gnn_eval['test/leiden/attempts']['ring_recall']:.3f}")

    # ---- identifiers per level: B2, L, N
    feats, levels_out = {}, {}
    for lvl in args.levels:
        path = args.overlay_dir / f"identifiers_p{lvl:03d}_s{seed}.csv.gz"
        link = lib.build_linkage(path)
        feats[lvl] = {n: lib.features(win[n]["view"], link) for n in win}
        b2 = {}
        for n in other_windows:
            pred = lib.b2_rings(link, win[n]["active"])
            for tname in truths[n]:
                b2[f"{n}/{tname}"] = lib.ring_metrics(pred, win[n][tname], win[n]["laundering"])
        share = report[(report["level"] == lvl) & (report["seed"] == seed)]["pairs_sharing_an_identifier_pct"]
        levels_out[lvl] = {"identifier_file": path.name, "measured_pair_share_pct": float(share.iloc[0]) if len(share) else None,
                           "owners": link.owner_check, "shared_values": int(link.shared["value"].nunique()),
                           "accounts_with_N_above_0": int((link.n_other_owners > 0).sum()),
                           "b2_groups_all_accounts": len(link.groups), "b2_linkage_alone": b2}
        log(f"seed {seed} level {lvl:3d}%: B2 test ring recall {b2['test/attempts']['ring_recall']:.3f} "
            f"({b2['test/attempts']['rings_found']}/{b2['test/attempts']['true_rings']}), "
            f"{len(link.groups):,} B2 groups")

    # ---- fusion, pooled over levels, fitted on validation only
    y_val = val["view"]["y"].to_numpy()
    fusion = {}
    for variant, cols in VARIANTS.items():
        X = np.vstack([feats[l]["val"][cols].to_numpy() for l in args.levels])
        y = np.concatenate([y_val] * len(args.levels))
        w = lib.fit_logistic(X, y)
        theta_s, f1_s = lib.best_f1_threshold(lib.apply_logistic(w, X), y)
        cases = []
        for l in args.levels:
            s = lib.apply_logistic(w, feats[l]["val"][cols].to_numpy())
            cases.append((lib.FlaggedTransferGraph(val["t"], set(val["view"].index[s >= theta_s])),
                          val["attempts"], val["laundering"]))
        res, grid = {}, {}
        for alg in GRIDS:
            res[alg], grid[alg] = tune(cases, alg)
        fusion[variant] = {"weights": dict(zip([f"w_{c}" for c in cols] + ["b"], w.round(4).tolist())),
                           "theta_s": theta_s, "val_account_f1_pooled": f1_s, "resolution": res, "tuning_grid": grid}
        for l in args.levels:
            ev = {}
            for n in other_windows:
                s = lib.apply_logistic(w, feats[l][n][cols].to_numpy())
                ev.update({f"{n}/{k}": v for k, v in evaluate(win[n], s, theta_s, res, truths[n]).items()})
            s = lib.apply_logistic(w, feats[l]["test"][cols].to_numpy())
            ev.update({f"test/theta_0.5/{k}": v for k, v in evaluate(win["test"], s, 0.5, res, ["attempts"], ("leiden",)).items()})
            levels_out[l][variant] = ev
        log(f"seed {seed} {variant}: weights {fusion[variant]['weights']}, theta_s {theta_s:.3f}, gamma {res['leiden']}; "
            "test ring recall by level " + " ".join(f"{l}%:{levels_out[l][variant]['test/leiden/attempts']['ring_recall']:.3f}"
                                                    for l in args.levels))

    # ---- check: fusion fitted per level (a bank tunes on its own data at its own sharing level)
    cols = VARIANTS["full_trace"]
    for l in args.levels:
        X = feats[l]["val"][cols].to_numpy()
        w = lib.fit_logistic(X, y_val)
        theta_l, _ = lib.best_f1_threshold(lib.apply_logistic(w, X), y_val)
        s = lib.apply_logistic(w, feats[l]["test"][cols].to_numpy())
        ev = evaluate(win["test"], s, theta_l, fusion["full_trace"]["resolution"], ["attempts"], ("leiden",))
        levels_out[l]["full_trace_fusion_fitted_per_level"] = {
            "weights": dict(zip([f"w_{c}" for c in cols] + ["b"], w.round(4).tolist())), "theta_s": theta_l,
            **{f"test/{k}": v for k, v in ev.items()}}

    return {"seed": seed, "score_file": str(score_path), "windows": info,
            "gnn_alone": {"theta_M": theta_m, "val_account_f1": f1_m, "resolution": gnn_res, "tuning_grid": gnn_grid,
                          "eval": gnn_eval},
            "fusion": fusion, "levels": levels_out}


# ------------------------------------------------------------------------- targets and summary

def found(run: dict, method: str, level: int, key: str = "test/leiden/attempts") -> np.ndarray:
    if method == "gnn_alone":
        return run["gnn_alone"]["eval"][key]["_found"]
    if method == "b2_linkage_alone":
        return run["levels"][level]["b2_linkage_alone"]["test/attempts"]["_found"]
    return run["levels"][level][method][key]["_found"]


def targets(runs: list, low_levels: list, method: str, boot: int) -> dict:
    hi, lo = max(LEVELS_USED), min(LEVELS_USED)
    t1 = [found(r, method, lo).mean() / found(r, method, hi).mean() if found(r, method, hi).mean() > 0 else np.nan
          for r in runs]
    counts = [f"{int(found(r, method, lo).sum())} of {len(found(r, method, lo))} at {lo}% vs "
              f"{int(found(r, method, hi).sum())} at {hi}%" for r in runs]

    def recovered(r, idx=None):
        vals = []
        for l in low_levels:
            b2, tr = found(r, "b2_linkage_alone", l), found(r, method, l)
            if idx is not None:
                b2, tr = b2[idx], tr[idx]
            missed = ~b2
            vals.append((tr & missed).sum() / missed.sum() if missed.any() else np.nan)
        return float(np.nanmean(vals)) if vals else np.nan

    t2 = [recovered(r) for r in runs]
    out = {"target_1_recall_at_lowest_over_highest_level": {"per_seed": t1, "mean": float(np.nanmean(t1)),
                                                            "sd": float(np.nanstd(t1, ddof=1)) if len(t1) > 1 else None,
                                                            "counts_per_seed": counts, "pass_if": ">= 0.70"},
           "target_2_share_of_b2_missed_rings_found": {"per_seed": t2, "mean": float(np.nanmean(t2)),
                                                       "sd": float(np.nanstd(t2, ddof=1)) if len(t2) > 1 else None,
                                                       "levels_averaged": low_levels, "pass_if": ">= 0.30"}}
    n = {len(found(r, method, hi)) for r in runs}
    if boot and len(n) == 1:
        rng = np.random.default_rng(0)
        k = n.pop()
        b1, b2s = [], []
        for _ in range(boot):
            idx = rng.integers(0, k, k)
            ratios = [found(r, method, lo)[idx].mean() / found(r, method, hi)[idx].mean()
                      for r in runs if found(r, method, hi)[idx].mean() > 0]
            b1.append(np.mean(ratios) if ratios else np.nan)
            b2s.append(np.nanmean([recovered(r, idx) for r in runs]))
        out["target_1_recall_at_lowest_over_highest_level"]["bootstrap_95ci_over_test_rings"] = \
            [float(np.nanpercentile(b1, 2.5)), float(np.nanpercentile(b1, 97.5))]
        out["target_2_share_of_b2_missed_rings_found"]["bootstrap_95ci_over_test_rings"] = \
            [float(np.nanpercentile(b2s, 2.5)), float(np.nanpercentile(b2s, 97.5))]
    return out


def cell(vals: list, counts: list | None = None, d: int = 3) -> str:
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    if not vals:
        return "n/a"
    s = f"{np.mean(vals):.{d}f}" + (f" ± {np.std(vals, ddof=1):.{d}f}" if len(vals) > 1 else "")
    if counts:
        f, t = np.mean([c[0] for c in counts]), counts[0][1]
        s += f" ({f:.0f}/{t})"
    return s


def metric(r: dict, method: str, level: int, key: str, m: str):
    if method == "gnn_alone":
        d = r["gnn_alone"]["eval"].get(key)
    elif method == "b2_linkage_alone":
        d = r["levels"][level]["b2_linkage_alone"].get(key.replace("leiden/", "").replace("louvain/", ""))
    elif method == "full_trace_fusion_fitted_per_level":
        d = r["levels"][level][method].get(key)
    else:
        d = r["levels"][level][method].get(key)
    return d[m] if d else None


def table(runs, title, key, m="ring_recall", methods=None, with_counts=True) -> list[str]:
    methods = methods or [("b2_linkage_alone", "B2 linkage alone"), ("gnn_alone", "GNN alone"),
                          ("full_trace", "Full TR@CE"), ("full_trace_without_N", "Full TR@CE without N")]
    lines = [f"### {title}", "", "| Level p | Measured pair share | " + " | ".join(n for _, n in methods) + " |",
             "| --- | --- | " + " | ".join("---" for _ in methods) + " |"]
    for l in LEVELS_USED:
        share = [r["levels"][l]["measured_pair_share_pct"] for r in runs]
        row = [f"{l}%", f"{np.mean([s for s in share if s is not None]):.2f}%" if any(s is not None for s in share) else "n/a"]
        for meth, _ in methods:
            vals = [metric(r, meth, l, key, m) for r in runs]
            cnt = None
            if with_counts and m == "ring_recall":
                cnt = [(metric(r, meth, l, key, "rings_found"), metric(r, meth, l, key, "true_rings")) for r in runs]
                cnt = None if any(c[0] is None for c in cnt) else cnt
            row.append(cell(vals, cnt, 0 if m in ("predicted_rings", "flagged_accounts") else 3))
        lines.append("| " + " | ".join(row) + " |")
    return lines + [""]


def write_summary(runs, tg, out: Path, args, low_levels):
    k = "test/leiden/attempts"
    L = ["# Identifier sweep (E3): results", "",
         f"Seeds {', '.join(str(r['seed']) for r in runs)} (MEGA seed i with overlay seed i) · mean ± sd over seeds · "
         "(rings found / true test rings, mean over seeds) · Leiden unless noted · fitted on validation, reported on test.", "",
         f"Test rings (attempts): {runs[0]['windows']['test']['true_rings_attempts']} · merged groups: "
         f"{runs[0]['windows']['test']['true_rings_groups']} · attempts wholly in test: "
         f"{runs[0]['windows']['test']['true_rings_attempts_wholly_in_test']} · validation rings: "
         f"{runs[0]['windows']['val']['true_rings_attempts']}", ""]
    L += table(runs, "Ring recall on test rings (main result)", k)
    L += ["## Targets (proposal section 8)", ""]
    for meth, name in (("full_trace", "Full TR@CE"), ("full_trace_without_N", "Full TR@CE without N (ablation)")):
        t1 = tg[meth]["target_1_recall_at_lowest_over_highest_level"]
        t2 = tg[meth]["target_2_share_of_b2_missed_rings_found"]
        ci1, ci2 = t1.get("bootstrap_95ci_over_test_rings"), t2.get("bootstrap_95ci_over_test_rings")
        L += [f"**{name}**", "",
              f"- Target 1, recall at {min(LEVELS_USED)}% ÷ recall at {max(LEVELS_USED)}%: {t1['mean']:.3f}"
              + (f" ± {t1['sd']:.3f}" if t1["sd"] is not None else "")
              + (f", 95% interval over test rings [{ci1[0]:.3f}, {ci1[1]:.3f}]" if ci1 else "")
              + f" (pass if ≥ 0.70). Counts: {'; '.join(t1['counts_per_seed'])}.",
              f"- Target 2, share of rings B2 misses that it finds, mean over levels {low_levels}: {t2['mean']:.3f}"
              + (f" ± {t2['sd']:.3f}" if t2["sd"] is not None else "")
              + (f", 95% interval [{ci2[0]:.3f}, {ci2[1]:.3f}]" if ci2 else "") + " (pass if ≥ 0.30).", ""]
    L += table(runs, "Ring precision on test (share of predicted rings that match a true ring)", k, "ring_precision")
    L += table(runs, "Mean ring purity (share of laundering accounts in predicted rings)", k, "mean_ring_purity")
    L += table(runs, "Predicted rings", k, "predicted_rings")
    L += table(runs, "Flagged test accounts", k, "flagged_accounts",
               [("gnn_alone", "GNN alone"), ("full_trace", "Full TR@CE"), ("full_trace_without_N", "Full TR@CE without N")])
    L += ["## Extra views", ""]
    L += table(runs, "Louvain instead of Leiden (ring recall)", "test/louvain/attempts", methods=[
        ("gnn_alone", "GNN alone"), ("full_trace", "Full TR@CE"), ("full_trace_without_N", "Full TR@CE without N")])
    L += table(runs, "Merged groups as the ring unit (ring recall)", "test/leiden/groups")
    L += table(runs, "Merged groups as the ring unit (ring precision)", "test/leiden/groups", "ring_precision")
    L += table(runs, "Attempts wholly inside the test split (ring recall)", "test/leiden/attempts_wholly_in_test")
    if "test_before_cut" in runs[0]["windows"]:
        L += table(runs, f"Test before {args.test_cut} only (ring recall)", "test_before_cut/leiden/attempts")
    L += table(runs, "Threshold 0.5 instead of the best-F1 cut (ring recall)", "test/theta_0.5/leiden/attempts", methods=[
        ("gnn_alone", "GNN alone"), ("full_trace", "Full TR@CE"), ("full_trace_without_N", "Full TR@CE without N")])
    L += table(runs, "Check: fusion fitted per level instead of pooled (ring recall)", k, methods=[
        ("full_trace", "Full TR@CE, pooled fit"), ("full_trace_fusion_fitted_per_level", "Full TR@CE, fitted per level")])
    L += ["## Fitted on validation", "", "| Seed | θ_M | γ GNN alone | Fusion weights (with N) | θ_s | γ | Fusion weights (without N) | θ_s | γ |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in runs:
        f, g = r["fusion"]["full_trace"], r["fusion"]["full_trace_without_N"]
        L.append(f"| {r['seed']} | {r['gnn_alone']['theta_M']:.3f} | {r['gnn_alone']['resolution']['leiden']} | "
                 f"{f['weights']} | {f['theta_s']:.3f} | {f['resolution']['leiden']} | {g['weights']} | "
                 f"{g['theta_s']:.3f} | {g['resolution']['leiden']} |")
    L += ["", "## Coverage of the MEGA score export", ""]
    for r in runs:
        L.append(f"- seed {r['seed']}: " + "; ".join(
            f"{n} {i['transfers_scored']:,} of {i['transfers']:,} transfers scored" for n, i in r["windows"].items()))
    L += ["", "Not implemented yet: Leiden edges weighted by US-dollar amount (ablation; needs exchange rates).", ""]
    (out / "identifier_sweep_summary.md").write_text("\n".join(L))


def main() -> None:
    global LEVELS_USED
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True, type=Path)
    ap.add_argument("--overlay-dir", required=True, type=Path)
    ap.add_argument("--patterns", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--levels", nargs="+", type=int, default=list(LEVELS))
    ap.add_argument("--test-cut", default="2022-09-11", help="extra view: test transfers before this date; 'none' to skip")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    LEVELS_USED = sorted(args.levels, reverse=True)
    args.levels = LEVELS_USED

    attempts = lib.parse_patterns(args.patterns)
    groups = lib.attach_groups(attempts, args.overlay_dir / "rings.csv")
    report = lib.load_overlay_report(args.overlay_dir / "overlay_report.csv")
    log(f"{len(attempts)} attempts, {len(groups)} merged groups; rings.csv matches the patterns file")

    runs = []
    for path in args.scores:
        m = re.search(r"seed(\d+)", path.name)
        if not m:
            raise SystemExit(f"cannot read the seed from {path.name}")
        runs.append(run_seed(path, int(m.group(1)), args, attempts, groups, report))

    share = report[report["seed"].isin([r["seed"] for r in runs])].groupby("level")["pairs_sharing_an_identifier_pct"].mean()
    low_levels = [l for l in LEVELS_USED if l in share.index and share[l] < 50]
    tg = {meth: targets(runs, low_levels, meth, args.bootstrap) for meth in ("full_trace", "full_trace_without_N")}

    def strip(o):
        if isinstance(o, dict):
            return {str(k): strip(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lib.save_json({"design": "identifier_sweep_E3_explained_v3.pdf (4 Dec 2026)",
                   "inputs": {"scores": [str(p) for p in args.scores], "overlay_dir": str(args.overlay_dir),
                              "patterns": str(args.patterns)},
                   "settings": {"levels": LEVELS_USED, "grids": GRIDS, "variants": VARIANTS, "test_cut": args.test_cut,
                                "bootstrap": args.bootstrap, "match_rule": "two-sided 50% (D9)",
                                "leiden_edge_weight": "transfer count, undirected", "fusion_l2": 1.0},
                   "targets": tg, "runs": strip(runs), "runtime_seconds": round(time.time() - T0, 1)},
                  args.out_dir / "identifier_sweep_results.json")
    write_summary(runs, tg, args.out_dir, args, low_levels)
    log(f"saved {args.out_dir}/identifier_sweep_summary.md and identifier_sweep_results.json")


if __name__ == "__main__":
    main()
