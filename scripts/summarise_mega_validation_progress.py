"""Summarise a MEGA / Multi-PNA run's training curve and apply our early-stop rule.

Usage: python summarise_mega_validation_progress.py <run_dir> <output_markdown>
  run_dir = folder holding train/ val/ test/ stats.json (copied from the MEGA repo).

Early-stop rule (agreed 25 Nov 2026 before any plateau was seen; VALIDATION + TRAIN
signals only, never test; identical for every run). Never stop before MIN_EPOCHS. Then
STOP when either:
  (a) validation has stalled: neither val F1 nor val PR-AUC has improved by MIN_DELTA
      for PATIENCE_EPOCHS epochs; or
  (b) learning has stopped: train loss changed by less than TRAIN_LOSS_FLAT_REL over the
      last PATIENCE_EPOCHS epochs AND val F1 has not improved by MIN_DELTA in that time.
Warnings (reported, no automatic stop):
  - overfitting: val loss rose at each of the last OVERFIT_CHECKS validation points
    while train loss fell over the same span;
  - NaN/inf in any loss: training is broken -> ALERT.
The MEGA code keeps the best-val-F1 checkpoint (ckpt_best), so stopping loses nothing.
Test scores are shown for reporting only.
"""
import json
import math
import sys
from pathlib import Path

MIN_EPOCHS = 40
PATIENCE_EPOCHS = 24        # = 6 validation points at eval_period 4
MIN_DELTA = 0.005           # 0.5 points, for both val F1 and val PR-AUC
TRAIN_LOSS_FLAT_REL = 0.01  # < 1% relative change in train loss = flat
TRAIN_LOSS_AVG = 4          # average train loss over 4 epochs to smooth noise
OVERFIT_CHECKS = 3


def read_stats(path):
    if not path.exists():
        return {}
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return {r["epoch"]: r for r in rows}


def best_tracker(series, delta):
    """Epoch of the last improvement by >= delta, and that best value."""
    best, best_ep = None, None
    for ep, v in series:
        if best is None or v >= best + delta:
            best, best_ep = v, ep
    return best, best_ep


def mean_loss(train, lo, hi):
    vals = [train[e]["loss"] for e in range(lo, hi + 1) if e in train]
    return sum(vals) / len(vals) if vals else None


def main():
    run_dir, out_md = Path(sys.argv[1]), Path(sys.argv[2])
    val = read_stats(run_dir / "val" / "stats.json")
    test = read_stats(run_dir / "test" / "stats.json")
    train = read_stats(run_dir / "train" / "stats.json")
    if not val:
        print("no validation points yet")
        return

    nan = lambda x: x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))
    alerts, warnings = [], []
    if any(nan(r.get("loss")) for d in (train, val) for r in d.values()):
        alerts.append("ALERT: NaN/inf loss, training is broken")

    v_eps = sorted(val)
    last_val, last_train = v_eps[-1], (max(train) if train else v_eps[-1])
    f1_best, f1_ep = best_tracker([(e, val[e]["f1"]) for e in v_eps], MIN_DELTA)
    pr_best, pr_ep = best_tracker([(e, val[e].get("pr-auc", 0.0)) for e in v_eps], MIN_DELTA)
    since_f1, since_pr = last_val - f1_ep, last_val - pr_ep

    # (b) train loss flatness: mean of last 4 epochs vs 4 epochs PATIENCE earlier
    now = mean_loss(train, last_train - TRAIN_LOSS_AVG + 1, last_train)
    then = mean_loss(train, last_train - PATIENCE_EPOCHS - TRAIN_LOSS_AVG + 1,
                     last_train - PATIENCE_EPOCHS)
    loss_change = (then - now) / then if (now is not None and then) else None
    train_flat = loss_change is not None and abs(loss_change) < TRAIN_LOSS_FLAT_REL

    # overfitting warning
    if len(v_eps) > OVERFIT_CHECKS:
        recent = v_eps[-(OVERFIT_CHECKS + 1):]
        vl = [val[e]["loss"] for e in recent]
        tl0, tl1 = train.get(recent[0], {}).get("loss"), train.get(recent[-1], {}).get("loss")
        if all(b > a for a, b in zip(vl, vl[1:])) and tl0 and tl1 and tl1 < tl0:
            warnings.append(f"WARNING: possible overfitting (val loss rose at the last "
                            f"{OVERFIT_CHECKS} checks while train loss fell)")

    old_enough = last_train + 1 >= MIN_EPOCHS
    stop_a = old_enough and since_f1 >= PATIENCE_EPOCHS and since_pr >= PATIENCE_EPOCHS
    stop_b = old_enough and train_flat and since_f1 >= PATIENCE_EPOCHS
    reason = ("validation stalled (F1 and PR-AUC)" if stop_a else
              "train loss flat and val F1 stalled" if stop_b else "")

    table = ["| Epoch | Train loss | Val loss | Val F1 | Val PR-AUC | Test F1 (report only) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for e in v_eps:
        table.append(f"| {e} | {train.get(e, {}).get('loss', float('nan')):.4f} "
                     f"| {val[e]['loss']:.4f} | {val[e]['f1']:.4f} "
                     f"| {val[e].get('pr-auc', float('nan')):.4f} "
                     f"| {test.get(e, {}).get('f1', float('nan')):.4f} |")

    lc = f"{loss_change * 100:+.1f}%" if loss_change is not None else "n/a yet"
    status = [
        f"Latest validation: epoch {last_val} (training at epoch {last_train}).",
        f"Val F1 best {f1_best:.4f} at epoch {f1_ep} ({since_f1} epochs since +{MIN_DELTA}).",
        f"Val PR-AUC best {pr_best:.4f} at epoch {pr_ep} ({since_pr} epochs since +{MIN_DELTA}).",
        f"Train loss change over last {PATIENCE_EPOCHS} epochs: {lc} "
        f"(flat if under {TRAIN_LOSS_FLAT_REL * 100:.0f}%).",
        f"Rule: stop after {PATIENCE_EPOCHS} stalled epochs, never before epoch {MIN_EPOCHS}.",
    ]
    verdict = f"EARLY_STOP: yes ({reason})" if reason else "EARLY_STOP: no"
    out = status + alerts + warnings + [verdict]

    out_md.write_text("# Training progress\n\n" + "\n".join(f"- {s}" for s in out)
                      + "\n\n" + "\n".join(table) + "\n")
    print("\n".join(out))
    print("\n".join(table[-3:]))


if __name__ == "__main__":
    main()
