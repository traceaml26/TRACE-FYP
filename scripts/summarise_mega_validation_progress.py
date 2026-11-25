"""Summarise a MEGA / Multi-PNA run's validation curve and apply our early-stop rule.

Usage: python summarise_mega_validation_progress.py <run_dir> <output_markdown>
  run_dir = folder holding train/ val/ test/ stats.json (copied from the MEGA repo).

Early-stop rule (fixed before any run, VALIDATION ONLY, same for every run):
  - never stop before epoch MIN_EPOCHS;
  - stop when the best validation F1 has not improved by at least MIN_DELTA
    for PATIENCE_EPOCHS epochs.
The MEGA code keeps the best-validation-F1 checkpoint (ckpt_best), so stopping
loses nothing. Test scores are shown for reporting only, never for decisions.
"""
import json
import sys
from pathlib import Path

MIN_EPOCHS = 40
PATIENCE_EPOCHS = 24  # = 6 validation points at eval_period 4
MIN_DELTA = 0.005     # 0.5 F1 points


def read_stats(path):
    if not path.exists():
        return {}
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return {r["epoch"]: r for r in rows}


def main():
    run_dir, out_md = Path(sys.argv[1]), Path(sys.argv[2])
    val = read_stats(run_dir / "val" / "stats.json")
    test = read_stats(run_dir / "test" / "stats.json")
    train = read_stats(run_dir / "train" / "stats.json")
    if not val:
        print("no validation points yet")
        return

    lines = ["| Epoch | Train loss | Val F1 | Val PR-AUC | Best val F1 so far | Test F1 (report only) |",
             "| --- | --- | --- | --- | --- | --- |"]
    best_f1, best_epoch = -1.0, None
    for ep in sorted(val):
        f1 = val[ep]["f1"]
        if f1 >= best_f1 + MIN_DELTA or best_epoch is None:
            best_f1, best_epoch = f1, ep
        tl = train.get(ep, {}).get("loss", float("nan"))
        tf = test.get(ep, {}).get("f1", float("nan"))
        lines.append(f"| {ep} | {tl:.4f} | {f1:.4f} | {val[ep].get('pr-auc', float('nan')):.4f} "
                     f"| {best_f1:.4f} (ep {best_epoch}) | {tf:.4f} |")

    last = max(val)
    last_train = max(train) if train else last
    since = last - best_epoch
    stop = last_train + 1 >= MIN_EPOCHS and since >= PATIENCE_EPOCHS
    status = (f"Latest validation: epoch {last} (training at epoch {last_train}). "
              f"Best val F1 {best_f1:.4f} at epoch {best_epoch}; "
              f"{since} epochs without a +{MIN_DELTA} improvement "
              f"(stop at >= {PATIENCE_EPOCHS}, not before epoch {MIN_EPOCHS}).")
    verdict = "EARLY_STOP: yes" if stop else "EARLY_STOP: no"

    out_md.write_text("# Validation progress\n\n" + status + "\n\n" + verdict + "\n\n"
                      + "\n".join(lines) + "\n")
    print(status)
    print(verdict)
    print("\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
