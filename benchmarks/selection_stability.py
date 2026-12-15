"""Was the single-tuning-seed selection in fair_comparison.py stable?

`benchmarks/fair_comparison.py` selected both arms on one tuning seed, and both
landed on the **largest learning rate in the grid**. Selection at a grid
boundary is a warning: the optimum may lie outside the range searched, so the
"best" config may be the best only of what was offered.

There is a second reason to check. On the tuning seed, FedAvg at lr = 1e-3 with
2 local epochs scored -0.545 dB on validation, while `benchmarks/compare.py`
reports -2.54 dB for the same configuration on the test set. A gap that size
between two runs of the same settings is either sampling noise on a single seed
or a difference in setup, and either way it means one tuning seed may have
misled the selection.

This script measures that. For both arms it evaluates several learning rates on
the **test** set across the same evaluation seeds, and reports whether the
validation-selected config is the one that actually wins there.

    THIS IS A DIAGNOSTIC, NOT A SELECTION PROCEDURE.

Reading the test set for several configs is exactly the bias `fair_comparison.py`
exists to remove. Nothing here may be used to choose the reported configuration,
and the headline result stays the one selected on validation even if this script
shows a different config doing better. The output is evidence about how
trustworthy that selection is, in the same way `frix/selection.py` keeps a
`peek` protocol so the bias can be measured rather than argued about.

    python -m benchmarks.selection_stability
"""
from __future__ import annotations

import argparse
import json
import pathlib
from datetime import datetime, timezone

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from benchmarks.fair_comparison import (
    BATCH_SIZE,
    CODE_DIM,
    NUM_ANTENNAS,
    NUM_CLIENTS,
    NUM_SUBCARRIERS,
    SAMPLES_PER_CLIENT,
    build_data,
    make_eval_fn,
    run_centralised,
    run_fedavg,
)
from src.csinet import CsiNet
from src.dataset import CSIDatasetConfig

OUT = pathlib.Path("results/selection_stability.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 1e-2])
    ap.add_argument("--eval-seeds", type=int, default=4)
    ap.add_argument("--json", default=str(OUT))
    args = ap.parse_args()

    eval_seeds = list(range(100, 100 + args.eval_seeds))
    device = torch.device("cpu")
    base_cfg = CSIDatasetConfig(num_samples=SAMPLES_PER_CLIENT,
                                num_antennas=NUM_ANTENNAS,
                                num_subcarriers=NUM_SUBCARRIERS)
    clients, pooled, _validation, test = build_data(base_cfg)

    def model_factory():
        return CsiNet(num_antennas=NUM_ANTENNAS,
                      truncate_delay_bins=base_cfg.truncate_delay_bins,
                      code_dim=CODE_DIM)

    test_fn = make_eval_fn(test, device)

    print("DIAGNOSTIC ONLY. Reading the test set for several configurations is")
    print("the bias fair_comparison.py removes; nothing here selects anything.\n")
    print(f"evaluation seeds {eval_seeds}, test set {len(test)} samples\n")
    print(f"{'arm':>12} {'lr':>8} {'setting':>14} {'test NMSE dB':>14} {'sd':>7}")

    rows = []
    for lr in args.lrs:
        vals = [run_fedavg(model_factory, clients, lr, 2, s, device, test_fn)[0]
                for s in eval_seeds]
        rows.append(dict(arm="fedavg", lr=lr, setting="2 local ep",
                         mean=float(np.mean(vals)),
                         sd=float(np.std(vals, ddof=1)), per_seed=vals))
        print(f"{'fedavg':>12} {lr:>8g} {'2 local ep':>14} "
              f"{np.mean(vals):>14.3f} {np.std(vals, ddof=1):>7.3f}")

    for lr in args.lrs:
        vals = [run_centralised(model_factory, pooled, lr, "epoch_matched", s,
                                device, test_fn)[0] for s in eval_seeds]
        rows.append(dict(arm="centralised", lr=lr, setting="epoch_matched",
                         mean=float(np.mean(vals)),
                         sd=float(np.std(vals, ddof=1)), per_seed=vals))
        print(f"{'centralised':>12} {lr:>8g} {'epoch_matched':>14} "
              f"{np.mean(vals):>14.3f} {np.std(vals, ddof=1):>7.3f}")

    print()
    for arm in ("fedavg", "centralised"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        best = min(arm_rows, key=lambda r: r["mean"])
        print(f"{arm}: best on TEST is lr={best['lr']:g} "
              f"({best['mean']:+.3f} dB). Selected on validation: lr=0.01.")
        if abs(best["lr"] - 0.01) > 1e-12:
            print(f"  -> the validation selection and the test optimum DISAGREE "
                  f"for this arm.")
        else:
            print(f"  -> the validation selection agrees with the test optimum "
                  f"for this arm.")

    rec = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "diagnostic of selection stability; not a selection procedure",
        "eval_seeds": eval_seeds,
        "rows": rows,
    }
    pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(rec, fh, indent=2)
        fh.write("\n")
    print(f"\nwrote {args.json}")
    print("\nWhatever this shows, the reported configuration remains the one")
    print("selected on validation. Changing it on the strength of test-set")
    print("numbers would reintroduce the bias.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
