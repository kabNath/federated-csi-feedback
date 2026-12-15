"""Centralised against FedAvg, with both arms tuned on an independent split.

Why this script exists
----------------------
`benchmarks/oracle_diagnosis.py` found that the centralised reference recovers
a 1.33 dB lead over FedAvg at lr = 3e-3. That result came with a caveat I wrote
into it at the time and will not quietly drop: **the centralised learning rate
was selected on the test set**, and FedAvg was given no comparable tuning
budget. The gap it reported is therefore an upper bound on the true one, not an
estimate of it.

This script removes that bias. Three things change:

1. **A validation set disjoint from the test set.** Hyperparameters are chosen
   on validation. The test set is touched once per arm, after selection.
2. **Equal tuning budgets.** Both arms search a grid of the same size, so
   neither wins by having been looked at harder.
3. **Disjoint seed roles.** Tuning seeds and evaluation seeds do not overlap.
   Selecting on the same seeds you evaluate on is a smaller version of the same
   error, and it would survive an otherwise clean data split.

What it does not settle
-----------------------
Whether centralised training *should* beat FedAvg here. That is the question,
and this script is built not to presuppose an answer: both arms get the same
treatment, and whichever wins, wins. A result in either direction is reported
with its interval.

    python -m benchmarks.fair_comparison --quick       # 1 tuning, 2 eval seeds
    python -m benchmarks.fair_comparison               # 2 tuning, 4 eval seeds
    python -m benchmarks.fair_comparison --tuning-seeds 3 --eval-seeds 6
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from fedcsi.csinet import CsiNet, nmse_db
from fedcsi.dataset import CSIDatasetConfig, make_client_datasets, make_test_dataset
from fedcsi.federated import centralised_train, federated_train

# These must match benchmarks/compare.py exactly, or this comparison is of a
# different model on different batches and its numbers cannot be read next to
# the published ones. The first run of this script used CODE_DIM = 32 and
# BATCH_SIZE = 64 against compare.py's 64 and 32, which is why FedAvg at
# lr = 1e-3 measured -0.894 dB here against -2.54 dB there. That was not seed
# variance and not a setup mystery: it was a different autoencoder.
NUM_CLIENTS = 5
SAMPLES_PER_CLIENT = 300
NUM_ANTENNAS = 16
NUM_SUBCARRIERS = 32
TRUNCATE = 16
CODE_DIM = 64
BATCH_SIZE = 32
NUM_ROUNDS = 25

# Disjoint data roles. The test seed is the one the repository already uses, so
# the final figures stay comparable with benchmarks/compare.py.
VALIDATION_SEED = 7777
TEST_SEED = 9999

# Equal-sized grids: 8 configurations each. Neither arm is searched harder.
LRS = (3e-4, 1e-3, 3e-3, 1e-2)
FED_LOCAL_EPOCHS = (1, 2)
CENT_EPOCH_BUDGETS = ("step_matched", "epoch_matched")

OUT = pathlib.Path("results/fair_comparison.json")


def make_eval_fn(dataset, device, batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    def eval_fn(model):
        model.eval()
        nmses = []
        with torch.no_grad():
            for x in loader:
                x = x.to(device)
                nmses.append(nmse_db(x, model(x)))
        return {"nmse_db": float(np.mean(nmses))}

    return eval_fn


def steps_per_epoch(n: int, batch: int) -> int:
    return max(1, int(np.ceil(n / batch)))


def resolve_centralised_epochs(budget: str, pooled_n: int) -> int:
    """Translate a named budget into an epoch count.

    `epoch_matched` gives the centralised arm the same number of epochs over the
    data as one FedAvg client path accumulates (rounds x local epochs).
    `step_matched` gives it the same number of sequential Adam steps as one
    client path, which is far fewer epochs because each client holds a fifth of
    the data. The two are different notions of "equal compute" and the
    literature is not consistent about which it means, so both are offered and
    validation decides.
    """
    client_steps = NUM_ROUNDS * 2 * steps_per_epoch(SAMPLES_PER_CLIENT, BATCH_SIZE)
    if budget == "step_matched":
        return max(1, round(client_steps / steps_per_epoch(pooled_n, BATCH_SIZE)))
    if budget == "epoch_matched":
        return NUM_ROUNDS * 2
    raise ValueError(f"unknown budget {budget!r}")


def build_data(base_cfg):
    clients = make_client_datasets(NUM_CLIENTS, SAMPLES_PER_CLIENT, iid=False,
                                  base_config=base_cfg, seed_offset=2000)
    pooled = ConcatDataset(clients)
    validation = make_test_dataset(num_samples=500, base_config=base_cfg,
                                   seed=VALIDATION_SEED)
    test = make_test_dataset(num_samples=500, base_config=base_cfg, seed=TEST_SEED)
    return clients, pooled, validation, test


def run_centralised(model_factory, pooled, lr, budget, seed, device, eval_fn):
    torch.manual_seed(seed)
    epochs = resolve_centralised_epochs(budget, len(pooled))
    model, _ = centralised_train(model_factory, pooled, epochs, BATCH_SIZE, lr,
                                 device, eval_fn=None, verbose=False)
    return eval_fn(model)["nmse_db"], epochs


def run_fedavg(model_factory, clients, lr, local_epochs, seed, device, eval_fn):
    torch.manual_seed(seed)
    model, _ = federated_train(model_factory, clients, NUM_ROUNDS, local_epochs,
                               BATCH_SIZE, lr, device, eval_fn=None, verbose=False)
    return eval_fn(model)["nmse_db"], NUM_ROUNDS


def boot_ci(values, n_boot=10_000, seed=0):
    v = np.asarray(values, dtype=float)
    if v.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tuning-seeds", type=int, default=2)
    ap.add_argument("--eval-seeds", type=int, default=4)
    ap.add_argument("--quick", action="store_true",
                    help="1 tuning seed, 2 eval seeds, 2 learning rates")
    ap.add_argument("--json", default=str(OUT))
    args = ap.parse_args()

    lrs = (1e-3, 3e-3) if args.quick else LRS
    n_tune = 1 if args.quick else args.tuning_seeds
    n_eval = 2 if args.quick else args.eval_seeds

    tuning_seeds = list(range(0, n_tune))
    eval_seeds = list(range(100, 100 + n_eval))      # disjoint from tuning
    assert not set(tuning_seeds) & set(eval_seeds)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_cfg = CSIDatasetConfig(num_samples=SAMPLES_PER_CLIENT,
                                num_antennas=NUM_ANTENNAS,
                                num_subcarriers=NUM_SUBCARRIERS,
                                truncate_delay_bins=TRUNCATE)
    clients, pooled, validation, test = build_data(base_cfg)

    def model_factory():
        return CsiNet(num_antennas=NUM_ANTENNAS,
                      truncate_delay_bins=base_cfg.truncate_delay_bins,
                      code_dim=CODE_DIM)

    val_fn = make_eval_fn(validation, device)
    test_fn = make_eval_fn(test, device)

    fed_grid = list(itertools.product(lrs, FED_LOCAL_EPOCHS))
    cent_grid = list(itertools.product(lrs, CENT_EPOCH_BUDGETS))
    assert len(fed_grid) == len(cent_grid), (
        "the two arms must search grids of the same size, or the comparison is "
        "not of equally tuned arms"
    )

    print(f"device={device}  pooled={len(pooled)}  validation={len(validation)}  "
          f"test={len(test)}")
    print(f"tuning seeds {tuning_seeds}, evaluation seeds {eval_seeds}")
    print(f"grid size per arm: {len(fed_grid)}\n")

    rec = {
        "generated_by": "benchmarks/fair_comparison.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "torch": torch.__version__,
        "validation_seed": VALIDATION_SEED,
        "test_seed": TEST_SEED,
        "tuning_seeds": tuning_seeds,
        "eval_seeds": eval_seeds,
        "grid_size_per_arm": len(fed_grid),
        "selection": {},
        "tuning": {"fedavg": [], "centralised": []},
        "test": {"fedavg": [], "centralised": []},
    }

    # ---------------- selection, on validation only ----------------
    t0 = time.time()
    print("Selection on the VALIDATION split (the test set is not read here)")
    print(f"{'arm':>12} {'lr':>8} {'setting':>14} {'val NMSE dB':>12}")

    fed_scores = {}
    for lr, le in fed_grid:
        vals = [run_fedavg(model_factory, clients, lr, le, s, device, val_fn)[0]
                for s in tuning_seeds]
        fed_scores[(lr, le)] = float(np.mean(vals))
        rec["tuning"]["fedavg"].append(
            dict(lr=lr, local_epochs=le, val_nmse_db=fed_scores[(lr, le)],
                 per_seed=vals))
        print(f"{'fedavg':>12} {lr:>8g} {f'{le} local ep':>14} "
              f"{fed_scores[(lr, le)]:>12.3f}")

    cent_scores = {}
    for lr, budget in cent_grid:
        vals, epochs = [], None
        for s in tuning_seeds:
            v, epochs = run_centralised(model_factory, pooled, lr, budget, s,
                                        device, val_fn)
            vals.append(v)
        cent_scores[(lr, budget)] = float(np.mean(vals))
        rec["tuning"]["centralised"].append(
            dict(lr=lr, budget=budget, epochs=epochs,
                 val_nmse_db=cent_scores[(lr, budget)], per_seed=vals))
        print(f"{'centralised':>12} {lr:>8g} {f'{epochs} ep':>14} "
              f"{cent_scores[(lr, budget)]:>12.3f}")

    best_fed = min(fed_scores, key=fed_scores.get)
    best_cent = min(cent_scores, key=cent_scores.get)
    rec["selection"] = {
        "fedavg": {"lr": best_fed[0], "local_epochs": best_fed[1],
                   "val_nmse_db": fed_scores[best_fed]},
        "centralised": {"lr": best_cent[0], "budget": best_cent[1],
                        "epochs": resolve_centralised_epochs(best_cent[1], len(pooled)),
                        "val_nmse_db": cent_scores[best_cent]},
    }
    print(f"\nSelected -- FedAvg: lr={best_fed[0]:g}, {best_fed[1]} local epochs "
          f"(val {fed_scores[best_fed]:.3f} dB)")
    print(f"Selected -- Centralised: lr={best_cent[0]:g}, {best_cent[1]} "
          f"(val {cent_scores[best_cent]:.3f} dB)")
    print(f"Selection took {(time.time() - t0) / 60:.1f} min\n")

    # ---------------- evaluation, on the test set, fresh seeds ----------------
    print("Evaluation on the TEST split, with seeds disjoint from tuning")
    print(f"{'seed':>6} {'fedavg':>10} {'centralised':>12} {'difference':>11}")
    fed_test, cent_test = [], []
    for s in eval_seeds:
        f, _ = run_fedavg(model_factory, clients, best_fed[0], best_fed[1], s,
                          device, test_fn)
        c, _ = run_centralised(model_factory, pooled, best_cent[0], best_cent[1],
                               s, device, test_fn)
        fed_test.append(f)
        cent_test.append(c)
        rec["test"]["fedavg"].append(dict(seed=s, nmse_db=f))
        rec["test"]["centralised"].append(dict(seed=s, nmse_db=c))
        print(f"{s:>6} {f:>10.3f} {c:>12.3f} {c - f:>11.3f}")

    diffs = np.asarray(cent_test) - np.asarray(fed_test)
    lo, hi = boot_ci(diffs.tolist())
    rec["result"] = {
        "fedavg_mean_db": float(np.mean(fed_test)),
        "fedavg_sd_db": float(np.std(fed_test, ddof=1)) if len(fed_test) > 1 else None,
        "centralised_mean_db": float(np.mean(cent_test)),
        "centralised_sd_db": float(np.std(cent_test, ddof=1)) if len(cent_test) > 1 else None,
        "paired_difference_db": float(np.mean(diffs)),
        "ci95_lo": lo, "ci95_hi": hi,
        "n_eval_seeds": len(eval_seeds),
    }

    print(f"\nFedAvg      {np.mean(fed_test):+.3f} dB"
          + (f" +/- {np.std(fed_test, ddof=1):.3f}" if len(fed_test) > 1 else ""))
    print(f"Centralised {np.mean(cent_test):+.3f} dB"
          + (f" +/- {np.std(cent_test, ddof=1):.3f}" if len(cent_test) > 1 else ""))
    print(f"Paired difference (centralised - FedAvg): {np.mean(diffs):+.3f} dB")
    if not np.isnan(lo):
        print(f"95% bootstrap CI: [{lo:+.3f}, {hi:+.3f}]")
        if lo < 0 < hi:
            print("\nThe interval contains zero: at this sample size the data do "
                  "not separate the two arms.")
        elif hi < 0:
            print("\nThe interval is entirely below zero: centralised is ahead "
                  "(NMSE is a cost, lower is better).")
        else:
            print("\nThe interval is entirely above zero: FedAvg is ahead.")
    print(f"\n{len(eval_seeds)} evaluation seeds is a small sample. The interval "
          f"is the result, not the point estimate.")

    pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(rec, fh, indent=2)
        fh.write("\n")
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
