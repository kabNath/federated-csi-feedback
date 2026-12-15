"""Why does FedAvg beat the centralised 'oracle'? Five hypotheses, measured.

benchmarks/compare.py reports FedAvg non-IID at -2.54 dB against a centralised
pooled baseline at -2.08 dB. An oracle that loses to the method it is supposed
to upper-bound is usually a misconfigured oracle -- but "usually" is not a
result, and a federated method CAN legitimately beat pooled training
(averaging is a regulariser). This script tests the alternatives instead of
assuming either way.

The equalisation in compare.py is CENTRALISED_EPOCHS = NUM_ROUNDS *
LOCAL_EPOCHS, i.e. equal *epochs over the data each learner sees*. That is not
equal optimisation. With 5 clients x 300 samples and batch 32:

  centralised : 50 epochs over 1500 samples = ~2350 sequential Adam steps
  one FedAvg client path : 25 rounds x 2 epochs over 300 samples
                         = ~500 sequential Adam steps, then averaged

So the centralised arm takes ~4.7x MORE sequential gradient steps at the same
learning rate. It is not under-trained; if anything it is over-trained on 1500
samples. Hypotheses:

  H1 gradient-update budget : equalise sequential steps instead of epochs
  H2 learning rate          : the centralised arm may want a smaller LR
  H3 compute budget         : more epochs may be actively harmful (overfitting)
  H4 regularisation         : weight decay may close the gap
  H5 seed variance          : the 0.46 dB gap may not survive repetition

    python -m benchmarks.oracle_diagnosis                 # ~15 min CPU
    python -m benchmarks.oracle_diagnosis --seeds 1 --quick
"""
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from fedcsi.dataset import (CSIDatasetConfig, make_client_datasets,
                         make_iid_clients_from_pool, make_test_dataset)
from fedcsi.csinet import CsiNet, nmse_db, cosine_similarity
from fedcsi.federated import federated_train, centralised_train

NUM_CLIENTS, SPC, BATCH = 5, 300, 32
NUM_ROUNDS, LOCAL_EPOCHS = 25, 2
NA, NC, TRUNC, CODE = 16, 32, 16, 64


def make_eval_fn(test_dataset, device, batch_size=64):
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    def eval_fn(model):
        model.eval()
        with torch.no_grad():
            n, c = [], []
            for x in loader:
                x = x.to(device)
                xh = model(x)
                n.append(nmse_db(x, xh)); c.append(cosine_similarity(x, xh))
        return {"nmse_db": float(np.mean(n)), "cosine": float(np.mean(c))}
    return eval_fn


def steps_per_epoch(n_samples, batch):
    return int(np.ceil(n_samples / batch))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", default="results/oracle_diagnosis.json")
    ap.add_argument("--quick", action="store_true", help="fewer LRs")
    args = ap.parse_args(argv)

    device = torch.device("cpu")
    base = CSIDatasetConfig(num_samples=SPC, num_antennas=NA, num_subcarriers=NC,
                            truncate_delay_bins=TRUNC)

    # Budget arithmetic, printed so the equalisation is auditable
    client_steps = NUM_ROUNDS * LOCAL_EPOCHS * steps_per_epoch(SPC, BATCH)
    pooled_n = NUM_CLIENTS * SPC
    cent_steps_default = (NUM_ROUNDS * LOCAL_EPOCHS) * steps_per_epoch(pooled_n, BATCH)
    # epochs that give the centralised arm the SAME sequential step count as one client
    cent_epochs_matched = max(1, round(client_steps / steps_per_epoch(pooled_n, BATCH)))
    print(f"sequential Adam steps -- one FedAvg client path : {client_steps}")
    print(f"                        centralised as published: {cent_steps_default} "
          f"({NUM_ROUNDS*LOCAL_EPOCHS} epochs)")
    print(f"                        centralised step-matched : "
          f"~{cent_epochs_matched * steps_per_epoch(pooled_n, BATCH)} "
          f"({cent_epochs_matched} epochs)\n")

    lrs = [1e-3] if args.quick else [1e-4, 3e-4, 1e-3, 3e-3]
    epoch_budgets = [(NUM_ROUNDS * LOCAL_EPOCHS, "published (epoch-matched)"),
                     (cent_epochs_matched, "step-matched to one client path")]
    wds = [0.0] if args.quick else [0.0, 1e-4]

    rows = []
    for seed in range(args.seeds):
        torch.manual_seed(seed); np.random.seed(seed)
        noniid = make_client_datasets(NUM_CLIENTS, SPC, iid=False, base_config=base,
                                      seed_offset=2000 + 100 * seed)
        pooled = ConcatDataset(noniid)
        test_set = make_test_dataset(num_samples=500, base_config=base, seed=9999)
        eval_fn = make_eval_fn(test_set, device)
        mf = lambda: CsiNet(num_antennas=NA, truncate_delay_bins=TRUNC, code_dim=CODE)

        # --- reference arm: FedAvg non-IID at the published settings
        torch.manual_seed(seed)
        _, h = federated_train(mf, noniid, NUM_ROUNDS, LOCAL_EPOCHS, BATCH, 1e-3,
                               device, eval_fn=eval_fn, verbose=False)
        rows.append(dict(seed=seed, arm="fedavg_noniid", lr=1e-3, epochs=NUM_ROUNDS,
                         weight_decay=0.0, budget="published",
                         nmse_db=h[-1]["nmse_db"], cosine=h[-1]["cosine"]))
        print(f"[seed {seed}] fedavg_noniid             nmse={h[-1]['nmse_db']:+.3f}", flush=True)

        # --- centralised sweep
        for epochs, budget_name in epoch_budgets:
            for lr in lrs:
                for wd in wds:
                    torch.manual_seed(seed)
                    model = mf().to(device)
                    loader = DataLoader(pooled, batch_size=BATCH, shuffle=True)
                    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
                    crit = torch.nn.MSELoss()
                    for _ in range(epochs):
                        model.train()
                        for x in loader:
                            x = x.to(device)
                            opt.zero_grad(); crit(model(x), x).backward(); opt.step()
                    m = eval_fn(model)
                    rows.append(dict(seed=seed, arm="centralised", lr=lr, epochs=epochs,
                                     weight_decay=wd, budget=budget_name,
                                     nmse_db=m["nmse_db"], cosine=m["cosine"]))
                    print(f"[seed {seed}] centralised lr={lr:<7g} ep={epochs:<3d} "
                          f"wd={wd:<6g} nmse={m['nmse_db']:+.3f}  ({budget_name})",
                          flush=True)

    # ---------------- summary ----------------
    print("\n" + "=" * 78)
    fed = np.array([r["nmse_db"] for r in rows if r["arm"] == "fedavg_noniid"])
    print(f"FedAvg non-IID over {len(fed)} seeds: {fed.mean():+.3f} ± {fed.std(ddof=1):.3f} dB"
          if len(fed) > 1 else f"FedAvg non-IID: {fed.mean():+.3f} dB")

    best = None
    print(f"\n{'lr':>8} {'epochs':>7} {'wd':>7}  {'mean nmse':>10} {'sd':>6}  "
          f"{'vs FedAvg':>10}  budget")
    print("-" * 78)
    seen = {}
    for r in rows:
        if r["arm"] != "centralised":
            continue
        key = (r["lr"], r["epochs"], r["weight_decay"], r["budget"])
        seen.setdefault(key, []).append(r["nmse_db"])
    for (lr, ep, wd, budget), vals in sorted(seen.items(), key=lambda kv: np.mean(kv[1])):
        v = np.array(vals)
        delta = v.mean() - fed.mean()
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        print(f"{lr:>8g} {ep:>7d} {wd:>7g}  {v.mean():>+10.3f} {sd:>6.3f}  "
              f"{delta:>+10.3f}  {budget}")
        if best is None or v.mean() < best[1]:
            best = ((lr, ep, wd, budget), v.mean())

    print(f"\nbest centralised configuration: lr={best[0][0]}, epochs={best[0][1]}, "
          f"wd={best[0][2]} -> {best[1]:+.3f} dB")
    gap = best[1] - fed.mean()
    if gap < 0:
        print(f"=> the oracle RECOVERS the lead by {abs(gap):.3f} dB once tuned: "
              f"the published gap was a configuration artifact, not a property of FedAvg.")
    else:
        print(f"=> FedAvg still leads by {gap:.3f} dB against the best centralised "
              f"configuration tried. Not explained by LR, budget or weight decay.")

    if args.json:
        rec = dict(generated_by="benchmarks/oracle_diagnosis.py",
                   generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   python=sys.version.split()[0], torch=torch.__version__,
                   client_sequential_steps=client_steps,
                   centralised_steps_published=cent_steps_default,
                   centralised_epochs_step_matched=cent_epochs_matched,
                   n_seeds=args.seeds, rows=rows)
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2); fh.write("\n")
        print(f"wrote {args.json}")
    return rows


if __name__ == "__main__":
    main()
