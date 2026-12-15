"""
Compare four training regimes for the CSI feedback autoencoder:

1. Centralised: oracle baseline — pool all client data, train one model.
2. FedAvg IID: federated training where all clients share the same channel
   distribution.
3. FedAvg non-IID: federated training where each client has a different
   propagation regime (the realistic 6G deployment scenario).
4. Local-only: each client trains alone, with no inter-cell collaboration —
   the lower bound that motivates FL in the first place.

The benchmark generates the figure used in the README.

Usage:
    python -m benchmarks.compare

Outputs:
    docs/comparison.png
    docs/learning_curves.png
"""

from __future__ import annotations
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import ConcatDataset, DataLoader

from fedcsi.dataset import (
    CSIDatasetConfig, make_client_datasets, make_iid_clients_from_pool,
    make_test_dataset, CHANNEL_SCENARIOS,
)
from fedcsi.csinet import CsiNet, nmse_db, cosine_similarity
from fedcsi.federated import (
    federated_train, centralised_train, local_only_train,
)


def make_eval_fn(test_dataset, device, batch_size=64):
    """Build an evaluation closure that computes NMSE & cosine on the test set."""
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    def eval_fn(model):
        model.eval()
        with torch.no_grad():
            nmse_vals, cos_vals = [], []
            for x in test_loader:
                x = x.to(device)
                x_hat = model(x)
                nmse_vals.append(nmse_db(x, x_hat))
                cos_vals.append(cosine_similarity(x, x_hat))
        return {"nmse_db": float(np.mean(nmse_vals)),
                "cosine": float(np.mean(cos_vals))}

    return eval_fn


def main():
    # ---- Configuration ----
    SEED = 42
    NUM_CLIENTS = 5
    SAMPLES_PER_CLIENT = 300
    NUM_ROUNDS = 25
    LOCAL_EPOCHS = 2
    CENTRALISED_EPOCHS = NUM_ROUNDS * LOCAL_EPOCHS  # equalise total client epochs
    BATCH_SIZE = 32
    LR = 1e-3
    CODE_DIM = 64
    NUM_ANTENNAS = 16
    TRUNCATE = 16
    NUM_SUBCARRIERS = 32

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")

    base_cfg = CSIDatasetConfig(
        num_samples=SAMPLES_PER_CLIENT,
        num_antennas=NUM_ANTENNAS,
        num_subcarriers=NUM_SUBCARRIERS,
        truncate_delay_bins=TRUNCATE,
    )
    print(f"Building datasets — {NUM_CLIENTS} clients × {SAMPLES_PER_CLIENT} samples each ...")
    iid_clients = make_client_datasets(NUM_CLIENTS, SAMPLES_PER_CLIENT, iid=True, base_config=base_cfg, seed_offset=1000)
    noniid_clients = make_client_datasets(NUM_CLIENTS, SAMPLES_PER_CLIENT, iid=False, base_config=base_cfg, seed_offset=2000)
    # Proper IID control: the SAME pool as noniid_clients, dealt out uniformly.
    # iid_clients above holds one scenario for all five clients, so comparing it
    # with noniid_clients confounds partitioning with total scenario diversity.
    pooled_iid_clients = make_iid_clients_from_pool(
        NUM_CLIENTS, SAMPLES_PER_CLIENT, base_config=base_cfg, seed_offset=2000)
    test_set = make_test_dataset(num_samples=500, base_config=base_cfg, seed=9999)
    print(f"Test set: {len(test_set)} samples spanning {len(CHANNEL_SCENARIOS)} scenarios.")

    eval_fn = make_eval_fn(test_set, device)

    def model_factory():
        return CsiNet(num_antennas=NUM_ANTENNAS, truncate_delay_bins=TRUNCATE, code_dim=CODE_DIM)

    sample_net = model_factory()
    print(f"CsiNet: {sample_net.count_parameters()} parameters, "
          f"compression ratio = {sample_net.compression_ratio:.4f}")

    # ---- 1) Centralised training (oracle) ----
    print("\n=== Centralised (pooled, oracle baseline) ===")
    pooled = ConcatDataset(noniid_clients)  # pool the non-IID clients
    t0 = time.perf_counter()
    cent_model, cent_hist = centralised_train(
        model_factory, pooled, CENTRALISED_EPOCHS, BATCH_SIZE, LR, device, eval_fn=eval_fn,
    )
    cent_time = time.perf_counter() - t0
    print(f"Centralised wall time: {cent_time:.1f}s")

    # ---- 2) FedAvg with IID clients ----
    print("\n=== FedAvg (IID clients) ===")
    t0 = time.perf_counter()
    fed_iid_model, fed_iid_hist = federated_train(
        model_factory, iid_clients, NUM_ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR, device, eval_fn=eval_fn,
    )
    fed_iid_time = time.perf_counter() - t0
    print(f"FedAvg IID wall time: {fed_iid_time:.1f}s")

    # ---- 3) FedAvg with non-IID clients ----
    print("\n=== FedAvg (non-IID clients) ===")
    t0 = time.perf_counter()
    fed_niid_model, fed_niid_hist = federated_train(
        model_factory, noniid_clients, NUM_ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR, device, eval_fn=eval_fn,
    )
    fed_niid_time = time.perf_counter() - t0
    print(f"FedAvg non-IID wall time: {fed_niid_time:.1f}s")

    # ---- 3b) FedAvg with a proper IID partition of the same pool ----
    print("\n=== FedAvg (IID partition of the non-IID pool) ===")
    t0 = time.perf_counter()
    fed_piid_model, fed_piid_hist = federated_train(
        model_factory, pooled_iid_clients, NUM_ROUNDS, LOCAL_EPOCHS, BATCH_SIZE, LR, device, eval_fn=eval_fn,
    )
    print(f"FedAvg pooled-IID wall time: {time.perf_counter() - t0:.1f}s")

    # ---- 4) Local-only (no collaboration) ----
    print("\n=== Local-only training (no collaboration) ===")
    t0 = time.perf_counter()
    local_models, local_hist = local_only_train(
        model_factory, noniid_clients, CENTRALISED_EPOCHS, BATCH_SIZE, LR, device, eval_fn=eval_fn,
    )
    local_time = time.perf_counter() - t0
    print(f"Local-only wall time: {local_time:.1f}s")

    # ---- Plot 1: Final NMSE comparison (bar chart) ----
    methods = ["Local-only\n(no FL)", "FedAvg\nnon-IID", "FedAvg IID\n(same pool)",
               "FedAvg IID\n(1 scenario)", "Centralised\n(oracle)"]
    nmse_vals = [
        local_hist[-1]["nmse_db"],
        fed_niid_hist[-1]["nmse_db"],
        fed_piid_hist[-1]["nmse_db"],
        fed_iid_hist[-1]["nmse_db"],
        cent_hist[-1]["nmse_db"],
    ]
    cos_vals = [
        local_hist[-1]["cosine"],
        fed_niid_hist[-1]["cosine"],
        fed_piid_hist[-1]["cosine"],
        fed_iid_hist[-1]["cosine"],
        cent_hist[-1]["cosine"],
    ]
    colors = ["gray", "C1", "C2", "C4", "C0"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bars = ax1.bar(methods, nmse_vals, color=colors, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, nmse_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val - 0.5, f"{val:.2f} dB",
                 ha="center", va="top", fontweight="bold")
    ax1.set_ylabel("NMSE (dB)  ↓ better")
    ax1.set_title("CSI reconstruction NMSE on mixed-scenario test set")
    ax1.grid(True, axis="y", alpha=0.3)

    bars2 = ax2.bar(methods, cos_vals, color=colors, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars2, cos_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.3f}",
                 ha="center", va="bottom", fontweight="bold")
    ax2.set_ylabel("Cosine similarity  ↑ better")
    ax2.set_title("CSI cosine similarity on mixed-scenario test set")
    ax2.set_ylim(min(cos_vals) - 0.05, 1.0)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Federated CSI feedback — CsiNet, "
                 f"compression {1/sample_net.compression_ratio:.0f}×, "
                 f"{NUM_CLIENTS} clients", fontsize=12)
    fig.tight_layout()
    os.makedirs("docs", exist_ok=True)
    fig.savefig("docs/comparison.png", dpi=150)
    print(f"\nSaved docs/comparison.png")

    # ---- Plot 2: Learning curves ----
    fig, ax = plt.subplots(figsize=(8, 5))
    # Centralised: epochs -> map to "equivalent rounds" axis at the same total
    epochs_cent = [m["epoch"] for m in cent_hist]
    nmse_cent = [m["nmse_db"] for m in cent_hist]
    # FedAvg: round axis
    rounds_iid = [m["round"] for m in fed_iid_hist]
    nmse_fediid = [m["nmse_db"] for m in fed_iid_hist]
    rounds_niid = [m["round"] for m in fed_niid_hist]
    nmse_fedniid = [m["nmse_db"] for m in fed_niid_hist]

    # Align centralised epochs to rounds by dividing by LOCAL_EPOCHS
    cent_x = [e / LOCAL_EPOCHS for e in epochs_cent]

    ax.plot(cent_x, nmse_cent, "o-", label="Centralised (oracle)", linewidth=2, color="C0")
    ax.plot([m["round"] for m in fed_piid_hist], [m["nmse_db"] for m in fed_piid_hist],
            "d-", label="FedAvg IID (same pool)", linewidth=2, color="C2")
    ax.plot(rounds_iid, nmse_fediid, "s--", label="FedAvg IID (1 scenario)", linewidth=1.5, color="C4")
    ax.plot(rounds_niid, nmse_fedniid, "^-", label="FedAvg non-IID", linewidth=2, color="C1")
    ax.axhline(y=local_hist[-1]["nmse_db"], linestyle="--", color="gray",
               label=f"Local-only (final = {local_hist[-1]['nmse_db']:.2f} dB)")
    ax.set_xlabel("Communication round (equivalent for centralised)")
    ax.set_ylabel("NMSE (dB)  ↓ better")
    ax.set_title("CSI feedback: convergence of FL vs centralised vs local-only")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("docs/learning_curves.png", dpi=150)
    print(f"Saved docs/learning_curves.png")

    # ---- Final report ----
    print("\n=== Summary ===")
    for name, nmse, cos in zip(methods, nmse_vals, cos_vals):
        print(f"  {name.replace(chr(10), ' '):30s}  NMSE={nmse:.2f} dB  cosine={cos:.3f}")


if __name__ == "__main__":
    main()
