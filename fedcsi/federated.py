"""
Federated averaging (FedAvg, McMahan et al. 2017) for CsiNet training.

Workflow per round:
    1. Server broadcasts current model parameters to all clients.
    2. Each client trains locally for `local_epochs` epochs on its private data.
    3. Server collects local parameter vectors and averages them (weighted by
       local dataset size).
    4. New global parameters = weighted average. Repeat.

For comparison, we also implement:
    - Centralised training: pool all client data, train one model.
    - Local-only: each client trains alone, never communicates.

References:
    McMahan et al., "Communication-Efficient Learning of Deep Networks from
    Decentralized Data", AISTATS 2017.
"""

from __future__ import annotations
from copy import deepcopy
from typing import Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ---- Local training ----

def train_local(
    model: nn.Module,
    dataset: Dataset,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> nn.Module:
    """Run a few epochs of SGD on a single dataset. Returns the same module."""
    model.train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        for x in loader:
            x = x.to(device)
            optimizer.zero_grad()
            x_hat = model(x)
            loss = criterion(x_hat, x)
            loss.backward()
            optimizer.step()
    return model


# ---- FedAvg ----

def federated_average(
    state_dicts: list[dict[str, torch.Tensor]],
    weights: list[float],
) -> dict[str, torch.Tensor]:
    """Weighted average of model parameters."""
    assert len(state_dicts) == len(weights)
    total = float(sum(weights))
    weights_norm = [w / total for w in weights]

    avg = {k: torch.zeros_like(v) for k, v in state_dicts[0].items()}
    for sd, w in zip(state_dicts, weights_norm):
        for k, v in sd.items():
            avg[k] = avg[k] + w * v.float()
    # Restore original dtypes for buffers (e.g. BN's num_batches_tracked).
    for k, v in state_dicts[0].items():
        avg[k] = avg[k].to(v.dtype)
    return avg


def federated_train(
    model_factory: Callable[[], nn.Module],
    client_datasets: list[Dataset],
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    eval_fn: Callable[[nn.Module], dict] | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, list[dict]]:
    """
    Run FedAvg for `num_rounds` rounds.

    Args:
        model_factory: Zero-argument callable that returns a fresh nn.Module
            (identical architecture for every client).
        client_datasets: List of per-client datasets.
        num_rounds: Communication rounds.
        local_epochs: Local SGD epochs per round.
        eval_fn: Optional callable taking the global model and returning a
            metrics dict (e.g. {'nmse_db': ..., 'cosine': ...}).

    Returns:
        (final global model, list of per-round metric dicts).
    """
    # Global model
    global_model = model_factory().to(device)
    history: list[dict] = []

    client_weights = [len(ds) for ds in client_datasets]

    for r in range(num_rounds):
        local_sds: list[dict[str, torch.Tensor]] = []

        # Each client trains locally starting from the global model
        for k, ds in enumerate(client_datasets):
            local_model = model_factory().to(device)
            local_model.load_state_dict(global_model.state_dict())
            local_model = train_local(local_model, ds, local_epochs, batch_size, lr, device)
            local_sds.append({k: v.detach().clone() for k, v in local_model.state_dict().items()})

        # Server: weighted average
        averaged = federated_average(local_sds, client_weights)
        global_model.load_state_dict(averaged)

        # Evaluation
        metrics = {"round": r + 1}
        if eval_fn is not None:
            metrics.update(eval_fn(global_model))
        history.append(metrics)
        if verbose:
            extras = " ".join(f"{k}={v:.3f}" for k, v in metrics.items() if k != "round")
            print(f"Round {r+1:3d}/{num_rounds}  {extras}")

    return global_model, history


def centralised_train(
    model_factory: Callable[[], nn.Module],
    pooled_dataset: Dataset,
    num_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    eval_fn: Callable[[nn.Module], dict] | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, list[dict]]:
    """Standard pooled training — oracle upper bound for FL."""
    model = model_factory().to(device)
    loader = DataLoader(pooled_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    history: list[dict] = []

    for epoch in range(num_epochs):
        model.train()
        for x in loader:
            x = x.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), x)
            loss.backward()
            optimizer.step()

        metrics = {"epoch": epoch + 1}
        if eval_fn is not None:
            metrics.update(eval_fn(model))
        history.append(metrics)
        if verbose:
            extras = " ".join(f"{k}={v:.3f}" for k, v in metrics.items() if k != "epoch")
            print(f"Epoch {epoch+1:3d}/{num_epochs}  {extras}")

    return model, history


def local_only_train(
    model_factory: Callable[[], nn.Module],
    client_datasets: list[Dataset],
    num_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    eval_fn: Callable[[nn.Module], dict] | None = None,
) -> tuple[list[nn.Module], list[dict]]:
    """
    Each client trains independently with no coordination.
    Lower bound for the FL story: it shows what is lost without collaboration.

    Returns: (list of per-client models, metrics on a shared evaluation set).
    """
    models: list[nn.Module] = []
    for ds in client_datasets:
        m = model_factory().to(device)
        m = train_local(m, ds, num_epochs, batch_size, lr, device)
        models.append(m)

    # Evaluate the AVERAGE quality of the K local models on the shared eval set
    # (this is the metric a deployment would actually see if each cell used its
    # own locally-trained model).
    metrics = {}
    if eval_fn is not None:
        nmses, cosines = [], []
        for m in models:
            r = eval_fn(m)
            nmses.append(r.get("nmse_db"))
            cosines.append(r.get("cosine"))
        metrics = {"nmse_db": sum(nmses) / len(nmses), "cosine": sum(cosines) / len(cosines)}
    return models, [metrics]
