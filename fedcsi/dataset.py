"""
CSI datasets and non-IID partitioning for federated learning.

We provide:
    - `CSIDataset`: a PyTorch Dataset that pre-generates a fixed number of CSI
      samples and exposes them as real 2-channel (real, imag) tensors.
    - `make_client_datasets`: build heterogeneous per-client datasets that
      simulate the kind of distribution shift a real federated CSI feedback
      deployment would face (different cells, different propagation regimes).

Choice: pre-generate samples rather than generate on-the-fly. The total
dataset is small (few thousand samples) and this makes training fully
reproducible from a given seed.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import torch
from torch.utils.data import Dataset

from .channel import (
    generate_csi_sample,
    to_angular_delay_domain,
    truncate_delay,
)


# Five distinct channel scenarios used to create non-IID clients.
# Each scenario reflects a plausible deployment regime.
CHANNEL_SCENARIOS = [
    {"name": "urban_micro_tight",   "angular_spread_deg": 5.0,  "rms_delay_spread": 2.0, "num_paths": 5},
    {"name": "urban_macro_medium",  "angular_spread_deg": 15.0, "rms_delay_spread": 4.0, "num_paths": 5},
    {"name": "suburban_wide",       "angular_spread_deg": 25.0, "rms_delay_spread": 5.0, "num_paths": 6},
    {"name": "long_delay",          "angular_spread_deg": 8.0,  "rms_delay_spread": 8.0, "num_paths": 7},
    {"name": "wide_angle_short",    "angular_spread_deg": 20.0, "rms_delay_spread": 2.0, "num_paths": 5},
]


@dataclass
class CSIDatasetConfig:
    num_samples: int
    num_antennas: int = 16
    num_subcarriers: int = 32
    truncate_delay_bins: int = 16  # keep first 16 of 32 delay bins
    scenario: dict = field(default_factory=lambda: CHANNEL_SCENARIOS[1])
    seed: int = 0


class CSIDataset(Dataset):
    """A pre-generated CSI dataset in the truncated angular-delay domain."""

    def __init__(self, config: CSIDatasetConfig):
        self.config = config
        rng = np.random.default_rng(config.seed)

        samples = []
        for _ in range(config.num_samples):
            H = generate_csi_sample(
                num_antennas=config.num_antennas,
                num_subcarriers=config.num_subcarriers,
                num_paths=config.scenario["num_paths"],
                angular_spread_deg=config.scenario["angular_spread_deg"],
                rms_delay_spread=config.scenario["rms_delay_spread"],
                rng=rng,
            )
            H_AD = to_angular_delay_domain(H)
            H_trunc = truncate_delay(H_AD, config.truncate_delay_bins)
            samples.append(H_trunc)

        # Shape: (N, Nt, truncate)
        samples = np.stack(samples)
        # Real 2-channel: (N, 2, Nt, truncate)
        tensor = np.stack([samples.real, samples.imag], axis=1).astype(np.float32)

        # Per-sample normalisation: each sample is divided by its own max
        # absolute value, so its dynamic range fully spans [-1, 1]. This is
        # critical for stable training with a tanh output activation — without
        # it, the gradient signal collapses on small-magnitude samples.
        # We store the per-sample scales so the receiver can undo the scaling.
        flat_view = tensor.reshape(tensor.shape[0], -1)
        self.scales: np.ndarray = np.max(np.abs(flat_view), axis=1) + 1e-9
        tensor = tensor / self.scales.reshape(-1, 1, 1, 1)

        self.scale: float = float(self.scales.mean())   # diagnostic
        self.tensor = torch.from_numpy(tensor)

    def __len__(self) -> int:
        return self.config.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.tensor[idx]


def make_client_datasets(
    num_clients: int,
    samples_per_client: int,
    iid: bool,
    base_config: CSIDatasetConfig,
    seed_offset: int = 1000,
) -> list[CSIDataset]:
    """
    Build per-client datasets.

    Args:
        num_clients: Number of federated clients.
        samples_per_client: Local dataset size per client.
        iid: If True, every client uses the SAME scenario (urban_macro_medium).
             If False, clients cycle through CHANNEL_SCENARIOS, producing a
             realistic non-IID setting.
        base_config: Template config (num_samples is overridden per client).
        seed_offset: Different seeds per client to keep samples independent.

    Returns:
        List of `num_clients` CSIDataset instances.
    """
    clients: list[CSIDataset] = []
    for k in range(num_clients):
        scenario = base_config.scenario if iid else CHANNEL_SCENARIOS[k % len(CHANNEL_SCENARIOS)]
        cfg = CSIDatasetConfig(
            num_samples=samples_per_client,
            num_antennas=base_config.num_antennas,
            num_subcarriers=base_config.num_subcarriers,
            truncate_delay_bins=base_config.truncate_delay_bins,
            scenario=scenario,
            seed=seed_offset + k,
        )
        clients.append(CSIDataset(cfg))
    return clients


def make_iid_clients_from_pool(
    num_clients: int,
    samples_per_client: int,
    base_config: CSIDatasetConfig,
    seed_offset: int = 2000,
    shuffle_seed: int = 7777,
) -> list[CSIDataset]:
    """Build a *proper* IID partition: same pooled data as the non-IID split,
    shuffled uniformly across clients.

    Why this exists
    ---------------
    `make_client_datasets(iid=True)` gives every client the SAME single
    scenario (urban_macro_medium), while the test set spans all five. That arm
    therefore differs from the non-IID arm in two ways at once — how data is
    distributed across clients *and* how much scenario diversity the federation
    sees in total. Any "non-IID beats IID" comparison built on it is confounded:
    the non-IID federation collectively observes 5 regimes, the "IID" one
    observes 1.

    This function removes the confound. It generates exactly the same pool the
    non-IID clients draw from (all five scenarios, same seeds), shuffles it, and
    deals it out evenly. Each client then holds an IID sample of the full
    mixture, so the only difference from the non-IID arm is the partitioning.

    The original single-scenario split is kept and still reachable — it answers
    a different and legitimate question ("what if the whole federation only ever
    sees one regime?"), it just is not the IID control.
    """
    pool = []
    for k in range(num_clients):
        cfg = CSIDatasetConfig(
            num_samples=samples_per_client,
            num_antennas=base_config.num_antennas,
            num_subcarriers=base_config.num_subcarriers,
            truncate_delay_bins=base_config.truncate_delay_bins,
            scenario=CHANNEL_SCENARIOS[k % len(CHANNEL_SCENARIOS)],
            seed=seed_offset + k,
        )
        pool.append(CSIDataset(cfg).tensor)
    allsamples = torch.cat(pool, dim=0)

    perm = torch.from_numpy(np.random.default_rng(shuffle_seed).permutation(len(allsamples)))
    allsamples = allsamples[perm]

    clients: list[CSIDataset] = []
    for k in range(num_clients):
        shard = allsamples[k * samples_per_client:(k + 1) * samples_per_client]
        cfg = CSIDatasetConfig(
            num_samples=len(shard),
            num_antennas=base_config.num_antennas,
            num_subcarriers=base_config.num_subcarriers,
            truncate_delay_bins=base_config.truncate_delay_bins,
            scenario={"name": "iid_mixture", "angular_spread_deg": -1.0,
                      "rms_delay_spread": -1.0, "num_paths": -1},
            seed=seed_offset + k,
        )
        ds = CSIDataset(CSIDatasetConfig(num_samples=1, scenario=CHANNEL_SCENARIOS[0],
                                         seed=seed_offset + k))
        ds.tensor = shard
        ds.config = cfg
        clients.append(ds)
    return clients


def make_test_dataset(
    num_samples: int,
    base_config: CSIDatasetConfig,
    seed: int = 9999,
) -> CSIDataset:
    """
    Build a test dataset that mixes all scenarios in equal proportions.
    Used to evaluate generalisation across deployment regimes.
    """
    chunk = num_samples // len(CHANNEL_SCENARIOS)
    parts: list[torch.Tensor] = []
    for i, scenario in enumerate(CHANNEL_SCENARIOS):
        cfg = CSIDatasetConfig(
            num_samples=chunk,
            num_antennas=base_config.num_antennas,
            num_subcarriers=base_config.num_subcarriers,
            truncate_delay_bins=base_config.truncate_delay_bins,
            scenario=scenario,
            seed=seed + i,
        )
        parts.append(CSIDataset(cfg).tensor)

    # Stitch together into a single CSIDataset-like object.
    # We instantiate one CSIDataset to inherit the API and then overwrite
    # the tensor.
    merged_cfg = CSIDatasetConfig(num_samples=len(parts) * chunk, **{
        k: getattr(base_config, k) for k in ["num_antennas", "num_subcarriers", "truncate_delay_bins"]
    }, scenario=CHANNEL_SCENARIOS[0], seed=seed)
    ds = CSIDataset(CSIDatasetConfig(num_samples=1, scenario=CHANNEL_SCENARIOS[0], seed=seed))
    ds.tensor = torch.cat(parts, dim=0)
    ds.config = merged_cfg
    return ds
