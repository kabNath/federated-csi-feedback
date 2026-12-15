"""Unit tests for the federated CSI feedback project."""

import numpy as np
import torch
import pytest

from fedcsi.channel import (
    generate_csi_sample,
    to_angular_delay_domain,
    from_angular_delay_domain,
    truncate_delay,
)
from fedcsi.dataset import (
    CSIDataset, CSIDatasetConfig, make_client_datasets,
    CHANNEL_SCENARIOS,
)
from fedcsi.csinet import CsiNet, nmse_db, cosine_similarity
from fedcsi.federated import federated_average


# ---- Channel ----

def test_csi_sample_shape():
    H = generate_csi_sample(num_antennas=16, num_subcarriers=32, num_paths=5, rng=np.random.default_rng(0))
    assert H.shape == (16, 32)
    assert H.dtype == np.complex128


def test_csi_sample_power_normalised():
    # Average power per (antenna, subcarrier) entry should be close to 1
    # (within Monte Carlo noise) since we normalise gains by 1/sqrt(L).
    rng = np.random.default_rng(0)
    powers = []
    for _ in range(200):
        H = generate_csi_sample(num_antennas=16, num_subcarriers=32, num_paths=5, rng=rng)
        powers.append(np.mean(np.abs(H) ** 2))
    avg_power = float(np.mean(powers))
    assert 0.5 < avg_power < 2.0, f"Avg power {avg_power} out of expected range"


def test_ad_transform_invertible():
    rng = np.random.default_rng(0)
    H = generate_csi_sample(num_antennas=16, num_subcarriers=32, rng=rng)
    H_AD = to_angular_delay_domain(H)
    H_back = from_angular_delay_domain(H_AD)
    assert np.allclose(H, H_back, atol=1e-10)


def test_ad_transform_unitary():
    """Energy should be preserved by the unitary 2D DFT."""
    rng = np.random.default_rng(0)
    H = generate_csi_sample(num_antennas=16, num_subcarriers=32, rng=rng)
    H_AD = to_angular_delay_domain(H)
    e1 = float(np.sum(np.abs(H) ** 2))
    e2 = float(np.sum(np.abs(H_AD) ** 2))
    assert abs(e1 - e2) / e1 < 1e-9


def test_ad_sparsity():
    """The truncated AD representation should preserve most channel energy."""
    rng = np.random.default_rng(0)
    energies_kept = []
    for _ in range(50):
        H = generate_csi_sample(num_antennas=16, num_subcarriers=32, num_paths=5,
                                rms_delay_spread=3.0, rng=rng)
        H_AD = to_angular_delay_domain(H)
        H_trunc = truncate_delay(H_AD, 16)  # keep half the delay bins
        ratio = (np.sum(np.abs(H_trunc) ** 2) / np.sum(np.abs(H_AD) ** 2))
        energies_kept.append(ratio)
    # With rms_delay_spread=3 and truncate=16 out of 32, we expect > 95%
    assert np.mean(energies_kept) > 0.95


# ---- Dataset ----

def test_csi_dataset_basic():
    cfg = CSIDatasetConfig(num_samples=10, num_antennas=8, num_subcarriers=16,
                           truncate_delay_bins=8)
    ds = CSIDataset(cfg)
    assert len(ds) == 10
    x = ds[0]
    assert x.shape == (2, 8, 8)  # (real/imag, Nt, Nc_trunc)
    assert x.abs().max() <= 1.0 + 1e-6   # normalised


def test_make_client_datasets_iid():
    base = CSIDatasetConfig(num_samples=10, num_antennas=8, num_subcarriers=16,
                            truncate_delay_bins=8)
    clients = make_client_datasets(num_clients=3, samples_per_client=5,
                                   iid=True, base_config=base)
    assert len(clients) == 3
    assert all(len(c) == 5 for c in clients)


def test_make_client_datasets_non_iid_uses_different_scenarios():
    base = CSIDatasetConfig(num_samples=10, num_antennas=8, num_subcarriers=16,
                            truncate_delay_bins=8)
    clients = make_client_datasets(num_clients=5, samples_per_client=5,
                                   iid=False, base_config=base)
    scenarios = [c.config.scenario["name"] for c in clients]
    # Five clients, five different scenarios in our table
    assert len(set(scenarios)) == 5


# ---- CsiNet ----

def test_csinet_forward_shape():
    net = CsiNet(num_antennas=16, truncate_delay_bins=16, code_dim=64)
    x = torch.randn(4, 2, 16, 16)
    y = net(x)
    assert y.shape == x.shape


def test_csinet_compression_ratio():
    net = CsiNet(num_antennas=16, truncate_delay_bins=16, code_dim=64)
    # ratio = code_dim / (2 * Nt * truncate) = 64 / 512 = 1/8
    assert abs(net.compression_ratio - 1.0 / 8.0) < 1e-9


def test_csinet_trainable_params_reasonable():
    net = CsiNet(num_antennas=16, truncate_delay_bins=16, code_dim=64)
    n = net.count_parameters()
    # Should be of order tens of thousands
    assert 10_000 < n < 1_000_000


# ---- Metrics ----

def test_nmse_zero_when_perfect():
    x = torch.randn(8, 2, 16, 16)
    assert nmse_db(x, x) < -100


def test_cosine_one_when_perfect():
    x = torch.randn(8, 2, 16, 16)
    assert abs(cosine_similarity(x, x) - 1.0) < 1e-5


def test_nmse_finite_when_wrong():
    x = torch.randn(8, 2, 16, 16)
    y = x + torch.randn_like(x) * 0.5
    val = nmse_db(x, y)
    assert -20 < val < 5


# ---- Federated averaging ----

def test_federated_average_two_clients():
    sd1 = {"w": torch.tensor([2.0, 4.0])}
    sd2 = {"w": torch.tensor([4.0, 8.0])}
    avg = federated_average([sd1, sd2], weights=[1.0, 1.0])
    assert torch.allclose(avg["w"], torch.tensor([3.0, 6.0]))


def test_federated_average_weighted():
    sd1 = {"w": torch.tensor([1.0])}
    sd2 = {"w": torch.tensor([4.0])}
    # 3:1 weight => 0.75 * 1 + 0.25 * 4 = 1.75
    avg = federated_average([sd1, sd2], weights=[3.0, 1.0])
    assert torch.allclose(avg["w"], torch.tensor([1.75]))
