"""The IID arm must be an IID partition of the same pool the non-IID arm uses.

`make_client_datasets(iid=True)` gives all clients one scenario while the test
set spans five, so it confounds "how data is split across clients" with "how
much diversity the federation sees in total". These tests pin down the
difference between that arm and the proper control.
"""
import numpy as np
import torch

from fedcsi.dataset import (
    CSIDatasetConfig,
    CHANNEL_SCENARIOS,
    make_client_datasets,
    make_iid_clients_from_pool,
)

BASE = CSIDatasetConfig(num_samples=40, num_antennas=16, num_subcarriers=32,
                        truncate_delay_bins=16)
NC, SPC = 5, 40


def _pool_tensor(clients):
    return torch.cat([c.tensor for c in clients], dim=0)


def test_single_scenario_arm_is_not_an_iid_control():
    """Documents the confound: the legacy 'IID' arm holds one scenario only."""
    legacy = make_client_datasets(NC, SPC, iid=True, base_config=BASE, seed_offset=1000)
    names = {c.config.scenario["name"] for c in legacy}
    assert names == {CHANNEL_SCENARIOS[1]["name"]}, (
        "legacy iid=True is expected to be single-scenario; if this changed, "
        "the confound note in make_iid_clients_from_pool needs updating"
    )


def test_pooled_iid_has_same_total_data_as_noniid():
    noniid = make_client_datasets(NC, SPC, iid=False, base_config=BASE, seed_offset=2000)
    iid = make_iid_clients_from_pool(NC, SPC, base_config=BASE, seed_offset=2000)
    assert len(iid) == len(noniid) == NC
    assert all(len(c) == SPC for c in iid)
    a = _pool_tensor(noniid).reshape(NC * SPC, -1)
    b = _pool_tensor(iid).reshape(NC * SPC, -1)
    # same multiset of samples, only the dealing differs
    assert a.shape == b.shape
    sa = torch.sort(a.sum(dim=1)).values
    sb = torch.sort(b.sum(dim=1)).values
    assert torch.allclose(sa, sb, atol=1e-4), "IID partition must reuse the same pool"


def test_pooled_iid_clients_are_statistically_similar():
    """Each IID client should look like the mixture; non-IID clients should not."""
    iid = make_iid_clients_from_pool(NC, SPC, base_config=BASE, seed_offset=2000)
    noniid = make_client_datasets(NC, SPC, iid=False, base_config=BASE, seed_offset=2000)

    def energy_profile(ds):
        # mean energy per delay bin: a direct fingerprint of the delay spread
        t = ds.tensor
        return (t ** 2).sum(dim=1).mean(dim=(0, 1)).numpy()

    iid_profiles = np.stack([energy_profile(c) for c in iid])
    niid_profiles = np.stack([energy_profile(c) for c in noniid])
    spread_iid = iid_profiles.std(axis=0).mean()
    spread_niid = niid_profiles.std(axis=0).mean()
    assert spread_iid < spread_niid, (
        f"IID clients should vary less across clients than non-IID ones "
        f"(got iid={spread_iid:.4e}, non-iid={spread_niid:.4e})"
    )


def test_pooled_iid_is_deterministic():
    a = make_iid_clients_from_pool(NC, SPC, base_config=BASE, shuffle_seed=123)
    b = make_iid_clients_from_pool(NC, SPC, base_config=BASE, shuffle_seed=123)
    for x, y in zip(a, b):
        assert torch.equal(x.tensor, y.tensor)
    c = make_iid_clients_from_pool(NC, SPC, base_config=BASE, shuffle_seed=456)
    assert not torch.equal(a[0].tensor, c[0].tensor), "shuffle_seed must change the split"
