"""Tests for the fedcsi command-line interface and packaging.

These cover the contract the CLI promises: that the package is importable under
its distribution name, that every training regime runs end to end, that a saved
checkpoint carries enough metadata to be reloaded without the original
arguments, and that `eval` reproduces the metric `train` reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from fedcsi.cli import REGIMES, build_parser, main


def test_package_importable_under_distribution_name():
    """The package must not be importable as `src` any more."""
    import fedcsi

    assert fedcsi.__version__
    assert hasattr(fedcsi, "CsiNet")
    assert hasattr(fedcsi, "federated_train")


def test_parser_rejects_unknown_regime():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--regime", "not-a-regime"])


def test_info_runs():
    assert main(["info", "--device", "cpu"]) == 0


@pytest.mark.parametrize("regime", REGIMES)
def test_train_writes_checkpoint_and_metrics(regime, tmp_path):
    """Every regime trains, saves a checkpoint and records its provenance."""
    rc = main([
        "train", "--regime", regime,
        "--num-clients", "2", "--samples-per-client", "16",
        "--rounds", "1", "--local-epochs", "1",
        "--test-samples", "16", "--batch-size", "8",
        "--seed", "3", "--device", "cpu",
        "--out-dir", str(tmp_path), "--tag", "t", "--quiet",
    ])
    assert rc == 0

    ckpt_path = tmp_path / "t.pt"
    metrics_path = tmp_path / "t_metrics.json"
    assert ckpt_path.is_file()
    assert metrics_path.is_file()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["regime"] == regime
    assert ckpt["seed"] == 3
    assert ckpt["format_version"] == 1
    # The checkpoint must be self-describing: enough to rebuild the model
    # without re-supplying the training arguments.
    assert set(ckpt["model_config"]) == {
        "num_antennas", "truncate_delay_bins", "code_dim",
    }

    record = json.loads(metrics_path.read_text())
    assert record["regime"] == regime
    assert record["torch"] == torch.__version__
    assert "nmse_db" in record["final_metrics"]
    assert "cosine" in record["final_metrics"]
    assert record["metric_scope"]
    assert record["history"]


def test_eval_reproduces_train_metric(tmp_path):
    """eval at the same batch size must reproduce what train reported."""
    main([
        "train", "--regime", "federated-noniid",
        "--num-clients", "2", "--samples-per-client", "16",
        "--rounds", "1", "--local-epochs", "1",
        "--test-samples", "16", "--batch-size", "8",
        "--seed", "11", "--device", "cpu",
        "--out-dir", str(tmp_path), "--tag", "rt", "--quiet",
    ])
    trained = json.loads((tmp_path / "rt_metrics.json").read_text())["final_metrics"]

    out_json = tmp_path / "eval.json"
    rc = main([
        "eval", "--checkpoint", str(tmp_path / "rt.pt"),
        "--test-samples", "16", "--batch-size", "8",
        "--device", "cpu", "--json", str(out_json),
    ])
    assert rc == 0

    reloaded = json.loads(out_json.read_text())["metrics"]
    # Same weights, same test set, same batching -> same number.
    assert reloaded["nmse_db"] == pytest.approx(trained["nmse_db"], abs=1e-4)
    assert reloaded["cosine"] == pytest.approx(trained["cosine"], abs=1e-4)


def test_eval_rejects_a_foreign_checkpoint(tmp_path):
    """A bare state_dict is not a fedcsi checkpoint and must be refused."""
    stray = tmp_path / "stray.pt"
    torch.save({"weights": torch.zeros(3)}, stray)
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--checkpoint", str(stray), "--device", "cpu"])
    assert "not a fedcsi checkpoint" in str(exc.value)


def test_eval_reports_a_missing_checkpoint_clearly(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([
            "eval", "--checkpoint", str(tmp_path / "absent.pt"), "--device", "cpu",
        ])
    assert "not found" in str(exc.value)


def test_repo_has_no_src_package():
    """Guard against the `src` package name coming back."""
    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "src").exists(), (
        "a top-level `src` package shadows every other project's `src` on "
        "install; the distribution package is `fedcsi`"
    )
