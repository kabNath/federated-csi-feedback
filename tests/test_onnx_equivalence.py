"""ONNX graphs must compute what PyTorch computes, and the split must compose.

Three things are checked, and the third is the one that caught a real bug:

1. The full graph agrees with the PyTorch model.
2. Encoder and decoder, composed, agree with the full graph. In a real link
   those halves run on different machines, so a demo that only ever exercised
   the round trip would never notice them drifting apart.
3. The metrics are the project's own. `cosine_similarity` is the magnitude of
   the **complex** inner product, not a real dot product over the flattened
   tensor. The browser page first implemented the latter and disagreed with
   PyTorch by up to 0.014 — small enough to look like noise, large enough to
   mislead. This test pins the definition.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

ort = pytest.importorskip("onnxruntime", reason="onnxruntime not installed")

from fedcsi.csinet import CsiNet, cosine_similarity, nmse_db  # noqa: E402
from fedcsi.dataset import CSIDatasetConfig, make_test_dataset  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ONNX_DIR = Path(__import__("os").environ.get("FEDCSI_ONNX_DIR", REPO / "onnx"))
CKPT_DIR = REPO / "checkpoints"

ATOL = 1e-5


def _manifest():
    m = ONNX_DIR / "onnx_manifest.json"
    if not m.is_file():
        return []
    return json.loads(m.read_text())["models"]


pytestmark = pytest.mark.skipif(
    not _manifest(),
    reason="no ONNX exports; run `fedcsi train` then "
           "`python scripts/export_onnx.py --all-from checkpoints --out-dir onnx`",
)


def _load(rec):
    ck = torch.load(CKPT_DIR / rec["checkpoint"], map_location="cpu", weights_only=False)
    m = CsiNet(**ck["model_config"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    cfg = CSIDatasetConfig(
        num_samples=32, num_antennas=ck["model_config"]["num_antennas"],
        num_subcarriers=ck["dataset_config"].get("num_subcarriers", 32),
        truncate_delay_bins=ck["model_config"]["truncate_delay_bins"])
    ds = make_test_dataset(num_samples=32, base_config=cfg, seed=9999)
    x = torch.stack([ds[i] for i in range(len(ds))])
    return m, x


def _sess(name):
    return ort.InferenceSession(str(ONNX_DIR / name), providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("rec", _manifest(), ids=lambda r: r["regime"] or r["checkpoint"])
def test_full_graph_matches_pytorch(rec):
    model, x = _load(rec)
    with torch.no_grad():
        expected = model(x).numpy()
    got = _sess(rec["files"]["full"]).run(["csi_hat"], {"csi": x.numpy().astype(np.float32)})[0]
    np.testing.assert_allclose(got, expected, atol=ATOL, rtol=1e-4)


@pytest.mark.parametrize("rec", _manifest(), ids=lambda r: r["regime"] or r["checkpoint"])
def test_encoder_decoder_compose_to_the_full_graph(rec):
    """The halves run on different machines in a real link; they must agree."""
    _, x = _load(rec)
    xn = x.numpy().astype(np.float32)
    code = _sess(rec["files"]["encoder"]).run(["codeword"], {"csi": xn})[0]
    assert code.shape == (len(x), rec["codeword_values"])
    split = _sess(rec["files"]["decoder"]).run(["csi_hat"], {"codeword": code})[0]
    full = _sess(rec["files"]["full"]).run(["csi_hat"], {"csi": xn})[0]
    np.testing.assert_allclose(split, full, atol=ATOL, rtol=1e-4)


@pytest.mark.parametrize("rec", _manifest(), ids=lambda r: r["regime"] or r["checkpoint"])
def test_metrics_agree_between_runtimes(rec):
    model, x = _load(rec)
    with torch.no_grad():
        t_hat = model(x)
    o_hat = torch.from_numpy(
        _sess(rec["files"]["full"]).run(["csi_hat"], {"csi": x.numpy().astype(np.float32)})[0])
    assert nmse_db(x, o_hat) == pytest.approx(nmse_db(x, t_hat), abs=1e-4)
    assert cosine_similarity(x, o_hat) == pytest.approx(
        cosine_similarity(x, t_hat), abs=1e-5)


def test_cosine_is_the_complex_inner_product_not_a_real_dot():
    """Pin the definition the browser page has to reimplement.

    A real dot product over the flattened tensor keeps only the real part of
    the complex inner product and is therefore never larger. Constructing a
    case where the two differ is what makes this a test rather than a comment.
    """
    torch.manual_seed(0)
    a = torch.randn(1, 2, 4, 4)
    # Rotate by 90 degrees in the complex plane: (r, i) -> (-i, r). The complex
    # inner product keeps its magnitude; the real dot product collapses.
    b = torch.stack([-a[:, 1], a[:, 0]], dim=1)

    rho = cosine_similarity(a, b)
    flat_a, flat_b = a.flatten(), b.flatten()
    real_dot = float(torch.dot(flat_a, flat_b) /
                     (flat_a.norm() * flat_b.norm()))

    assert rho == pytest.approx(1.0, abs=1e-5), (
        "a 90-degree complex rotation must keep |rho| = 1")
    assert abs(real_dot) < 1e-5, "the real dot product collapses to zero here"
    assert rho > real_dot + 0.9
