# Federated CSI Feedback

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![tests](https://github.com/kabNath/federated-csi-feedback/actions/workflows/tests.yml/badge.svg)](https://github.com/kabNath/federated-csi-feedback/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/federated-csi-feedback.svg)](https://pypi.org/project/federated-csi-feedback/)
[![Release](https://img.shields.io/github/v/release/kabNath/federated-csi-feedback)](https://github.com/kabNath/federated-csi-feedback/releases/latest)

An end-to-end CsiNet-style autoencoder for CSI compression, trained with FedAvg across synthetic heterogeneous wireless channel scenarios.

**What it demonstrates:** PyTorch training, angular-delay channel representation, IID/non-IID partitioning, federated aggregation, reproducible benchmark design, checkpointed command-line tools and ONNX browser inference.

## Try it

```bash
pip install federated-csi-feedback
fedcsi info --device cpu
```

From a clone:

```bash
pip install -e ".[dev]"
pytest tests/ -v
python -m benchmarks.compare
```

- [Browser inference demo](spaces-static/): separate ONNX encoders and decoders, with a PyTorch reference self-check.
- [Local Gradio interface](app.py)
- [PyPI](https://pypi.org/project/federated-csi-feedback/) · [Releases](https://github.com/kabNath/federated-csi-feedback/releases)

## Results and limitations

In the fair comparison, both the centralised and FedAvg arms were tuned on a separate validation split. Centralised training led by **0.544 dB NMSE** (centralised minus FedAvg: −0.544 dB, 95% bootstrap CI [−0.720, −0.307]). This is based on four evaluation seeds, one tuning seed and a limited grid.

The channels are synthetic, not a standardised 3GPP simulator or physical measurements. The single-seed five-regime comparison and the earlier learning-rate diagnosis are retained as separate exploratory evidence.

- [Technical guide: architecture, experiments and CLI](docs/TECHNICAL_GUIDE.md)
- [Fair comparison report](results/FAIR_COMPARISON.md) · [Raw metrics](results/fair_comparison.json)

## Project map

| Path | Purpose |
|---|---|
| `fedcsi/` | Channel model, datasets, CsiNet, FedAvg, CLI |
| `benchmarks/` | Comparison and selection diagnostics |
| `tests/` | Regression tests, CLI and ONNX equivalence |
| `results/`, `docs/` | Reports, metrics and figures |
| `scripts/export_onnx.py`, `spaces-static/` | Browser inference export and application |
| [RELEASE.md](RELEASE.md) | Historical v0.1.0 release dossier |

[MIT license](LICENSE).
