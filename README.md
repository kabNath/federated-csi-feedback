# federated-csi-feedback

**Federated learning for CSI feedback compression in AI-RAN — CsiNet + FedAvg under non-IID channel statistics**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![tests](https://github.com/kabNath/federated-csi-feedback/actions/workflows/tests.yml/badge.svg)](https://github.com/kabNath/federated-csi-feedback/actions/workflows/tests.yml)

An end-to-end implementation of an autoencoder-based CSI feedback pipeline,
trained with FedAvg across heterogeneous clients. Targets the 3GPP Release 18
study item *AI/ML for NR Air Interface* and the broader NVIDIA Aerial / O-RAN
AI-ML roadmap.

---

## Why this exists

In massive MIMO, the UE has to feed back its measured channel matrix
`H ∈ C^{Nt × Nc}` to the gNB every coherence interval so the gNB can compute
precoding weights. Type II codebooks (5G Rel-16) achieve modest compression
with significant overhead. ML-based compression — autoencoders trained on
real channel statistics — does substantially better, and **3GPP Release 18
formally adopted it as a study item in 2024**.

The catch: training an autoencoder needs CSI data from many UEs across many
deployment regimes (dense urban, suburban, rural, indoor). UEs aren't going
to ship raw CSI to a central server. **Federated learning is the natural fit**:
each cell trains locally, only model weights cross the network.

This repo asks the basic engineering question: *how much performance do we
lose by going federated, and how does the loss scale with channel
heterogeneity?* It builds the smallest defensible setup that answers it.

---

## Results

### Reconstruction quality — four training regimes

We compare four regimes on a **mixed-scenario test set** (500 samples spanning
five channel scenarios: urban-tight, urban-medium, suburban-wide, long-delay,
wide-angle-short):

![Comparison](docs/comparison.png)

| Method                 | NMSE (dB) | Cosine similarity |
|------------------------|----------:|------------------:|
| Local-only (no FL)     | -0.44     | 0.332             |
| **FedAvg non-IID**     | **-2.55** | **0.646**         |
| FedAvg IID             | -1.98     | 0.592             |
| Centralised (oracle)   | -2.07     | 0.603             |

### Convergence

![Learning curves](docs/learning_curves.png)

Three observations:

1. **Local-only training is 1.5-2 dB worse than any FL variant.** This is the
   core argument for federated CSI feedback: a single cell does not see enough
   channel diversity to train a robust encoder/decoder pair on its own.
2. **FedAvg converges to centralised performance.** The privacy-preserving
   path costs essentially nothing in steady state — what you'd expect from
   theory when local datasets are well-behaved.
3. **Non-IID is not the disaster the FL literature sometimes suggests.** In
   this setup FedAvg non-IID is actually slightly better than centralised,
   which we read as ensemble-like regularisation from averaging clients with
   different specialisations. Reproducibility across seeds is left as a
   roadmap item.

### Honest caveats

Numbers should be read as **relative trends, not absolute records**:

- Trained for ~50 effective epochs on CPU, ~1500 training samples total.
  Reference CsiNet papers train 1000+ epochs on 100k+ samples and report
  NMSE in the −10 to −20 dB range.
- The CsiNet here is intentionally small (~30k parameters) to keep CPU
  training tractable.
- Channel model is synthetic (multipath + ULA), not a 3GPP TDL or real
  measurement campaign.

What carries over to production: the **architecture**, the **federated
training loop**, and the **non-IID partitioning strategy** are
production-faithful. Scaling to longer training, real datasets, and larger
models is the standard delta.

---

## Architecture

```
Each client k (= UE / cell):
  ┌───────────────────────────────────────────────────────────┐
  │  Local CSI data H_k ∈ C^{16 × 32}                         │
  │                                                           │
  │  Angular-Delay transform → truncate (→ 16 × 16 sparse)    │
  │                                                           │
  │  Real 2-channel tensor (real, imag) → per-sample norm     │
  │                                                           │
  │  ┌─────────────────┐         ┌──────────────────────┐    │
  │  │ Encoder         │  code   │ Decoder              │    │
  │  │ Conv + Dense    │ ─────►  │ Dense + RefineNet ×2 │    │
  │  │  output: R^64   │ (8× compression)│ + Conv + tanh  │  │
  │  └─────────────────┘         └──────────────────────┘    │
  │                                                           │
  │  Local SGD (2 epochs/round)                              │
  └───────────────────────────────────────────────────────────┘
                                │
                                ▼  (model weights, NOT data)
                       ┌──────────────────┐
                       │ FedAvg server    │
                       │ weighted average │
                       └──────────────────┘
                                │
                                ▼
                       Broadcast new global model
                       (15-30 communication rounds)
```

The encoder/decoder follow CsiNet (Wen et al., IEEE WCL 2018): Conv +
BatchNorm + LeakyReLU on the encoder side; Dense + two RefineNet residual
blocks + Conv + tanh on the decoder side. The compression ratio reported
above (8×) is `2 × Nt × Nc_trunc / code_dim = 512 / 64`.

---

## Repository layout

```
federated-csi-feedback/
├── src/
│   ├── channel.py             # MIMO channel + angular-delay transform
│   ├── dataset.py             # PyTorch dataset + non-IID partitioning
│   ├── csinet.py              # CsiNet autoencoder + NMSE / cosine metrics
│   └── federated.py           # FedAvg, centralised, local-only training
├── benchmarks/
│   └── compare.py             # End-to-end 4-way comparison + plots
├── tests/
│   └── test_all.py            # 16 unit tests, all passing
└── docs/
    ├── comparison.png
    └── learning_curves.png
```

---

## Quick start

```bash
git clone https://github.com/kabNath/federated-csi-feedback.git
cd federated-csi-feedback
pip install -r requirements.txt

# Run the test suite (fast, ~1 min on CPU)
pytest tests/ -v

# Run the full 4-way comparison (~3 min on CPU)
python -m benchmarks.compare
```

The benchmark generates `docs/comparison.png` and `docs/learning_curves.png`
from scratch. Reproducibility is via a fixed seed in `compare.py`.

---

## Channel scenarios

Five scenarios are configured in `src/dataset.py`:

| Name                    | Angular spread (°) | RMS delay spread | Paths |
|-------------------------|------------------:|-----------------:|------:|
| urban_micro_tight       | 5                 | 2                | 5     |
| urban_macro_medium      | 15                | 4                | 5     |
| suburban_wide           | 25                | 5                | 6     |
| long_delay              | 8                 | 8                | 7     |
| wide_angle_short        | 20                | 2                | 5     |

For the **non-IID** setup, the five clients each receive samples from a
different scenario. For the **IID** setup, all five clients see
`urban_macro_medium` only. The test set spans all five.

---

## Engineering choices worth defending in interview

1. **Per-sample normalisation, not global.** Each CSI sample is scaled by its
   own max-abs value so the tanh output activation gets a usable gradient
   signal. Global normalisation (max over the whole dataset) was the first
   thing I tried and it failed badly: many samples collapsed near zero.
2. **Analytical 2D DFT for the AD transform.** Most CsiNet implementations
   call the FFT once per sample; we keep the same path but the math is
   exposed in `channel.py` for inspectability.
3. **Truncation to the first 16 delay bins.** With our RMS delay spread of
   2–8 samples this preserves > 95% of channel energy (verified by a unit
   test). Truncation is what makes the compression ratio reportable: we
   compress against the truncated representation, not the full one.
4. **Per-client equal weighting in FedAvg.** Local dataset sizes are equal,
   so the weighted average reduces to a plain average. For unequal sizes
   the implementation handles it correctly (see `federated_average`).
5. **Same total client-epochs across regimes.** The centralised baseline
   gets `num_rounds × local_epochs` epochs over the pooled data, so the
   comparison is per-compute-unit, not per-wall-time.

---

## References

1. Z. Wen, T. Shih, S. Jin, "Deep Learning for Massive MIMO CSI Feedback,"
   *IEEE Wireless Communications Letters*, vol. 7, no. 5, pp. 748-751, 2018.
2. H. B. McMahan et al., "Communication-Efficient Learning of Deep Networks
   from Decentralized Data," *AISTATS*, 2017.
3. 3GPP TR 38.843, "Study on AI/ML for NR Air Interface", Release 18, 2024.
4. NVIDIA, *Aerial cuPHY documentation*, https://developer.nvidia.com/aerial-sdk
5. F. Sattler et al., "Robust and Communication-Efficient Federated Learning
   from Non-IID Data," IEEE TNNLS, 2020.

---

## Roadmap

- [ ] Replace synthetic channel with 3GPP TDL-A / TDL-C / CDL-D realisations
- [ ] Quantisation of the compressed code (4-bit, 6-bit) — closer to deployment
- [ ] Compare FedAvg with **FedProx** (proximal term mitigates client drift)
      and **FedNova** (normalised updates) on the non-IID setup
- [ ] Multi-seed runs with statistical significance reporting
- [ ] Larger model + longer training to reproduce CsiNet's −10 dB numbers
- [ ] Personalised FL: per-client decoder head, shared encoder

---

## Citation

```bibtex
@misc{kabore2026fedcsi,
  author       = {Wendenda Nathanael Kabor\'e},
  title        = {{federated-csi-feedback}: CSI feedback compression with
                  FedAvg under non-IID channel statistics},
  year         = {2026},
  howpublished = {\url{https://github.com/kabNath/federated-csi-feedback}}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Author

Wendenda Nathanael Kaboré — PhD candidate, Electronic Engineering, National
Taipei University of Technology. AI-native wireless systems, multi-agent
deep RL, 6G / SAGIN / federated learning.
