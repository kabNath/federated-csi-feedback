# federated-csi-feedback

**Federated learning for CSI feedback compression in AI-RAN — CsiNet + FedAvg under non-IID channel statistics**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![tests](https://github.com/kabNath/federated-csi-feedback/actions/workflows/tests.yml/badge.svg)](https://github.com/kabNath/federated-csi-feedback/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/federated-csi-feedback.svg)](https://pypi.org/project/federated-csi-feedback/)
[![Release](https://img.shields.io/github/v/release/kabNath/federated-csi-feedback)](https://github.com/kabNath/federated-csi-feedback/releases/latest)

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

We compare five regimes on a **mixed-scenario test set** (500 samples spanning
five channel scenarios: urban-tight, urban-medium, suburban-wide, long-delay,
wide-angle-short):

![Comparison](docs/comparison.png)

| Method                      | NMSE (dB) | Cosine similarity |
|-----------------------------|----------:|------------------:|
| Local-only (no FL)          | -0.37     | 0.307             |
| **FedAvg non-IID**          | **-2.54** | **0.645**         |
| FedAvg IID (same pool)      | -2.45     | 0.637             |
| FedAvg IID (1 scenario)     | -1.99     | 0.592             |
| Centralised (oracle)        | -2.08     | 0.604             |

> **The IID row was corrected on 2026-12-15.** An earlier version of this table
> compared non-IID (-2.55 dB) against an "IID" arm at -1.98 dB and read the
> 0.57 dB gap as evidence that heterogeneity costs little. That comparison was
> confounded: `make_client_datasets(iid=True)` gives **all five clients the same
> single scenario** (`urban_macro_medium`) while the test set spans five, so that
> arm differed from the non-IID arm in two ways at once — how data is split
> across clients *and* how much scenario diversity the federation sees in total.
> It measured data diversity, not IID-ness.
>
> `make_iid_clients_from_pool` adds the proper control: the **same pool** the
> non-IID clients draw from, shuffled uniformly across clients, so partitioning
> is the only thing that differs.
>
> Read the direction carefully. Non-IID is **not penalised here — it is 0.09 dB
> ahead** of the matched IID partition (-2.54 vs -2.45 dB). What the correction
> changes is the *size* of that lead, not its sign: measured against the
> single-scenario arm it looked like 0.55 dB, and about 84% of that was the
> federation seeing five regimes instead of one, not heterogeneity helping.
> A 0.09 dB lead on one seed is, in practice, **indistinguishable from no
> difference** — which is the defensible claim: at this scale, how the data is
> partitioned across clients barely matters. Calling it a measured penalty, or
> a measured benefit, would both overstate one seed.
>
> The single-scenario arm is kept, relabelled, because it answers a different
> and legitimate question: what if the whole federation only ever sees one
> regime? That costs 0.46-0.55 dB, and it is the largest effect in the table
> after local-only training.

### Convergence

![Learning curves](docs/learning_curves.png)

Three observations:

1. **Local-only training is ~2 dB worse than any FL variant.** This is the
   core argument for federated CSI feedback: a single cell does not see enough
   channel diversity to train a robust encoder/decoder pair on its own. This is
   the largest and most robust effect in the table.
2. **How the data is partitioned across clients barely matters here.** Against
   a matched IID partition, non-IID is 0.09 dB *ahead* — a difference too small
   on one seed to call a benefit or a penalty. That is the claim the correction
   strengthens: it now rests on a comparison where partitioning is the only
   variable. Note the scope: five clients, equal dataset sizes, scenarios that
   differ in spread but share a generative model. This is mild heterogeneity,
   not the pathological label-skew that FL papers usually mean.
3. **FedAvg beating the centralised oracle was a learning-rate artifact.**
   Investigated on 2026-12-15 with `benchmarks/oracle_diagnosis.py`: three
   seeds, two compute budgets, four learning rates, two weight decays. The
   centralised arm had been run at `lr = 1e-3`, which is under-tuned for pooled
   training. At `lr = 3e-3` it reaches **−3.355 ± 0.183 dB** against FedAvg's
   **−2.023 ± 0.671 dB** over the same three seeds — the oracle recovers the
   lead by **1.33 dB**.

   The first hypothesis was wrong, and in the opposite direction. "Equal total
   client-epochs" does give the centralised arm ~4.7× more sequential Adam
   steps than any one FedAvg client path, but cutting it to a step-matched
   11 epochs makes it *much* worse (−1.65 dB at the same best LR). It was never
   under-trained; it was under-tuned.

**Read point 3 as exploratory, not settled.** Three things stop it being a
result:

   - **Three seeds.** FedAvg's own spread over them is ±0.671 dB, wider than
     several of the gaps being discussed. The single-seed −2.54 dB in the table
     above sits on the favourable side of that distribution.
   - **The centralised learning rate was selected on the test set.** That is the
     same bias this project criticises elsewhere, reproduced here: sweeping four
     LRs and reporting the best one makes −3.355 dB optimistic by an unknown
     amount.
   - **FedAvg was not tuned at all** — it ran at the fixed `lr = 1e-3`
     throughout. So the comparison is now unfair in the *other* direction.

   A defensible comparison needs both arms tuned on an independent validation
   split and repeated over enough seeds. **That comparison has now been run**
   — see below.

4. **The fair comparison, 2026-12-15.** `benchmarks/fair_comparison.py` tunes
   both arms on a validation split disjoint from the test set (seed 7777
   against 9999), with equal-sized grids of eight configurations per arm, and
   with tuning and evaluation seeds disjoint.

   | | |
   |---|---:|
   | FedAvg (lr = 3e-3, 2 local epochs) | **−3.058 ± 0.211 dB** |
   | Centralised (lr = 1e-2, 50 epochs) | **−3.603 ± 0.288 dB** |
   | Paired difference (centralised − FedAvg) | **−0.544 dB** |
   | 95 % bootstrap CI | **[−0.720, −0.307]** |

   The interval lies entirely below zero, so the centralised arm is ahead. But
   the gap is **0.544 dB, not 1.33 dB**: the biased figure was about 2.4× the
   fair one. The direction of point 3 survives; its magnitude does not.

   Two limitations, one of which cuts against the number reported here. The
   centralised arm's selection sits at the **grid boundary** (lr = 1e-2 is the
   largest rate offered and it won), while FedAvg's is interior — so widening
   the grid would, if anything, widen the gap, making 0.544 dB more likely an
   under-estimate than an over-estimate. And selection used **one tuning seed**
   with **four evaluation seeds**, which is small.

   Full record, including a misconfiguration in the first run of that script
   and how it was caught:
   [`results/FAIR_COMPARISON.md`](results/FAIR_COMPARISON.md).

Every number in the main table is **a single seed (42)**; the oracle
investigation uses three; the fair comparison above uses four evaluation seeds
with tuning held out. The main table has not been re-measured under the fair
protocol.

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
├── fedcsi/                    # installable package (import fedcsi)
│   ├── channel.py             # MIMO channel + angular-delay transform
│   ├── dataset.py             # PyTorch dataset + non-IID partitioning
│   ├── csinet.py              # CsiNet autoencoder + NMSE / cosine metrics
│   ├── federated.py           # FedAvg, centralised, local-only training
│   └── cli.py                 # fedcsi info / train / eval
├── benchmarks/
│   ├── compare.py             # End-to-end 4-way comparison + plots
│   ├── oracle_diagnosis.py    # Centralised-reference anomaly diagnosis
│   ├── fair_comparison.py     # Both arms tuned on a held-out validation split
│   └── selection_stability.py # Diagnostic: did one tuning seed mislead?
├── tests/
│   ├── test_all.py            # Core unit tests
│   ├── test_iid_partition.py  # IID control partitioning
│   └── test_cli.py            # CLI contract + checkpoint round-trip
└── docs/
    ├── comparison.png
    └── learning_curves.png
```

---

## Install

```bash
pip install federated-csi-feedback
```

Published on PyPI as
[`federated-csi-feedback`](https://pypi.org/project/federated-csi-feedback/);
distributions are also attached to the
[v0.1.0 release](https://github.com/kabNath/federated-csi-feedback/releases/tag/v0.1.0).

Installing puts five commands on `PATH`. Verified from the published wheel:

```bash
$ fedcsi info --device cpu
  parameters       : 299186
  compression ratio: 0.1250
  Channel scenarios  : 5

$ fedcsi train --regime federated-noniid --num-clients 2 \
    --samples-per-client 40 --rounds 2 --local-epochs 1 \
    --test-samples 60 --seed 7 --device cpu --out-dir ck --tag smoke
  final (single global model): NMSE=6.564 dB  cosine=0.0503

$ fedcsi eval --checkpoint ck/smoke.pt --test-samples 60 --device cpu
  NMSE       : 6.564 dB
```

`eval` rebuilds the model from the checkpoint alone and reproduces what `train`
reported. That short run is an **install check, not a result**: at 2 clients and
2 rounds the autoencoder has not converged, and its NMSE says nothing about the
regimes. The results tables below come from `benchmarks/compare.py` and
`benchmarks/fair_comparison.py` at their published settings.

## Quick start

```bash
git clone https://github.com/kabNath/federated-csi-feedback.git
cd federated-csi-feedback
pip install -e ".[dev]"

# Run the test suite (fast, ~1 min on CPU)
pytest tests/ -v

# Run the full 4-way comparison (~3 min on CPU)
python -m benchmarks.compare
```

The benchmark generates `docs/comparison.png` and `docs/learning_curves.png`
from scratch. Reproducibility is via a fixed seed in `compare.py`.

### Interactive applications

Two, sharing the same checkpoints and the same metric definitions.

**Browser** — [`spaces-static/`](spaces-static/) runs the four models
client-side with a vendored `onnxruntime-web`: no server, no Python, no
third-party request. Encoder and decoder are separate ONNX graphs, because
that is the shape of the real problem — the handset runs the encoder and sends
only the 64-value codeword over the air.

```bash
cd spaces-static && ./fetch_runtime.sh && python -m http.server 8000
```

It carries a self-check: a PyTorch reference table computed before packaging,
and a button that re-runs all four models over all twenty samples *in the
browser* and compares. Verified in headless Chrome, 80 encode+decode passes,
worst disagreement **3.7e-07**:

| regime | NMSE here | NMSE PyTorch | cosine here | cosine PyTorch | |
|---|---:|---:|---:|---:|---|
| centralised | −2.8923 | −2.8923 | 0.64070 | 0.64070 | match |
| federated-iid | −2.9861 | −2.9861 | 0.63671 | 0.63671 | match |
| federated-noniid | −3.0184 | −3.0184 | 0.64378 | 0.64378 | match |
| local | −0.9851 | −0.9851 | 0.42803 | 0.42803 | match |

That check paid for itself immediately: the first version of the page computed
cosine similarity as a plain real dot product and disagreed by up to 0.014.
The metric is the magnitude of the **complex** inner product, and the
imaginary term is not optional. `tests/test_onnx_equivalence.py` now pins the
definition with a case where the two answers differ by 1.0.

**Python** — [`app.py`](app.py) runs PyTorch server-side, which lets it do
what the browser page cannot: a per-scenario breakdown showing *where* a
regime loses.

```bash
pip install -e ".[dev]" gradio && python app.py
```

| scenario | local NMSE | federated non-IID NMSE |
|---|---:|---:|
| urban_micro_tight | −2.413 | −6.024 |
| urban_macro_medium | −0.770 | −2.739 |
| suburban_wide | +0.038 | −1.245 |
| long_delay | −0.152 | −1.420 |
| wide_angle_short | −0.602 | −2.019 |
| **mean** | **−0.780** | **−2.690** |

Eight samples per scenario. The local-only arm is about 1.9 dB behind
everywhere, because each client trains alone on one scenario — the argument
for collaborating, and the one comparison here that does not depend on
hyperparameter tuning.

### ONNX export

```bash
python scripts/export_onnx.py --all-from checkpoints --out-dir onnx
pytest tests/test_onnx_equivalence.py
```

Three graphs per checkpoint — encoder, decoder, and the composed model, at
opset 17. Equivalence with PyTorch is ~1e-6 absolute on tensors of range 0.85.

**Demo checkpoints are not a ranking.** The four share one seed and one set of
untuned hyperparameters; at equal settings the federated arms edge out
centralised, which is the opposite of
[`results/FAIR_COMPARISON.md`](results/FAIR_COMPARISON.md), where tuning each
arm on a held-out split put centralised ahead by 0.544 dB, 95 % CI
[−0.720, −0.307]. A single-seed gap near 0.1 dB is inside that noise.

### Command-line interface

Installing the package puts three commands on `PATH`:

```bash
fedcsi info                      # environment, model geometry, scenarios
fedcsi train --regime <regime>   # train, checkpoint, write metrics JSON
fedcsi eval --checkpoint <path>  # re-evaluate a saved checkpoint
fedcsi-compare                   # benchmarks/compare.py
fedcsi-diagnose                  # benchmarks/oracle_diagnosis.py
```

`--regime` is one of `centralised`, `local`, `federated-iid`,
`federated-noniid`. A short run, useful for checking the install:

```bash
fedcsi train --regime federated-noniid \
  --num-clients 2 --samples-per-client 40 \
  --rounds 2 --local-epochs 1 --test-samples 60 \
  --out-dir checkpoints --tag quickcheck
fedcsi eval --checkpoint checkpoints/quickcheck.pt --test-samples 60
```

`train` writes two files per run: `<tag>.pt`, a self-describing checkpoint
carrying the model and dataset configuration, the regime and the seed; and
`<tag>_metrics.json`, carrying the full per-round history plus the Python and
PyTorch versions the run used. `eval` rebuilds the model from the checkpoint
alone, so it needs none of the original training arguments.

Two notes on reading the numbers. NMSE and cosine similarity are averaged over
batches, matching `benchmarks/compare.py` so CLI output stays comparable with
the results table above; because a batch-averaged mean is not a sample-averaged
one, hold `--batch-size` fixed when comparing runs. For `--regime local` the
reported metric is the mean over the K independently trained client models,
while the saved checkpoint is client 0 — the metric describes the regime, the
checkpoint is one sample from it.

Short runs like the one above are install checks, not results: at 2 clients and
2 rounds the autoencoder has not converged, and the NMSE it prints says nothing
about the regimes' relative performance. The table above comes from
`benchmarks/compare.py` at its published settings.

---

## Channel scenarios

Five scenarios are configured in `fedcsi/dataset.py`:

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
