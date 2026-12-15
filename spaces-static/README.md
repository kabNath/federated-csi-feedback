---
title: Federated CSI Feedback — Browser Compression
emoji: 📶
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
---

# Federated CSI feedback — compression in your browser

A CsiNet autoencoder compresses a 16×16 MIMO channel matrix to a 64-number
codeword and reconstructs it, running **client-side** with a vendored
`onnxruntime-web`. No server, no Python, no inference API, no third-party
request.

Encoder and decoder are **separate ONNX graphs**, because that is the shape of
the real problem: the handset runs the encoder and sends only the codeword over
the air; the base station runs the decoder. A demo exposing only the round trip
would hide the one quantity the design is about.

## What it does

- Four training regimes: centralised, federated IID, federated non-IID, local-only.
- Twenty real channel samples across five scenarios from the project's own
  clustered-delay-line model.
- Original, reconstruction and absolute-error heatmaps.
- NMSE in dB and complex cosine similarity, computed in the page.
- The 64-value codeword, drawn.

## Self-check against PyTorch

The page ships a reference table computed with PyTorch before packaging. The
button runs all four models over all twenty samples **in the browser** and
compares. Current result:

| regime | NMSE here | NMSE PyTorch | cosine here | cosine PyTorch | |
|---|---:|---:|---:|---:|---|
| centralised | −2.8923 | −2.8923 | 0.64070 | 0.64070 | match |
| federated-iid | −2.9861 | −2.9861 | 0.63671 | 0.63671 | match |
| federated-noniid | −3.0184 | −3.0184 | 0.64378 | 0.64378 | match |
| local | −0.9851 | −0.9851 | 0.42803 | 0.42803 | match |

Worst disagreement over 80 encode+decode passes: **3.7e-07**.

That check earned its place immediately. The first version of this page
computed cosine similarity as a plain real dot product over the 512 values and
disagreed with PyTorch by up to 0.014. The reference metric is the **magnitude
of the complex inner product** — the tensor is two channels of a complex field,
and the imaginary term `Σ(Ht_i·Hp_r − Ht_r·Hp_i)` is not optional. A real dot
product keeps only the first term and is always smaller.

## What these numbers are, and what they are not

**The four checkpoints share one set of hyperparameters and one seed.** They
exist to make the demo work, not to rank the regimes. At equal untuned settings
the federated arms come out marginally ahead of centralised — the *opposite* of
the project's fair comparison, where each arm was tuned on a held-out
validation split and centralised led by **0.544 dB, 95 % CI [−0.720, −0.307]**
over four evaluation seeds. A single-seed gap of ~0.1 dB is well inside that
noise. Read the ranking from
[`FAIR_COMPARISON.md`](https://github.com/kabNath/federated-csi-feedback/blob/main/results/FAIR_COMPARISON.md).

**The `local` arm is the one honest gap**: about 2 dB behind, because each
client trains alone on one scenario. That argument does not depend on tuning.

**Synthetic channels**, from the project's own model across five scenarios —
not measurements, and not a standardised 3GPP channel implementation.
Compression ratio fixed at 64/512 = 0.125.

## Building it

```bash
./fetch_runtime.sh          # vendors onnxruntime-web 1.20.1 into ort/
python -m http.server 8000  # then open http://127.0.0.1:8000/
```

Regenerate the models with
`python ../scripts/export_onnx.py --all-from ../checkpoints --out-dir .`.

Code: [kabNath/federated-csi-feedback](https://github.com/kabNath/federated-csi-feedback) ·
`pip install federated-csi-feedback`
