"""Gradio application for federated CSI feedback compression.

The Python counterpart to `spaces-static/`. Same four checkpoints, same
metrics, same honesty about what the numbers mean — but running PyTorch
server-side, which lets it do two things the browser page cannot: sweep a
regime over every scenario on demand, and report the per-scenario breakdown
that shows *why* the local-only arm falls behind.

    python app.py

On Hugging Face Spaces this file is the entry point and `checkpoints/` must be
present; `scripts/train_and_save.py` is not needed because the CLI produces
them: see the README.
"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fedcsi.csinet import CsiNet, cosine_similarity, nmse_db
from fedcsi.dataset import CHANNEL_SCENARIOS, CSIDatasetConfig, CSIDataset

REPO = Path(__file__).resolve().parent
CKPT_DIR = REPO / "checkpoints"
REGIMES = ["centralised", "federated-iid", "federated-noniid", "local"]

_models: dict[str, CsiNet] = {}


def load_model(regime: str) -> CsiNet | None:
    if regime in _models:
        return _models[regime]
    path = CKPT_DIR / f"{regime}.pt"
    if not path.is_file():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = CsiNet(**ck["model_config"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    _models[regime] = m
    return m


def sample_channel(scenario_index: int, index: int, seed_base: int = 7000):
    sc = CHANNEL_SCENARIOS[scenario_index]
    cfg = CSIDatasetConfig(num_samples=index + 1, num_antennas=16,
                           num_subcarriers=32, truncate_delay_bins=16,
                           scenario=sc, seed=seed_base + scenario_index)
    return CSIDataset(cfg)[index], sc


def _heat(ax, data, title, signed=True):
    panel = np.concatenate([data[0], data[1]], axis=1)
    if signed:
        peak = max(np.abs(panel).max(), 1e-12)
        ax.imshow(panel, cmap="RdBu_r", vmin=-peak, vmax=peak, aspect="auto")
    else:
        ax.imshow(np.abs(panel), cmap="inferno", aspect="auto")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("delay bin  (real | imag)", fontsize=7)
    ax.set_ylabel("antenna", fontsize=7)
    ax.tick_params(labelsize=6)


def reconstruct(regime: str, scenario_index: int, index: int):
    model = load_model(regime)
    if model is None:
        return None, f"No checkpoint for `{regime}`. Train it first:\n\n" \
                     f"    fedcsi train --regime {regime} --out-dir checkpoints --tag {regime}"
    x, sc = sample_channel(int(scenario_index), int(index))
    xb = x.unsqueeze(0)
    with torch.no_grad():
        code = model.encoder(xb)
        xh = model.decoder(code)
    nm = nmse_db(xb, xh)
    cs = cosine_similarity(xb, xh)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    fig.patch.set_facecolor("#0f1115")
    for ax in axes:
        ax.set_facecolor("#0f1115")
        for s in ax.spines.values():
            s.set_color("#272b35")
        ax.xaxis.label.set_color("#9aa1b1"); ax.yaxis.label.set_color("#9aa1b1")
        ax.title.set_color("#e6e8ee"); ax.tick_params(colors="#9aa1b1")
    _heat(axes[0], x.numpy(), "original")
    _heat(axes[1], xh[0].numpy(), "reconstructed")
    _heat(axes[2], (x - xh[0]).numpy(), "error", signed=False)
    axes[3].bar(range(code.shape[1]), code[0].numpy(), color="#6ea8fe", width=1.0)
    axes[3].set_title("codeword (64 values sent)", fontsize=9)
    axes[3].set_xlabel("index", fontsize=7)
    fig.tight_layout()

    text = (
        f"**{sc['name']}** — angular spread {sc['angular_spread_deg']}°, "
        f"rms delay {sc['rms_delay_spread']}, {sc['num_paths']} paths\n\n"
        f"| | |\n|---|---:|\n"
        f"| NMSE | **{nm:.3f} dB** |\n"
        f"| cosine similarity | **{cs:.4f}** |\n"
        f"| values in → out | 512 → 64 |\n"
        f"| compression ratio | 0.1250 |\n"
    )
    return fig, text


def per_scenario_table(regime: str, n_per: int = 8):
    """Where the local-only arm actually loses: one scenario at a time."""
    model = load_model(regime)
    if model is None:
        return f"No checkpoint for `{regime}`."
    rows = ["| scenario | NMSE dB | cosine |", "|---|---:|---:|"]
    all_nm = []
    for si, sc in enumerate(CHANNEL_SCENARIOS):
        cfg = CSIDatasetConfig(num_samples=n_per, num_antennas=16,
                               num_subcarriers=32, truncate_delay_bins=16,
                               scenario=sc, seed=7000 + si)
        ds = CSIDataset(cfg)
        xb = torch.stack([ds[i] for i in range(len(ds))])
        with torch.no_grad():
            xh = model(xb)
        nm, cs = nmse_db(xb, xh), cosine_similarity(xb, xh)
        all_nm.append(nm)
        rows.append(f"| {sc['name']} | {nm:.3f} | {cs:.4f} |")
    rows.append(f"| **mean** | **{np.mean(all_nm):.3f}** | |")
    rows.append("")
    rows.append(f"_{n_per} samples per scenario, seed 7000+index. "
                f"Spread across scenarios: {max(all_nm) - min(all_nm):.3f} dB._")
    return "\n".join(rows)


LIMITS = """
### What these numbers are, and what they are not

**One seed, one set of hyperparameters.** These checkpoints exist to make the
demo work, not to rank the regimes. At equal untuned settings the federated
arms come out marginally ahead of centralised — the *opposite* of the project's
fair comparison, where each arm was tuned on a held-out validation split and
centralised led by **0.544 dB, 95 % CI [−0.720, −0.307]** over four evaluation
seeds. A single-seed gap near 0.1 dB is well inside that noise. The ranking
lives in `results/FAIR_COMPARISON.md`, not here.

**The `local` arm is the one honest gap** — about 2 dB behind, because each
client trains alone on one scenario and never sees the others. The per-scenario
table shows that directly, and it does not depend on tuning.

**Synthetic channels** from this project's clustered-delay-line model across
five scenarios: not measurements, and not a standardised 3GPP implementation.
"""


def build() -> gr.Blocks:
    with gr.Blocks(title="Federated CSI feedback", theme=gr.themes.Base()) as demo:
        gr.Markdown(
            "# Federated CSI feedback — compression and reconstruction\n"
            "A CsiNet autoencoder compresses a 16×16 MIMO channel matrix to a "
            "64-number codeword. Encoder and decoder are applied separately, as "
            "they would be across a real link."
        )
        with gr.Tab("Reconstruct one channel"):
            with gr.Row():
                with gr.Column(scale=1):
                    regime = gr.Dropdown(REGIMES, value="federated-noniid", label="Training regime")
                    scen = gr.Dropdown(
                        [(s["name"], i) for i, s in enumerate(CHANNEL_SCENARIOS)],
                        value=0, label="Channel scenario")
                    idx = gr.Slider(0, 7, value=0, step=1, label="Sample index")
                    out_txt = gr.Markdown()
                with gr.Column(scale=3):
                    out_fig = gr.Plot()
            for ctl in (regime, scen, idx):
                ctl.change(reconstruct, [regime, scen, idx], [out_fig, out_txt])
            demo.load(reconstruct, [regime, scen, idx], [out_fig, out_txt])

        with gr.Tab("Per-scenario breakdown"):
            gr.Markdown(
                "Where a regime wins or loses, scenario by scenario. The "
                "local-only arm is trained on a single scenario per client, so "
                "its spread across scenarios is the cost of not collaborating.")
            reg2 = gr.Dropdown(REGIMES, value="local", label="Training regime")
            tbl = gr.Markdown()
            reg2.change(per_scenario_table, reg2, tbl)
            demo.load(per_scenario_table, reg2, tbl)

        gr.Markdown(LIMITS)
    return demo


if __name__ == "__main__":
    build().launch()
