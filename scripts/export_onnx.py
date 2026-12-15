"""Export a trained CsiNet checkpoint to ONNX.

Three graphs are written per checkpoint, because a CSI feedback autoencoder is
not one operation but a link:

    <tag>_encoder.onnx    (B, 2, A, D) -> (B, code_dim)
    <tag>_decoder.onnx    (B, code_dim) -> (B, 2, A, D)
    <tag>_full.onnx       (B, 2, A, D) -> (B, 2, A, D)

Splitting the encoder from the decoder is the point of the model. In a real
link the UE runs the encoder and sends `code_dim` numbers over the air, and the
base station runs the decoder; a demo that only exposes the round trip hides
the one quantity the whole design is about — how many numbers crossed the
channel. The combined graph is exported too, so equivalence can be checked
end to end without composing two sessions.

    python scripts/export_onnx.py --all-from checkpoints --out-dir onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from fedcsi.csinet import CsiNet

OPSET = 17


class _Encoder(torch.nn.Module):
    def __init__(self, model: CsiNet):
        super().__init__()
        self.encoder = model.encoder

    def forward(self, csi):
        return self.encoder(csi)


class _Decoder(torch.nn.Module):
    def __init__(self, model: CsiNet):
        super().__init__()
        self.decoder = model.decoder

    def forward(self, codeword):
        return self.decoder(codeword)


def _weights_digest(state_dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict):
        h.update(k.encode("utf-8"))
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def load(ckpt_path: Path) -> tuple[CsiNet, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model_config"):
        if key not in ck:
            raise SystemExit(f"error: {ckpt_path} has no '{key}'; not a fedcsi checkpoint")
    model = CsiNet(**ck["model_config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def export_one(ckpt_path: Path, out_dir: Path, batch: int = 4) -> dict:
    model, ck = load(ckpt_path)
    cfg = ck["model_config"]
    A = cfg["num_antennas"]
    D = cfg["truncate_delay_bins"]
    code = cfg["code_dim"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = ckpt_path.stem

    csi = torch.randn(batch, 2, A, D)
    with torch.no_grad():
        codeword = model.encoder(csi)

    dyn = lambda *names: {n: {0: "batch"} for n in names}  # noqa: E731

    paths = {}
    with torch.no_grad():
        torch.onnx.export(
            _Encoder(model).eval(), (csi,), str(out_dir / f"{stem}_encoder.onnx"),
            input_names=["csi"], output_names=["codeword"],
            dynamic_axes=dyn("csi", "codeword"),
            opset_version=OPSET, do_constant_folding=True, dynamo=False)
        paths["encoder"] = f"{stem}_encoder.onnx"

        torch.onnx.export(
            _Decoder(model).eval(), (codeword,), str(out_dir / f"{stem}_decoder.onnx"),
            input_names=["codeword"], output_names=["csi_hat"],
            dynamic_axes=dyn("codeword", "csi_hat"),
            opset_version=OPSET, do_constant_folding=True, dynamo=False)
        paths["decoder"] = f"{stem}_decoder.onnx"

        torch.onnx.export(
            model, (csi,), str(out_dir / f"{stem}_full.onnx"),
            input_names=["csi"], output_names=["csi_hat"],
            dynamic_axes=dyn("csi", "csi_hat"),
            opset_version=OPSET, do_constant_folding=True, dynamo=False)
        paths["full"] = f"{stem}_full.onnx"

    uncompressed = 2 * A * D
    return {
        "checkpoint": ckpt_path.name,
        "regime": ck.get("regime"),
        "seed": ck.get("seed"),
        "weights_sha256_16": _weights_digest(ck["state_dict"]),
        "model_config": cfg,
        "recorded_metrics": ck.get("final_metrics", {}),
        "files": paths,
        "bytes": {k: (out_dir / v).stat().st_size for k, v in paths.items()},
        "shapes": {
            "csi": ["batch", 2, A, D],
            "codeword": ["batch", code],
            "csi_hat": ["batch", 2, A, D],
        },
        "uncompressed_values": uncompressed,
        "codeword_values": code,
        "compression_ratio": code / uncompressed,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-from", type=Path, default=Path("checkpoints"))
    ap.add_argument("--out-dir", type=Path, default=Path("onnx"))
    args = ap.parse_args(argv)

    ckpts = sorted(p for p in args.all_from.glob("*.pt"))
    if not ckpts:
        raise SystemExit(f"error: no .pt under {args.all_from}")

    records = []
    for c in ckpts:
        rec = export_one(c, args.out_dir)
        records.append(rec)
        print(f"  {c.name:24s} -> encoder {rec['bytes']['encoder']:>7} B, "
              f"decoder {rec['bytes']['decoder']:>7} B, full {rec['bytes']['full']:>7} B  "
              f"(ratio {rec['compression_ratio']:.4f})")

    manifest = args.out_dir / "onnx_manifest.json"
    manifest.write_text(json.dumps({"opset": OPSET, "models": records}, indent=2) + "\n")
    print(f"  wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
