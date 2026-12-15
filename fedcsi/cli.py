"""Command-line interface for the federated CSI feedback framework.

Three subcommands:

    fedcsi info                      Report the environment and model geometry.
    fedcsi train --regime <regime>   Train one regime, save a checkpoint and metrics.
    fedcsi eval --checkpoint <path>  Evaluate a saved checkpoint on the test set.

Every run is reproducible from its arguments: the seed, the dataset geometry and
the optimiser settings are all recorded in the metrics file written alongside
the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from fedcsi.csinet import CsiNet, cosine_similarity, nmse_db
from fedcsi.dataset import (
    CHANNEL_SCENARIOS,
    CSIDatasetConfig,
    make_client_datasets,
    make_iid_clients_from_pool,
    make_test_dataset,
)
from fedcsi.federated import centralised_train, federated_train, local_only_train

REGIMES = ("centralised", "local", "federated-iid", "federated-noniid")


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------

def _make_eval_fn(test_dataset, device: torch.device, batch_size: int = 32):
    """Build an evaluation closure returning NMSE (dB) and cosine similarity.

    Note: both metrics are averaged over batches, matching the definition used
    by ``benchmarks/compare.py`` so that CLI numbers stay comparable with the
    published results table. A batch-averaged mean is not identical to a
    sample-averaged one, so the reported value depends on ``batch_size``; keep
    it fixed when comparing runs.
    """
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    def eval_fn(model):
        model.eval()
        with torch.no_grad():
            nmse_vals, cos_vals = [], []
            for x in loader:
                x = x.to(device)
                x_hat = model(x)
                nmse_vals.append(nmse_db(x, x_hat))
                cos_vals.append(cosine_similarity(x, x_hat))
        return {
            "nmse_db": float(np.mean(nmse_vals)),
            "cosine": float(np.mean(cos_vals)),
        }

    return eval_fn


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "error: --device cuda requested but torch.cuda.is_available() is False. "
            "Use --device cpu, or install a CUDA-enabled torch build."
        )
    return torch.device(name)


def _base_config(args) -> CSIDatasetConfig:
    return CSIDatasetConfig(
        num_samples=args.samples_per_client,
        num_antennas=args.num_antennas,
        num_subcarriers=args.num_subcarriers,
        truncate_delay_bins=args.truncate,
    )


def _model_factory(args):
    def factory():
        return CsiNet(
            num_antennas=args.num_antennas,
            truncate_delay_bins=args.truncate,
            code_dim=args.code_dim,
        )

    return factory


def _provenance(args, device: torch.device) -> dict:
    return {
        "generated_by": "fedcsi.cli",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "args": {k: v for k, v in vars(args).items() if k != "func"},
    }


# --------------------------------------------------------------------------
# info
# --------------------------------------------------------------------------

def cmd_info(args) -> int:
    device = _resolve_device(args.device)
    model = _model_factory(args)()
    print("federated-csi-feedback")
    print(f"  python           : {platform.python_version()} ({platform.system()})")
    print(f"  torch            : {torch.__version__}")
    print(f"  cuda available   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  cuda device      : {torch.cuda.get_device_name(0)}")
    print(f"  resolved device  : {device}")
    print()
    print("CsiNet geometry")
    print(f"  antennas         : {args.num_antennas}")
    print(f"  delay bins kept  : {args.truncate} of {args.num_subcarriers}")
    print(f"  code dim         : {args.code_dim}")
    print(f"  parameters       : {model.count_parameters()}")
    print(f"  compression ratio: {model.compression_ratio:.4f}")
    print()
    print(f"Channel scenarios  : {len(CHANNEL_SCENARIOS)}")
    for i, sc in enumerate(CHANNEL_SCENARIOS):
        name = sc.get("name", f"scenario-{i}") if isinstance(sc, dict) else str(sc)
        print(f"  [{i}] {name}")
    return 0


# --------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------

def cmd_train(args) -> int:
    device = _resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    base_cfg = _base_config(args)
    factory = _model_factory(args)

    test_set = make_test_dataset(num_samples=args.test_samples, base_config=base_cfg, seed=9999)
    eval_fn = _make_eval_fn(test_set, device, batch_size=args.batch_size)

    print(f"regime={args.regime}  device={device}  seed={args.seed}")
    print(f"test set: {len(test_set)} samples spanning {len(CHANNEL_SCENARIOS)} scenarios")

    t0 = time.perf_counter()

    if args.regime == "centralised":
        clients = make_client_datasets(
            args.num_clients, args.samples_per_client, iid=False,
            base_config=base_cfg, seed_offset=2000,
        )
        pooled = ConcatDataset(clients)
        epochs = args.rounds * args.local_epochs
        model, history = centralised_train(
            factory, pooled, epochs, args.batch_size, args.lr, device,
            eval_fn=eval_fn, verbose=not args.quiet,
        )
        step_key = "epoch"

    elif args.regime == "local":
        clients = make_client_datasets(
            args.num_clients, args.samples_per_client, iid=False,
            base_config=base_cfg, seed_offset=2000,
        )
        epochs = args.rounds * args.local_epochs
        # local_only_train takes no `verbose` argument and evaluates once, at the
        # end, averaging over the K independently trained client models.
        models, history = local_only_train(
            factory, clients, epochs, args.batch_size, args.lr, device,
            eval_fn=eval_fn,
        )
        # The saved checkpoint is client 0; the reported metric is the K-model
        # average, which is what a deployment without collaboration would see.
        model = models[0]
        step_key = "final"

    elif args.regime == "federated-iid":
        clients = make_iid_clients_from_pool(
            args.num_clients, args.samples_per_client,
            base_config=base_cfg, seed_offset=2000,
        )
        model, history = federated_train(
            factory, clients, args.rounds, args.local_epochs,
            args.batch_size, args.lr, device, eval_fn=eval_fn, verbose=not args.quiet,
        )
        step_key = "round"

    else:  # federated-noniid
        clients = make_client_datasets(
            args.num_clients, args.samples_per_client, iid=False,
            base_config=base_cfg, seed_offset=2000,
        )
        model, history = federated_train(
            factory, clients, args.rounds, args.local_epochs,
            args.batch_size, args.lr, device, eval_fn=eval_fn, verbose=not args.quiet,
        )
        step_key = "round"

    wall_time = time.perf_counter() - t0

    if args.regime == "local":
        # Reported metric is the average over the K independent client models,
        # not the single checkpointed one — re-evaluating `model` alone would
        # report one client and label it as the regime's result.
        final = dict(history[-1])
        metric_scope = f"mean over {args.num_clients} independent client models"
    else:
        final = eval_fn(model)
        metric_scope = "single global model"

    print(f"\nfinal ({metric_scope}): NMSE={final['nmse_db']:.3f} dB  "
          f"cosine={final['cosine']:.4f}  wall={wall_time:.1f}s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.tag or f"{args.regime}_seed{args.seed}"

    ckpt_path = out_dir / f"{stem}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {
                "num_antennas": args.num_antennas,
                "truncate_delay_bins": args.truncate,
                "code_dim": args.code_dim,
            },
            "dataset_config": asdict(base_cfg),
            "regime": args.regime,
            "seed": args.seed,
            "final_metrics": final,
            "format_version": 1,
        },
        ckpt_path,
    )
    print(f"wrote {ckpt_path}")

    metrics_path = out_dir / f"{stem}_metrics.json"
    record = _provenance(args, device)
    record.update(
        regime=args.regime,
        step_key=step_key,
        metric_scope=metric_scope,
        wall_time_s=round(wall_time, 3),
        final_metrics=final,
        history=history,
        checkpoint=str(ckpt_path),
    )
    metrics_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {metrics_path}")
    return 0


# --------------------------------------------------------------------------
# eval
# --------------------------------------------------------------------------

def cmd_eval(args) -> int:
    device = _resolve_device(args.device)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise SystemExit(f"error: checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "state_dict" not in ckpt or "model_config" not in ckpt:
        raise SystemExit(
            f"error: {ckpt_path} is not a fedcsi checkpoint "
            "(expected 'state_dict' and 'model_config' keys)."
        )

    mcfg = ckpt["model_config"]
    model = CsiNet(**mcfg).to(device)
    model.load_state_dict(ckpt["state_dict"])

    dcfg = ckpt.get("dataset_config", {})
    base_cfg = CSIDatasetConfig(
        num_samples=args.test_samples,
        num_antennas=mcfg["num_antennas"],
        num_subcarriers=dcfg.get("num_subcarriers", 32),
        truncate_delay_bins=mcfg["truncate_delay_bins"],
    )
    test_set = make_test_dataset(num_samples=args.test_samples, base_config=base_cfg, seed=9999)
    metrics = _make_eval_fn(test_set, device, batch_size=args.batch_size)(model)

    print(f"checkpoint : {ckpt_path}")
    print(f"regime     : {ckpt.get('regime', 'unknown')}  seed={ckpt.get('seed', 'unknown')}")
    print(f"test set   : {len(test_set)} samples")
    print(f"NMSE       : {metrics['nmse_db']:.3f} dB")
    print(f"cosine     : {metrics['cosine']:.4f}")

    if args.json:
        Path(args.json).write_text(json.dumps({
            "checkpoint": str(ckpt_path),
            "regime": ckpt.get("regime"),
            "seed": ckpt.get("seed"),
            "test_samples": args.test_samples,
            "metrics": metrics,
        }, indent=2) + "\n")
        print(f"wrote {args.json}")
    return 0


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

def _add_geometry(p: argparse.ArgumentParser) -> None:
    p.add_argument("--num-antennas", type=int, default=16)
    p.add_argument("--num-subcarriers", type=int, default=32)
    p.add_argument("--truncate", type=int, default=16, help="delay bins kept")
    p.add_argument("--code-dim", type=int, default=64)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fedcsi",
        description="Federated learning for CSI feedback compression (CsiNet + FedAvg).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="report environment and model geometry")
    _add_geometry(p_info)
    p_info.set_defaults(func=cmd_info)

    p_train = sub.add_parser("train", help="train one regime and save a checkpoint")
    _add_geometry(p_train)
    p_train.add_argument("--regime", required=True, choices=REGIMES)
    p_train.add_argument("--num-clients", type=int, default=5)
    p_train.add_argument("--samples-per-client", type=int, default=300)
    p_train.add_argument("--rounds", type=int, default=25)
    p_train.add_argument("--local-epochs", type=int, default=2)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--test-samples", type=int, default=500)
    p_train.add_argument("--out-dir", default="checkpoints")
    p_train.add_argument("--tag", default=None, help="output filename stem")
    p_train.add_argument("--quiet", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="evaluate a saved checkpoint")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--test-samples", type=int, default=500)
    # Default matches `train` so the two agree out of the box: NMSE is averaged
    # over batches, so the reported value shifts slightly with batch size.
    p_eval.add_argument("--batch-size", type=int, default=32)
    p_eval.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_eval.add_argument("--json", default=None, help="also write metrics to this path")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:
        # `fedcsi info | head` closes the pipe early. Without this the
        # interpreter prints a traceback on an otherwise successful run.
        try:
            sys.stdout.close()
        finally:
            return 0
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
