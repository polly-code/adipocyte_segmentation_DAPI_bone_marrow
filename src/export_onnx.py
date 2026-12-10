#!/usr/bin/env python
"""Export trained AdipocyteLightningModule (atrous UNetTwoHead) to ONNX.

Run from the ATROUS project so `import train` resolves to the atrous train.py
(the one whose AdipocyteConfig has `bottleneck_dilation`). Prefer --artifact:
it resolves config AND weights from the same object, so they can't be mismatched.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
from typing import Any

import onnx
import torch
import wandb

from train import AdipocyteConfig, AdipocyteLightningModule


def build_cfg_from_run_config(run_cfg: dict[str, Any]) -> AdipocyteConfig:
    allowed = {f.name for f in fields(AdipocyteConfig)}
    dropped = sorted(set(run_cfg) - allowed)
    if dropped:
        # TRIPWIRE: expected only ['source_run_path'] for extended runs.
        # If 'bottleneck_dilation' is here, you imported the WRONG train.py and
        # will build a dilation=1 model — weights still load under strict=False.
        print(f"[warn] run-config keys absent from AdipocyteConfig (IGNORED): {dropped}")
    filtered = {k: v for k, v in run_cfg.items() if k in allowed}
    for k, v in list(filtered.items()):
        if isinstance(v, str) and v.lower() == "none":
            filtered[k] = None
    return AdipocyteConfig(**filtered)


def export(weights: str, out: str, cfg: AdipocyteConfig, opset: int = 17) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lit = AdipocyteLightningModule(cfg)
    state = torch.load(weights, map_location="cpu", weights_only=False)
    sd = state.get("state_dict", state) if isinstance(state, dict) else state
    missing, unexpected = lit.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[warn] missing={missing}\n[warn] unexpected={unexpected}")

    model = lit.model.eval().to(device)  # inner nn.Module only
    dummy = torch.randn(1, cfg.in_channels, cfg.tile_size, cfg.tile_size, device=device)

    with torch.no_grad():
        m, d = model(dummy)
        print(f"forward ok: mask_logits={tuple(m.shape)} dist={tuple(d.shape)}")

    torch.onnx.export(
        model, dummy, out,
        export_params=True, opset_version=opset, do_constant_folding=True,
        input_names=["input"],
        output_names=["mask_logits", "dist"],
        dynamic_axes={
            "input":       {0: "batch", 2: "height", 3: "width"},
            "mask_logits": {0: "batch", 2: "height", 3: "width"},
            "dist":        {0: "batch", 2: "height", 3: "width"},
        },
        external_data=False,   # single self-contained .onnx (no .data sidecar)
    )
    onnx.checker.check_model(onnx.load(out))
    print(f"✅ exported → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", help="entity/project/name:version — resolves config + weights together")
    ap.add_argument("--run", help="W&B run path (config only; pair with --weights)")
    ap.add_argument("--weights", help="Path to .pth (only without --artifact)")
    ap.add_argument("--out", required=True, help="Output .onnx path")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tile-size", type=int, default=None)
    args = ap.parse_args()

    if args.artifact:
        wandb.login()
        art = wandb.Api().artifact(args.artifact, type="model")
        src = art.logged_by()  # the extended run -> config matches these weights
        if src is None:  # fallback to metadata pointer set in train.save_artifact
            src = wandb.Api().run(
                f"{art.entity}/{art.project}/{art.metadata['source_run']}"
            )
        cfg = build_cfg_from_run_config(dict(src.config or {}))
        weights = str(next(Path(art.download()).glob("*.pth")))
    elif args.run:
        wandb.login()
        cfg = build_cfg_from_run_config(dict(wandb.Api().run(args.run).config or {}))
        weights = args.weights
    else:
        cfg = AdipocyteConfig()
        weights = args.weights

    if args.tile_size is not None:
        cfg.tile_size = args.tile_size

    print(f"cfg: in_ch={cfg.in_channels} base={cfg.base_channels} norm={cfg.norm} "
          f"dist_act={cfg.distance_activation} "
          f"dilation={getattr(cfg, 'bottleneck_dilation', 'MISSING!')} tile={cfg.tile_size}")

    export(weights, args.out, cfg, opset=args.opset)