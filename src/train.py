import json
from pathlib import Path
from dataclasses import dataclass
import time
import os
import hashlib

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import make_grid

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

import segmentation_models_pytorch as smp
import wandb
from huggingface_hub import PyTorchModelHubMixin

from monai.data import Dataset as MonaiDataset, list_data_collate, set_track_meta
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    RandFlipd,
    RandRotate90d,
    RandAffined,
    ResizeWithPadOrCropd,
    ScaleIntensityRanged,
    NormalizeIntensityd,
    ToTensord,
)

set_track_meta(False)
torch.set_float32_matmul_precision("medium")


# -------------------------
# Config
# -------------------------
@dataclass
class AdipocyteConfig:
    # model
    in_channels: int = 1
    base_channels: int = 32
    norm: str = "bn"  # "bn" or "in"
    distance_activation: str = "sigmoid"  # "sigmoid" if dist target is [0,1]; else "linear"
    bottleneck_dilation: int = 1  # 1 = plain UNetTwoHead; >1 = atrous bottleneck

    # optimization
    batch_size: int = 8
    lr: float = 1e-4
    optimizer: str = "adamw"
    weight_decay: float = 1e-5
    max_epochs: int = 50
    grad_accum: int = 1

    # data / system
    num_workers: int = 4
    precision: str = "bf16-mixed"
    tile_size: int = 512
    dataset_variant: str = "dapi"  # folder suffix

    # aug
    augment_intensity: str = "medium"  # "medium" or "aggressive"

    # loss weights
    loss_mix: str = "jaccard+focal"  # mask loss mix
    lambda_dist: float = 1.0         # weight for distance loss
    dist_beta: float = 1.0           # SmoothL1 beta (Huber-like)

    # misc
    log_examples_every: int = 2      # epochs


# -------------------------
# UNet blocks
# -------------------------
class ConvBlock(nn.Module):
    """(Conv -> Norm -> ReLU) * 2, optionally dilated (padding tracks dilation)."""
    def __init__(self, in_ch: int, out_ch: int, norm: str = "bn", dilation: int = 1):
        super().__init__()
        Norm = nn.BatchNorm2d if norm == "bn" else nn.InstanceNorm2d
        pad = dilation  # keeps spatial size for 3x3 kernels
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=pad, dilation=dilation, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=pad, dilation=dilation, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "bn", dilation: int = 1):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch, norm=norm, dilation=dilation)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "bn"):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch, out_ch, norm=norm)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# -------------------------
# Two-head UNet (mask logits + distance)
# -------------------------
class UNetTwoHead(
    nn.Module,
    PyTorchModelHubMixin,
    repo_url="https://github.com/polly-code/adipocyte_segmentation_DAPI_bone_marrow",
    license="MIT",
    pipeline_tag="image-segmentation",
    tags=["instance-segmentation", "adipocyte", "dapi", "immunofluorescence"],
):
    """
    Outputs:
      - mask_logits: (B,1,H,W) raw logits
      - dist_pred:   (B,1,H,W) distance prediction
    """
    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        norm: str = "bn",
        distance_activation: str = "sigmoid",
        bottleneck_dilation: int = 1,
    ):
        super().__init__()
        c = base_channels

        # Encoder
        self.inc = ConvBlock(in_channels, c, norm=norm)
        self.down1 = Down(c, 2 * c, norm=norm)
        self.down2 = Down(2 * c, 4 * c, norm=norm)
        self.down3 = Down(4 * c, 8 * c, norm=norm)
        self.down4 = Down(8 * c, 16 * c, norm=norm, dilation=bottleneck_dilation)

        # Decoder
        self.up3 = Up(16 * c, 8 * c, norm=norm)
        self.up2 = Up(8 * c, 4 * c, norm=norm)
        self.up1 = Up(4 * c, 2 * c, norm=norm)
        self.up0 = Up(2 * c, c, norm=norm)

        self.shared = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c) if norm == "bn" else nn.InstanceNorm2d(c),
            nn.ReLU(inplace=True),
        )

        self.mask_head = nn.Sequential(
            nn.Conv2d(c, c // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 2, 1, kernel_size=1),
        )

        self.dist_head = nn.Sequential(
            nn.Conv2d(c, c // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 2, 1, kernel_size=1),
        )

        self.distance_activation = distance_activation

    def forward(self, x):
        # Encoder
        x0 = self.inc(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        xb = self.down4(x3)

        # Decoder
        y3 = self.up3(xb, x3)
        y2 = self.up2(y3, x2)
        y1 = self.up1(y2, x1)
        y0 = self.up0(y1, x0)

        feat = self.shared(y0)

        mask_logits = self.mask_head(feat)

        dist_raw = self.dist_head(feat)
        if self.distance_activation == "sigmoid":
            dist_pred = torch.sigmoid(dist_raw)
        elif self.distance_activation == "linear":
            dist_pred = dist_raw
        else:
            raise ValueError(f"Unsupported distance_activation: {self.distance_activation}")

        return mask_logits, dist_pred


# -------------------------
# Loss (mask + distance)
# -------------------------
class CombinedMaskLoss(nn.Module):
    """
    Uses SMP losses on logits.
    """
    def __init__(self, mix: str):
        super().__init__()
        self.mix = mix

        if mix == "jaccard+focal":
            self.l1 = smp.losses.JaccardLoss(mode="binary", from_logits=True)
            self.l2 = smp.losses.FocalLoss(mode="binary", gamma=2.0)
        elif mix == "dice+tversky":
            self.l1 = smp.losses.DiceLoss(mode="binary", from_logits=True)
            self.l2 = smp.losses.TverskyLoss(mode="binary", from_logits=True)
        elif mix == "combo":
            self.l1 = smp.losses.DiceLoss(mode="binary", from_logits=True)
            self.l2 = smp.losses.FocalLoss(mode="binary", gamma=2.0)
        else:
            raise ValueError(f"Unsupported loss_mix: {mix}")

    def forward(self, mask_logits: torch.Tensor, mask_true: torch.Tensor) -> torch.Tensor:
        loss1 = self.l1(mask_logits, mask_true)

        if self.mix in ("jaccard+focal", "combo"):
            probs = torch.sigmoid(mask_logits)
            loss2 = self.l2(probs, mask_true)
        else:
            loss2 = self.l2(mask_logits, mask_true)

        return loss1 + loss2


def masked_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    SmoothL1 on pixels where mask=1 (foreground).
    pred/target: (B,1,H,W)
    mask:        (B,1,H,W) float {0,1}
    """
    loss_map = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    denom = mask.sum() + eps
    return (loss_map * mask).sum() / denom


# -------------------------
# W&B visualization helper
# -------------------------
def add_column_titles_to_grid(
    grid_chw: torch.Tensor,
    titles: list[str],
    nrow: int,
    pad_top: int = 24,
) -> np.ndarray:
    """
    Add titles above each column in a torchvision make_grid() image.

    Parameters
    ----------
    grid_chw : torch.Tensor
        Grid image in CHW format.
    titles : list[str]
        One title per column.
    nrow : int
        Number of columns in the grid.
    pad_top : int
        Extra top padding in pixels for text.

    Returns
    -------
    np.ndarray
        HWC uint8 image ready for wandb.Image(...)
    """
    if grid_chw.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape {tuple(grid_chw.shape)}")
    if len(titles) != nrow:
        raise ValueError(f"len(titles)={len(titles)} must equal nrow={nrow}")

    grid = grid_chw.detach().cpu()
    if grid.shape[0] == 1:
        grid = grid.repeat(3, 1, 1)

    grid_np = grid.permute(1, 2, 0).numpy()
    grid_np = np.clip(grid_np, 0.0, 1.0)
    grid_np = (grid_np * 255).astype(np.uint8)

    h, w, _ = grid_np.shape
    out = np.ones((h + pad_top, w, 3), dtype=np.uint8) * 255
    out[pad_top:] = grid_np

    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    col_w = w / float(nrow)
    for j, title in enumerate(titles):
        x_center = (j + 0.5) * col_w
        try:
            bbox = draw.textbbox((0, 0), title, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        except AttributeError:
            text_w, text_h = draw.textsize(title, font=font)

        x = int(round(x_center - text_w / 2))
        y = max(0, (pad_top - text_h) // 2)
        draw.text((x, y), title, fill=(0, 0, 0), font=font)

    return np.asarray(img)


# -------------------------
# Transforms (image + mask + dist)
# -------------------------
def build_train_transforms(cfg: AdipocyteConfig) -> Compose:
    ts = cfg.tile_size

    geom_aug = [
        RandFlipd(keys=["image", "mask", "dist"], spatial_axis=0, prob=0.5),
        RandFlipd(keys=["image", "mask", "dist"], spatial_axis=1, prob=0.5),
        RandRotate90d(keys=["image", "mask", "dist"], prob=0.5, max_k=3),
    ]

    if cfg.augment_intensity == "aggressive":
        geom_aug.append(
            RandAffined(
                keys=["image", "mask", "dist"],
                prob=0.5,
                translate_range=(ts * 0.05, ts * 0.05),
                scale_range=(0.1, 0.1),
                rotate_range=(0.26, 0.26),
                padding_mode="border",
                mode=("bilinear", "nearest", "bilinear"),
            )
        )

    return Compose(
        [
            EnsureChannelFirstd(keys=["image", "mask", "dist"], channel_dim="no_channel"),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=0.0,
                a_max=255.0,
                b_min=0.0,
                b_max=1.0,
                clip=False,
            ),
            ResizeWithPadOrCropd(keys=["image", "mask", "dist"], spatial_size=(ts, ts)),
            *geom_aug,
            NormalizeIntensityd(keys=["image"], subtrahend=0.5, divisor=0.2),
            ToTensord(keys=["image", "mask", "dist"]),
        ]
    )


def build_val_transforms(cfg: AdipocyteConfig) -> Compose:
    ts = cfg.tile_size
    return Compose(
        [
            EnsureChannelFirstd(keys=["image", "mask", "dist"], channel_dim="no_channel"),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=0.0,
                a_max=255.0,
                b_min=0.0,
                b_max=1.0,
                clip=False,
            ),
            ResizeWithPadOrCropd(keys=["image", "mask", "dist"], spatial_size=(ts, ts)),
            NormalizeIntensityd(keys=["image"], subtrahend=0.5, divisor=0.2),
            ToTensord(keys=["image", "mask", "dist"]),
        ]
    )


# -------------------------
# Lightning Module
# -------------------------
class AdipocyteLightningModule(pl.LightningModule):
    def __init__(self, cfg: AdipocyteConfig):
        super().__init__()
        self.cfg = cfg

        self.model = UNetTwoHead(
            in_channels=cfg.in_channels,
            base_channels=cfg.base_channels,
            norm=cfg.norm,
            distance_activation=cfg.distance_activation,
            bottleneck_dilation=cfg.bottleneck_dilation,
        )

        self.mask_loss_fn = CombinedMaskLoss(cfg.loss_mix)

    def forward(self, x):
        return self.model(x)

    def _step(self, batch, stage: str):
        x = batch["image"]  # (B,1,H,W)
        y = batch["mask"]   # (B,1,H,W)
        d = batch["dist"]   # (B,1,H,W)

        y = y.float()
        d = d.float()

        mask_logits, dist_pred = self(x)

        l_mask = self.mask_loss_fn(mask_logits, y)

        fg = (y > 0.5).float()
        l_dist = masked_smooth_l1(
            pred=dist_pred,
            target=d,
            mask=fg,
            beta=float(self.cfg.dist_beta),
        )

        loss = l_mask + float(self.cfg.lambda_dist) * l_dist

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss detected: loss={loss.item()} "
                f"l_mask={l_mask.item()} l_dist={l_dist.item()} stage={stage}"
            )

        with torch.no_grad():
            preds = (torch.sigmoid(mask_logits) > 0.5).float()
            tp, fp, fn, tn = smp.metrics.get_stats(
                preds.long().squeeze(1),
                y.long().squeeze(1),
                mode="binary",
            )
            iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro")

        self.log(
            f"{stage}_loss",
            loss,
            prog_bar=(stage == "val"),
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            f"{stage}_mask_loss",
            l_mask,
            prog_bar=False,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            f"{stage}_dist_loss",
            l_dist,
            prog_bar=False,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            f"{stage}_iou",
            iou,
            prog_bar=True,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )

        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch, "val")

        if batch_idx == 0 and self.current_epoch % int(self.cfg.log_examples_every) == 0:
            x = batch["image"]
            y = batch["mask"].float()
            d = batch["dist"].float()

            mask_logits, dist_pred = self(x)
            preds = (torch.sigmoid(mask_logits) > 0.5).float()

            dist_vis = dist_pred.detach()
            if self.cfg.distance_activation == "linear":
                dist_vis = dist_vis.clamp(0, 1)

            vis = []
            for i in range(min(2, x.size(0))):
                vis.extend([
                    x[i].cpu(),
                    y[i].cpu(),
                    preds[i].cpu(),
                    d[i].cpu(),
                    dist_vis[i].cpu(),
                ])

            nrow = 5
            grid = make_grid(vis, nrow=nrow, normalize=True, scale_each=False)
            grid_np = add_column_titles_to_grid(
                grid,
                titles=["image", "gt mask", "pred mask", "gt dist", "pred dist"],
                nrow=nrow,
                pad_top=24,
            )

            if isinstance(self.logger, WandbLogger):
                self.logger.experiment.log(
                    {
                        "examples": wandb.Image(grid_np),
                        "global_step": self.global_step,
                    }
                )

        return loss

    def configure_optimizers(self):
        if self.cfg.optimizer == "adamw":
            return torch.optim.AdamW(
                self.parameters(),
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
            )
        elif self.cfg.optimizer == "lion":
            from lion_pytorch import Lion
            return Lion(
                self.parameters(),
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
            )
        elif self.cfg.optimizer == "sgd_nesterov":
            return torch.optim.SGD(
                self.parameters(),
                lr=self.cfg.lr,
                momentum=0.9,
                nesterov=True,
                weight_decay=self.cfg.weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.cfg.optimizer}")


# -------------------------
# Data loading
# -------------------------
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_meta_codex(variant: str) -> dict:
    """
    Tries the newer dist-only folder first, then the older folder name.
    """
    root = project_root()
    candidate_paths = [
        root / "data" / f"processed_dist_codex_visiumhd_xenium_packed_{variant}" / "meta_packed.json",
        root / "data" / f"processed_codex_visiumhd_xenium_packed_{variant}" / "meta_packed.json",
    ]

    for meta_path in candidate_paths:
        if meta_path.exists():
            with open(meta_path, "r") as f:
                return json.load(f)

    raise FileNotFoundError(
        "Meta not found. Tried:\n" + "\n".join(str(p) for p in candidate_paths)
    )


def _resolve_path_from_meta(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = project_root() / p
    return p


def _infer_image_dtype_from_meta(meta: dict) -> np.dtype:
    """
    Dataprep stores uint8 images.
    meta["dtype"] may be something like "uint8_image__float16_dist".
    """
    dtype_meta = meta.get("dtype", "uint8")
    if isinstance(dtype_meta, list):
        dtype_meta = dtype_meta[0]

    s = str(dtype_meta).lower()
    if "uint16" in s:
        return np.dtype(np.uint16)
    if "uint8" in s:
        return np.dtype(np.uint8)
    try:
        return np.dtype(dtype_meta)
    except Exception:
        return np.dtype(np.uint8)


def load_parquet_split_codex(meta: dict):
    """
    Reads train/val parquet and reconstructs numpy arrays for:
      - image: uint8 (H,W)
      - mask:  uint8 (H,W)
      - dist:  float16 (H,W)
    """
    train_path = _resolve_path_from_meta(meta["train_packed"])
    val_path = _resolve_path_from_meta(meta["val_packed"])

    train_table = pq.read_table(train_path)
    val_table = pq.read_table(val_path)

    required_cols = {"image_bytes", "mask_bytes", "dist_bytes", "height", "width"}
    train_cols = set(train_table.schema.names)
    val_cols = set(val_table.schema.names)

    missing_train = required_cols - train_cols
    missing_val = required_cols - val_cols
    if missing_train:
        raise KeyError(f"Train parquet is missing columns: {sorted(missing_train)}")
    if missing_val:
        raise KeyError(f"Val parquet is missing columns: {sorted(missing_val)}")

    img_dtype = _infer_image_dtype_from_meta(meta)
    dist_dtype = np.float16

    def tbl_to_arrays(tbl):
        d = tbl.to_pydict()
        imgs, msks, dists = [], [], []
        for ib, mb, db, h, w in zip(
            d["image_bytes"],
            d["mask_bytes"],
            d["dist_bytes"],
            d["height"],
            d["width"],
        ):
            h = int(h)
            w = int(w)

            img = np.frombuffer(ib, dtype=img_dtype).reshape(h, w)
            msk = np.frombuffer(mb, dtype=np.uint8).reshape(h, w)
            dst = np.frombuffer(db, dtype=dist_dtype).reshape(h, w)

            imgs.append(img)
            msks.append(msk)
            dists.append(dst)

        return np.stack(imgs), np.stack(msks), np.stack(dists)

    train_imgs, train_msks, train_dists = tbl_to_arrays(train_table)
    val_imgs, val_msks, val_dists = tbl_to_arrays(val_table)
    return train_imgs, train_msks, train_dists, val_imgs, val_msks, val_dists


# -------------------------
# W&B -> Config
# -------------------------
def build_config_from_run(run) -> AdipocyteConfig:
    cfg = AdipocyteConfig()
    if run is None or run.config is None:
        return cfg

    for k, v in dict(run.config).items():
        if hasattr(cfg, k):
            if isinstance(v, str) and v.lower() == "none":
                v = None
            setattr(cfg, k, v)
    return cfg


# -------------------------
# Train
# -------------------------
def train(run, save_artifact: bool = False):
    cfg = build_config_from_run(run)

    meta = load_meta_codex(cfg.dataset_variant)
    (
        train_imgs,
        train_msks,
        train_dists,
        val_imgs,
        val_msks,
        val_dists,
    ) = load_parquet_split_codex(meta)

    train_data = [
        {"image": i, "mask": m, "dist": d}
        for i, m, d in zip(train_imgs, train_msks, train_dists)
    ]
    val_data = [
        {"image": i, "mask": m, "dist": d}
        for i, m, d in zip(val_imgs, val_msks, val_dists)
    ]

    train_ds = MonaiDataset(train_data, transform=build_train_transforms(cfg))
    val_ds = MonaiDataset(val_data, transform=build_val_transforms(cfg))

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        collate_fn=list_data_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        collate_fn=list_data_collate,
    )

    logger = WandbLogger(experiment=run, log_model=False)
    model = AdipocyteLightningModule(cfg)

    ckpt_cb = ModelCheckpoint(
        monitor="val_iou",
        mode="max",
        save_top_k=1,
        dirpath="checkpoints",
        filename=f"best_{run.id}",
    ) if save_artifact else None

    callbacks = [EarlyStopping(monitor="val_loss", mode="min", patience=10)]
    if ckpt_cb is not None:
        callbacks.append(ckpt_cb)

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        strategy="auto",
        precision=cfg.precision,
        max_epochs=cfg.max_epochs,
        accumulate_grad_batches=cfg.grad_accum,
        logger=logger,
        enable_checkpointing=save_artifact,
        enable_model_summary=False,
        callbacks=callbacks,
    )

    trainer.fit(model, train_loader, val_loader)

    if save_artifact:
        # Reload best-val_iou weights before exporting the artifact
        if ckpt_cb is not None and ckpt_cb.best_model_path:
            best = AdipocyteLightningModule.load_from_checkpoint(
                ckpt_cb.best_model_path, cfg=cfg
            )
            model.load_state_dict(best.state_dict())
            print(f"Loaded best checkpoint: {ckpt_cb.best_model_path} "
                  f"(val_iou={ckpt_cb.best_model_score})")
        # Create directory for checkpoints
        ckpt_dir = "checkpoints"
        os.makedirs(ckpt_dir, exist_ok=True)

        # Determine identifier for the checkpoint
        epoch_or_step = getattr(cfg, "current_epoch", None) or int(time.time())

        # Create a short hash for the config to distinguish different configs
        # This will generate a consistent 6-char hash from the cfg dict
        cfg_str = str(sorted(cfg.__dict__.items()))
        cfg_hash = hashlib.sha1(cfg_str.encode()).hexdigest()[:6]

        # Filename includes run id, config hash, and epoch
        model_filename = f"model_{run.id}_cfg{cfg_hash}_epoch{epoch_or_step}.pth"
        model_path = os.path.join(ckpt_dir, model_filename)

        # Save the model
        torch.save(model.state_dict(), model_path)

        # Artifact name also includes config hash and epoch
        artifact_name = f"model-{run.id}-cfg{cfg_hash}-epoch{epoch_or_step}"

        # Create artifact with metadata
        artifact = wandb.Artifact(
            name=artifact_name,
            type="model",
            metadata={
                "source_run": run.id,
                "epoch": epoch_or_step,
                "cfg_hash": cfg_hash,
                "max_epochs": cfg.max_epochs,
                "dataset_variant": cfg.dataset_variant,
                "base_channels": cfg.base_channels,
                "norm": cfg.norm,
                "distance_activation": cfg.distance_activation,
                "lambda_dist": cfg.lambda_dist,
                "bottleneck_dilation": cfg.bottleneck_dilation,
            },
        )
        artifact.add_file(model_path)
        run.log_artifact(artifact)

        print(f"Saved checkpoint: {model_path} -> logged as W&B artifact: {artifact_name}")


# -------------------------
# Entry
# -------------------------
if __name__ == "__main__":
    default_sweep_config = {
        # model
        "in_channels": 1,
        "base_channels": 32,
        "norm": "bn",
        "distance_activation": "sigmoid",
        "bottleneck_dilation": 1,

        # optimization
        "batch_size": 8,
        "lr": 1e-4,
        "optimizer": "adamw",
        "weight_decay": 1e-5,
        "grad_accum": 1,
        "max_epochs": 50,

        # data/aug
        "dataset_variant": "dapi",
        "tile_size": 512,
        "augment_intensity": "medium",

        # loss
        "loss_mix": "jaccard+focal",
        "lambda_dist": 1.0,
        "dist_beta": 1.0,

        # logging
        "log_examples_every": 2,
        "precision": "bf16-mixed",
        "num_workers": 4,
    }

    run = wandb.init(
        project="adipocyte-segmentation-if-dist",
        config=default_sweep_config,
    )
    train(run)