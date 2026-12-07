"""Dense tasks on FracAtlas: our CenterNet-style detector (T-023) and segmentation (T-024).

Detection
    targets   per box: a Gaussian peak at the box centre on a stride-4 heatmap (radius from the
              CenterNet formula), plus box size (w, h in input px) and the sub-pixel centre
              offset at the peak pixel. Built in `collate` (numpy, in DataLoader workers).
    loss      penalty-reduced focal loss on the heatmap (Law & Deng 2018; Zhou et al. 2019)
              + 0.1 * L1(size) + L1(offset), both only at peak pixels.
    metrics   AP@0.5 (VOC all-point) on all val images and on fractured images only (the
              latter matches how the FracAtlas paper evaluates), image-level AUROC from the top
              peak score (the detector as a classifier), recall of any box in the top 3.
Segmentation
    loss      BCE + soft Dice (Dice over the whole batch, so empty masks are fine)
    metrics   mean Dice over fractured val images at p >= 0.5, pixel-level Dice, AUROC from
              the max pixel probability.
"""

from __future__ import annotations

import math
from contextlib import AbstractContextManager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from orthoagent.core.config import RunConfig
from orthoagent.data.datasets import build_detection_datasets, build_segmentation_datasets
from orthoagent.models.dense import STRIDE, CenterNet, SegNet, decode_centernet
from orthoagent.train.tasks import binary_auroc

MAX_OBJS = 8  # FracAtlas has at most 5 fractures per image


# ---------------------------------------------------------------- targets
def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    """CenterNet's radius: a box whose corners move by r still has IoU >= min_overlap."""
    b1, c1 = h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(0.0, b1**2 - 4 * c1))) / 2
    b2, c2 = 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(max(0.0, b2**2 - 16 * c2))) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(max(0.0, b3**2 - 4 * a3 * c3))) / 2
    return min(r1, r2, r3)


def draw_gaussian(hm: np.ndarray, cx: int, cy: int, radius: int) -> None:
    """Max-paste a 2D Gaussian (sigma = diameter / 6) centred at integer (cx, cy), in place."""
    d = 2 * radius + 1
    sigma = d / 6
    ys, xs = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    h, w = hm.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    patch = hm[cy - top : cy + bottom, cx - left : cx + right]
    gp = g[radius - top : radius + bottom, radius - left : radius + right]
    np.maximum(patch, gp, out=patch)


def centernet_targets(
    boxes: np.ndarray, image_size: int, stride: int = STRIDE, max_objs: int = MAX_OBJS
) -> dict[str, np.ndarray]:
    """boxes [K, 4] xyxy (input px) -> heatmap [1,h,w], wh/off [max_objs,2], ind, mask."""
    fs = image_size // stride
    hm = np.zeros((1, fs, fs), dtype=np.float32)
    wh = np.zeros((max_objs, 2), dtype=np.float32)
    off = np.zeros((max_objs, 2), dtype=np.float32)
    ind = np.zeros(max_objs, dtype=np.int64)
    mask = np.zeros(max_objs, dtype=np.float32)
    for k, (x0, y0, x1, y1) in enumerate(boxes[:max_objs]):
        bw, bh = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2 / stride, (y0 + y1) / 2 / stride
        ix, iy = min(int(cx), fs - 1), min(int(cy), fs - 1)
        r = max(0, int(gaussian_radius(bh / stride, bw / stride)))
        draw_gaussian(hm[0], ix, iy, r)
        wh[k] = (bw, bh)
        off[k] = (cx - ix, cy - iy)
        ind[k] = iy * fs + ix
        mask[k] = 1.0
    return {"hm": hm, "wh": wh, "off": off, "ind": ind, "reg_mask": mask}


def focal_loss(logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Penalty-reduced pixel focal loss, normalised by the number of peaks."""
    p = logits.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pos_loss = (torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = (torch.log(1 - p) * p**2 * (1 - gt) ** 4 * (1 - pos)).sum()
    return -(pos_loss + neg_loss) / pos.sum().clamp(min=1)


def _gather(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """feat [B,C,h,w], ind [B,K] -> [B,K,C]."""
    b, c = feat.shape[:2]
    f = feat.float().view(b, c, -1).permute(0, 2, 1)
    return f.gather(1, ind[..., None].expand(-1, -1, c))


def _masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].expand_as(pred)
    return (F.l1_loss(pred * m, target * m, reduction="sum")) / (m.sum() + 1e-4)


# ---------------------------------------------------------------- metrics
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a [N,4] and b [M,4] (xyxy)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def average_precision(
    preds: list[np.ndarray], gts: list[np.ndarray], iou_thr: float = 0.5
) -> float:
    """VOC all-point AP for one class. preds[i]: [n,5] (xyxy, score); gts[i]: [m,4]."""
    n_gt = sum(len(g) for g in gts)
    if n_gt == 0:
        return float("nan")
    dets = [(float(p[4]), i, p[:4]) for i, ps in enumerate(preds) for p in ps]
    dets.sort(key=lambda d: -d[0])
    used = [np.zeros(len(g), dtype=bool) for g in gts]
    tp = np.zeros(len(dets))
    for k, (_, i, box) in enumerate(dets):
        if len(gts[i]) == 0:
            continue
        ious = box_iou(box[None], gts[i])[0]
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr and not used[i][j]:
            used[i][j] = True
            tp[k] = 1
    ctp = np.cumsum(tp)
    recall = ctp / n_gt
    precision = ctp / np.arange(1, len(dets) + 1)
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[0.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = float((pred & gt).sum())
    denom = float(pred.sum() + gt.sum())
    return 1.0 if denom == 0 else 2 * inter / denom


# ---------------------------------------------------------------- tasks
def _stack(batch: list[dict], key: str) -> torch.Tensor:
    return torch.stack([b[key] for b in batch])


class DetectionTask:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    def build_datasets(self) -> tuple[Dataset, Dataset]:
        return build_detection_datasets(self.cfg.data, self.cfg.seed)

    def build_model(self) -> nn.Module:
        backbone = self.cfg.model.name.removeprefix("centernet_")
        return CenterNet(backbone, self.cfg.model.pretrained)

    def collate(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        size = batch[0]["image"].shape[-1]
        tg = [centernet_targets(b["boxes"], size) for b in batch]
        gt = np.zeros((len(batch), MAX_OBJS, 4), dtype=np.float32)
        for i, b in enumerate(batch):
            gt[i, : min(len(b["boxes"]), MAX_OBJS)] = b["boxes"][:MAX_OBJS]
        out = {k: _stack(batch, k) for k in ("image", "label", "region")}
        for k in tg[0]:
            out[k] = torch.from_numpy(np.stack([t[k] for t in tg]))
        out["gt_boxes"] = torch.from_numpy(gt)
        out["n_boxes"] = torch.tensor([min(len(b["boxes"]), MAX_OBJS) for b in batch])
        return out

    def loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        out = model(batch["image"])
        hm = focal_loss(out["hm"], batch["hm"])
        wh = _masked_l1(_gather(out["wh"], batch["ind"]), batch["wh"], batch["reg_mask"])
        off = _masked_l1(_gather(out["off"], batch["ind"]), batch["off"], batch["reg_mask"])
        return hm + 0.1 * wh + off

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        autocast: AbstractContextManager,
    ) -> dict[str, float]:
        was_training = model.training
        model.eval()
        preds, gts, labels, losses = [], [], [], []
        for batch in loader:
            dev = {k: v.to(device) for k, v in batch.items()}
            with autocast:
                out = model(dev["image"])
            losses.append(
                float(
                    focal_loss(out["hm"], dev["hm"])
                    + 0.1 * _masked_l1(_gather(out["wh"], dev["ind"]), dev["wh"], dev["reg_mask"])
                    + _masked_l1(_gather(out["off"], dev["ind"]), dev["off"], dev["reg_mask"])
                )
            )
            for i, det in enumerate(decode_centernet(out, k=10)):
                preds.append(det.cpu().numpy())
                gts.append(batch["gt_boxes"][i, : int(batch["n_boxes"][i])].numpy())
            labels.append(batch["label"].numpy())
        model.train(was_training)
        lab = np.concatenate(labels)
        top = np.array([p[0, 4] if len(p) else 0.0 for p in preds])
        frac = [i for i, g in enumerate(gts) if len(g)]
        hit3 = [
            box_iou(preds[i][:3, :4], gts[i]).max() >= 0.5 if len(preds[i]) else False
            for i in frac
        ]
        return {
            "val_loss": float(np.mean(losses)),
            "val_ap50": average_precision(preds, gts),
            "val_ap50_fractured_only": average_precision(
                [preds[i] for i in frac], [gts[i] for i in frac]
            ),
            "val_auroc": binary_auroc(top, lab),
            "val_hit_at3": float(np.mean(hit3)) if hit3 else float("nan"),
        }


class SegmentationTask:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    def build_datasets(self) -> tuple[Dataset, Dataset]:
        return build_segmentation_datasets(self.cfg.data, self.cfg.seed)

    def build_model(self) -> nn.Module:
        backbone = self.cfg.model.name.removeprefix("unet_")
        return SegNet(backbone, self.cfg.model.pretrained)

    @staticmethod
    def _loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, mask)
        p = logits.sigmoid()
        soft_dice = 1 - (2 * (p * mask).sum() + 1) / (p.sum() + mask.sum() + 1)
        return bce + soft_dice

    def loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._loss(model(batch["image"]), batch["mask"])

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        autocast: AbstractContextManager,
    ) -> dict[str, float]:
        was_training = model.training
        model.eval()
        dices, losses, top, labels = [], [], [], []
        inter = total = 0.0
        for batch in loader:
            x, m = batch["image"].to(device), batch["mask"].to(device)
            with autocast:
                logits = model(x)
            losses.append(float(self._loss(logits, m)))
            prob = logits.float().sigmoid()
            pred = (prob >= 0.5).cpu().numpy()[:, 0]
            gt = m.cpu().numpy()[:, 0] > 0.5
            for i in range(len(pred)):
                if gt[i].any():
                    dices.append(dice(pred[i], gt[i]))
            inter += float((pred & gt).sum())
            total += float(pred.sum() + gt.sum())
            top.append(prob.amax(dim=(1, 2, 3)).cpu().numpy())
            labels.append(batch["label"].numpy())
        model.train(was_training)
        return {
            "val_loss": float(np.mean(losses)),
            "val_dice_fractured": float(np.mean(dices)) if dices else float("nan"),
            "val_dice_pixels": 2 * inter / total if total else float("nan"),
            "val_auroc": binary_auroc(np.concatenate(top), np.concatenate(labels)),
        }
