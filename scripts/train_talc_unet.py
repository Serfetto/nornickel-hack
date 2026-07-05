# -*- coding: utf-8 -*-
"""
Обучение настоящей сегментационной модели U-Net для талька.

Вход:
  outputs/talc_roboflow/manifest.csv
    split,image,mask,qa,src,talc_pct

Выход:
  outputs/models/talc_unet.pt
  outputs/talc_unet/history.csv
  outputs/talc_unet/qa/*.jpg

Запуск:
  python scripts/train_talc_unet.py --epochs 30 --crop 512 --batch 4
"""
import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, imwrite_u
from src.talc.unet import UNet


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_tensor(bgr, mask=None):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    if mask is None:
        return x
    y = torch.from_numpy((mask > 0).astype(np.float32))[None]
    return x, y


def read_pair(row):
    img = imread_u(row["image"])
    mask = imread_u(row["mask"])
    if img is None or mask is None:
        raise RuntimeError(f"Cannot read pair: {row}")
    mask = mask[..., 0] if mask.ndim == 3 else mask
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, mask


class TalcTrainDataset(Dataset):
    def __init__(self, df, crop=512, samples_per_image=24, seed=1):
        self.rows = df.to_dict("records")
        self.crop = crop
        self.samples_per_image = samples_per_image
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows) * self.samples_per_image

    def __getitem__(self, idx):
        row = self.rows[idx % len(self.rows)]
        img, mask = read_pair(row)
        h, w = img.shape[:2]
        c = self.crop
        if h < c or w < c:
            scale = max(c / h, c / w)
            nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            h, w = img.shape[:2]

        # 70% crops центрируем рядом с talc-пикселями, иначе случайные negative.
        ys, xs = np.where(mask > 0)
        if len(xs) and self.rng.random() < 0.7:
            j = self.rng.randrange(len(xs))
            x0 = int(np.clip(xs[j] - self.rng.randrange(c), 0, w - c))
            y0 = int(np.clip(ys[j] - self.rng.randrange(c), 0, h - c))
        else:
            x0 = self.rng.randrange(0, w - c + 1)
            y0 = self.rng.randrange(0, h - c + 1)
        img = img[y0:y0 + c, x0:x0 + c].copy()
        mask = mask[y0:y0 + c, x0:x0 + c].copy()

        if self.rng.random() < 0.5:
            img = cv2.flip(img, 1); mask = cv2.flip(mask, 1)
        if self.rng.random() < 0.5:
            img = cv2.flip(img, 0); mask = cv2.flip(mask, 0)
        k = self.rng.randrange(4)
        if k:
            img = np.rot90(img, k).copy()
            mask = np.rot90(mask, k).copy()
        if self.rng.random() < 0.6:
            alpha = self.rng.uniform(0.85, 1.15)
            beta = self.rng.uniform(-12, 12)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return to_tensor(img, mask)


class TalcValDataset(Dataset):
    def __init__(self, df, crop=512, max_tiles_per_image=16):
        self.items = []
        for row in df.to_dict("records"):
            img, _ = read_pair(row)
            h, w = img.shape[:2]
            step = crop
            coords = []
            for y in range(0, max(1, h - crop + 1), step):
                for x in range(0, max(1, w - crop + 1), step):
                    coords.append((row, x, y))
            if not coords:
                coords = [(row, 0, 0)]
            self.items += coords[:max_tiles_per_image]
        self.crop = crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        row, x, y = self.items[i]
        img, mask = read_pair(row)
        c = self.crop
        crop_img = img[y:y + c, x:x + c]
        crop_mask = mask[y:y + c, x:x + c]
        if crop_img.shape[:2] != (c, c):
            crop_img = cv2.copyMakeBorder(crop_img, 0, c - crop_img.shape[0],
                                          0, c - crop_img.shape[1], cv2.BORDER_REFLECT)
            crop_mask = cv2.copyMakeBorder(crop_mask, 0, c - crop_mask.shape[0],
                                           0, c - crop_mask.shape[1], cv2.BORDER_CONSTANT)
        return to_tensor(crop_img, crop_mask)


def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (den + eps)).mean()


@torch.no_grad()
def evaluate(model, loader, device, thr=0.5):
    model.eval()
    inter = union = pred_sum = true_sum = 0.0
    losses = []
    for x, y in loader:
        x = x.to(device); y = y.to(device)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
        losses.append(float(loss.item()))
        p = torch.sigmoid(logits) >= thr
        t = y > 0.5
        inter += float((p & t).sum().item())
        union += float((p | t).sum().item())
        pred_sum += float(p.sum().item())
        true_sum += float(t.sum().item())
    iou = inter / union if union else 0.0
    dice = 2 * inter / (pred_sum + true_sum) if pred_sum + true_sum else 0.0
    return dict(loss=float(np.mean(losses)) if losses else 0.0, iou=iou, dice=dice,
                pred_pct=100 * pred_sum / max(1.0, pred_sum + (0)), true_px=true_sum)


@torch.no_grad()
def predict_full(model, bgr, device, crop=512, overlap=128):
    model.eval()
    h, w = bgr.shape[:2]
    prob = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    step = crop - overlap
    ys = list(range(0, max(1, h - crop + 1), step))
    xs = list(range(0, max(1, w - crop + 1), step))
    if ys[-1] + crop < h:
        ys.append(h - crop)
    if xs[-1] + crop < w:
        xs.append(w - crop)
    ys = sorted(set(max(0, y) for y in ys))
    xs = sorted(set(max(0, x) for x in xs))
    win = np.outer(np.hanning(crop), np.hanning(crop)).astype(np.float32)
    win = np.maximum(win, 0.05)
    for y in ys:
        for x in xs:
            tile = bgr[y:y + crop, x:x + crop]
            inp = to_tensor(tile)[None].to(device)
            p = torch.sigmoid(model(inp))[0, 0].cpu().numpy()
            prob[y:y + crop, x:x + crop] += p * win
            wsum[y:y + crop, x:x + crop] += win
    return prob / np.maximum(wsum, 1e-6)


def overlay_pred(bgr, prob, mask=None, thr=0.5):
    out = bgr.copy()
    pred = prob >= thr
    red = np.zeros_like(out); red[..., 2] = 255
    out[pred] = (0.45 * out[pred] + 0.55 * red[pred]).astype(np.uint8)
    if mask is not None:
        cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 255, 255), 2)
    return out


def save_qa(model, df, out_dir, device, crop, thr, limit=8):
    qa = out_dir / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    for _, row in df.head(limit).iterrows():
        bgr, mask = read_pair(row)
        prob = predict_full(model, bgr, device, crop=crop)
        ov = overlay_pred(bgr, prob, mask=mask, thr=thr)
        stem = Path(row["src"]).stem
        imwrite_u(qa / f"{stem}_pred.jpg", ov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="outputs/talc_roboflow/manifest.csv")
    ap.add_argument("--out", default="outputs/talc_unet")
    ap.add_argument("--weights", default="outputs/models/talc_unet.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"].isin(["val", "test"])].reset_index(drop=True)
    if len(train_df) == 0 or len(val_df) == 0:
        raise SystemExit("Нужны train и val/test строки в manifest.")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    Path(args.weights).parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(base=args.base).to(device)
    tr = TalcTrainDataset(train_df, crop=args.crop)
    va = TalcValDataset(val_df, crop=args.crop)
    trl = DataLoader(tr, args.batch, shuffle=True, num_workers=args.workers,
                     pin_memory=(device == "cuda"), drop_last=True)
    val = DataLoader(va, args.batch, shuffle=False, num_workers=args.workers,
                     pin_memory=(device == "cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))

    best, hist = -1.0, []
    print(f"device={device} train_images={len(train_df)} val_images={len(val_df)} "
          f"crop={args.crop} batch={args.batch}")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        losses = []
        for x, y in trl:
            x = x.to(device); y = y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device, enabled=(device == "cuda")):
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
        m = evaluate(model, val, device, thr=args.thr)
        row = dict(epoch=ep, train_loss=float(np.mean(losses)), **m)
        hist.append(row)
        print(f"ep {ep:02d}/{args.epochs} loss={row['train_loss']:.3f} "
              f"val_dice={m['dice']:.3f} val_iou={m['iou']:.3f} "
              f"val_loss={m['loss']:.3f} {time.time()-t0:.0f}s")
        if m["dice"] > best:
            best = m["dice"]
            torch.save({"model": model.state_dict(), "arch": "simple_unet",
                        "base": args.base, "crop": args.crop,
                        "metrics": m}, args.weights)
            print(f"  saved best dice={best:.3f} -> {args.weights}")
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    ck = torch.load(args.weights, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    save_qa(model, val_df, out, device, args.crop, args.thr)
    print(f"\nBest val Dice: {best:.3f}")
    print(f"Weights: {args.weights}")
    print(f"QA: {out / 'qa'}")


if __name__ == "__main__":
    main()
