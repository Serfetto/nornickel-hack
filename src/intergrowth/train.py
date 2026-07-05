# -*- coding: utf-8 -*-
"""
Обучение патчевого классификатора СОРТА руды на 3 класса
(ordinary / refractory / talcose).

Метрика — IMAGE-LEVEL macro-F1: агрегируем softmax тайлов по снимку ->
argmax -> сорт; сравниваем с меткой снимка. Это и есть цель ТЗ. Классы
несбалансированы (talcose мало) -> веса классов в лоссе.

Запуск на сервере:
  cd ~/nornick-ore && ~/venv/bin/python -m src.intergrowth.train \
     --manifest outputs/patches3/manifest_rel.csv --epochs 20 --batch 96
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.intergrowth.dataset import TileDataset, CLASS_NAMES

NC = len(CLASS_NAMES)


def make_model(dropout=0.3, num_classes=NC):
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[0].p = dropout
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def macro_f1(y_true, y_pred, nc=NC):
    f1s = []
    for c in range(nc):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s)), f1s


@torch.no_grad()
def evaluate(model, loader, device, nc=NC):
    model.eval()
    tile_true, tile_pred = [], []
    img_prob, img_true = defaultdict(list), {}
    for x, y, src in loader:
        x = x.to(device, non_blocking=True)
        prob = torch.softmax(model(x), 1).cpu().numpy()      # (B, NC)
        tile_pred += prob.argmax(1).tolist(); tile_true += y.tolist()
        for s, p, t in zip(src, prob, y.tolist()):
            img_prob[s].append(p); img_true[s] = t
    tile_true, tile_pred = np.array(tile_true), np.array(tile_pred)
    tile_f1, _ = macro_f1(tile_true, tile_pred, nc)

    srcs = list(img_true)
    it = np.array([img_true[s] for s in srcs])
    ip = np.array([np.mean(img_prob[s], axis=0).argmax() for s in srcs])
    img_f1, per = macro_f1(it, ip, nc)
    img_acc = float((it == ip).mean())
    conf = np.zeros((nc, nc), int)
    for a, b in zip(it, ip):
        conf[a, b] += 1
    return dict(tile_f1=tile_f1, img_f1=img_f1, img_acc=img_acc,
                per_f1=[round(x, 3) for x in per], conf=conf.tolist(),
                n_img=len(srcs))


def class_weights(ds, device, classes):
    nc = len(classes)
    labels = ds.df["label"].map({c: i for i, c in enumerate(classes)}).values
    counts = np.bincount(labels, minlength=nc).astype(np.float32)
    w = counts.sum() / (nc * np.maximum(counts, 1))
    return torch.tensor(w, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="outputs/patches3/manifest_rel.csv")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="outputs/models")
    ap.add_argument("--classes", default=",".join(CLASS_NAMES),
                    help="список сортов через запятую; напр. ordinary,refractory")
    ap.add_argument("--name", default=None, help="имя файла весов (по умолчанию авто)")
    ap.add_argument("--select-metric", choices=["img_f1", "tile_f1"], default="img_f1",
                    help="по какой метрике сохранять лучший чекпоинт")
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    nc = len(classes)
    ckpt_name = args.name or (f"grade_effb0_{nc}cls.pt" if nc != 3 else "grade_effb0.pt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}  классы ({nc}): {classes}  -> {ckpt_name}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tr = TileDataset(args.manifest, "train", size=args.size, classes=classes)
    va = TileDataset(args.manifest, "val", size=args.size, classes=classes)
    weights = class_weights(tr, device, classes)
    print(f"веса классов: {weights.cpu().numpy().round(2)}")
    if args.limit:
        tr = Subset(tr, range(min(args.limit, len(tr))))
        va = Subset(va, range(min(args.limit, len(va))))
    print(f"train тайлов: {len(tr)}  val тайлов: {len(va)}")

    trl = DataLoader(tr, args.batch, shuffle=True, num_workers=args.workers,
                     pin_memory=(device == "cuda"), drop_last=True)
    val = DataLoader(va, args.batch, shuffle=False, num_workers=args.workers,
                     pin_memory=(device == "cuda"))

    model = make_model(dropout=args.dropout, num_classes=nc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))

    best, hist = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); running = 0.0
        for x, y, _ in trl:
            x = x.to(device, non_blocking=True); y = y.to(device)
            opt.zero_grad()
            with torch.amp.autocast(device, enabled=(device == "cuda")):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            running += loss.item()
        sched.step()
        m = evaluate(model, val, device, nc)
        print(f"эп {ep:2d}/{args.epochs} loss={running/max(1,len(trl)):.3f} "
              f"tile_f1={m['tile_f1']:.3f} IMG_macroF1={m['img_f1']:.3f} "
              f"acc={m['img_acc']:.3f} per={m['per_f1']} (n={m['n_img']}) "
              f"{time.time()-t0:.0f}c")
        hist.append(dict(epoch=ep, loss=running/max(1, len(trl)),
                         **{k: v for k, v in m.items() if k != "conf"}))
        score = m[args.select_metric]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "arch": "efficientnet_b0",
                        "classes": classes, "size": args.size, "metrics": m},
                       out / ckpt_name)
            print(f"    ↑ сохранил ({args.select_metric}={best:.3f})  conf={m['conf']}")

    pd.DataFrame(hist).to_csv(out / f"train_{nc}cls_history.csv", index=False)
    print(f"\nЛучшая val метрика {args.select_metric}: {best:.3f}\nВеса: {out/ckpt_name}")


if __name__ == "__main__":
    main()
