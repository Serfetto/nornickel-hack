# -*- coding: utf-8 -*-
"""
Инференс talc-детектора скользящим окном + сравнение с CV.

Для каждого снимка:
  1) предобработка -> нарезка тайлов (256/overlap) -> вероятность талька на
     тайл (CNN talc_effb0) -> бесшовная heatmap через Stitcher (косинус);
  2) CV-маска талька (src.talc.segment) для сравнения;
  3) панель: [оригинал | CNN heatmap | CV-маска], с долей талька у каждого.

Запуск:
  python scripts/talc_heatmap.py --config configs/dataset.local.yaml \
      --images "<путь1>" "<путь2>" ... [--thr 0.5]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, imwrite_u, preprocess
from src.preprocess.tiling import iter_tiles, Stitcher
from src.intergrowth.dataset import build_transforms
from src.intergrowth.train import make_model
from src.sulfide.segment import segment_sulfide
from src.magnetite.segment import segment_magnetite
from src.talc.segment import segment_talc

TILE, OVERLAP = 256, 64


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device)
    classes = ck.get("classes", ["talc", "not_talc"])
    m = make_model(num_classes=len(classes)).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    talc_idx = classes.index("talc")
    return m, talc_idx, ck.get("size", 224)


@torch.no_grad()
def cnn_heatmap(model, talc_idx, size, proc, device, batch=64):
    """Бесшовная heatmap вероятности талька (0..1) в размер proc."""
    h, w = proc.shape[:2]
    tf = build_transforms(train=False, size=size)
    st = Stitcher(h, w, channels=1, tile=TILE, overlap=OVERLAP)
    buf, coords = [], []

    def flush():
        if not buf:
            return
        x = torch.stack(buf).to(device)
        p = torch.softmax(model(x), 1)[:, talc_idx].cpu().numpy()
        for prob, (xx, yy, th, tw) in zip(p, coords):
            st.add(np.full((th, tw), float(prob), np.float32), xx, yy)
        buf.clear(); coords.clear()

    for t, x, y in iter_tiles(proc, tile=TILE, overlap=OVERLAP):
        th, tw = t.shape[:2]
        rgb = cv2.cvtColor(t, cv2.COLOR_BGR2RGB)
        buf.append(tf(rgb)); coords.append((x, y, th, tw))
        if len(buf) >= batch:
            flush()
    flush()
    return st.result()[..., 0]


def heat_overlay(proc, heat, thr):
    """Красный полупрозрачный по интенсивности heatmap (выше thr)."""
    out = proc.copy().astype(np.float32)
    a = np.clip((heat - thr) / max(1e-6, 1 - thr), 0, 1)      # 0..1 выше порога
    red = np.zeros_like(out); red[..., 2] = 255
    a3 = (a * 0.6)[..., None]
    return (out * (1 - a3) + red * a3).astype(np.uint8)


def mask_overlay(proc, mask):
    out = proc.copy()
    sel = mask > 0
    red = np.zeros_like(out); red[..., 2] = 255
    out[sel] = (0.45 * out[sel] + 0.55 * red[sel]).astype(np.uint8)
    return out


def band(w, text, h=34):
    b = np.full((h, w, 3), 30, np.uint8)
    cv2.putText(b, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.local.yaml")
    ap.add_argument("--ckpt", default="outputs/models/talc_effb0.pt")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(cfg["outputs"]) / "talc_heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, talc_idx, size = load_model(args.ckpt, device)
    print(f"Устройство: {device}  порог: {args.thr}")

    for ip in args.images:
        ip = Path(ip)
        img = imread_u(ip)
        if img is None:
            print(f"  [!] не читается {ip}")
            continue
        proc, _ = preprocess(img, name=ip.name, do_denoise=False)

        heat = cnn_heatmap(model, talc_idx, size, proc, device)
        cnn_pct = float((heat >= args.thr).mean()) * 100

        sulf, _ = segment_sulfide(proc)
        mag, _ = segment_magnetite(proc, sulfide=sulf)
        cv_mask, cv_frac = segment_talc(proc, sulfide=sulf, magnetite=mag)
        cv_pct = cv_frac * 100

        panel = np.hstack([
            proc,
            heat_overlay(proc, heat, args.thr),
            mask_overlay(proc, cv_mask),
        ])
        w = proc.shape[1]
        header = np.hstack([
            band(w, "original"),
            band(w, f"CNN talc heatmap  {cnn_pct:.1f}%"),
            band(w, f"CV talc mask  {cv_pct:.1f}%"),
        ])
        panel = np.vstack([header, panel])
        dst = out_dir / f"{ip.stem}_cmp.jpg"
        imwrite_u(dst, panel)
        print(f"  {ip.name:24s} CNN={cnn_pct:5.1f}%  CV={cv_pct:5.1f}%  -> {dst.name}")

    print(f"\nПанели: {out_dir}")


if __name__ == "__main__":
    main()
