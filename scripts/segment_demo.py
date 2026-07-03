# -*- coding: utf-8 -*-
"""
Демонстрация полной сегментации: CV (сульфид/тальк) + CNN (обычные/тонкие).

Для каждого примера: предобработка -> маска сульфида и талька (CV) ->
классификация тайлов сульфида CNN (p тонкого) -> цветная маска:
  🟩 обычные срастания, 🟥 тонкие срастания, 🟦 тальк.
+ метрики (доли) и предсказанный сорт по правилу.

Запуск: python scripts/segment_demo.py --config configs/dataset.yaml
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, imwrite_u, preprocess
from src.preprocess.tiling import iter_tiles, Stitcher
from src.sulfide.segment import segment_sulfide
from src.magnetite.segment import segment_magnetite
from src.talc.segment import segment_talc
from src.intergrowth.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.intergrowth.train import make_model

TILE, OVERLAP, INP = 256, 64, 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLORS = {"ordinary": (0, 200, 0), "fine": (0, 0, 220), "talc": (220, 0, 0)}  # BGR


def load_model(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    m = make_model(); m.load_state_dict(ck["model"]); m.to(DEVICE).eval()
    return m


@torch.no_grad()
def fine_prob_map(model, proc):
    """Стичим p(тонкое) по тайлам в карту вероятностей на весь снимок."""
    h, w = proc.shape[:2]
    st = Stitcher(h, w, 1, TILE, OVERLAP)
    batch, coords = [], []

    def flush():
        if not batch:
            return
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().to(DEVICE)
        x = (x / 255.0 - torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)) \
            / torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)
        p = torch.softmax(model(x), 1)[:, 1].cpu().numpy()
        for (xx, yy), pv in zip(coords, p):
            st.add(np.full((TILE, TILE), pv, np.float32), xx, yy)
        batch.clear(); coords.clear()

    for t, x, y in iter_tiles(proc, TILE, OVERLAP):
        if t.shape[:2] != (TILE, TILE):
            continue
        rgb = cv2.cvtColor(cv2.resize(t, (INP, INP)), cv2.COLOR_BGR2RGB)
        batch.append(rgb); coords.append((x, y))
        if len(batch) >= 64:
            flush()
    flush()
    return st.result()[..., 0]


def segment(model, img, name):
    proc, _ = preprocess(img, name=name, do_denoise=False)
    h, w = proc.shape[:2]
    sulf, _ = segment_sulfide(proc)
    mag, _ = segment_magnetite(proc, sulfide=sulf)
    talc, _ = segment_talc(proc, sulfide=sulf, magnetite=mag)
    prob = fine_prob_map(model, proc)

    fine = (sulf > 0) & (prob >= 0.5)
    ordi = (sulf > 0) & (prob < 0.5)
    talc_only = (talc > 0) & (sulf == 0)

    ov = proc.copy()
    for sel, col in [(ordi, COLORS["ordinary"]), (fine, COLORS["fine"]),
                     (talc_only, COLORS["talc"])]:
        c = np.zeros_like(proc); c[:] = col
        ov[sel] = (0.5 * ov[sel] + 0.5 * c[sel]).astype(np.uint8)

    area = h * w
    m = dict(sulfide=round((sulf > 0).mean() * 100, 1),
             ordinary=round(ordi.mean() * 100, 1),
             fine=round(fine.mean() * 100, 1),
             talc=round(talc_only.mean() * 100, 1))
    # доли по сульфиду для правила
    sa = max(1, (sulf > 0).sum())
    fine_share = fine.sum() / sa * 100
    if m["talc"] > 10:
        grade = "оталькованная"
    elif fine_share > 50:
        grade = "труднообогатимая"
    else:
        grade = "рядовая"
    return proc, ov, m, grade, round(fine_share, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--weights", default="outputs/models/intergrowth_effb0.pt")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(cfg["outputs"]) / "segment"; out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.weights)
    idx = pd.read_csv(Path(cfg["outputs"]) / "eda" / "images_index.csv")
    man = pd.read_csv(Path(cfg["outputs"]) / "patches" / "manifest.csv")
    val_src = set(man[man.split == "val"]["src"])

    # по одному val-снимку каждого класса (модель их не видела)
    picks = []
    for cls in ["ordinary", "refractory", "talcose"]:
        cand = idx[(idx.cls == cls) & (idx.name.isin(val_src))]
        if cls == "talcose":                          # talcose нет в манифесте -> берём любой
            cand = idx[idx.cls == "talcose"]
        if len(cand):
            picks.append(cand.iloc[0])

    tiles = []
    for r in picks:
        img = imread_u(r["path"])
        if img is None:
            continue
        proc, ov, m, grade, fine_share = segment(model, img, r["name"])
        print(f"\n{r['name']} [{r['cls']}]:")
        print(f"  сульфид={m['sulfide']}%  обычные={m['ordinary']}%  "
              f"тонкие={m['fine']}%  тальк={m['talc']}%")
        print(f"  тонких среди сульфида: {fine_share:.0f}%  ->  СОРТ: {grade}")
        H = 460
        def fit(a): return cv2.resize(a, (int(a.shape[1] * H / a.shape[0]), H))
        pair = np.hstack([fit(proc), np.full((H, 10, 3), 40, np.uint8), fit(ov)])
        cv2.putText(pair, f"{r['cls']} -> {grade}", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        imwrite_u(out / f"seg_{r['cls']}_{Path(r['name']).stem}.jpg", pair)
        tiles.append(pair)

    if tiles:
        wmax = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, wmax - t.shape[1],
                 cv2.BORDER_CONSTANT, value=(30, 30, 30)) for t in tiles]
        combo = np.vstack([np.pad(t, ((0, 8), (0, 0), (0, 0))) for t in tiles])
        imwrite_u(out / "segment_all.jpg", combo)
        print(f"\nИтог: {out / 'segment_all.jpg'}  (слева оригинал, справа маска)")
        print("Легенда: 🟩 обычные  🟥 тонкие  🟦 тальк")


if __name__ == "__main__":
    main()
