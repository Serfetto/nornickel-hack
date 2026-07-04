# -*- coding: utf-8 -*-
"""
Бинарный патч-датасет для talc-детектора: talc / not_talc (Вариант A).

Идея — учить модель РЕАЛЬНОМУ облику талька, а не «тёмное+зернистое», давая
ей hard-negatives ровно того вида, который CV путает:

  POSITIVE (talc):
    - патчи из псевдомасок талька (make_talc_pseudomasks.py), только по
      снимкам с надёжной зоной (mode=filled), где доля talc в патче высока.

  NEGATIVE (not_talc):
    - HARD: тёмно-зернистая матрица из РЯДОВЫХ и ТРУДНООБОГАТИМЫХ снимков —
      выглядит как тальк, но тальком не является (ключевой сигнал);
    - тёмно-зернистое ВНЕ зоны оталькования в самих оталькованных снимках;
    - EASY: сульфид-насыщенные патчи (яркая руда) — для полноты.

Сплит train/val — по ОБРАЗЦАМ (префикс 25xxxxx / имя файла), без утечки.
Метки в манифесте: talc / not_talc. Обучать тем же тренлупом:

  python -m src.intergrowth.train --manifest outputs/talc_patches/manifest_rel.csv \
      --classes talc,not_talc --name talc_effb0.pt --epochs 20

Запуск сборки:
  python scripts/build_talc_patches.py --config configs/dataset.local.yaml
"""
import argparse
import hashlib
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, imwrite_u, preprocess
from src.preprocess.tiling import iter_tiles
from src.sulfide.segment import segment_sulfide

TILE, OVERLAP = 256, 64


def sample_key(name):
    """Ключ образца: числовой префикс аншлифа, иначе имя файла (как в build_dataset)."""
    stem = Path(name).stem
    m = re.match(r"^(\d{6,7})", stem)
    return f"S{m.group(1)}" if m else f"F{stem}"


def split_of(gkey, val_frac=0.2):
    """Детерминированный сплит группы по СТАБИЛЬНОМУ хешу ключа (md5)."""
    d = hashlib.md5(gkey.encode("utf-8")).hexdigest()
    h = int(d[:8], 16) % 1000 / 1000.0
    return "val" if h < val_frac else "train"


def local_std(gray, ksize=9):
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (ksize, ksize))
    sqmean = cv2.boxFilter(g * g, -1, (ksize, ksize))
    return np.sqrt(np.clip(sqmean - mean * mean, 0, None))


def appearance_masks(proc_bgr):
    """Маски по внешнему виду: (sulfide, talc_appear).

    talc_appear = тёмное (среди не-сульфида, Otsu) & зернистое — тот самый
    облик, который путается с тальком. Логика идентична пиксельной части
    make_talc_pseudomasks, чтобы positive/negative были в одном пространстве.
    """
    gray = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)
    sulf, _ = segment_sulfide(proc_bgr)
    sulf = sulf > 0
    nonsulf = ~sulf
    vals = gray[nonsulf]
    t2 = 0
    if vals.size >= 100:
        t2, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = nonsulf & (gray < t2)
    tex = local_std(gray, 9)
    tex_thr = float(np.median(tex[dark])) if dark.any() else 0.0
    appear = dark & (tex >= 0.8 * tex_thr)
    return sulf, appear


def emit(proc, selector, label, src, gkey, split, out_dir, rows, cap, rng,
         min_frac):
    """Нарезать тайлы, где selector(tile-region) >= min_frac; писать <=cap штук."""
    h, w = proc.shape[:2]
    cand = []
    for t, x, y in iter_tiles(proc, tile=TILE, overlap=OVERLAP):
        if t.shape[:2] != (TILE, TILE):
            continue
        frac = float(selector[y:y + TILE, x:x + TILE].mean())
        if frac >= min_frac:
            cand.append((round(frac, 3), x, y, t))
    rng.shuffle(cand)
    dst = out_dir / split / label
    dst.mkdir(parents=True, exist_ok=True)
    for frac, x, y, t in cand[:cap]:
        fn = f"{Path(src).stem}_{x}_{y}.jpg"
        imwrite_u(dst / fn, t)
        rows.append(dict(split=split, label=label, tile=str((dst / fn).resolve()),
                         src=src, gkey=gkey, x=x, y=y, frac=frac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.local.yaml")
    ap.add_argument("--pos-thr", type=float, default=0.45,
                    help="мин. доля talc в патче для POSITIVE")
    ap.add_argument("--neg-appear-thr", type=float, default=0.40,
                    help="мин. доля talc-облика для HARD negative")
    ap.add_argument("--sulf-min", type=float, default=0.30,
                    help="мин. доля сульфида для EASY negative")
    ap.add_argument("--cap-pos", type=int, default=40)
    ap.add_argument("--cap-neg-hard", type=int, default=14)
    ap.add_argument("--cap-neg-out", type=int, default=8)
    ap.add_argument("--cap-neg-sulf", type=int, default=4)
    ap.add_argument("--neg-images", type=int, default=90,
                    help="сколько ord/ref снимков брать под hard-negatives (на класс)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    outputs = Path(cfg["outputs"])
    out_dir = outputs / "talc_patches"
    mask_dir = outputs / "talc_pseudomasks" / "masks"
    stats = pd.read_csv(outputs / "talc_pseudomasks" / "pseudomask_stats.csv")
    filled = set(stats[stats["mode"] == "filled"]["name"].map(lambda n: Path(n).stem))
    print(f"Надёжных зон (mode=filled): {len(filled)}")

    idx = pd.read_csv(outputs / "eda" / "images_index.csv")
    rng = random.Random(1)
    rows = []

    # ── POSITIVES + neg-вне-зоны: оталькованные снимки с псевдомаской ────────
    tdf = idx[idx["cls"] == "talcose"].drop_duplicates("md5")
    n_pos_imgs = 0
    for _, r in tdf.iterrows():
        stem = Path(r["name"]).stem
        if stem not in filled:
            continue
        mpath = mask_dir / f"{stem}.png"
        if not mpath.exists():
            continue
        img = imread_u(r["path"])
        if img is None:
            continue
        proc, _ = preprocess(img, name=r["name"], do_denoise=False)
        mask = imread_u(mpath)
        mask = mask[..., 0] if mask.ndim == 3 else mask
        mask = cv2.resize(mask, (proc.shape[1], proc.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
        gk = sample_key(r["name"]); sp = split_of(gk)
        _, appear = appearance_masks(proc)
        # positive: доля talc(=1) в патче
        emit(proc, (mask == 1).astype(np.float32), "talc", r["name"], gk, sp,
             out_dir, rows, args.cap_pos, rng, args.pos_thr)
        # hard-neg: тёмно-зернистое ВНЕ зоны (label==2) — тот же облик, но не тальк
        outside = ((mask == 2) & appear).astype(np.float32)
        emit(proc, outside, "not_talc", r["name"], gk, sp,
             out_dir, rows, args.cap_neg_out, rng, args.neg_appear_thr)
        n_pos_imgs += 1
    print(f"Оталькованных снимков в работе: {n_pos_imgs}")

    # ── HARD + EASY negatives: рядовые и труднообогатимые ───────────────────
    for cls in ("ordinary", "refractory"):
        sub = idx[idx["cls"] == cls].drop_duplicates("md5")
        sub = sub.sample(min(args.neg_images, len(sub)), random_state=1)
        for _, r in sub.iterrows():
            img = imread_u(r["path"])
            if img is None:
                continue
            proc, _ = preprocess(img, name=r["name"], do_denoise=False)
            gk = sample_key(r["name"]); sp = split_of(gk)
            sulf, appear = appearance_masks(proc)
            # HARD: тёмно-зернистая матрица, похожая на тальк, но из НЕ-оталькованных
            emit(proc, appear.astype(np.float32), "not_talc", r["name"], gk, sp,
                 out_dir, rows, args.cap_neg_hard, rng, args.neg_appear_thr)
            # EASY: яркий сульфид
            emit(proc, sulf.astype(np.float32), "not_talc", r["name"], gk, sp,
                 out_dir, rows, args.cap_neg_sulf, rng, args.sulf_min)

    man = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    man.to_csv(out_dir / "manifest_rel.csv", index=False, encoding="utf-8-sig")

    print("\n=========== ИТОГ ДАТАСЕТА ===========")
    print(man.groupby(["split", "label"]).size().to_string())
    print(f"\nВсего патчей: {len(man)}")
    tr_g = set(man[man.split == "train"]["gkey"])
    va_g = set(man[man.split == "val"]["gkey"])
    leak = tr_g & va_g
    print(f"Пересечение групп train/val: {len(leak)} "
          f"({'OK, утечки нет' if not leak else 'ВНИМАНИЕ: утечка!'})")
    print(f"Манифест: {out_dir / 'manifest_rel.csv'}")


if __name__ == "__main__":
    main()
