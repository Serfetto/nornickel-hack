# -*- coding: utf-8 -*-
"""
Демонстрация Этапа 2: предобработка + тайлинг/сшивка.

  1) до/после предобработки на снимках с обеих камер (2272 и 4160);
  2) разбор увеличения -> масштаб для набора имён;
  3) тайлинг панорамы плитками + сшивка обратно (проверка бесшовности),
     превью результата и тайминг.

Запуск: python scripts/preprocess_demo.py --config configs/dataset.yaml
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import (imread_u, imwrite_u, preprocess,
                                       parse_magnification, scale_factor)
from src.preprocess.tiling import PanoramaTiler, Stitcher


def demo_fields(df, out):
    """До/после на одном снимке каждой из двух камер-разрешений."""
    picks = []
    for res in [(2272, 1704), (4160, 2768)]:
        sub = df[(df.width == res[0]) & (df.height == res[1])]
        if len(sub):
            picks.append(sub.iloc[0])
    for row in picks:
        img = imread_u(row["path"])
        if img is None:
            continue
        proc, f = preprocess(img, name=row["name"])
        # приведём обе картинки к одной высоте для склейки
        H = 700
        def fit(a):
            return cv2.resize(a, (int(a.shape[1] * H / a.shape[0]), H))
        before, after = fit(img), fit(proc)
        gap = np.full((H, 12, 3), 40, np.uint8)
        combo = np.hstack([before, gap, after])
        cv2.putText(combo, f"BEFORE  {row['name']} {img.shape[1]}x{img.shape[0]}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(combo, f"AFTER  scale x{f:.2f}",
                    (before.shape[1] + 22, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        name = f"field_{row['width']}_{Path(row['name']).stem}.jpg"
        imwrite_u(out / name, combo)
        print(f"  до/после: {name}  (увеличение={parse_magnification(row['name'])}, "
              f"scale=x{f:.2f})")


def demo_scale():
    print("\nРазбор увеличения -> масштаб к 10x:")
    for n in ["2550376-1 5x.JPG", "2550374-2 10х.JPG", "foo 20x.JPG",
              "bar 24x.JPG", "DSCN3048.JPG"]:
        print(f"  {n:22s} mag={parse_magnification(n)}  scale=x{scale_factor(n):.2f}")


def demo_panorama(base, cfg, out):
    """Тайлинг + сшивка панорамы (round-trip): проверяем бесшовность."""
    pano_dir = base / cfg["panoramas"]
    # берём панораму поменьше для скорости демо
    cands = sorted(pano_dir.glob("*.jpg"),
                   key=lambda p: p.stat().st_size)
    if not cands:
        print("  панорам не найдено"); return
    path = cands[0]
    tile, overlap = 1024, 128
    tiler = PanoramaTiler(path, tile=tile, overlap=overlap)
    print(f"\nПанорама {path.name}: {tiler.w}x{tiler.h} "
          f"({tiler.megapixels} Мпикс), плитка {tile}, перекрытие {overlap}")

    st = Stitcher(tiler.h, tiler.w, channels=3, tile=tile, overlap=overlap)
    t0 = time.time()
    n = 0
    for bgr, x, y in tiler:
        # (здесь в бою — предобработка/инференс тайла; для демо кладём как есть)
        st.add(bgr, x, y)
        n += 1
    recon = st.result().astype(np.uint8)
    dt = time.time() - t0
    print(f"  обработано плиток: {n}, время: {dt:.1f} c "
          f"({dt / n * 1000:.0f} мс/плитка)")

    # честная проверка бесшовности: полное разрешение в зоне стыка плиток
    step = tile - overlap
    bx, by = min(step, tiler.w - 400), min(step, tiler.h - 400)  # около границы
    crop_recon = recon[by:by + 400, bx:bx + 400]
    crop_orig = cv2.cvtColor(
        np.asarray(tiler.im.crop((bx, by, bx + 400, by + 400))),
        cv2.COLOR_RGB2BGR)
    diff = cv2.absdiff(crop_orig, crop_recon)
    print(f"  проверка стыка (полное разрешение): max|recon-orig|={int(diff.max())}, "
          f"mean={diff.mean():.2f}  (0-1 = сшивка бесшовная)")

    # превью сшивки (уменьшенное)
    prev_w = 1400
    prev = cv2.resize(recon, (prev_w, int(tiler.h * prev_w / tiler.w)))
    imwrite_u(out / f"panorama_preview_{path.stem}.jpg", prev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base = Path(cfg["base"])
    out = Path(cfg["outputs"]) / "preprocess"
    out.mkdir(parents=True, exist_ok=True)

    idx = Path(cfg["outputs"]) / "eda" / "images_index.csv"
    if idx.exists():
        df = pd.read_csv(idx)
        print("До/после предобработки:")
        demo_fields(df, out)
    else:
        print("[!] нет images_index.csv — сначала запусти scripts/eda.py")

    demo_scale()
    demo_panorama(base, cfg, out)
    print(f"\nРезультаты: {out}")


if __name__ == "__main__":
    main()
