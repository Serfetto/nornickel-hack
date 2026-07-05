# -*- coding: utf-8 -*-
"""
Сбор тайлов класса «background» (силикатная матрица / «руды нет») для 4-го
класса grade-CNN. Решает перекос «тёмная матрица -> talcose» на панорамах.

Источники (ВАЖНО — НЕ из talcose-шлифов, там тёмное = тальк):
  1) ordinary/refractory-шлифы: тайлы БЕЗ сульфида и БЕЗ магнетита, гладкие
     (низкое СКО) — это чёрная силикатная матрица;
  2) панорамы: тёмные пустые области (по глобальным яркостным порогам).

Сплит слайд-тайлов наследуется от того же снимка (без утечки, по manifest.csv).
Панорамы делятся по id (по умолчанию последняя -> val).

Выход:
  outputs/patches3/{split}/background/*.jpg
  outputs/patches3/manifest4.csv   (= manifest.csv + строки background)

Запуск:
  python scripts/build_background_tiles.py --per-slide 6 --pano-per 120
"""
import argparse
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, imwrite_u, preprocess, apply_clahe, flatten_background
from src.preprocess.tiling import iter_tiles
from src.sulfide.segment import segment_sulfide
from src.magnetite.segment import segment_magnetite
from src.panorama import global_thresholds

Image.MAX_IMAGE_PIXELS = None
TILE = 256


def is_background(gray, sulf_frac, mag_frac, sulf_max, mag_max, std_max):
    """Тайл — матрица: почти нет сульфида/магнетита и гладкий (низкое СКО)."""
    return (sulf_frac <= sulf_max and mag_frac <= mag_max
            and float(gray.std()) <= std_max)


def collect_from_slides(index_df, src2split, out_dir, per_slide, sulf_max,
                        mag_max, std_max, rows, seed=7):
    rng = random.Random(seed)
    # только ordinary/refractory и только снимки, чей сплит известен из manifest
    df = index_df[index_df["cls"].isin(["ordinary", "refractory"])]
    n_slides = 0
    for _, r in df.iterrows():
        split = src2split.get(r["name"])
        if split is None:
            continue                                   # снимок не попал в датасет — пропуск
        img = imread_u(r["path"])
        if img is None:
            continue
        proc, _ = preprocess(img, name=r["name"], do_denoise=False)
        sulf, _ = segment_sulfide(proc)
        mag, _ = segment_magnetite(proc, sulfide=sulf)
        gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
        cand = []
        for t, x, y in iter_tiles(proc, tile=TILE, overlap=64):
            if t.shape[:2] != (TILE, TILE):
                continue
            sf = float((sulf[y:y+TILE, x:x+TILE] > 0).mean())
            mf = float((mag[y:y+TILE, x:x+TILE] > 0).mean())
            g = gray[y:y+TILE, x:x+TILE]
            if is_background(g, sf, mf, sulf_max, mag_max, std_max):
                cand.append((x, y, t))
        rng.shuffle(cand)
        dst = out_dir / split / "background"
        dst.mkdir(parents=True, exist_ok=True)
        for x, y, t in cand[:per_slide]:
            fn = f"{Path(r['name']).stem}_{x}_{y}.jpg"
            imwrite_u(dst / fn, t)
            rows.append(dict(split=split, label="background", tile=str((dst / fn).resolve()),
                             src=r["name"], gkey=f"S{Path(r['name']).stem}",
                             x=x, y=y, frac=0.0))
        if cand:
            n_slides += 1
    print(f"  слайд-источник: background с {n_slides} снимков")


def collect_from_panoramas(pano_dir, out_dir, pano_per, sulf_max, mag_max,
                           std_max, rows, val_last=1, seed=11):
    rng = random.Random(seed)
    panos = sorted(p for p in Path(pano_dir).glob("*.jpg"))
    if not panos:
        print(f"  [!] панорамы не найдены в {pano_dir}")
        return
    for i, pp in enumerate(panos):
        split = "val" if i >= len(panos) - val_last else "train"
        im = Image.open(pp)
        W, H = im.size
        t1, t2 = global_thresholds(im)
        # координаты грубой сеткой
        step = TILE * 3
        coords = [(x, y) for y in range(0, H - TILE, step)
                  for x in range(0, W - TILE, step)]
        rng.shuffle(coords)
        dst = out_dir / split / "background"
        dst.mkdir(parents=True, exist_ok=True)
        kept = 0
        for x, y in coords:
            if kept >= pano_per:
                break
            crop = np.asarray(im.crop((x, y, x+TILE, y+TILE)).convert("RGB"))
            bgr = apply_clahe(flatten_background(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            graw = cv2.cvtColor(np.asarray(Image.fromarray(crop)), cv2.COLOR_RGB2GRAY)
            sf = float((graw >= t1).mean())
            mf = float(((graw >= t2) & (graw < t1)).mean())
            if is_background(gray, sf, mf, sulf_max, mag_max, std_max):
                fn = f"{pp.stem}_{x}_{y}.jpg"
                imwrite_u(dst / fn, bgr)
                rows.append(dict(split=split, label="background", tile=str((dst / fn).resolve()),
                                 src=f"pano_{pp.stem}", gkey=f"P{pp.stem}",
                                 x=x, y=y, frac=0.0))
                kept += 1
        print(f"  панорама {pp.name} [{split}]: background {kept}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="outputs/eda/images_index.csv")
    ap.add_argument("--manifest", default="outputs/patches3/manifest.csv")
    ap.add_argument("--out", default="outputs/patches3")
    ap.add_argument("--per-slide", type=int, default=6)
    ap.add_argument("--pano-per", type=int, default=120)
    ap.add_argument("--sulf-max", type=float, default=0.005)
    ap.add_argument("--mag-max", type=float, default=0.05)
    ap.add_argument("--std-max", type=float, default=22.0)
    ap.add_argument("--pano-dir", default=os.path.join(
        os.environ.get("NORNICK_DATA", "../data"), "Панорамы"),
        help="папка с панорамами (по умолчанию $NORNICK_DATA/Панорамы или ../data/Панорамы)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    index_df = pd.read_csv(args.index)
    man = pd.read_csv(args.manifest)
    src2split = dict(zip(man["src"], man["split"]))

    rows = []
    print("1) background из ordinary/refractory-шлифов:")
    collect_from_slides(index_df, src2split, out_dir, args.per_slide,
                        args.sulf_max, args.mag_max, args.std_max, rows)
    print("2) background из панорам:")
    collect_from_panoramas(args.pano_dir, out_dir, args.pano_per,
                           args.sulf_max, args.mag_max, args.std_max, rows)

    bg = pd.DataFrame(rows)
    if bg.empty:
        raise SystemExit("Не набрано ни одного background-тайла — ослабь пороги.")
    man4 = pd.concat([man, bg], ignore_index=True)
    man4.to_csv(out_dir / "manifest4.csv", index=False, encoding="utf-8-sig")

    print("\n=========== ИТОГ 4-КЛАССОВОГО ДАТАСЕТА ===========")
    print(man4.groupby(["split", "label"]).size().to_string())
    print(f"\nВсего background: {len(bg)} (train/val: "
          f"{(bg['split']=='train').sum()}/{(bg['split']=='val').sum()})")
    print(f"Манифест: {out_dir / 'manifest4.csv'}")


if __name__ == "__main__":
    main()
