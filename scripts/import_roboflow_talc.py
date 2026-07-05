# -*- coding: utf-8 -*-
"""
Импорт Roboflow PNG Masks For Semantic Segmentation для талька.

Ожидаемый формат Roboflow:
  train/valid/test/
    image.jpg
    image_mask.png      # 0=background, 1=talc
    _classes.csv

Выход:
  outputs/talc_roboflow/
    images/{split}/*.jpg
    masks/{split}/*.png     # бинарная маска: 0=фон, 255=тальк
    qa/{split}/*_qa.jpg     # оверлей для быстрой проверки глазами
    manifest.csv

Запуск:
  python scripts/import_roboflow_talc.py ^
    --src "C:/Users/Serfetto/Desktop/nornick/data/sdfsd.png-mask-semantic"
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, imwrite_u


EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def read_classes(path):
    classes = {}
    if not path.exists():
        return classes
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            classes[int(row["Pixel Value"])] = row[" Class"].strip()
    return classes


def image_stem_from_mask(mask_path):
    stem = mask_path.stem
    return stem[:-5] if stem.endswith("_mask") else stem


def find_image_for_mask(split_dir, mask_path):
    stem = image_stem_from_mask(mask_path)
    for p in split_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        if p.suffix.lower() == ".png" and p.stem.endswith("_mask"):
            continue
        if p.stem == stem:
            return p
    return None


def overlay_talc(bgr, mask):
    out = bgr.copy()
    sel = mask > 0
    red = np.zeros_like(out)
    red[..., 2] = 255
    out[sel] = (0.45 * out[sel] + 0.55 * red[sel]).astype(np.uint8)
    cnts, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 0, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="папка Roboflow export")
    ap.add_argument("--out", default="outputs/talc_roboflow")
    ap.add_argument("--class-id", type=int, default=1,
                    help="pixel value класса talc в Roboflow mask")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    if not src.exists():
        raise SystemExit(f"Папка не найдена: {src}")
    out.mkdir(parents=True, exist_ok=True)

    all_rows = []
    print(f"Roboflow export: {src}")
    for rf_split, split in SPLITS.items():
        split_dir = src / rf_split
        if not split_dir.exists():
            continue
        classes = read_classes(split_dir / "_classes.csv")
        if classes:
            print(f"{rf_split}: classes={classes}")
        masks = sorted(split_dir.glob("*_mask.png"))
        print(f"{rf_split}: масок {len(masks)}")

        for d in ["images", "masks", "qa"]:
            (out / d / split).mkdir(parents=True, exist_ok=True)

        for mp in masks:
            ip = find_image_for_mask(split_dir, mp)
            if ip is None:
                print(f"  [!] нет изображения для {mp.name}")
                continue

            img = imread_u(ip)
            if img is None:
                print(f"  [!] не читается изображение {ip.name}")
                continue

            mask_arr = np.array(Image.open(mp))
            if mask_arr.ndim == 3:
                mask_arr = mask_arr[..., 0]
            bin_mask = (mask_arr == args.class_id).astype(np.uint8) * 255
            if bin_mask.shape[:2] != img.shape[:2]:
                bin_mask = cv2.resize(bin_mask, (img.shape[1], img.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)

            stem = image_stem_from_mask(mp)
            img_dst = out / "images" / split / f"{stem}{ip.suffix.lower()}"
            mask_dst = out / "masks" / split / f"{stem}.png"
            qa_dst = out / "qa" / split / f"{stem}_qa.jpg"

            shutil.copy2(ip, img_dst)
            imwrite_u(mask_dst, bin_mask)
            imwrite_u(qa_dst, overlay_talc(img, bin_mask))

            talc_pct = round(float((bin_mask > 0).mean()) * 100, 2)
            all_rows.append(dict(split=split, image=str(img_dst.resolve()),
                                 mask=str(mask_dst.resolve()),
                                 qa=str(qa_dst.resolve()), src=ip.name,
                                 talc_pct=talc_pct))

    if not all_rows:
        raise SystemExit("Не найдено ни одной пары image/mask.")

    import pandas as pd
    df = pd.DataFrame(all_rows)
    df.to_csv(out / "manifest.csv", index=False, encoding="utf-8-sig")

    print("\n=========== ИТОГ ROBoflow TALC ===========")
    print(df.groupby("split").size().to_string())
    print("\nTalc %, по снимкам:")
    print(df.groupby("split")["talc_pct"].describe().round(2).to_string())
    print(f"\nМанифест: {out / 'manifest.csv'}")
    print(f"QA:       {out / 'qa'}")


if __name__ == "__main__":
    main()
