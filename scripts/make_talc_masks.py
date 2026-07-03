# -*- coding: utf-8 -*-
"""
Извлечение бинарных масок талька из ручной СИНЕЙ обводки.

Для каждой пары (оригинал, размеченный) из папок talc_pairs:
  1) детектируем синюю линию контура (HSV);
  2) сшиваем разрывы (дилатация) и заливаем внутренние области (fill holes);
  3) сохраняем бинарную маску талька и QA-оверлей для визуальной проверки;
  4) считаем долю площади талька -> калибровка правила «тальк > 10%».

Запуск:
    python scripts/make_talc_masks.py --config configs/dataset.yaml
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


def imread_u(path):
    """cv2.imread с поддержкой кириллических путей (Windows)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ext = Path(path).suffix
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))
    return ok


# Синий контур в HSV (OpenCV: H 0..179). Синий ~ 120.
BLUE_LOW = np.array([95, 80, 60], np.uint8)
BLUE_HIGH = np.array([135, 255, 255], np.uint8)


def detect_blue(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)
    return mask


def local_std(gray, ksize=9):
    """Локальное СКО яркости (мера зернистости/текстуры)."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (ksize, ksize))
    sqmean = cv2.boxFilter(g * g, -1, (ksize, ksize))
    var = np.clip(sqmean - mean * mean, 0, None)
    return np.sqrt(var)


def talc_by_appearance(anno_bgr, blue, min_frac=0.003):
    """Тальк = тёмная РАССЕЯННАЯ нерудная фаза. Сегментируем по внешнему виду
    (стабильно; синяя линия как граница ненадёжна — часто открыта):
      1) Otsu -> сульфид (яркое) / не-сульфид;
      2) среди не-сульфида Otsu -> тёмное;
      3) тальк = тёмное И текстурное (высокое локальное СКО) — это отсекает
         гладкие тени/трещины и чистую тёмную матрицу.
    Возвращает (маска, n_связных_областей)."""
    h, w = blue.shape
    gray = cv2.cvtColor(anno_bgr, cv2.COLOR_BGR2GRAY)

    line = cv2.dilate(blue, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    valid = line == 0

    t1, _ = cv2.threshold(gray[valid], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nonsulf = valid & (gray < t1)

    vals = gray[nonsulf]
    if vals.size < 100:
        return np.zeros((h, w), np.uint8), 0
    t2, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = nonsulf & (gray < t2)

    # текстура: тальк диссеминированный -> зернистый. Порог по медиане СКО тёмного
    tex = local_std(gray, ksize=9)
    tex_thr = float(np.median(tex[dark])) if dark.any() else 0.0
    talc = (dark & (tex >= 0.8 * tex_thr)).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    talc = cv2.morphologyEx(talc, cv2.MORPH_CLOSE, k)
    talc = cv2.morphologyEx(talc, cv2.MORPH_OPEN, k)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(talc, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    min_area = min_frac * h * w
    n_reg = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lbl == i] = 255
            n_reg += 1
    return out, n_reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base = Path(cfg["base"])
    orig_dir = base / cfg["talc_pairs"]["original"]
    anno_dir = base / cfg["talc_pairs"]["annotated"]
    out = Path(cfg["outputs"]) / "talc_masks"
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "qa").mkdir(parents=True, exist_ok=True)

    rows = []
    annos = sorted(p for p in anno_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Найдено размеченных снимков: {len(annos)}\n")

    for ap_ in annos:
        anno = imread_u(ap_)
        if anno is None:
            print(f"  [!] не читается {ap_.name}")
            continue
        h, w = anno.shape[:2]

        blue = detect_blue(anno)
        blue_px = int((blue > 0).sum())
        mask, n_reg = talc_by_appearance(anno, blue)
        frac = float((mask > 0).sum()) / (h * w)

        # QA-оверлей: тальк красным поверх размеченного снимка
        overlay = anno.copy()
        red = np.zeros_like(anno); red[..., 2] = 255
        sel = mask > 0
        overlay[sel] = (0.55 * overlay[sel] + 0.45 * red[sel]).astype(np.uint8)

        stem = ap_.stem
        imwrite_u(out / "masks" / f"{stem}.png", mask)
        imwrite_u(out / "qa" / f"{stem}_qa.jpg", overlay)

        has_orig = (orig_dir / ap_.name).exists()
        rows.append(dict(name=ap_.name, width=w, height=h,
                         blue_px=blue_px, n_regions=n_reg,
                         talc_frac=round(frac, 4),
                         talc_pct=round(frac * 100, 1),
                         orig_exists=has_orig))
        flag = ""
        if n_reg == 0:
            flag = "  <-- регион не выделен (открытый контур?)"
        elif frac > 0.9:
            flag = "  <-- почти весь кадр, проверить!"
        print(f"  {ap_.name:22s} тальк={frac*100:5.1f}%  регионов={n_reg}  "
              f"синих_px={blue_px}{flag}")

    df = pd.DataFrame(rows).sort_values("talc_pct", ascending=False)
    df.to_csv(out / "talc_fractions.csv", index=False, encoding="utf-8-sig")

    print("\n================= КАЛИБРОВКА ПРАВИЛА =================")
    print(f"Снимков обработано: {len(df)}")
    print(f"Доля талька: медиана={df['talc_pct'].median():.1f}%  "
          f"среднее={df['talc_pct'].mean():.1f}%  "
          f"мин={df['talc_pct'].min():.1f}%  макс={df['talc_pct'].max():.1f}%")
    print(f"Снимков с тальком > 10%: {(df['talc_pct'] > 10).sum()} из {len(df)}")
    print(f"Снимков с тальком <= 3%: {(df['talc_pct'] <= 3).sum()} "
          f"(потенциально плохая разметка/мало синего)")
    print(f"\nМаски: {out/'masks'}\nQA-оверлеи: {out/'qa'}\nCSV: {out/'talc_fractions.csv'}")


if __name__ == "__main__":
    main()
