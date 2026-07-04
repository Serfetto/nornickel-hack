# -*- coding: utf-8 -*-
"""
Наглядная инструкция по ручной разметке талька: на реальном снимке подсвечивает,
ЧТО отмечать (тальк) и ЧТО пропускать (сульфид, серое/магнетит, матрица вне зоны).

Не для обучения — только чтобы человек глазами понял правило перед Label Studio.

Запуск:
  python scripts/make_labeling_guide.py --orig "<путь оригинала>" --anno "<путь размеченного синим>"
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sulfide.segment import segment_sulfide
from src.magnetite.segment import segment_magnetite


def imread_u(p):
    d = np.fromfile(str(p), np.uint8)
    return cv2.imdecode(d, cv2.IMREAD_COLOR) if d.size else None


def imwrite_u(p, img):
    ok, buf = cv2.imencode(Path(p).suffix, img)
    if ok:
        buf.tofile(str(p))
    return ok


def local_std(gray, k=9):
    g = gray.astype(np.float32)
    m = cv2.boxFilter(g, -1, (k, k))
    m2 = cv2.boxFilter(g * g, -1, (k, k))
    return np.sqrt(np.clip(m2 - m * m, 0, None))


def fill_holes(mask):
    ff = mask.copy()
    hh, ww = mask.shape
    m2 = np.zeros((hh + 2, ww + 2), np.uint8)
    cv2.floodFill(ff, m2, (0, 0), 255)
    return (mask | cv2.bitwise_not(ff)) > 0


def biggest(mask, min_area):
    """Центроид и bbox крупнейшей связной компоненты (или None)."""
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    best, ba = None, min_area
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > ba:
            ba = stats[i, cv2.CC_STAT_AREA]; best = i
    if best is None:
        return None
    x, y, w, h = (stats[best, cv2.CC_STAT_LEFT], stats[best, cv2.CC_STAT_TOP],
                  stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT])
    return (int(x), int(y), int(w), int(h))


def tint(img, mask, color, a=0.4):
    sel = mask > 0
    c = np.zeros_like(img); c[:] = color
    img[sel] = (img[sel] * (1 - a) + c[sel] * a).astype(np.uint8)


def callout(img, box, color, text, scale):
    if box is None:
        return
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), color, max(2, int(3 * scale)))
    ty = y - 8 if y > 30 else y + h + int(26 * scale)
    cv2.putText(img, text, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                (0, 0, 0), int(5 * scale), cv2.LINE_AA)
    cv2.putText(img, text, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                color, max(1, int(2 * scale)), cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--anno", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    orig = imread_u(args.orig)
    anno = imread_u(args.anno)
    if orig is None or anno is None:
        raise SystemExit("не читается orig/anno")
    if anno.shape[:2] != orig.shape[:2]:
        anno = cv2.resize(anno, (orig.shape[1], orig.shape[0]))
    h, w = orig.shape[:2]
    scale = w / 1400.0
    diag = float(np.hypot(h, w))

    # зона оталькования из синей линии (ориентир эксперта)
    hsv = cv2.cvtColor(anno, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([95, 80, 60], np.uint8), np.array([135, 255, 255], np.uint8))
    br = max(9, int(0.012 * diag)) | 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (br, br))
    zone = fill_holes(cv2.dilate(blue, k))
    zone = cv2.erode(zone.astype(np.uint8) * 255, k) > 0

    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    sulf, _ = segment_sulfide(orig); sulf = sulf > 0
    mag, _ = segment_magnetite(orig, sulfide=sulf.astype(np.uint8) * 255); mag = mag > 0

    nonsulf = ~sulf
    vals = gray[nonsulf]
    t2, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU) if vals.size else (0, None)
    dark = nonsulf & (gray < t2)
    grainy = local_std(gray, 9) >= 0.8 * (np.median(local_std(gray, 9)[dark]) if dark.any() else 0)

    talc_in = zone & dark & grainy & ~sulf & ~mag          # ОТМЕЧАТЬ
    dark_out = (~zone) & dark & grainy & ~sulf & ~mag       # НЕ отмечать (вне зоны)

    guide = orig.copy()
    tint(guide, talc_in, (0, 220, 0), 0.40)                 # зелёный = тальк
    cnts, _ = cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(guide, cnts, -1, (255, 255, 0), max(2, int(2 * scale)))  # cyan = зона эксперта

    min_a = 0.0008 * h * w
    callout(guide, biggest(talc_in, min_a), (0, 220, 0), "OTMECHAT: tal'k (temn., zernist.)", scale)
    callout(guide, biggest(sulf, min_a * 3), (0, 0, 255), "PROPUSK: sul'fid (yarkiy)", scale)
    callout(guide, biggest(mag, min_a * 2), (0, 165, 255), "PROPUSK: seroe/magnetit", scale)
    callout(guide, biggest(dark_out, min_a * 2), (255, 0, 255), "PROPUSK: matrica VNE zony", scale)

    # шапка-легенда
    bar_h = int(120 * scale)
    bar = np.full((bar_h, w, 3), 25, np.uint8)
    lines = [
        ("cyan = zona ekspertnoy obvodki (orientir, ne granica pikseley)", (255, 255, 0)),
        ("ZELENYM otmechaem TOL'KO temnuyu zernistuyu matricu vnutri zony = tal'k", (0, 220, 0)),
        ("NE otmechaem: yarkiy sul'fid, seroe/magnetit, dyrki/caresiny, matricu vne zony", (0, 165, 255)),
    ]
    for i, (t, c) in enumerate(lines):
        cv2.putText(bar, t, (12, int((28 + i * 32) * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62 * scale, c, max(1, int(2 * scale)), cv2.LINE_AA)
    out_img = np.vstack([bar, guide])

    out = args.out or str(Path(args.orig).with_suffix("").name) + "_guide.jpg"
    out = Path("outputs/labeling_guide") / out
    out.parent.mkdir(parents=True, exist_ok=True)
    imwrite_u(out, out_img)
    frac = float(talc_in.sum()) / (h * w) * 100
    print(f"тальк-к-отметке ~{frac:.1f}% площади  ->  {out}")


if __name__ == "__main__":
    main()
