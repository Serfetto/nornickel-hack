# -*- coding: utf-8 -*-
"""
Псевдо-метки талька по схеме «ЗОНА-как-гейт» (weak supervision).

Отличие от make_talc_masks.py: тот сегментирует тальк по внешнему виду
ГЛОБАЛЬНО и гасит синюю линию. Здесь наоборот — синий контур используется
как ЗОНА оталькования (talc-alteration domain), а внутри неё выделяется
собственно тальк:

    talc (=1)  : ВНУТРИ зоны  &  не-сульфид  &  тёмное  &  зернистое
    neg  (=2)  : сульфид (яркая руда, где угодно)  ∪  тёмная матрица ВНЕ зоны
    ignore(=0) : кайма синей линии (неуверенная граница)

«Тёмная матрица ВНЕ зоны» — ключевые hard negatives: именно их текущий CV
путает с тальком. Appearance считаем по ОРИГИНАЛУ (как на инференсе); синюю
линию детектим по размеченному снимку.

Выход:
  masks/{stem}.png    значения {0=ignore, 1=talc, 2=neg}
  qa/{stem}_qa.jpg    оверлей: тальк=красный, извлечённая зона=голубой контур
  pseudomask_stats.csv  доли talc/zone + флаги качества извлечения зоны

Запуск:
    python scripts/make_talc_pseudomasks.py --config configs/dataset.local.yaml
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sulfide.segment import segment_sulfide


# ── ввод/вывод с кириллицей ──────────────────────────────────────────────
def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


# ── синий контур ─────────────────────────────────────────────────────────
BLUE_LOW = np.array([95, 80, 60], np.uint8)
BLUE_HIGH = np.array([135, 255, 255], np.uint8)


def detect_blue(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH)


def local_std(gray, ksize=9):
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (ksize, ksize))
    sqmean = cv2.boxFilter(g * g, -1, (ksize, ksize))
    return np.sqrt(np.clip(sqmean - mean * mean, 0, None))


def fill_holes(mask):
    """Заливка внутренних (полностью замкнутых) областей бинарной маски."""
    h, w = mask.shape
    ff = mask.copy()
    m2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, m2, (0, 0), 255)          # фон, связный с углом
    holes = cv2.bitwise_not(ff)                 # то, что фон не достал = дырки
    return (mask | holes) > 0


def extract_zone(blue, appear, diag):
    """Зона оталькования из синей обводки, с дизамбигуацией по внешнему виду.

    Контуры часто РАЗОРВАНЫ, открыты и упираются в края кадра — заливка от
    угла тогда выбирает СЛУЧАЙНУЮ сторону (инверсия) или протекает на весь
    кадр. Поэтому:
      1) сшиваем разрывы дилатацией (~1.2% диагонали), заливаем замкнутое;
      2) рассматриваем ДВЕ гипотезы зоны: залитую и её дополнение;
      3) выбираем ту, где ВЫШЕ плотность талька-по-виду (`appear`) и чья доля
         в разумном диапазоне [2%, 75%] — тальк живёт внутри зоны, значит его
         там должно быть больше;
      4) если обе вне диапазона (нет синего / протечка) → буфер вокруг линии,
         а если и линии почти нет → 'reject'.

    `appear` — bool-маска «тёмное & зернистое & не-сульфид» (кандидат в тальк).
    Возвращает (zone_bool, mode) где mode ∈ {'filled','buffer','reject','empty'}.
    """
    if not blue.any():
        return np.zeros_like(blue, bool), "empty"

    br = max(9, int(round(0.012 * diag))) | 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (br, br))
    bridged = cv2.dilate(blue, k) > 0
    filled = fill_holes(bridged.astype(np.uint8) * 255)
    inside = cv2.erode(filled.astype(np.uint8) * 255, k) > 0

    line_band = cv2.dilate(blue, k) > 0
    total = float(blue.size)

    def dens(cand):
        a = float(cand.sum())
        return (float((appear & cand).sum()) / a) if a else 0.0

    # две гипотезы: залитое и дополнение (обе без полосы самой линии)
    best = None
    for cand in (inside & ~line_band, (~inside) & ~line_band):
        frac = float(cand.sum()) / total
        if 0.02 <= frac <= 0.75:
            score = dens(cand)
            if best is None or score > best[1]:
                best = (cand, score)
    if best is not None:
        return best[0], "filled"

    # заливка не дала разумной зоны: буфер вокруг линии, если её достаточно
    if float(blue.sum()) / total >= 0.002:
        bk = max(15, int(round(0.025 * diag))) | 1
        kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bk, bk))
        return (cv2.dilate(blue, kb) > 0), "buffer"

    return np.zeros_like(blue, bool), "reject"


def build_pseudomask(orig_bgr, blue, min_frac=0.002, tex_rel=0.8):
    """Псевдо-метка {0=ignore,1=talc,2=neg} по схеме зона-как-гейт."""
    h, w = blue.shape
    diag = float(np.hypot(h, w))
    gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)

    # яркий сульфид (руда) — где угодно negative
    sulf, _ = segment_sulfide(orig_bgr)
    sulf = sulf > 0

    # тёмное среди не-сульфида (двойной Otsu, как в исходном CV)
    nonsulf = ~sulf
    vals = gray[nonsulf]
    if vals.size >= 100:
        t2, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        t2 = 0
    dark = nonsulf & (gray < t2)

    # зернистость
    tex = local_std(gray, 9)
    tex_thr = float(np.median(tex[dark])) if dark.any() else 0.0
    grainy = tex >= tex_rel * tex_thr

    # кандидат в тальк «по виду» — им же дизамбигуируем сторону зоны
    appear = dark & grainy
    zone, mode = extract_zone(blue, appear, diag)

    talc = zone & appear
    # чистка морфологией + мелочью
    talc = cv2.morphologyEx(talc.astype(np.uint8) * 255,
                            cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    talc = cv2.morphologyEx(talc, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(talc, connectivity=8)
    talc_clean = np.zeros((h, w), bool)
    min_area = min_frac * h * w
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            talc_clean |= (lbl == i)

    # ignore: кайма синей линии (пиксели под/рядом с обводкой ненадёжны)
    line_band = cv2.dilate(blue, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0

    # сборка меток: neg по умолчанию, talc поверх, ignore главнее всего
    label = np.full((h, w), 2, np.uint8)         # 2 = neg
    label[talc_clean] = 1                          # 1 = talc
    label[line_band] = 0                           # 0 = ignore
    return label, zone, mode


def make_overlay(orig_bgr, label, zone):
    """QA: тальк=красный полупрозрачный; извлечённая зона=голубой контур."""
    out = orig_bgr.copy()
    red = np.zeros_like(out); red[..., 2] = 255
    sel = label == 1
    out[sel] = (0.5 * out[sel] + 0.5 * red[sel]).astype(np.uint8)
    cnts, _ = cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), 3)   # cyan = зона
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.local.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base = Path(cfg["base"])
    orig_dir = base / cfg["talc_pairs"]["original"]
    anno_dir = base / cfg["talc_pairs"]["annotated"]
    out = Path(cfg["outputs"]) / "talc_pseudomasks"
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "qa").mkdir(parents=True, exist_ok=True)

    annos = sorted(p for p in anno_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Размеченных снимков: {len(annos)}\n")

    rows = []
    for ap_ in annos:
        anno = imread_u(ap_)
        if anno is None:
            print(f"  [!] не читается {ap_.name}")
            continue
        # appearance по оригиналу (как на инференсе); линия — по размеченному
        orig_path = orig_dir / ap_.name
        orig = imread_u(orig_path) if orig_path.exists() else anno
        if orig.shape[:2] != anno.shape[:2]:
            orig = cv2.resize(orig, (anno.shape[1], anno.shape[0]))

        blue = detect_blue(anno)
        label, zone, mode = build_pseudomask(orig, blue)

        area = label.size
        talc_frac = float((label == 1).sum()) / area
        zone_frac = float(zone.sum()) / area
        # доля талька ВНУТРИ зоны (сколько зоны реально занял тальк)
        in_zone = zone.sum()
        talc_in_zone = float(((label == 1) & zone).sum()) / in_zone if in_zone else 0.0

        stem = ap_.stem
        imwrite_u(out / "masks" / f"{stem}.png", label)
        imwrite_u(out / "qa" / f"{stem}_qa.jpg", make_overlay(orig, label, zone))

        flag = ""
        if mode == "buffer":
            flag = "  <-- открытый контур: зона=буфер"
        elif mode == "empty":
            flag = "  <-- синего не найдено!"
        elif mode == "reject":
            flag = "  <-- зону извлечь не удалось (мало синего/протечка)"
        rows.append(dict(name=ap_.name, mode=mode,
                         zone_pct=round(zone_frac * 100, 1),
                         talc_pct=round(talc_frac * 100, 1),
                         talc_in_zone_pct=round(talc_in_zone * 100, 1),
                         orig_used=orig_path.exists()))
        print(f"  {ap_.name:22s} зона={zone_frac*100:5.1f}%  тальк={talc_frac*100:5.1f}%"
              f"  тальк/зона={talc_in_zone*100:5.1f}%  [{mode}]{flag}")

    df = pd.DataFrame(rows).sort_values("talc_pct", ascending=False)
    df.to_csv(out / "pseudomask_stats.csv", index=False, encoding="utf-8-sig")

    print("\n===================== СВОДКА =====================")
    print(f"Обработано: {len(df)}")
    print(f"Зона извлечена заливкой: {(df['mode']=='filled').sum()}, "
          f"буфером: {(df['mode']=='buffer').sum()}, "
          f"отбраковано: {(df['mode']=='reject').sum()}, "
          f"пусто: {(df['mode']=='empty').sum()}")
    print("-> ЧИСТЫЙ сабсет для обучения = mode=filled (зона однозначна)")
    if len(df):
        print(f"Тальк% (по кадру):  медиана={df['talc_pct'].median():.1f}  "
              f"среднее={df['talc_pct'].mean():.1f}  "
              f"мин={df['talc_pct'].min():.1f}  макс={df['talc_pct'].max():.1f}")
        print(f"Тальк% ВНУТРИ зоны: медиана={df['talc_in_zone_pct'].median():.1f}  "
              f"среднее={df['talc_in_zone_pct'].mean():.1f}")
    print(f"\nМаски:   {out/'masks'}\nQA:      {out/'qa'}\nCSV:     {out/'pseudomask_stats.csv'}")


if __name__ == "__main__":
    main()
