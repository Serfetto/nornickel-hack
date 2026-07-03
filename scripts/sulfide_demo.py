# -*- coding: utf-8 -*-
"""
Демо Этапа 3: сегментация сульфида + 3-фазовая карта.

Берёт по несколько снимков каждого класса, прогоняет предобработку ->
сегментацию сульфида и 3-фазовую карту, печатает метрики и собирает
контактные листы (сульфид зелёный, тальк красный).

Запуск: python scripts/sulfide_demo.py --config configs/dataset.yaml
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, imwrite_u, preprocess
from src.phases import phase_map, overlay

PER_CLASS = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(cfg["outputs"]) / "sulfide"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(cfg["outputs"]) / "eda" / "images_index.csv")
    cells = []
    print(f"{'файл':28s} {'класс':11s} сульфид%  тальк%")
    for cls in ["ordinary", "refractory", "talcose"]:
        sub = df[df.cls == cls].drop_duplicates("md5").head(PER_CLASS)
        for _, r in sub.iterrows():
            img = imread_u(r["path"])
            if img is None:
                continue
            proc, _ = preprocess(img, name=r["name"], do_denoise=False)
            label, m = phase_map(proc)
            ov = overlay(proc, label)
            print(f"{r['name'][:28]:28s} {cls:11s} {m['sulfide_pct']:6.1f}  "
                  f"{m['talc_pct']:6.1f}")
            lab = f"{cls}:{r['name'][:16]} S={m['sulfide_pct']}% T={m['talc_pct']}%"
            cells.append((cv2.resize(ov, (520, 390)), lab))

    # контактный лист 3x4
    cols = 3
    rows = (len(cells) + cols - 1) // cols
    cw, ch, pad, top = 520, 390, 6, 22
    W = cols * cw + (cols + 1) * pad
    H = rows * (ch + top) + (rows + 1) * pad
    sheet = np.full((H, W, 3), 30, np.uint8)
    for j, (img, lab) in enumerate(cells):
        rr, cc = divmod(j, cols)
        x = pad + cc * (cw + pad); y = pad + rr * (ch + top) + top
        sheet[y:y + ch, x:x + cw] = img
        cv2.putText(sheet, lab, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    imwrite_u(out / "sulfide_contact.jpg", sheet)
    print(f"\nКонтактный лист: {out / 'sulfide_contact.jpg'}")


if __name__ == "__main__":
    main()
