# -*- coding: utf-8 -*-
"""Собирает QA-оверлеи талька в контактные листы (сетка с подписями)
для быстрого визуального просмотра всех снимков сразу."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml

cfg = yaml.safe_load(Path("configs/dataset.yaml").read_text(encoding="utf-8"))
qa = Path(cfg["outputs"]) / "talc_masks" / "qa"
out = Path(cfg["outputs"]) / "talc_masks" / "contact"
out.mkdir(parents=True, exist_ok=True)

frac = pd.read_csv(Path(cfg["outputs"]) / "talc_masks" / "talc_fractions.csv")
pct = {r["name"]: r["talc_pct"] for _, r in frac.iterrows()}

files = sorted(qa.glob("*_qa.jpg"))
cols, rows = 3, 2                       # 6 на лист
cw, ch = 640, 480                       # размер ячейки
pad, top = 8, 26
sheet_i, cells = 0, []


def flush(cells, idx):
    W = cols * cw + (cols + 1) * pad
    H = rows * (ch + top) + (rows + 1) * pad
    sheet = np.full((H, W, 3), 30, np.uint8)
    for j, (img, label) in enumerate(cells):
        r, c = divmod(j, cols)
        x = pad + c * (cw + pad)
        y = pad + r * (ch + top) + top
        sheet[y:y + ch, x:x + cw] = cv2.resize(img, (cw, ch))
        cv2.putText(sheet, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    p = out / f"contact_{idx:02d}.jpg"
    cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{p}  ({len(cells)} шт.)")


for f in files:
    name = f.name.replace("_qa.jpg", "")
    key = next((k for k in pct if Path(k).stem == name), None)
    lab = f"{name}  talc={pct.get(key, '?')}%"
    data = np.fromfile(str(f), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    cells.append((img, lab))
    if len(cells) == cols * rows:
        flush(cells, sheet_i); sheet_i += 1; cells = []
if cells:
    flush(cells, sheet_i)
print("Готово:", out)
