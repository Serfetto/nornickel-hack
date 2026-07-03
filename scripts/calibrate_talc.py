# -*- coding: utf-8 -*-
"""
Калибровка талька (порог правила «оталькованная»).

Прогоняет CV-детектор талька по выборке всех 3 классов, печатает
распределение обнаруженного талька% по классам и подбирает порог,
максимально отделяющий talcose от {ordinary, refractory}.

Запуск: python scripts/calibrate_talc.py --config configs/dataset.yaml --per 40
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, preprocess
from src.sulfide.segment import segment_sulfide
from src.magnetite.segment import segment_magnetite
from src.talc.segment import segment_talc


def talc_pct(bgr, name):
    proc, _ = preprocess(bgr, name=name, do_denoise=False)
    sulf, _ = segment_sulfide(proc)
    mag, _ = segment_magnetite(proc, sulfide=sulf)
    _, tf = segment_talc(proc, sulfide=sulf, magnetite=mag)
    return tf * 100


def f1_at(y_talcose, pct, thr):
    pred = pct >= thr
    tp = int((pred & y_talcose).sum()); fp = int((pred & ~y_talcose).sum())
    fn = int((~pred & y_talcose).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0, p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--per", type=int, default=40, help="снимков на класс")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    df = pd.read_csv(Path(cfg["outputs"]) / "eda" / "images_index.csv")

    rows = []
    for cls in ["ordinary", "refractory", "talcose"]:
        sub = df[df.cls == cls].drop_duplicates("md5").sample(
            min(args.per, (df.cls == cls).sum()), random_state=1)
        for _, r in sub.iterrows():
            img = imread_u(r["path"])
            if img is None:
                continue
            rows.append(dict(cls=cls, name=r["name"], talc=talc_pct(img, r["name"])))
        print(f"  {cls}: обработано {sum(x['cls']==cls for x in rows)}")

    d = pd.DataFrame(rows)
    print("\n=== Распределение обнаруженного талька% по классам ===")
    print(d.groupby("cls")["talc"].describe()[["mean", "50%", "25%", "75%", "max"]]
          .round(1).to_string())

    y = (d.cls == "talcose").values
    pct = d.talc.values
    print("\n=== Подбор порога (talcose vs остальные) ===")
    best = (0, 0.0)
    for thr in np.arange(3, 30.5, 0.5):
        f1, p, r = f1_at(y, pct, thr)
        if f1 > best[1]:
            best = (thr, f1)
    for thr in [10] + [best[0]]:
        f1, p, r = f1_at(y, pct, thr)
        tag = "  <- ТЗ" if thr == 10 else "  <- лучший"
        print(f"  порог={thr:4.1f}%:  F1={f1:.3f}  precision={p:.3f}  recall={r:.3f}{tag}")

    d.to_csv(Path(cfg["outputs"]) / "talc_calibration.csv", index=False,
             encoding="utf-8-sig")
    print(f"\nДетали: {Path(cfg['outputs']) / 'talc_calibration.csv'}")


if __name__ == "__main__":
    main()
