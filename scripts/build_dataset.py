# -*- coding: utf-8 -*-
"""
Этап 4: датасет тайлов для патчевого CNN (обычные vs тонкие срастания).

Шаги:
  1) Дедупликация по содержимому (md5) и снятие КОНФЛИКТОВ меток
     (один и тот же файл в ordinary И refractory -> выкинуть).
     Класс talcose для типа срастаний не используется (отдельная ось).
  2) Группировка без утечки: по образцу (префикс 25xxxxx) + по md5 ->
     связные группы; все поля одного образца идут в ОДИН сплит.
  3) Сплит train/val по группам (стратификация по классу).
  4) Нарезка тайлов из ПРЕДОБРАБОТАННЫХ снимков; берём только тайлы с
     достаточной долей СУЛЬФИДА (тип срастания — свойство сульфида).

Запуск:
  python scripts/build_dataset.py --config configs/dataset.yaml \
      --tile 256 --overlap 64 --sulf-min 0.12 --max-tiles 30 --val-frac 0.2
"""
import argparse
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
from src.magnetite.segment import segment_magnetite
from src.talc.segment import segment_talc

# 3 сорта руды
GRADES = ["ordinary", "refractory", "talcose"]


def sample_key(name):
    """Ключ образца: префикс 25xxxxx (поля одного аншлифа), иначе имя-файла."""
    stem = Path(name).stem
    m = re.match(r"^(\d{6,7})", stem)
    return f"S{m.group(1)}" if m else f"F{stem}"


class UF:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def resolve_grade(classes):
    """Сорт по набору папок для одного файла (по правилу ТЗ):
    тальк ПЕРЕБИВАЕТ -> talcose; ordinary+refractory без талька -> конфликт."""
    if "talcose" in classes:
        return "talcose"                               # тальк перебивает всё
    if classes == {"ordinary"}:
        return "ordinary"
    if classes == {"refractory"}:
        return "refractory"
    return None                                        # ordinary+refractory -> конфликт


def dedup_and_resolve(df):
    """Чистые непротиворечивые представители 3 сортов
    (ordinary/refractory/talcose)."""
    kept, dropped_conflict, dups_collapsed = [], 0, 0
    for md5, g in df.groupby("md5"):
        classes = set(g["cls"])
        label = resolve_grade(classes)
        if label is None:
            dropped_conflict += 1
            continue
        rep = g[g["cls"] == label].iloc[0]
        if len(g) > 1:
            dups_collapsed += 1
        kept.append(dict(path=rep["path"], name=rep["name"], label=label))
    print(f"  дедуп: групп-дублей схлопнуто {dups_collapsed}, "
          f"конфликтов ordinary/refractory выкинуто {dropped_conflict}")
    return kept


def make_groups(items):
    """Связные группы без утечки: union по образцу и (уже) по md5-представителю."""
    uf = UF()
    for it in items:
        gk = sample_key(it["name"])
        it["gkey"] = gk
        uf.union(it["path"], gk)                       # связать снимок с его образцом
    groups = defaultdict(list)
    for it in items:
        groups[uf.find(it["path"])].append(it)
    return list(groups.values())


def split_groups(groups, val_frac, seed=42):
    """Сплит групп по классам (стратификация по доминирующему классу группы)."""
    rng = random.Random(seed)
    by_cls = defaultdict(list)
    for grp in groups:
        labels = [it["label"] for it in grp]
        dom = max(set(labels), key=labels.count)
        by_cls[dom].append(grp)
    train, val = [], []
    for cls, grps in by_cls.items():
        rng.shuffle(grps)
        n_val = max(1, int(round(len(grps) * val_frac)))
        val += grps[:n_val]; train += grps[n_val:]
    return train, val


def emit_tiles(groups, split, out_dir, tile, overlap, sulf_min, max_tiles, rows):
    """Нарезка тайлов -> файлы + строки манифеста.
    Для ordinary/refractory берём сульфид-насыщенные тайлы (тип срастания —
    свойство сульфида). Для talcose ДОПОЛНИТЕЛЬНО берём тайлы с тальком,
    иначе модель не увидит признак оталькованности."""
    rng = random.Random(1)
    for grp in groups:
        for it in grp:
            img = imread_u(it["path"])
            if img is None:
                continue
            proc, _ = preprocess(img, name=it["name"], do_denoise=False)
            sulf, _ = segment_sulfide(proc)
            talc = None
            if it["label"] == "talcose":
                mag, _ = segment_magnetite(proc, sulfide=sulf)
                talc, _ = segment_talc(proc, sulfide=sulf, magnetite=mag)
            cand = []
            for t, x, y in iter_tiles(proc, tile=tile, overlap=overlap):
                if t.shape[:2] != (tile, tile):
                    continue
                sf = float((sulf[y:y + tile, x:x + tile] > 0).mean())
                tf = float((talc[y:y + tile, x:x + tile] > 0).mean()) if talc is not None else 0.0
                if sf >= sulf_min or tf >= sulf_min:
                    cand.append((round(max(sf, tf), 3), x, y, t))
            rng.shuffle(cand)
            cand = cand[:max_tiles]
            dst = out_dir / split / it["label"]
            dst.mkdir(parents=True, exist_ok=True)
            for frac, x, y, t in cand:
                fn = f"{Path(it['name']).stem}_{x}_{y}.jpg"
                imwrite_u(dst / fn, t)
                rows.append(dict(split=split, label=it["label"],
                                 tile=str(dst / fn), src=it["name"],
                                 gkey=it["gkey"], x=x, y=y, frac=frac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--sulf-min", type=float, default=0.12)
    ap.add_argument("--max-tiles", type=int, default=30)
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(cfg["outputs"]) / "patches3"        # 3-классовый датасет отдельно
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(cfg["outputs"]) / "eda" / "images_index.csv")

    print("1) Дедуп и снятие конфликтов:")
    items = dedup_and_resolve(df)
    counts = {c: sum(i["label"] == c for i in items) for c in GRADES}
    print(f"   чистых снимков: {len(items)}  {counts}")

    print("2) Группы без утечки:")
    groups = make_groups(items)
    print(f"   групп (образцов): {len(groups)}")

    print("3) Сплит train/val по группам:")
    train, val = split_groups(groups, args.val_frac)
    def cnt(gs):
        c = defaultdict(int)
        for g in gs:
            for it in g: c[it["label"]] += 1
        return dict(c)
    print(f"   train: {len(train)} групп {cnt(train)}")
    print(f"   val:   {len(val)} групп {cnt(val)}")

    print("4) Нарезка тайлов (это займёт пару минут)...")
    rows = []
    emit_tiles(train, "train", out_dir, args.tile, args.overlap,
               args.sulf_min, args.max_tiles, rows)
    emit_tiles(val, "val", out_dir, args.tile, args.overlap,
               args.sulf_min, args.max_tiles, rows)

    man = pd.DataFrame(rows)
    man.to_csv(out_dir / "manifest.csv", index=False, encoding="utf-8-sig")
    print("\n=========== ИТОГ ДАТАСЕТА ===========")
    print(man.groupby(["split", "label"]).size().to_string())
    print(f"\nВсего тайлов: {len(man)}")
    print(f"Манифест: {out_dir / 'manifest.csv'}")
    print(f"Тайлы: {out_dir}")

    # проверка отсутствия утечки групп между train/val
    tr_g = {it["gkey"] for g in train for it in g}
    va_g = {it["gkey"] for g in val for it in g}
    leak = tr_g & va_g
    print(f"Пересечение групп train/val: {len(leak)} "
          f"({'OK, утечки нет' if not leak else 'ВНИМАНИЕ: утечка!'})")


if __name__ == "__main__":
    main()
