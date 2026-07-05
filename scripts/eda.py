# -*- coding: utf-8 -*-
"""
EDA по датасету Задачи 3 «Скажи мне, кто твой шлиф».

Собирает по всем изображениям: класс, часть (ч1/ч2), размеры, увеличение
(5x/10x), размер файла, режим; ищет дубликаты по имени и по содержимому;
строит графики баланса классов и распределения увеличений.

Запуск:
    python scripts/eda.py --config configs/dataset.yaml
"""
import argparse
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # огромные панорамы — не ругаться на «бомбу»

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
# Увеличение: "10х"/"10x" (кириллица и латиница), с пробелом или без.
MAG_RE = re.compile(r"(\d+)\s*[xх]", re.IGNORECASE)


def list_images(folder: Path, recursive: bool = False):
    """Файлы-изображения в папке. По умолчанию БЕЗ рекурсии
    (важно: 'Области оталькования' вложена в 'Оталькованные руды')."""
    if not folder.exists():
        print(f"  [!] нет папки: {folder}", file=sys.stderr)
        return
    it = folder.rglob("*") if recursive else folder.iterdir()
    for p in it:
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            yield p


def parse_mag(name: str):
    m = MAG_RE.search(name)
    return int(m.group(1)) if m else None


def part_of(rel: str):
    if "ч1" in rel:
        return "ч1"
    if "ч2" in rel:
        return "ч2"
    return "?"


def md5_of(path: Path, limit_mb: float = 8.0):
    """MD5 содержимого; для файлов крупнее limit_mb пропускаем (панорамы)."""
    if path.stat().st_size > limit_mb * 1024 * 1024:
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_size(path: Path):
    try:
        with Image.open(path) as im:
            return im.width, im.height, im.mode
    except Exception as e:
        print(f"  [!] не читается {path.name}: {e}", file=sys.stderr)
        return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    # NORNICK_DATA (env) переопределяет base из конфига — используется в Docker.
    base = Path(os.environ.get("NORNICK_DATA", cfg["base"]))
    out_dir = Path(cfg["outputs"]) / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cls, folders in cfg["classes"].items():
        for rel in folders:
            folder = base / rel
            n = 0
            for p in list_images(folder, recursive=False):
                w, h, mode = safe_size(p)
                rows.append(dict(
                    cls=cls, part=part_of(rel), folder=rel, name=p.name,
                    path=str(p), width=w, height=h, mode=mode,
                    mag=parse_mag(p.name),
                    size_kb=round(p.stat().st_size / 1024, 1),
                    md5=md5_of(p),
                ))
                n += 1
            print(f"{cls:11s} | {rel}  ->  {n} шт.")

    df = pd.DataFrame(rows)
    csv_path = out_dir / "images_index.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # ---- Сводка ----
    print("\n================= СВОДКА =================")
    print(f"Всего размеченных изображений: {len(df)}")
    print("\nБаланс классов:")
    print(df["cls"].value_counts().to_string())
    print("\nПо частям (ч1/ч2):")
    print(df.groupby(["cls", "part"]).size().to_string())
    print("\nУвеличение (по классам):")
    print(df.groupby(["cls", "mag"]).size().to_string())
    print("\nРазрешения (топ-5):")
    res = (df["width"].astype("Int64").astype(str) + "x"
           + df["height"].astype("Int64").astype(str))
    print(res.value_counts().head(5).to_string())

    # ---- Дубликаты ----
    print("\n================ ДУБЛИКАТЫ ================")
    name_dup = df[df.duplicated("name", keep=False)].sort_values("name")
    print(f"Совпадений по ИМЕНИ файла: {name_dup['name'].nunique()} имён "
          f"({len(name_dup)} файлов)")
    if len(name_dup):
        show = (name_dup.groupby("name")["cls"].apply(lambda s: sorted(set(s)))
                .reset_index())
        cross = show[show["cls"].apply(len) > 1]
        print(f"  из них в РАЗНЫХ классах: {len(cross)}")
        if len(cross):
            print(cross.head(20).to_string(index=False))

    hashed = df.dropna(subset=["md5"])
    hash_dup = hashed[hashed.duplicated("md5", keep=False)]
    print(f"\nСовпадений по СОДЕРЖИМОМУ (md5): {hash_dup['md5'].nunique()} "
          f"групп ({len(hash_dup)} файлов, панорамы пропущены)")
    if len(hash_dup):
        for _, g in hash_dup.groupby("md5"):
            names = g["cls"] + "/" + g["name"]
            print("   =", " | ".join(names.tolist()))
    name_dup.to_csv(out_dir / "dup_by_name.csv", index=False, encoding="utf-8-sig")
    hash_dup.to_csv(out_dir / "dup_by_content.csv", index=False, encoding="utf-8-sig")

    # ---- Панорамы ----
    pano_dir = base / cfg["panoramas"]
    print("\n================ ПАНОРАМЫ ================")
    pano_rows = []
    for p in sorted(list_images(pano_dir)):
        w, h, mode = safe_size(p)
        mp = round(w * h / 1e6, 1) if w else None
        pano_rows.append(dict(name=p.name, width=w, height=h, megapix=mp,
                              size_mb=round(p.stat().st_size / 1024 / 1024, 1)))
        print(f"  {p.name:10s} {w}x{h}  {mp} Мпикс  {pano_rows[-1]['size_mb']} МБ")
    pd.DataFrame(pano_rows).to_csv(out_dir / "panoramas.csv", index=False,
                                   encoding="utf-8-sig")

    # ---- Графики ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        df["cls"].value_counts().plot.bar(ax=ax[0], color="#4c72b0")
        ax[0].set_title("Баланс классов")
        ax[0].tick_params(axis="x", rotation=0)
        df.groupby(["cls", "mag"]).size().unstack().plot.bar(ax=ax[1])
        ax[1].set_title("Увеличение по классам")
        ax[1].tick_params(axis="x", rotation=0)
        fig.tight_layout()
        fig.savefig(out_dir / "summary.png", dpi=120)
        print(f"\nГрафик сохранён: {out_dir / 'summary.png'}")
    except Exception as e:
        print(f"[!] график не построен: {e}", file=sys.stderr)

    print(f"\nИндекс: {csv_path}")


if __name__ == "__main__":
    main()
