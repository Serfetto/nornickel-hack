# -*- coding: utf-8 -*-
"""Создаёт manifest_rel.csv с путями тайлов ОТНОСИТЕЛЬНО папки patches
(для переноса на Linux-сервер, где Windows-пути не работают)."""
import sys
import pandas as pd
from pathlib import Path

patches = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/patches").resolve()
m = pd.read_csv(patches / "manifest.csv")


def rel(p):
    return Path(str(p)).resolve().relative_to(patches).as_posix()


m["tile"] = m["tile"].map(rel)
m.to_csv(patches / "manifest_rel.csv", index=False, encoding="utf-8")
print("manifest_rel.csv:", len(m), "строк; пример:", m["tile"].iloc[0])
