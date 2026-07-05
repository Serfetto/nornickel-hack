# -*- coding: utf-8 -*-
"""
Датасет тайлов для классификатора срастаний (обычные vs тонкие).

Читает манифест из Этапа 4, отдаёт тайл + метку. Аугментации нацелены на
робастность к освещению/масштабу (ТЗ), но НЕ размывают текстуру — она и
есть сигнал (крупное vs игольчатое).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

LABELS = {"ordinary": 0, "refractory": 1, "talcose": 2, "background": 3}
CLASS_NAMES = ["ordinary", "refractory", "talcose"]  # база 3 сорта; background — 4-й
                                                     # класс подключается через --classes
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(train: bool, size: int = 224):
    ops = [v2.ToImage()]
    if train:
        ops += [
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomChoice([v2.RandomRotation((0, 0)),
                             v2.RandomRotation((90, 90)),
                             v2.RandomRotation((180, 180)),
                             v2.RandomRotation((270, 270))]),
            v2.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1),
                                 antialias=True),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
        ]
        tail = [v2.RandomErasing(p=0.25, scale=(0.02, 0.1))]  # регуляризация
    else:
        ops += [v2.CenterCrop(size) if size else v2.Identity()]
        tail = []
    ops += [v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    ops += tail                                            # RandomErasing после нормализации
    return v2.Compose(ops)


class TileDataset(Dataset):
    def __init__(self, manifest_csv, split, size=224, train=None, classes=None):
        # classes=None -> все 3 сорта; список -> оставляем и ремапим только их
        # (для 2-классовой оси срастаний: ["ordinary", "refractory"]).
        self.classes = list(classes) if classes else CLASS_NAMES
        self.label_map = {c: i for i, c in enumerate(self.classes)}
        df = pd.read_csv(manifest_csv)
        df = df[(df["split"] == split) & (df["label"].isin(self.classes))]
        self.df = df.reset_index(drop=True)
        self.root = Path(manifest_csv).resolve().parent   # для относительных путей тайлов
        self.tf = build_transforms(train if train is not None else split == "train",
                                   size)

    def __len__(self):
        return len(self.df)

    def _resolve(self, tile):
        tile = str(tile).replace("\\", "/")
        if os.path.isabs(tile) and os.path.exists(tile):
            return tile
        return str(self.root / tile)                       # относительно манифеста

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self._resolve(r["tile"])).convert("RGB")
        x = self.tf(img)
        y = self.label_map[r["label"]]
        return x, y, r["src"]                         # src — для image-level метрики
