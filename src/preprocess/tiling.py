# -*- coding: utf-8 -*-
"""
Тайлинг и сшивка (Этап 2).

- iter_tiles: режет массив на тайлы с перекрытием (для обычных полей).
- PanoramaTiler: потоковое чтение гигапиксельной панорамы плитками через PIL
  crop (не держим весь кадр в cv2). Для сверхбольших (>~300 Мпикс) лучше
  libvips/pyvips — оставлено как опция.
- Stitcher: собирает предсказания тайлов обратно с косинусным сглаживанием
  перекрытий (бесшовная маска).
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def tile_positions(h, w, tile, overlap):
    """Левые-верхние координаты тайлов, с гарантией покрытия правого/нижнего края."""
    step = max(1, tile - overlap)
    xs = list(range(0, max(1, w - overlap), step))
    ys = list(range(0, max(1, h - overlap), step))
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    xs = [min(x, max(0, w - tile)) for x in xs]
    ys = [min(y, max(0, h - tile)) for y in ys]
    return sorted(set(ys)), sorted(set(xs))


def iter_tiles(img, tile=256, overlap=64):
    """Генератор (tile_img, x, y) по массиву изображения."""
    h, w = img.shape[:2]
    ys, xs = tile_positions(h, w, tile, overlap)
    for y in ys:
        for x in xs:
            yield img[y:y + tile, x:x + tile], x, y


class PanoramaTiler:
    """Плитки гигапиксельной панорамы без полной загрузки в cv2."""

    def __init__(self, path, tile=1024, overlap=128):
        self.im = Image.open(str(path))
        self.w, self.h = self.im.size
        self.tile, self.overlap = tile, overlap

    @property
    def megapixels(self):
        return round(self.w * self.h / 1e6, 1)

    def __iter__(self):
        ys, xs = tile_positions(self.h, self.w, self.tile, self.overlap)
        for y in ys:
            for x in xs:
                crop = self.im.crop((x, y, x + self.tile, y + self.tile))
                bgr = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)
                yield bgr, x, y


def _blend_window(tile, overlap):
    """Косинусное окно для мягкой сшивки перекрытий."""
    w = np.ones(tile, np.float32)
    if overlap > 0:
        r = (1 - np.cos(np.linspace(0, np.pi, overlap))) / 2
        w[:overlap] = r
        w[-overlap:] = r[::-1]
    return np.outer(w, w)


class Stitcher:
    """Аккумулирует тайлы (маски/вероятности) в общий холст со сглаживанием."""

    def __init__(self, h, w, channels=1, tile=256, overlap=64):
        self.acc = np.zeros((h, w, channels), np.float32)
        self.wsum = np.zeros((h, w, 1), np.float32)
        self.win = _blend_window(tile, overlap)[..., None]
        self.tile = tile

    def add(self, arr, x, y):
        a = arr.astype(np.float32)
        if a.ndim == 2:
            a = a[..., None]
        th, tw = a.shape[:2]
        win = self.win[:th, :tw]
        self.acc[y:y + th, x:x + tw] += a * win
        self.wsum[y:y + th, x:x + tw] += win

    def result(self):
        return (self.acc / np.maximum(self.wsum, 1e-6))
