# -*- coding: utf-8 -*-
"""
Предобработка микрофото шлифов (Этап 2).

Приводит любой вход к единому виду перед сегментацией/тайлингом:
  - чтение с поддержкой кириллических путей;
  - выравнивание неравномерного освещения (division flat-field);
  - CLAHE (локальный контраст);
  - лёгкое шумоподавление;
  - оценка масштаба по увеличению из имени файла (5x/10x/...).

Масштаб: абсолютной калибровки (мкм/пиксель) в данных нет, поэтому
нормируем по УВЕЛИЧЕНИЮ (доминирующий фактор): физический размер пикселя
~ 1/увеличение. Приводим к опорному 10x, чтобы тайлы разных снимков
покрывали сопоставимую физическую площадь. Разницу сенсоров (2272 vs 4160)
добираем аугментацией масштаба при обучении; при наличии шкалы её можно
уточнить через MICRONS_PER_PIXEL_AT_10X.
"""
import re
from pathlib import Path

import cv2
import numpy as np

REF_MAG = 10.0                      # опорное увеличение
MAG_RE = re.compile(r"(\d+)\s*[xх]", re.IGNORECASE)  # 10x / 10х (лат+кир)


def imread_u(path):
    """cv2.imread с поддержкой кириллических путей (Windows)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


def parse_magnification(name: str):
    """Увеличение из имени файла ('... 10x.JPG' -> 10.0). None если нет.
    Игнорируем неправдоподобные (>100) — это ложные срабатывания на числах."""
    for m in MAG_RE.finditer(name):
        v = int(m.group(1))
        if 2 <= v <= 100:
            return float(v)
    return None


def scale_factor(name: str):
    """Коэффициент ресайза к опорному 10x. 20x -> 0.5 (уменьшить),
    5x -> 2.0 (увеличить). Если увеличение неизвестно — 1.0 (без изменений)."""
    mag = parse_magnification(name)
    return REF_MAG / mag if mag else 1.0


def normalize_scale(bgr, name, max_factor=2.0):
    """Ресайз к опорному масштабу по увеличению (с ограничением фактора,
    чтобы не раздувать/схлопывать чрезмерно)."""
    f = scale_factor(name)
    f = float(np.clip(f, 1.0 / max_factor, max_factor))
    if abs(f - 1.0) < 1e-3:
        return bgr, 1.0
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR
    out = cv2.resize(bgr, None, fx=f, fy=f, interpolation=interp)
    return out, f


def flatten_background(bgr, sigma_frac=0.125, work=512):
    """Выравнивание освещения делением на оценку фона (крупное размытие).
    Оценку фона считаем на уменьшенной копии — быстро для гигапикселей."""
    h, w = bgr.shape[:2]
    scale = min(1.0, work / max(h, w))
    small = cv2.resize(bgr, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    sigma = max(3.0, sigma_frac * max(small.shape[:2]))
    bg_small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), sigma)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    mean = float(bg.mean())
    flat = bgr.astype(np.float32) / (bg + 1e-3) * mean
    return np.clip(flat, 0, 255).astype(np.uint8)


def apply_clahe(bgr, clip=2.0, grid=8):
    """CLAHE по L-каналу LAB (контраст без искажения цвета)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def denoise(bgr, d=5, sigma=40):
    """Лёгкое сглаживание с сохранением границ (билатеральный фильтр)."""
    return cv2.bilateralFilter(bgr, d, sigma, sigma)


def preprocess(bgr, name="", do_scale=True, do_flatten=True,
               do_clahe=True, do_denoise=True):
    """Полный конвейер предобработки одного изображения (или тайла)."""
    f = 1.0
    if do_scale:
        bgr, f = normalize_scale(bgr, name)
    if do_flatten:
        bgr = flatten_background(bgr)
    if do_denoise:
        bgr = denoise(bgr)
    if do_clahe:
        bgr = apply_clahe(bgr)
    return bgr, f
