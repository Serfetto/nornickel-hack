# -*- coding: utf-8 -*-
"""
Сборка 3-фазовой карты: сульфид / тальк / матрица.

Приоритет: пиксель яркий -> сульфид; из остального тёмное+зернистое -> тальк;
прочее -> матрица. Это прообраз ПСЕВДО-МЕТОК для обучения U-Net.
Метки: 0=матрица, 1=сульфид, 2=тальк.
"""
import cv2
import numpy as np

from src.sulfide.segment import segment_sulfide
from src.magnetite.segment import segment_magnetite
from src.talc.segment import segment_talc

COLORS = {1: (0, 200, 0), 2: (0, 0, 220)}   # BGR: сульфид=зелёный, тальк=красный


def phase_map(bgr):
    """Возвращает (label {0,1,2}, метрики dict)."""
    h, w = bgr.shape[:2]
    sulf, sf = segment_sulfide(bgr)
    mag, _ = segment_magnetite(bgr, sulfide=sulf)
    talc, _ = segment_talc(bgr, sulfide=sulf, magnetite=mag)   # плотность руды отсекает замещение

    label = np.zeros((h, w), np.uint8)
    label[talc > 0] = 2                      # тальк
    label[sulf > 0] = 1                      # сульфид перекрывает тальк (яркое главнее)

    area = h * w
    sulf_frac = float((label == 1).sum()) / area
    talc_frac = float((label == 2).sum()) / area
    return label, dict(sulfide_pct=round(sulf_frac * 100, 1),
                       talc_pct=round(talc_frac * 100, 1))


def overlay(bgr, label, alpha=0.45):
    """Полупрозрачная цветная маска поверх снимка."""
    out = bgr.copy()
    for cls, color in COLORS.items():
        sel = label == cls
        if sel.any():
            col = np.zeros_like(bgr); col[:] = color
            out[sel] = (1 - alpha) * out[sel] + alpha * col[sel]
    return out.astype(np.uint8)
