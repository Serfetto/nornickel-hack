# -*- coding: utf-8 -*-
"""
Сегментация магнетита — СЕРОЙ фазы (Этап 6, по docx-постановке).

Магнетит = средний тир яркости между ярким сульфидом и тёмной матрицей/тальком.
Замещение сульфида магнетитом = признак труднообогатимости. Здесь он нужен,
чтобы отделить ТАЛЬК (тёмное в НЕрудных зонах) от тёмного ЗАМЕЩЕНИЯ рядом с
рудой: тальк ищем только вдали от (сульфид ∪ магнетит).
"""
import cv2
import numpy as np


def segment_magnetite(bgr, sulfide=None, min_frac=0.001):
    """Бинарная маска магнетита (255=магнетит, серый тир). Возвращает (mask, frac)."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    t1, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nonsulf = gray < t1
    if sulfide is not None:
        nonsulf &= (sulfide == 0)
    vals = gray[nonsulf]
    if vals.size < 100:
        return np.zeros((h, w), np.uint8), 0.0
    t2, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mag = (nonsulf & (gray >= t2) & (gray < t1)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mag = cv2.morphologyEx(mag, cv2.MORPH_OPEN, k)
    mag = cv2.morphologyEx(mag, cv2.MORPH_CLOSE, k)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mag, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    min_area = min_frac * h * w
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lbl == i] = 255
    return out, float((out > 0).sum()) / (h * w)
