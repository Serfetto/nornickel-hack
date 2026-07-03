# -*- coding: utf-8 -*-
"""
Сегментация сульфидов (Этап 3) — без обучения, по яркости.

Сульфид — самая яркая фаза (жёлто-белый) на фоне тёмной матрицы, поэтому
отделяется порогом Otsu по яркости. Морфология убирает шум и дырки.
Результат: бинарная маска сульфида + доля площади. Служит «разметчиком»
для будущего U-Net (псевдо-метки).
"""
import cv2
import numpy as np


def segment_sulfide(bgr, min_frac=0.0002, tophat_k=15, tophat_thr=22):
    """Бинарная маска сульфида (255=сульфид).

    Гибридный порог, чтобы брать И крупные зёрна, И тонкие иглы:
      1) глобальный Otsu — крупный яркий сульфид;
      2) white top-hat — тонкие яркие иглы на тёмном фоне (их глобальный
         порог теряет), с абсолютным ограничением яркости (не силикат/шум).
    Морфология минимальная (не стираем иглы); мелочь чистим по компонентам.
    Возвращает (mask, frac)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    t, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # top-hat выделяет мелкие светлые структуры (иглы) меньше ядра
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tophat_k, tophat_k))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    needle = (th >= tophat_thr) & (gray >= 0.6 * t)      # ярко = сульфид, не силикат
    mask = (otsu > 0) | needle
    mask = mask.astype(np.uint8) * 255

    # лёгкое закрытие дырок; БЕЗ open, чтобы не стереть иглы
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)

    # чистим мелкие крапинки по площади компонент
    h, w = mask.shape
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    min_area = min_frac * h * w
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lbl == i] = 255

    frac = float((out > 0).sum()) / (h * w)
    return out, frac
