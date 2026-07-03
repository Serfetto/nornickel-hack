# -*- coding: utf-8 -*-
"""
Сегментация талька по внешнему виду (переиспользуемая версия из Этапа 1/6).

Тальк = тёмная РАССЕЯННАЯ (зернистая) нерудная фаза. Двойной Otsu
(сульфид/не-сульфид, затем тёмное) + текстурный фильтр (локальное СКО),
чтобы отсечь гладкую матрицу и дефекты. Синяя линия не требуется (опц.).
"""
import cv2
import numpy as np


def local_std(gray, ksize=9):
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (ksize, ksize))
    sqmean = cv2.boxFilter(g * g, -1, (ksize, ksize))
    return np.sqrt(np.clip(sqmean - mean * mean, 0, None))


def segment_talc(bgr, blue=None, sulfide=None, magnetite=None, min_frac=0.003,
                 tex_rel=0.8, max_ore_density=0.18, dens_win=61):
    """Бинарная маска талька (255=тальк). Возвращает (mask, frac).

    ВАЖНО: тальк и ТОНКОЕ СРАСТАНИЕ оба тёмные+зернистые. Отличие — тальк
    находится в НЕрудных зонах, а тёмное замещение — рядом с рудой (сульфид
    ∪ магнетит). Поэтому отсекаем кандидаты в зонах с высокой локальной
    плотностью РУДЫ (сульфид+магнетит) — это замещение/тонкие срастания."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    valid = np.ones((h, w), bool)
    if blue is not None:                                  # погасить линию разметки
        line = cv2.dilate(blue, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        valid = line == 0

    t1, _ = cv2.threshold(gray[valid], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nonsulf = valid & (gray < t1)                         # не-сульфид
    vals = gray[nonsulf]
    if vals.size < 100:
        return np.zeros((h, w), np.uint8), 0.0
    t2, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = nonsulf & (gray < t2)                          # тёмное среди не-сульфида

    tex = local_std(gray, 9)                              # зернистость
    tex_thr = float(np.median(tex[dark])) if dark.any() else 0.0
    talc = (dark & (tex >= tex_rel * tex_thr)).astype(np.uint8) * 255

    # отсечь замещение/тонкие срастания: высокая локальная плотность РУДЫ рядом
    ore = None
    if sulfide is not None:
        ore = (sulfide > 0)
    if magnetite is not None:
        ore = (magnetite > 0) if ore is None else (ore | (magnetite > 0))
    if ore is not None:
        win = dens_win | 1
        dens = cv2.boxFilter(ore.astype(np.float32), -1, (win, win))
        talc[dens > max_ore_density] = 0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    talc = cv2.morphologyEx(talc, cv2.MORPH_CLOSE, k)
    talc = cv2.morphologyEx(talc, cv2.MORPH_OPEN, k)

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(talc, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    min_area = min_frac * h * w
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lbl == i] = 255
    return out, float((out > 0).sum()) / (h * w)
