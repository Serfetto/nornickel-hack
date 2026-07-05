# -*- coding: utf-8 -*-
"""Small drawing helpers for report/UI images."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    for p in [r"C:\Windows\Fonts\arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_zoned_map(prev_bgr, gprob, classes, colors, names_ru, breakdown,
                     tile_px, draw_fill=True, draw_contours=True, smooth=True):
    """Карта сортов из накопленных вероятностей тайлов.

    smooth=True  — сглаженное поле вероятностей -> плавные зоны + контуры;
    smooth=False — ЖЁСТКИЕ КВАДРАТЫ по тайлам (argmax без сглаживания), без
                   контуров. В обоих режимах рисуются подписи «сорт %».

    prev_bgr : превью-подложка (BGR)
    gprob    : (H, W, C) накопленные softmax-векторы тайлов в превью-разрешении
    classes  : список сортов (ключи), colors/names_ru/breakdown — по этим ключам
    tile_px  : размер тайла в пикселях ПРЕВЬЮ (масштаб сглаживания/морфологии)
    Возвращает (overlay_bgr, label_map, conf_map, mask).
    """
    ph, pw = prev_bgr.shape[:2]
    occ = gprob.sum(2) > 1e-6
    if smooth:
        sigma = max(1.0, tile_px * 0.6)
        gp = cv2.GaussianBlur(gprob.astype(np.float32), (0, 0), sigma)
        occ_s = cv2.GaussianBlur(occ.astype(np.float32), (0, 0), sigma)
        denom = occ_s[..., None]
        mask = occ_s > 0.15                               # область руды после сглаживания
    else:
        gp = gprob.astype(np.float32)                     # квадраты: без сглаживания
        denom = gprob.sum(2, keepdims=True)
        mask = occ
    gp = gp / np.maximum(denom, 1e-6)                     # нормировка по покрытию
    lab = gp.argmax(2).astype(np.int32)
    conf = gp.max(2)

    out = prev_bgr.copy()
    if draw_fill:
        grade_rgb = np.zeros_like(prev_bgr)
        for i, c in enumerate(classes):
            grade_rgb[lab == i] = colors[c]
        a = np.zeros((ph, pw), np.float32)
        a[mask] = np.clip((conf[mask] - 0.34) / 0.66, 0, 1) * 0.4 + 0.2  # 0.2..0.6
        out = (prev_bgr * (1 - a[..., None]) + grade_rgb * a[..., None]).astype(np.uint8)

    anchors = []                                          # для подписей — центроид зоны/класс
    ksz = max(3, int(tile_px) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    min_area = float(tile_px) ** 2                        # выкинуть одиночные тайлы-шум
    for i, c in enumerate(classes):
        reg = ((lab == i) & mask).astype(np.uint8) * 255
        if smooth:                                        # сглаживаем контур зоны
            reg = cv2.morphologyEx(reg, cv2.MORPH_OPEN, k)
            reg = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, k)
        cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = [ct for ct in cnts if cv2.contourArea(ct) >= min_area]
        if smooth and draw_contours:
            cv2.drawContours(out, big, -1, colors[c], 2)
        if big:
            ct = max(big, key=cv2.contourArea)
            M = cv2.moments(ct)
            if M["m00"] > 0:
                anchors.append((int(M["m10"] / M["m00"]),
                                int(M["m01"] / M["m00"]), c))

    if anchors:                                           # подписи (кириллица через PIL)
        img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        font = _font(max(12, ph // 45))
        for cx, cy, c in anchors:
            pct = breakdown.get(names_ru[c])
            txt = f"{names_ru[c]}" + (f" {pct}%" if pct is not None else "")
            bb = d.textbbox((0, 0), txt, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            x, y = int(cx - tw / 2), int(cy - th / 2)
            d.rectangle([x - 4, y - 3, x + tw + 4, y + th + 4], fill=(0, 0, 0))
            d.text((x, y), txt, fill=(255, 255, 255), font=font)
        out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    return out, lab, conf, mask


def add_confidence_legend(bgr, x_pad=8):
    """Draw a simple vertical confidence scale on the right side of a BGR image.

    The image itself uses OpenCV JET colors: blue means low probability,
    green/yellow means medium probability, red means high probability.
    """
    out = bgr.copy()
    h, w = out.shape[:2]
    if h < 80 or w < 120:
        return out

    panel_w = min(92, max(70, w // 5))
    x0 = w - panel_w

    # Dark translucent panel so text is readable on any microscope background.
    panel = out[:, x0:].copy()
    dark = np.zeros_like(panel)
    out[:, x0:] = cv2.addWeighted(panel, 0.35, dark, 0.65, 0)

    img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font = _font(max(10, min(13, h // 20)))
    small = _font(max(9, min(11, h // 24)))

    bar_x = x0 + x_pad
    bar_w = max(12, min(18, panel_w // 4))
    y0, y1 = 18, h - 18
    bar_h = max(1, y1 - y0)

    for yy in range(y0, y1):
        value = int(round(255 * (1 - (yy - y0) / max(1, bar_h - 1))))
        color = cv2.applyColorMap(np.array([[value]], np.uint8), cv2.COLORMAP_JET)[0, 0]
        rgb = (int(color[2]), int(color[1]), int(color[0]))
        draw.line([(bar_x, yy), (bar_x + bar_w, yy)], fill=rgb)

    draw.rectangle([bar_x, y0, bar_x + bar_w, y1], outline=(255, 255, 255), width=1)
    tx = bar_x + bar_w + 5
    labels = [
        (y0 - 2, "100%", "выс"),
        ((y0 + y1) // 2 - 8, "50%", "сред"),
        (y1 - 18, "0%", "низ"),
    ]
    for y, pct, word in labels:
        draw.text((tx, y), pct, fill=(255, 255, 255), font=font)
        draw.text((tx, y + 13), word, fill=(230, 230, 230), font=small)

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
