# -*- coding: utf-8 -*-
"""
End-to-end пайплайн анализа шлифа (Этап 7, интеграция 3-классового CNN).

Сорт руды определяет ОБУЧЕННЫЙ 3-классовый CNN (ordinary/refractory/talcose)
агрегацией тайлов -> argmax. CV-сегментация даёт маску-визуализацию:
  🟩 обычные срастания, 🟥 тонкие срастания (сульфид, по CNN-текстуре),
  🟦 тальк — ОБЛАСТИ с локальной плотностью талька >=10% (по уточнению
  организатора: сегментируем зоны, а не отдельные точки).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from src.preprocess.preprocess import preprocess
from src.preprocess.tiling import iter_tiles, Stitcher
from src.sulfide.segment import segment_sulfide
from src.magnetite.segment import segment_magnetite
from src.talc.segment import segment_talc
from src.talc.unet import load_talc_unet, predict_talc_mask
from src.intergrowth.dataset import IMAGENET_MEAN, IMAGENET_STD, CLASS_NAMES
from src.visual import add_confidence_legend

TILE, OVERLAP, INP = 256, 128, 224   # больше перекрытие -> плавнее карта тайлов
GATE = 0.12                       # тайл информативен: доля сульфида/талька
TALC_WIN, TALC_THR = 129, 0.10    # регион талька: >=10% в окне
TALC_UNET_THR = 0.5               # порог бинаризации вероятности U-Net талька
COL_ORD = (0, 200, 0)             # обычные — зелёный
COL_FINE = (0, 0, 220)            # тонкие — красный
COL_TALC = (220, 0, 0)            # тальк — синий
GRADE_RU = {"ordinary": "рядовая", "refractory": "труднообогатимая",
            "talcose": "оталькованная", "background": "фон/матрица"}


@dataclass
class Result:
    name: str
    grade: str
    grade_probs: dict
    metrics: dict
    conclusion: str
    overlay: np.ndarray = field(repr=False)
    heatmap: np.ndarray = field(repr=False)
    proc: np.ndarray = field(repr=False)


def make_model(dropout=0.3, num_classes=3):
    import torch.nn as nn
    from torchvision.models import efficientnet_b0
    m = efficientnet_b0(weights=None)
    m.classifier[0].p = dropout
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    classes = ck.get("classes", CLASS_NAMES)
    m = make_model(num_classes=len(classes))
    m.load_state_dict(ck["model"]); m.to(device).eval()
    m._device = device; m._classes = classes
    return m


def load_talc_model(path, device=None):
    """Загружает обученную сегментационную U-Net талька (talc_unet.pt).
    Возвращает None, если файла нет — тогда пайплайн падает на CV-детектор."""
    from pathlib import Path
    if not path or not Path(path).exists():
        return None
    return load_talc_unet(path, device=device)


@torch.no_grad()
def _infer(model, proc, sulf, talc):
    """Возвращает (вектор средних вероятностей сорта, карта p тонкого по сульфиду)."""
    h, w = proc.shape[:2]
    dev = model._device
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    st = Stitcher(h, w, 1, TILE, OVERLAP)                 # карта «тонкости» сульфида
    cls = model._classes
    i_ord, i_ref = cls.index("ordinary"), cls.index("refractory")
    grade_acc = np.zeros(len(cls), np.float64); n_gate = 0
    batch, coords = [], []

    def flush():
        nonlocal n_gate
        if not batch:
            return
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().to(dev)
        x = (x / 255.0 - mean) / std
        p = torch.softmax(model(x), 1).cpu().numpy()      # (B, C)
        for (xx, yy, gated), pv in zip(coords, p):
            if gated:
                grade_acc[:] += pv; n_gate += 1
            fr = pv[i_ref] / max(1e-6, pv[i_ord] + pv[i_ref])   # тонкость сульфида
            st.add(np.full((TILE, TILE), fr, np.float32), xx, yy)
        batch.clear(); coords.clear()

    for t, x, y in iter_tiles(proc, TILE, OVERLAP):
        if t.shape[:2] != (TILE, TILE):
            continue
        sf = float((sulf[y:y + TILE, x:x + TILE] > 0).mean())
        tf = float((talc[y:y + TILE, x:x + TILE] > 0).mean())
        batch.append(cv2.cvtColor(cv2.resize(t, (INP, INP)), cv2.COLOR_BGR2RGB))
        coords.append((x, y, sf >= GATE or tf >= GATE))
        if len(batch) >= 64:
            flush()
    flush()
    grade_vec = grade_acc / n_gate if n_gate else np.ones(len(cls)) / len(cls)
    return grade_vec, st.result()[..., 0]


def talc_regions(talc, win=TALC_WIN, thr=TALC_THR):
    """Регионы, где локальная доля талька >= thr (области, не точки)."""
    dens = cv2.boxFilter((talc > 0).astype(np.float32), -1, (win | 1, win | 1))
    reg = (dens >= thr).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    reg = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, k)
    reg = cv2.morphologyEx(reg, cv2.MORPH_OPEN, k)
    return reg


def conclusion_text(grade_ru, m, probs):
    conf = int(round(max(probs.values()) * 100))
    if conf >= 75:
        level = "высокая"
    elif conf >= 55:
        level = "средняя"
    else:
        level = "низкая"
    parts = [f"Главный вывод: это {grade_ru} руда. "
             f"Уверенность модели {conf}% ({level})."]
    if grade_ru == "оталькованная":
        parts.append(f"Модель видит признаки оталькования; синие зоны показывают "
                     f"вероятные области талька ({m['talc_pct']}% площади).")
    parts.append(f"Сульфиды занимают {m['sulfide_pct']}% кадра. "
                 f"Среди сульфидов тонких срастаний {m['fine_share']}%, "
                 f"обычных {100 - m['fine_share']}%.")
    if grade_ru == "труднообогатимая":
        parts.append("Практический смысл: такую руду сложнее обогащать, потому что "
                     "сульфиды сильнее раздроблены или замещены.")
    elif grade_ru == "рядовая":
        parts.append("Практический смысл: руда выглядит более простой для обогащения, "
                     "потому что преобладают обычные срастания.")
    return " ".join(parts)


def analyze(bgr, name, model, talc_model=None):
    proc, _ = preprocess(bgr, name=name, do_denoise=False)
    h, w = proc.shape[:2]
    sulf, _ = segment_sulfide(proc)
    mag, _ = segment_magnetite(proc, sulfide=sulf)
    # Источник маски талька: обученная U-Net (надёжна) либо CV-детектор (fallback).
    if talc_model is not None:
        talc, _ = predict_talc_mask(talc_model, proc, thr=TALC_UNET_THR)
    else:
        talc, _ = segment_talc(proc, sulfide=sulf, magnetite=mag)

    grade_vec, fine_map = _infer(model, proc, sulf, talc)
    fine_map = cv2.GaussianBlur(fine_map, (0, 0), TILE / 3.0)  # убрать «квадраты» тайлов
    # для одиночного шлифа сорт — из 3 реальных классов (background = «руды нет»,
    # для целого шлифа не итоговый сорт, а признак; исключаем из выбора).
    pick = grade_vec.copy()
    if "background" in model._classes:
        pick[model._classes.index("background")] = -1.0
    gi = int(pick.argmax())
    grade_key = model._classes[gi]
    grade_ru = GRADE_RU[grade_key]
    probs = {GRADE_RU[c]: round(float(grade_vec[i]), 3)
             for i, c in enumerate(model._classes)}

    talc_reg = talc_regions(talc)                         # тальк как ОБЛАСТИ >=10%
    # U-Net-тальк надёжен -> показываем как есть. CV-детектор ложно красит тёмную
    # матрицу между иглами как «тальк», поэтому для него гейтим по сорту CNN.
    if talc_model is None and grade_key != "talcose":
        talc_reg = np.zeros_like(talc_reg)

    fine = (sulf > 0) & (fine_map >= 0.5)
    ordi = (sulf > 0) & (fine_map < 0.5)
    talc_only = (talc_reg > 0) & (sulf == 0)

    sa = max(1, int((sulf > 0).sum()))
    m = dict(sulfide_pct=round((sulf > 0).mean() * 100, 1),
             ordinary_pct=round(ordi.mean() * 100, 1),
             fine_pct=round(fine.mean() * 100, 1),
             talc_pct=round(talc_only.mean() * 100, 1),
             magnetite_pct=round((mag > 0).mean() * 100, 1),
             fine_share=int(round(fine.sum() / sa * 100)))

    ov = proc.copy()
    for sel, col in [(ordi, COL_ORD), (fine, COL_FINE), (talc_only, COL_TALC)]:
        c = np.zeros_like(proc); c[:] = col
        ov[sel] = (0.5 * ov[sel] + 0.5 * c[sel]).astype(np.uint8)

    hm = cv2.applyColorMap((fine_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.addWeighted(proc, 0.5, hm, 0.5, 0)
    hm[sulf == 0] = proc[sulf == 0]
    hm = add_confidence_legend(hm)

    return Result(name=name, grade=grade_ru, grade_probs=probs, metrics=m,
                  conclusion=conclusion_text(grade_ru, m, probs),
                  overlay=ov, heatmap=hm, proc=proc)
