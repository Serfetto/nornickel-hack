# -*- coding: utf-8 -*-
"""
Интерфейс анализа шлифов руды (Этап 8, Streamlit).

Две вкладки:
  1) Одиночный снимок — пиксельная сегментация фаз (🟩 обычные / 🟥 тонкие /
     🟦 тальк) + сорт руды + метрики + выгрузка PDF/CSV.
  2) Панорама — потоковый обзор: карта сортов по тайлам 256px. Клик по карте
     разворачивает конкретный тайл 256px: оригинал + маска фаз + сорт CNN.

Запуск:  python -m streamlit run app.py
"""
import hashlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

Image.MAX_IMAGE_PIXELS = None

from src.pipeline import (analyze, load_model, load_talc_model, GRADE_RU,
                          talc_regions, COL_ORD, COL_FINE, COL_TALC)
from src.panorama import analyze_panorama
from src.report.report import build_pdf, write_csv, save_panorama_report, METRIC_LABELS
from src.preprocess.preprocess import apply_clahe, flatten_background
from src.sulfide.segment import segment_sulfide
from src.magnetite.segment import segment_magnetite
from src.talc.segment import segment_talc
from src.intergrowth.dataset import IMAGENET_MEAN, IMAGENET_STD

WEIGHTS_DEFAULT = str(ROOT / "outputs" / "models" / "grade_effb0.pt")
TALC_WEIGHTS_DEFAULT = str(ROOT / "outputs" / "models" / "talc_unet.pt")
TILE, INP = 256, 224
GRADE_COLOR = {"рядовая": "#25a244", "труднообогатимая": "#e5383b",
               "оталькованная": "#2563eb"}
FEEDBACK_DIR = ROOT / "outputs" / "feedback"     # пул экспертной проверки
RU2EN = {v: k for k, v in GRADE_RU.items()}


def tiles_to_geojson(tiles, classes, tile=TILE):
    """Тайлы панорамы -> GeoJSON: полигон-квадрат на тайл + сорт и вероятности
    (доп. пожелание №4, интеграция с ГИС). Координаты — пиксели снимка."""
    feats = []
    for rec in tiles:
        gx, gy = int(rec[0]), int(rec[1]); pv = rec[2:]
        grade = GRADE_RU[classes[int(np.argmax(pv))]]
        x0, y0, x1, y1 = gx, gy, gx + tile, gy + tile
        props = {"grade": grade}
        props.update({f"p_{classes[i]}": round(float(pv[i]), 3)
                      for i in range(len(classes))})
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "Polygon", "coordinates":
                                   [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}})
    return {"type": "FeatureCollection", "features": feats}


def save_feedback(crop_bgr, label_en, src, gx, gy):
    """Сохраняет исправленный экспертом тайл в набор для дообучения."""
    import csv
    import time
    from src.preprocess.preprocess import imwrite_u
    d = FEEDBACK_DIR / label_en
    d.mkdir(parents=True, exist_ok=True)
    tile_path = d / f"{Path(src).stem}_{gx}_{gy}.jpg"
    imwrite_u(tile_path, crop_bgr)
    man = FEEDBACK_DIR / "feedback.csv"
    new = not man.exists()
    with open(man, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["tile", "label", "src", "gx", "gy", "ts"])
        w.writerow([str(tile_path), label_en, src, gx, gy,
                    time.strftime("%Y-%m-%d %H:%M:%S")])
    return tile_path

st.set_page_config(page_title="Анализ шлифов руды", layout="wide",
                   page_icon="🪨")


# ----------------------------------------------------------------------------- utils
@st.cache_resource(show_spinner="Загрузка модели…")
def get_model(path):
    return load_model(path)


@st.cache_resource(show_spinner="Загрузка модели талька…")
def get_talc_model(path):
    return load_talc_model(path)


def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def draw_click_grid(disp, W, H, tile=TILE, min_px=16, alpha=0.28):
    """Наложить сетку тайлов на карту сортов — подсказка «куда можно жать».
    Линии идут по границам 256px-тайлов (в координатах панорамы), прорежаются,
    если ячейка на экране мельче min_px."""
    dh, dw = disp.shape[:2]
    cell_x = tile * dw / W                       # ширина тайла в пикселях дисплея
    cell_y = tile * dh / H
    step = max(1, int(round(min_px / max(1e-6, min(cell_x, cell_y)))))
    grid = disp.copy()
    x = cell_x * step
    while x < dw:
        cv2.line(grid, (int(x), 0), (int(x), dh), (235, 235, 235), 1)
        x += cell_x * step
    y = cell_y * step
    while y < dh:
        cv2.line(grid, (0, int(y)), (dw, int(y)), (235, 235, 235), 1)
        y += cell_y * step
    return cv2.addWeighted(disp, 1 - alpha, grid, alpha, 0)


def grade_badge(grade):
    c = GRADE_COLOR.get(grade, "#666")
    st.markdown(
        f"<div style='display:inline-block;padding:6px 16px;border-radius:8px;"
        f"background:{c};color:#fff;font-size:22px;font-weight:700'>"
        f"{grade.upper()}</div>", unsafe_allow_html=True)


def confidence_level(prob):
    pct = float(prob) * 100
    if pct >= 75:
        return "высокая"
    if pct >= 55:
        return "средняя"
    return "низкая"


def confidence_note(prob):
    level = confidence_level(prob)
    pct = round(float(prob) * 100)
    if level == "высокая":
        return f"{pct}% — высокая: результат можно считать устойчивым."
    if level == "средняя":
        return f"{pct}% — средняя: результат рабочий, но лучше проверить глазами."
    return f"{pct}% — низкая: модель сомневается; нужен экспертный просмотр."


def show_confidence(probs):
    top = max(probs.values()) if probs else 0.0
    st.caption(f"Уверенность: {confidence_note(top)}")


@st.cache_data(show_spinner=False)
def run_panorama(path, key, _model, _talc_model=None):
    return analyze_panorama(path, _model, talc_model=_talc_model,
                            log=lambda *a, **k: None)


def metrics_table(metrics):
    rows = {lbl: metrics[k] for k, lbl in METRIC_LABELS if k in metrics}
    st.dataframe({"Метрика": list(rows), "Значение": list(rows.values())},
                 hide_index=True, use_container_width=True)


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🪨 Анализ шлифов руды")
st.sidebar.caption("Норникель · классификация сортов + сегментация фаз")
weights = st.sidebar.text_input("Веса модели", value=WEIGHTS_DEFAULT)
if not Path(weights).exists():
    st.sidebar.error("Файл весов не найден")
    st.stop()
model = get_model(weights)
st.sidebar.success(f"Модель загружена · {model._device}")
st.sidebar.caption("Классы: " + ", ".join(GRADE_RU[c] for c in model._classes))
talc_model = get_talc_model(TALC_WEIGHTS_DEFAULT)
st.sidebar.caption("Тальк: " + ("U-Net сегментация" if talc_model
                                 else "CV-детектор (U-Net не найден)"))

tab_single, tab_pano = st.tabs(["📷 Одиночный снимок", "🗺️ Панорама"])


# ----------------------------------------------------------------------------- single
with tab_single:
    up = st.file_uploader("Микрофото шлифа", type=["jpg", "jpeg", "png"],
                          key="single_up")
    if up:
        arr = np.frombuffer(up.read(), np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        with st.spinner("Анализ…"):
            res = analyze(bgr, up.name, model, talc_model=talc_model)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.write("**Сорт руды:**")
            grade_badge(res.grade)
            show_confidence(res.grade_probs)
        c2.info(res.conclusion)

        cols = st.columns(3)
        cols[0].image(rgb(res.proc), caption="После предобработки",
                      use_container_width=True)
        cols[1].image(
            rgb(res.overlay),
            caption="Маска участков: 🟩 рядовые срастания · "
                    "🟥 труднообогатимые срастания · 🟦 тальк",
            use_container_width=True)
        cols[2].image(rgb(res.heatmap),
                      caption="Градация CNN: красный=высокая, "
                              "жёлтый/зелёный=средняя, синий=низкая",
                      use_container_width=True)

        st.subheader("Метрики")
        metrics_table(res.metrics)

        st.subheader("Вероятности сортов")
        for k, v in sorted(res.grade_probs.items(), key=lambda x: -x[1]):
            st.write(f"{k} — {v * 100:.1f}% · {confidence_level(v)}")
            st.progress(float(v))

        # --- Метаданные снимка (доп. пожелание №2) ---
        from src.preprocess.preprocess import parse_magnification, scale_factor
        mag = parse_magnification(up.name)
        with st.expander("🏷️ Метаданные снимка", expanded=False):
            mm = st.columns(2)
            mm[0].metric("Увеличение (из имени файла)", f"{mag:.0f}×" if mag else "н/д")
            mm[1].metric("Масштаб к опорному 10×", f"{scale_factor(up.name):.2f}")
            deposit = st.text_input("Тип месторождения / участок", key="meta_dep")
            conditions = st.text_input("Условия съёмки / оператор", key="meta_cond")
        meta = {"Увеличение": (f"{mag:.0f}×" if mag else "—"),
                "Тип месторождения": deposit or "—",
                "Условия съёмки": conditions or "—"}

        tmp = Path(tempfile.mkdtemp())
        pdf = tmp / "report.pdf"; build_pdf(res, pdf, meta=meta)
        csv = tmp / "metrics.csv"; write_csv([res], csv)
        stem = Path(up.name).stem
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Скачать PDF-отчёт", pdf.read_bytes(),
                           file_name=f"{stem}_report.pdf", mime="application/pdf")
        d2.download_button("⬇️ Скачать CSV-метрики", csv.read_bytes(),
                           file_name=f"{stem}_metrics.csv", mime="text/csv")
    else:
        st.caption("Загрузите снимок — получите сорт, маску фаз, метрики и отчёт.")


# ----------------------------------------------------------------------------- panorama
def tile_mask(path, gx, gy, pv, classes):
    """Маска фаз тайла. Нормализуем в КОНТЕКСТЕ плиты (как обзор панорамы),
    сорт и tonкость берём из СОХРАНЁННЫХ вероятностей pv -> результат совпадает
    с цветом тайла на обзорной карте."""
    im = Image.open(path)
    W, H = im.size
    CTX = 2048
    cx0 = int(np.clip(gx + TILE // 2 - CTX // 2, 0, max(0, W - CTX)))
    cy0 = int(np.clip(gy + TILE // 2 - CTX // 2, 0, max(0, H - CTX)))
    cw, ch = min(CTX, W - cx0), min(CTX, H - cy0)
    ctx_bgr = cv2.cvtColor(np.asarray(im.crop((cx0, cy0, cx0 + cw, cy0 + ch))
                                      .convert("RGB")), cv2.COLOR_RGB2BGR)
    proc = apply_clahe(flatten_background(ctx_bgr))
    lx, ly = gx - cx0, gy - cy0
    tile = proc[ly:ly + TILE, lx:lx + TILE]
    raw = ctx_bgr[ly:ly + TILE, lx:lx + TILE]

    sulf, _ = segment_sulfide(tile)
    mag, _ = segment_magnetite(tile, sulfide=sulf)
    talc, _ = segment_talc(tile, sulfide=sulf, magnetite=mag)

    i_ord, i_ref = classes.index("ordinary"), classes.index("refractory")
    fr = pv[i_ref] / max(1e-6, pv[i_ord] + pv[i_ref])       # тонкость из pv
    grade_key = classes[int(np.argmax(pv))]
    talc_reg = talc_regions(talc)
    if grade_key != "talcose":               # тальк рисуем ТОЛЬКО на оталькованных
        talc_reg = np.zeros_like(talc_reg)   # тёмная матрица ≠ тальк (см. Айназ)

    fine = (sulf > 0) & (fr >= 0.5)
    ordi = (sulf > 0) & (fr < 0.5)
    talc_only = (talc_reg > 0) & (sulf == 0)
    ov = tile.copy()
    for sel, col in [(ordi, COL_ORD), (fine, COL_FINE), (talc_only, COL_TALC)]:
        c = np.zeros_like(tile); c[:] = col
        ov[sel] = (0.5 * ov[sel] + 0.5 * c[sel]).astype(np.uint8)
    return raw, ov


def show_tile(path, gx, gy, pv, classes):
    """Разбор тайла по СОХРАНЁННЫМ вероятностям обзора (без пересчёта)."""
    probs = {GRADE_RU[c]: float(pv[i]) for i, c in enumerate(classes)}
    top = max(probs, key=probs.get)
    raw, ov = tile_mask(path, gx, gy, pv, classes)

    st.markdown(f"#### Тайл 256px @ ({gx}, {gy})")
    grade_badge(top)
    show_confidence(probs)
    cols = st.columns([1, 1, 1])
    cols[0].image(rgb(raw), caption="Оригинал тайла", use_container_width=True)
    cols[1].image(
        rgb(ov),
        caption="Маска участков: 🟩 рядовые срастания · "
                "🟥 труднообогатимые срастания · 🟦 тальк",
        use_container_width=True)
    with cols[2]:
        st.write("**Вероятности сортов** (как на карте)")
        for k, v in sorted(probs.items(), key=lambda x: -x[1]):
            st.write(f"{k} — {v * 100:.1f}% · {confidence_level(v)}")
            st.progress(float(v))

    # --- Режим «экспертной проверки» (доп. пожелание №1, active learning) ---
    st.markdown("**🔎 Экспертная проверка** — если сорт неверный, укажите верный "
                "и добавьте тайл в набор для дообучения:")
    fc = st.columns([3, 1])
    opts = [GRADE_RU[c] for c in classes]
    correct = fc[0].radio("Правильный сорт тайла:", opts,
                          index=opts.index(top), horizontal=True,
                          key=f"fb_{gx}_{gy}")
    if fc[1].button("💾 В набор дообучения", key=f"btn_{gx}_{gy}"):
        p = save_feedback(raw, RU2EN[correct], Path(path).name, gx, gy)
        st.success(f"Сохранено: {p.name} → «{correct}»")
    man = FEEDBACK_DIR / "feedback.csv"
    if man.exists():
        import pandas as pd
        st.caption(f"В пуле дообучения: {len(pd.read_csv(man))} тайлов · {FEEDBACK_DIR}")


with tab_pano:
    st.caption("Панорамы большие — для файлов >200 МБ надёжнее указать путь, "
               "а не загружать.")
    cu = st.columns([3, 4])
    up_p = cu[0].file_uploader("Панорама", type=["jpg", "jpeg", "png"],
                               key="pano_up")
    path_in = cu[1].text_input("…или путь к файлу на диске", value="")

    path, key = None, None
    if up_p is not None:
        data = up_p.read()
        key = hashlib.md5(data).hexdigest()
        tmp = Path(tempfile.gettempdir()) / f"pano_{key}.jpg"
        tmp.write_bytes(data)
        path = str(tmp)
    elif path_in.strip():
        p = Path(path_in.strip().strip('"'))
        if p.exists():
            path = str(p)
            key = f"{p}:{p.stat().st_size}"
        else:
            st.error("Файл не найден")

    if path:
        with st.spinner("Потоковый анализ панорамы… (для гигапикселей до ~1 мин)"):
            result = run_panorama(path, key, model, talc_model)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.write("**Преобладающий сорт:**")
            grade_badge(result["dominant"])
            show_confidence(result["probs"])
            st.caption(f"Сульфиды {result['metrics']['sulfide_pct']}% · "
                       f"рудных тайлов {result['metrics']['ore_tiles']} · "
                       f"{result['seconds']} с")
        with c2:
            st.write("**Состав по регионам, % рудной площади**")
            bd = result["breakdown"]
            st.dataframe({"Сорт": list(bd), "Доля, %": list(bd.values())},
                         hide_index=True, use_container_width=True)

        st.subheader("Карта сортов · кликните для разбора тайла")
        st.caption("🟩 рядовая · 🟥 труднообогатимая · 🟦 оталькованная. "
                   "Серое — безрудная матрица (сорт не назначается).")
        gmap = rgb(result["grade_map"])
        ph, pw = gmap.shape[:2]
        DW = 960
        disp = cv2.resize(gmap, (DW, max(1, int(ph * DW / pw))))
        W, H = result["wh"]
        disp = draw_click_grid(disp, W, H)           # сетка тайлов — подсказка клика
        coords = streamlit_image_coordinates(disp, key="panomap")

        if coords:
            X = int(coords["x"] / disp.shape[1] * W)
            Y = int(coords["y"] / disp.shape[0] * H)
            tiles = result["tiles"]; classes = result["classes"]
            hit = None
            if len(tiles):
                m = ((tiles[:, 0] <= X) & (X < tiles[:, 0] + TILE) &
                     (tiles[:, 1] <= Y) & (Y < tiles[:, 1] + TILE))
                idx = np.where(m)[0]
                if len(idx):
                    hit = int(idx[-1])       # при перекрытии плит — последний (как на карте)
            if hit is None:
                st.info(f"Точка ({X}, {Y}) — безрудная матрица, сорт не назначается. "
                        "Кликните по цветному тайлу.")
            else:
                rec = tiles[hit]
                show_tile(path, int(rec[0]), int(rec[1]), rec[2:], classes)

        pdf_path = save_panorama_report(result, Path(path).name,
                                        str(ROOT / "outputs" / "reports"))
        stem = Path(path).stem
        dl = st.columns(2)
        dl[0].download_button("⬇️ PDF-отчёт по панораме",
                              Path(pdf_path).read_bytes(),
                              file_name=Path(pdf_path).name,
                              mime="application/pdf")
        import json
        gj = json.dumps(tiles_to_geojson(result["tiles"], result["classes"]),
                        ensure_ascii=False).encode("utf-8")
        dl[1].download_button("⬇️ Экспорт GeoJSON (ГИС)", gj,
                              file_name=f"{stem}_grades.geojson",
                              mime="application/geo+json")
    else:
        st.caption("Загрузите панораму или укажите путь — получите карту сортов "
                   "с кликабельным разбором по тайлам.")
