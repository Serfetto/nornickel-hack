# -*- coding: utf-8 -*-
"""
Экспорт результатов (Этап 7): CSV-метрики и PDF-отчёт.
Кириллица в PDF — через системный шрифт Arial (Unicode).
"""
import csv
import tempfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from src.preprocess.preprocess import imwrite_u

_FONT = "AppFont"
for _p in [r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
    if Path(_p).exists():
        pdfmetrics.registerFont(TTFont(_FONT, _p)); break
else:
    _FONT = "Helvetica"

METRIC_LABELS = [
    ("sulfide_pct", "Доля сульфидов, %"),
    ("ordinary_pct", "Обычные срастания, % кадра"),
    ("fine_pct", "Тонкие срастания, % кадра"),
    ("fine_share", "Тонких среди сульфида, %"),
    ("talc_pct", "Тальк, %"),
    ("magnetite_pct", "Магнетит (серая фаза), %"),
]

METRIC_EXPLAIN = {
    "sulfide_pct": "сколько в кадре яркой рудной фазы",
    "ordinary_pct": "зелёная зона на маске",
    "fine_pct": "красная зона на маске",
    "fine_share": "чем больше число, тем сложнее руда",
    "talc_pct": "синяя зона; учитывается только для оталькованной руды",
    "magnetite_pct": "серая фаза; вспомогательная оценка",
}


def confidence_level(prob):
    """Человеческая градация уверенности по вероятности top-1 класса."""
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


def _top_prob(probs):
    return max(probs.values()) if probs else 0.0


def _prob_rows(probs):
    return [["Сорт", "Вероятность", "Оценка уверенности"]] + [
        [k, f"{float(v) * 100:.1f}%", confidence_level(v)]
        for k, v in sorted(probs.items(), key=lambda x: -x[1])
    ]


def write_csv(results, path):
    """results — список Result. Пишет одну строку на снимок."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        prob_cols = ["P(рядовая)", "P(труднообогатимая)", "P(оталькованная)"]
        w.writerow(["Снимок", "Сорт", "Уверенность модели, %",
                    "Градация уверенности"] + prob_cols +
                   [lbl for _, lbl in METRIC_LABELS])
        for r in results:
            top = _top_prob(r.grade_probs)
            probs = [round(float(r.grade_probs.get(k, 0.0)) * 100, 1)
                     for k in ["рядовая", "труднообогатимая", "оталькованная"]]
            w.writerow([r.name, r.grade, round(top * 100, 1),
                        confidence_level(top)] + probs +
                       [r.metrics[k] for k, _ in METRIC_LABELS])


def _panorama_conclusion(result, name):
    b = result["breakdown"]; m = result["metrics"]
    conf = confidence_note(_top_prob(result.get("probs", {})))
    return (f"Панорама «{name}». Главный вывод: преобладающий сорт — "
            f"{result['dominant']}. Уверенность модели: {conf} "
            f"Порегионный состав рудной части: "
            + ", ".join(f"{k} {v}%" for k, v in b.items())
            + f". Сульфиды занимают {m['sulfide_pct']}% всей панорамы; "
            f"найдено рудных тайлов: {m['ore_tiles']}. "
            f"Анализ занял {result['seconds']} с.")


def save_panorama_report(result, name, out_dir):
    """Сохраняет по панораме: карту сортов, превью, txt, CSV и PDF."""
    from src.preprocess.preprocess import imwrite_u
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    gm = out_dir / f"{stem}_grademap.jpg"
    imwrite_u(gm, result["grade_map"])
    imwrite_u(out_dir / f"{stem}_preview.jpg", result["preview"])
    cm = None
    if "conf_map" in result:
        cm = out_dir / f"{stem}_confmap.jpg"
        imwrite_u(cm, result["conf_map"])

    concl = _panorama_conclusion(result, name)
    (out_dir / f"{stem}_report.txt").write_text(concl, encoding="utf-8")

    with open(out_dir / f"{stem}_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Панорама", "Преобладающий сорт", "Сульфиды %",
                    "Рудных участков", "Уверенность модели, %",
                    "Градация уверенности", "Время с"])
        top = _top_prob(result.get("probs", {}))
        w.writerow([name, result["dominant"], result["metrics"]["sulfide_pct"],
                    result["metrics"]["ore_tiles"], round(top * 100, 1),
                    confidence_level(top), result["seconds"]])
        w.writerow([])
        w.writerow(["Вероятность сорта", "Значение %", "Оценка"])
        for row in _prob_rows(result.get("probs", {}))[1:]:
            w.writerow(row)
        w.writerow([])
        w.writerow(["Сорт (по регионам)", "Доля %"])
        for k, v in result["breakdown"].items():
            w.writerow([k, v])

    _panorama_pdf(result, name, str(gm), out_dir / f"{stem}_report.pdf",
                  conf_path=str(cm) if cm else None)
    return out_dir / f"{stem}_report.pdf"


def _panorama_pdf(result, name, grademap_path, out_path, conf_path=None):
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName=_FONT, fontSize=15)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName=_FONT, fontSize=12)
    body = ParagraphStyle("body", parent=styles["Normal"], fontName=_FONT,
                          fontSize=10, leading=14)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, topMargin=15 * mm,
                            bottomMargin=15 * mm, leftMargin=15 * mm, rightMargin=15 * mm)
    story = [
        Paragraph(f"Анализ панорамы: {name}", h1),
        Paragraph(f"Преобладающий сорт: <b>{result['dominant'].upper()}</b>", h2),
        Paragraph(_panorama_conclusion(result, name), body),
        Spacer(1, 5 * mm),
    ]
    probs = result.get("probs", {})
    if probs:
        story += [
            Paragraph("Насколько модель уверена", h2),
            Paragraph(confidence_note(_top_prob(probs)), body),
        ]
        pt = Table(_prob_rows(probs), colWidths=[70 * mm, 35 * mm, 55 * mm])
        pt.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), _FONT, 9),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4c72b0")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#eef2f8")]),
        ]))
        story += [pt, Spacer(1, 5 * mm)]
    rows = [["Сорт (по регионам)", "Доля площади руды, %"]] + \
           [[k, str(v)] for k, v in result["breakdown"].items()]
    rows += [["Доля сульфидов, %", str(result["metrics"]["sulfide_pct"])],
             ["Рудных участков", str(result["metrics"]["ore_tiles"])],
             ["Время анализа, с", str(result["seconds"])]]
    tbl = Table(rows, colWidths=[95 * mm, 45 * mm])
    tbl.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), _FONT, 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4c72b0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f8")]),
    ]))
    story += [tbl, Spacer(1, 5 * mm),
              Paragraph("Карта сортов по регионам ("
                        '<font color="#00c800">■</font> рядовая, '
                        '<font color="#dc0000">■</font> труднообогатимая, '
                        '<font color="#0000dc">■</font> оталькованная):', body),
              Image(grademap_path, width=175 * mm,
                    height=175 * mm * result["grade_map"].shape[0] / result["grade_map"].shape[1])]
    if conf_path:
        cm = result["conf_map"]
        story += [Spacer(1, 5 * mm),
                  Paragraph("Карта уверенности по тайлам "
                            '(<font color="#0000dc">■</font> низкая · '
                            '<font color="#f0c000">■</font> средняя · '
                            '<font color="#dc0000">■</font> высокая):', body),
                  Image(conf_path, width=175 * mm,
                        height=175 * mm * cm.shape[0] / cm.shape[1])]
    doc.build(story)
    return out_path


def build_pdf(result, out_path, meta=None):
    """PDF-отчёт по одному снимку: сорт, заключение, метрики, изображения.
    meta — необязательный dict метаданных (масштаб, месторождение, условия)."""
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName=_FONT, fontSize=15)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName=_FONT, fontSize=12)
    body = ParagraphStyle("body", parent=styles["Normal"], fontName=_FONT, fontSize=10,
                          leading=14)

    tmp = Path(tempfile.mkdtemp())
    def save(img, n):
        p = tmp / n; imwrite_u(p, img); return str(p)
    p_proc = save(result.proc, "proc.jpg")
    p_ov = save(result.overlay, "ov.jpg")
    p_hm = save(result.heatmap, "hm.jpg")

    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                            topMargin=15 * mm, bottomMargin=15 * mm,
                            leftMargin=15 * mm, rightMargin=15 * mm)
    story = [
        Paragraph(f"Анализ шлифа: {result.name}", h1),
        Paragraph(f"Сорт руды: <b>{result.grade.upper()}</b>", h2),
        Paragraph(f"Уверенность модели: <b>{confidence_note(_top_prob(result.grade_probs))}</b>",
                  body),
        Paragraph(result.conclusion, body),
    ]
    if meta:
        line = " · ".join(f"{k}: {v}" for k, v in meta.items() if v and v != "—")
        if line:
            story.append(Paragraph(f"<i>Метаданные — {line}</i>", body))
    story.append(Spacer(1, 6 * mm))

    prob_tbl = Table(_prob_rows(result.grade_probs),
                     colWidths=[70 * mm, 35 * mm, 55 * mm])
    prob_tbl.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), _FONT, 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4c72b0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#eef2f8")]),
    ]))
    story += [Paragraph("Насколько модель уверена", h2), prob_tbl,
              Paragraph("Шкала: высокая >=75%, средняя 55-75%, низкая &lt;55%.",
                        body),
              Spacer(1, 6 * mm)]

    rows = [["Метрика", "Значение", "Что это значит"]] + \
           [[lbl, str(result.metrics[k]), METRIC_EXPLAIN.get(k, "")]
            for k, lbl in METRIC_LABELS]
    tbl = Table(rows, colWidths=[60 * mm, 25 * mm, 80 * mm])
    tbl.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), _FONT, 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4c72b0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f8")]),
    ]))
    story += [tbl, Spacer(1, 6 * mm)]

    iw = 88 * mm
    def fig(path, cap):
        return [Image(path, width=iw, height=iw * 0.75),
                Paragraph(cap, ParagraphStyle("cap", parent=body, fontSize=8))]
    grid = Table([[fig(p_proc, "Исходное (после предобработки)"),
                   fig(p_ov, "Маска участков: зелёный=рядовые срастания, "
                             "красный=труднообогатимые срастания, синий=тальк")],
                  [fig(p_hm, "Градация CNN: красный=высокая, "
                             "жёлтый/зелёный=средняя, синий=низкая"), [Paragraph("", body)]]],
                 colWidths=[iw + 4 * mm, iw + 4 * mm])
    story.append(grid)
    doc.build(story)
    return out_path
