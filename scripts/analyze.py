# -*- coding: utf-8 -*-
"""
CLI Этапа 7: анализ снимка(ов) -> маска, метрики, текст, CSV, PDF.

Один снимок:
  python scripts/analyze.py --image "путь/к/шлифу.jpg"
Папка (пакетно):
  python scripts/analyze.py --dir "путь/к/папке" --out outputs/reports
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.preprocess import imread_u, imwrite_u
from src.pipeline import analyze, load_model, load_talc_model
from src.report.report import write_csv, build_pdf

EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="один снимок")
    ap.add_argument("--dir", help="папка со снимками (пакетно)")
    ap.add_argument("--weights", default="outputs/models/grade_effb0.pt")
    ap.add_argument("--talc-weights", default="outputs/models/talc_unet.pt",
                    help="U-Net сегментации талька; если файла нет — CV-детектор")
    ap.add_argument("--out", default="outputs/reports")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.weights)
    print(f"Модель загружена, классы: {getattr(model, '_classes', '?')}")
    talc_model = load_talc_model(args.talc_weights)
    print(f"Тальк: {'U-Net ' + args.talc_weights if talc_model else 'CV-детектор (U-Net не найден)'}")

    if args.image:
        files = [Path(args.image)]
    elif args.dir:
        files = sorted(p for p in Path(args.dir).iterdir()
                       if p.suffix.lower() in EXT)
    else:
        ap.error("нужно --image или --dir")

    results = []
    for f in files:
        img = imread_u(f)
        if img is None:
            print(f"  [!] не читается: {f.name}"); continue
        r = analyze(img, f.name, model, talc_model=talc_model)
        stem = f.stem
        imwrite_u(out / f"{stem}_mask.jpg", r.overlay)
        imwrite_u(out / f"{stem}_heatmap.jpg", r.heatmap)
        build_pdf(r, out / f"{stem}_report.pdf")
        (out / f"{stem}_conclusion.txt").write_text(r.conclusion, encoding="utf-8")
        results.append(r)
        print(f"\n{f.name}  ->  СОРТ: {r.grade.upper()}")
        print(f"  {r.conclusion}")
        print(f"  сульфид={r.metrics['sulfide_pct']}%  тонких_среди_сульфида="
              f"{r.metrics['fine_share']}%  тальк={r.metrics['talc_pct']}%")

    if results:
        write_csv(results, out / "metrics.csv")
        print(f"\nГотово: {len(results)} снимк(ов). Отчёты в {out}")
        print(f"  • *_mask.jpg  • *_heatmap.jpg  • *_report.pdf  • metrics.csv")


if __name__ == "__main__":
    main()
