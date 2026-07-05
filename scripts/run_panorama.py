# -*- coding: utf-8 -*-
"""Run streaming panorama analysis.

Example:
  python scripts/run_panorama.py "data/Панорамы/13.jpg" --weights outputs/models/grade_effb0.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import load_model, load_talc_model
from src.panorama import analyze_panorama
from src.report.report import save_panorama_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="path to a panorama image")
    ap.add_argument("--weights", default="outputs/models/grade_effb0.pt",
                    help="grade classifier checkpoint")
    ap.add_argument("--talc-weights", default="outputs/models/talc_unet.pt",
                    help="optional U-Net talc checkpoint")
    ap.add_argument("--out", default="outputs/reports",
                    help="output directory for report files")
    args = ap.parse_args()

    model = load_model(args.weights)
    talc_model = load_talc_model(args.talc_weights)
    print(f"Тальк-гейт: {'U-Net ' + args.talc_weights if talc_model else 'выкл (U-Net не найден)'}",
          flush=True)
    result = analyze_panorama(args.path, model, talc_model=talc_model)

    print("\n=== РЕЗУЛЬТАТ ПАНОРАМЫ ===", flush=True)
    print("Преобладающий сорт:", result["dominant"], flush=True)
    print("Вероятности:", result["probs"], flush=True)
    print("Регионы:", result["breakdown"], flush=True)
    print("Метрики:", result["metrics"], flush=True)
    print("Время, с:", result["seconds"], flush=True)

    out = save_panorama_report(result, Path(args.path).name, args.out)
    print("\nФайлы отчёта:", flush=True)
    for path in out.values():
        print(" ", path, flush=True)


if __name__ == "__main__":
    main()
