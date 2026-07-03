# -*- coding: utf-8 -*-
"""
Потоковый инференс на панораме (гигапиксели).
Запуск (сервер): ~/venv/bin/python scripts/run_panorama.py <путь> [weights]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import load_model
from src.panorama import analyze_panorama
from src.report.report import save_panorama_report

path = sys.argv[1]
weights = sys.argv[2] if len(sys.argv) > 2 else "outputs/models/grade_effb0.pt"

model = load_model(weights)
r = analyze_panorama(path, model)

print("\n=== РЕЗУЛЬТАТ ПАНОРАМЫ ===", flush=True)
print("Преобладающий сорт:", r["dominant"], flush=True)
print("Вероятности:", r["probs"], flush=True)
print("Разбивка регионов по сортам, %:", r["breakdown"], flush=True)
print("Метрики:", r["metrics"], flush=True)
print("Время анализа:", r["seconds"], "c", flush=True)

pdf = save_panorama_report(r, Path(path).name, "outputs/reports")
print(f"Отчёт: {pdf} (+ .txt, _metrics.csv, _grademap.jpg)", flush=True)
