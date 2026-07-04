# -*- coding: utf-8 -*-
"""Сравнение панорамы БЕЗ и С тальковым гейтом (до/после).
Запуск: python scripts/test_talc_gate.py <панорама> [weights]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import load_model
from src.panorama import analyze_panorama
from src.preprocess.preprocess import imwrite_u

path = sys.argv[1]
weights = sys.argv[2] if len(sys.argv) > 2 else "outputs/models/grade_effb0.pt"
out = Path("outputs/reports"); out.mkdir(parents=True, exist_ok=True)
stem = Path(path).stem
model = load_model(weights)

def run(tg):
    r = analyze_panorama(path, model, talc_gate=tg, log=lambda *a, **k: None)
    return r

print(f"\n### {Path(path).name} ###", flush=True)
for tag, tg in [("БЕЗ гейта", False), ("С гейтом", True)]:
    r = run(tg)
    m = r["metrics"]
    extra = ""
    if tg:
        extra = f"  [гейт +{m.get('talc_gate_tiles',0)} тайлов, talcose {m.get('talc_gate_talcose',0)}]"
    print(f"\n{tag}: сорт={r['dominant']}", flush=True)
    print(f"  разбивка={r['breakdown']}  рудных={m['ore_tiles']}{extra}", flush=True)
    imwrite_u(out / f"{stem}_gate_{int(tg)}.jpg", r["grade_map"])
print(f"\nкарты: {out}/{stem}_gate_0.jpg (без)  и  _gate_1.jpg (с гейтом)", flush=True)
