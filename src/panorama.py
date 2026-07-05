# -*- coding: utf-8 -*-
"""
Потоковый анализ гигапиксельных панорам (решает 3 задачи):
  (а) СТРИМИНГ: читаем панораму плитками (PanoramaTiler), полный кадр не
      держим в памяти -> идут и 573 Мпикс;
  (в) ГЛОБАЛЬНЫЕ ПОРОГИ: яркостные пороги считаем один раз с уменьшенной
      копии панорамы -> сегментация согласована по всему кадру (per-tile
      Otsu делил бы пустую матрицу на «магнетит/тёмное»);
  (б) ПОРЕГИОННЫЙ АНАЛИЗ: каждую 256-плитку классифицирует CNN -> карта
      сортов по регионам + разбивка по долям, а не один сорт на весь кадр.
"""
import time

import cv2
import numpy as np
import torch
from PIL import Image

from src.preprocess.preprocess import apply_clahe, flatten_background
from src.preprocess.tiling import tile_positions
from src.intergrowth.dataset import IMAGENET_MEAN, IMAGENET_STD, CLASS_NAMES
from src.talc.unet import predict_talc_prob
from src.visual import add_confidence_legend, render_zoned_map

Image.MAX_IMAGE_PIXELS = None
TILE, INP = 256, 224
GRADE_RU = {"ordinary": "рядовая", "refractory": "труднообогатимая",
            "talcose": "оталькованная", "background": "фон/матрица"}
GRADE_COL = {"ordinary": (0, 200, 0), "refractory": (0, 0, 220),
             "talcose": (220, 0, 0), "background": (90, 90, 90)}   # карта регионов: BGR


def global_thresholds(im, sample_w=2000, sulf_pct=99.0):
    """Глобальные яркостные пороги по уменьшенной копии.
    t1 — сульфид: НЕ Otsu (он на разреженной руде ставит порог низко и пускает
    тёмную матрицу), а ВЫСОКИЙ ПЕРЦЕНТИЛЬ яркости -> только реально яркий
    сульфид. t2 — граница тёмного (тальк/магнетит) через Otsu."""
    sw = min(sample_w, im.width)
    small = im.resize((sw, max(1, int(im.height * sw / im.width))))
    gray = cv2.cvtColor(np.asarray(small.convert("RGB")), cv2.COLOR_RGB2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t1 = max(float(otsu), float(np.percentile(gray, sulf_pct)))   # яркий сульфид
    dark = gray[gray < otsu]
    t2, _ = cv2.threshold(dark, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU) \
        if dark.size else (otsu * 0.6, None)
    return float(t1), float(t2)


@torch.no_grad()
def analyze_panorama(path, model, talc_model=None, talc_min=0.10,
                     plate=2048, overlap=256, preview_w=1600,
                     gate=0.05, sulf_pct=99.5, talc_gate=False, talc_tex=14.0,
                     talc_dark_lo=15, talc_conf=0.6, log=print):
    # gate: мин. доля сульфида в тайле, чтобы его классифицировать (иначе матрица);
    # sulf_pct: перцентиль яркости для порога сульфида t1 (выше -> строже, меньше
    # ложного сульфида на тёмных панорамах). Оба ужесточают ore-gate без обучения.
    # talc_model: обученная U-Net талька. Если задана — тайл, названный CNN
    # talcose, ПОДТВЕРЖДАЕТСЯ сегментатором: тальк в тайле должен занимать
    # >= talc_min. Иначе это тёмная матрица -> тайл переклассифицируется в
    # лучший НЕ-talcose сорт (убирает ложный синий на панораме).
    im = Image.open(path)
    W, H = im.size
    dev = model._device
    cls = model._classes
    i_talcose = cls.index("talcose") if "talcose" in cls else -1
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    t1, t2 = global_thresholds(im, sulf_pct=sulf_pct)
    log(f"панорама {W}x{H} ({W*H/1e6:.0f} Мпикс); пороги t1={t1:.0f} t2={t2:.0f}")

    sc = preview_w / W
    pw, ph = preview_w, max(1, int(H * sc))
    prev = np.zeros((ph, pw, 3), np.uint8)     # уменьшенный оверлей фаз
    gprob = np.zeros((ph, pw, len(cls)), np.float32)  # накопленные softmax тайлов

    acc = dict(sulf=0, mag=0, talc=0, total=0)
    grade_prob = np.zeros(len(cls), np.float64); n_ore = 0
    tile_grade_area = {c: 0 for c in cls}
    tiles = []                                 # (gx, gy, p0, p1, p2) для drill-down
    n_talc_gate = 0; n_talc_hit = 0            # диагностика тального гейта
    n_talc_reject = 0                          # talcose, отклонённых U-Net-гейтом
    n_bg = 0                                    # тайлов, названных background (не руда)

    ys, xs = tile_positions(H, W, plate, overlap)
    step = plate - overlap
    t0 = time.time()
    for y in ys:
        for x in xs:
            crop = np.asarray(im.crop((x, y, x + plate, y + plate)).convert("RGB"))
            raw_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)   # для U-Net талька (обучен на сырых)
            # тальк-вероятность по плите (U-Net); classifier — на CLAHE-обработанном
            tprob = predict_talc_prob(talc_model, raw_bgr) if talc_model is not None else None
            bgr = apply_clahe(flatten_background(raw_bgr))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sulf = (gray >= t1)
            mag = (gray >= t2) & (gray < t1)
            ph_, pw_ = bgr.shape[:2]
            acc["total"] += ph_ * pw_
            acc["sulf"] += int(sulf.sum()); acc["mag"] += int(mag.sum())

            # плитки 256 внутри плиты -> CNN сорт. Берём рудоносные (сульфид), а с
            # talc_gate — ещё и бессульфидные ТЁМНЫЕ ТЕКСТУРНЫЕ (тальк без сульфида,
            # который иначе пропускается). Решение «тальк/нет» всё равно за CNN.
            batch, pos = [], []
            for ty in range(0, ph_ - TILE + 1, TILE):
                for tx in range(0, pw_ - TILE + 1, TILE):
                    sf = float(sulf[ty:ty+TILE, tx:tx+TILE].mean())
                    is_talc = False
                    if sf < gate:
                        if not talc_gate:
                            continue
                        g = gray[ty:ty+TILE, tx:tx+TILE]
                        if not (talc_dark_lo < float(g.mean()) < t1
                                and float(g.std()) >= talc_tex):
                            continue
                        is_talc = True
                    t = bgr[ty:ty+TILE, tx:tx+TILE]
                    batch.append(cv2.cvtColor(cv2.resize(t, (INP, INP)), cv2.COLOR_BGR2RGB))
                    pos.append((tx, ty, is_talc))
            if batch:
                xb = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().to(dev)
                xb = (xb / 255.0 - mean) / std
                p = torch.softmax(model(xb), 1).cpu().numpy()
                for (tx, ty, is_talc), pv in zip(pos, p):
                    gi = int(pv.argmax()); gname = cls[gi]
                    if gname == "background":     # 4-й класс: руды нет -> не красим/не считаем
                        n_bg += 1
                        continue
                    if is_talc:
                        # тальковый гейт: принимаем тайл, ТОЛЬКО если CNN уверенно
                        # назвал его talcose. Иначе это тёмная матрица -> выброс
                        # (не красим, не считаем), чтобы не залить панораму.
                        if gname != "talcose" or float(pv[i_talcose]) < talc_conf:
                            continue
                        n_talc_gate += 1; n_talc_hit += 1
                    # U-Net-гейт талька: talcose подтверждаем сегментатором.
                    pv_use = pv
                    if talc_model is not None and gname == "talcose" and i_talcose >= 0:
                        tt = tprob[ty:ty+TILE, tx:tx+TILE]
                        if float((tt >= 0.5).mean()) < talc_min:
                            # U-Net не видит талька -> не оталькованная: убираем
                            # тальк-массу и берём лучший из ordinary/refractory.
                            pv_use = pv.copy(); pv_use[i_talcose] = 0.0
                            gname = cls[int(pv_use.argmax())]
                            n_talc_reject += 1
                    grade_prob += pv_use; n_ore += 1
                    tile_grade_area[gname] += 1
                    tiles.append((x + tx, y + ty, *[float(v) for v in pv_use]))
                    # накопить softmax тайла в превью-разрешении (гладкий рендер потом)
                    X0 = int((x + tx) * sc); Y0 = int((y + ty) * sc)
                    X1 = int((x + tx + TILE) * sc); Y1 = int((y + ty + TILE) * sc)
                    gprob[Y0:Y1, X0:X1, :] += pv_use

            # уменьшенный превью-оверлей (сульфид зелёным для наглядности)
            ov = bgr.copy(); ov[sulf] = (0.5*ov[sulf] + 0.5*np.array([0, 200, 0])).astype(np.uint8)
            X0 = int(x*sc); Y0 = int(y*sc)
            tw = max(1, int(pw_*sc)); th = max(1, int(ph_*sc))
            prev[Y0:Y0+th, X0:X0+tw] = cv2.resize(ov, (tw, th))
        log(f"  строка y={y}: плит {len(xs)}, рудных тайлов всего {n_ore}, {time.time()-t0:.0f}c")

    # итоги
    grade_vec = grade_prob / n_ore if n_ore else np.ones(len(cls))/len(cls)
    dom = cls[int(grade_vec.argmax())]
    total = max(1, acc["total"])
    breakdown = {GRADE_RU[c]: round(tile_grade_area[c] / max(1, n_ore) * 100, 1)
                 for c in cls}
    metrics = dict(sulfide_pct=round(acc["sulf"]/total*100, 2),
                   magnetite_pct=round(acc["mag"]/total*100, 2),
                   ore_tiles=n_ore)
    if talc_gate:
        metrics["talc_gate_tiles"] = n_talc_gate     # тайлов добавил тальковый гейт
        metrics["talc_gate_talcose"] = n_talc_hit    # из них CNN назвал оталькованными
        log(f"тальковый гейт: +{n_talc_gate} тайлов, из них talcose {n_talc_hit}")
    if "background" in cls:
        metrics["background_tiles"] = n_bg           # тайлов «руды нет» (не крашены)
        log(f"background-гейт: пропущено тайлов-матрицы {n_bg}")
    if talc_model is not None:
        metrics["talc_unet_rejected"] = n_talc_reject  # talcose, снятых U-Net-гейтом
        log(f"U-Net-гейт талька: отклонено talcose-тайлов {n_talc_reject} "
            f"(порог талька в тайле {talc_min:.0%})")
    # гладкая карта сортов: заливка по уверенности + сглаженные контуры зон + подписи
    tile_px = TILE * sc                                  # размер тайла в пикселях превью
    blend, lab, confs, m = render_zoned_map(
        prev, gprob, cls, GRADE_COL, GRADE_RU, breakdown, tile_px, smooth=False)
    # карта уверенности из СГЛАЖЕННОГО поля: [0.34..1] -> JET (синее спорно, красное уверенно)
    cn = np.clip((confs - 0.34) / 0.66, 0, 1)
    cheat = cv2.applyColorMap((cn * 255).astype(np.uint8), cv2.COLORMAP_JET)
    conf_vis = prev.copy()
    conf_vis[m] = (0.45*prev[m] + 0.55*cheat[m]).astype(np.uint8)
    conf_vis = add_confidence_legend(conf_vis)
    return dict(dominant=GRADE_RU[dom], probs={GRADE_RU[c]: round(float(grade_vec[i]), 3)
               for i, c in enumerate(cls)}, breakdown=breakdown, metrics=metrics,
               grade_map=blend, conf_map=conf_vis, preview=prev, seconds=round(time.time()-t0, 1),
               tiles=np.array(tiles, np.float32) if tiles else np.zeros((0, 3 + len(cls)), np.float32),
               classes=list(cls), wh=(W, H), tile=TILE)
