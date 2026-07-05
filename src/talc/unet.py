# -*- coding: utf-8 -*-
"""
Инференс обученной сегментационной U-Net для талька.

Обучение: scripts/train_talc_unet.py -> outputs/models/talc_unet.pt
Здесь — переиспользуемая модель + загрузка + предсказание маски талька
для интеграции в pipeline.py (замена ненадёжного CV-детектора талька).
"""
import cv2
import numpy as np
import torch
import torch.nn as nn

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.d1 = DoubleConv(3, base)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)
        self.d4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.mid = DoubleConv(base * 8, base * 16)
        self.u4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.c4 = DoubleConv(base * 16, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.c3 = DoubleConv(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.c2 = DoubleConv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.c1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(self.pool(d1))
        d3 = self.d3(self.pool(d2))
        d4 = self.d4(self.pool(d3))
        m = self.mid(self.pool(d4))
        x = self.c4(torch.cat([self.u4(m), d4], dim=1))
        x = self.c3(torch.cat([self.u3(x), d3], dim=1))
        x = self.c2(torch.cat([self.u2(x), d2], dim=1))
        x = self.c1(torch.cat([self.u1(x), d1], dim=1))
        return self.out(x)


def _to_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def load_talc_unet(path, device=None):
    """Загружает чекпойнт talc_unet.pt. Возвращает модель с ._device/._crop."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    model = UNet(base=ck.get("base", 24))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    model._device = device
    model._crop = ck.get("crop", 512)
    model._metrics = ck.get("metrics", {})
    return model


@torch.no_grad()
def predict_talc_prob(model, bgr, crop=None, overlap=128, batch=8):
    """Вероятностная карта талька [0..1] полного размера (скользящее окно + ганнинг)."""
    crop = crop or getattr(model, "_crop", 512)
    dev = model._device
    h, w = bgr.shape[:2]
    # если снимок меньше окна — паддинг отражением
    pad_h = max(0, crop - h)
    pad_w = max(0, crop - w)
    if pad_h or pad_w:
        bgr = cv2.copyMakeBorder(bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    H, W = bgr.shape[:2]
    prob = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    step = max(1, crop - overlap)
    ys = list(range(0, max(1, H - crop + 1), step))
    xs = list(range(0, max(1, W - crop + 1), step))
    if ys[-1] + crop < H:
        ys.append(H - crop)
    if xs[-1] + crop < W:
        xs.append(W - crop)
    win = np.outer(np.hanning(crop), np.hanning(crop)).astype(np.float32)
    win = np.maximum(win, 0.05)
    tiles, coords = [], []

    def flush():
        if not tiles:
            return
        x = torch.stack(tiles).to(dev)
        p = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
        for (yy, xx), pm in zip(coords, p):
            prob[yy:yy + crop, xx:xx + crop] += pm * win
            wsum[yy:yy + crop, xx:xx + crop] += win
        tiles.clear(); coords.clear()

    for y in ys:
        for x in xs:
            tiles.append(_to_tensor(bgr[y:y + crop, x:x + crop]))
            coords.append((y, x))
            if len(tiles) >= batch:
                flush()
    flush()
    prob = prob / np.maximum(wsum, 1e-6)
    return prob[:h, :w]


def predict_talc_mask(model, bgr, thr=0.5, **kw):
    """Бинарная маска талька (0/255) из U-Net по порогу thr."""
    prob = predict_talc_prob(model, bgr, **kw)
    return (prob >= thr).astype(np.uint8) * 255, prob
