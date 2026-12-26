"""Petit U-Net (environ 0,5 M de paramètres), rapide à entraîner sur un seul GPU."""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import shrink, to_input


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, n_in=4, n_classes=3, b=16):
        super().__init__()
        c = [b, 2 * b, 4 * b, 8 * b]
        self.enc = nn.ModuleList([block(n_in, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[k], c[k - 1], 2, 2) for k in (3, 2, 1)])
        self.dec = nn.ModuleList([block(2 * c[k - 1], c[k - 1]) for k in (3, 2, 1)])
        self.head = nn.Conv2d(b, n_classes, 1)

    def forward(self, x):
        skips = []
        for k, e in enumerate(self.enc):
            x = e(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, dec, s in zip(self.up, self.dec, skips[-2::-1]):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


def load_model(path):
    m = UNet()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval().to("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, img):
    """Image BGR -> carte de classes (0/1/2) à la résolution d'origine."""
    x = torch.from_numpy(to_input(shrink(img)))[None].to(next(model.parameters()).device)
    h, w = x.shape[2:]
    x = F.pad(x, (0, -w % 8, 0, -h % 8), mode="replicate")  # dimensions multiples de 8
    p = model(x).softmax(1)[0, :, :h, :w].cpu().numpy().transpose(1, 2, 0)
    p = cv2.resize(p, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return p.argmax(2).astype(np.uint8)
