"""Chargement du dataset CWFID (carottes + adventices, images d'un robot de champ).

Le capteur est multispectral : le canal vert du PNG contient le proche infrarouge (NIR),
les canaux rouge et bleu contiennent le rouge. On peut donc calculer un NDVI.

Classes : 0 = sol, 1 = culture, 2 = adventice
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cwfid"
CLASSES = ["sol", "culture", "adventice"]
SCALE = 0.5  # le réseau travaille à demi-résolution

# 6 images retirées de l'entraînement pour choisir le meilleur modèle
VAL_IDS = [8, 19, 31, 41, 51, 59]


def splits():
    """Découpage officiel train/test, avec une validation prise dans le train.

    L'image 28 figure à la fois dans le train et le test officiels : on la garde
    uniquement dans le test, sinon le score serait calculé sur une image déjà vue.
    """
    s = yaml.safe_load((DATA / "train_test_split.yaml").read_text())
    test = sorted(s["test"])
    train = sorted(set(s["train"]) - set(test) - set(VAL_IDS))
    return {"train": train, "val": VAL_IDS, "test": test}


def load_image(i):
    img = cv2.imread(str(DATA / "images" / f"{i:03d}_image.png"))
    if img is None:
        raise FileNotFoundError(f"Image {i} absente : lancez d'abord la commande git clone du README.")
    return img  # BGR


def load_label(i):
    a = cv2.imread(str(DATA / "annotations" / f"{i:03d}_annotation.png"))
    y = np.zeros(a.shape[:2], np.uint8)
    y[a[..., 1] > 127] = 1  # vert = culture
    y[a[..., 2] > 127] = 2  # rouge = adventice
    return y


def ndvi(img):
    nir, red = img[..., 1].astype(np.float32), img[..., 2].astype(np.float32)
    return (nir - red) / (nir + red + 1e-6)


def to_input(img):
    """Image BGR -> tenseur 3 canaux (rouge, NIR, NDVI) à demi-résolution."""
    small = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    x = np.stack([small[..., 2] / 255.0, small[..., 1] / 255.0, ndvi(small)], 0)
    return x.astype(np.float32)


class CropWeedPatches(Dataset):
    """Patchs aléatoires avec augmentation (retournements, rotations, luminosité)."""

    def __init__(self, ids, patch=256, per_image=4):
        self.x = [to_input(load_image(i)) for i in ids]
        self.y = [cv2.resize(load_label(i), (x.shape[2], x.shape[1]), interpolation=cv2.INTER_NEAREST)
                  for i, x in zip(ids, self.x)]
        # positions des pixels de culture, la classe la plus rare
        self.crop_px = [np.argwhere(y == 1) for y in self.y]
        self.patch, self.per_image = patch, per_image

    def __len__(self):
        return len(self.x) * self.per_image

    def __getitem__(self, k):
        n = k % len(self.x)
        x, y, p = self.x[n], self.y[n], self.patch
        h, w = y.shape
        r = lambda m: int(torch.randint(0, m, (1,)))
        if len(self.crop_px[n]) and torch.rand(1) < 0.5:  # une fois sur deux, centré sur la culture
            cy, cx = self.crop_px[n][r(len(self.crop_px[n]))]
            t, l = int(np.clip(cy - p // 2, 0, h - p)), int(np.clip(cx - p // 2, 0, w - p))
        else:
            t, l = r(h - p + 1), r(w - p + 1)
        x, y = x[:, t:t + p, l:l + p], y[t:t + p, l:l + p]
        q = r(4)
        x, y = np.rot90(x, q, (1, 2)), np.rot90(y, q)
        if torch.rand(1) < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        x = x.copy()
        x[:2] *= 0.8 + 0.4 * float(torch.rand(1))  # luminosité (le NDVI n'en dépend pas)
        return torch.from_numpy(x), torch.from_numpy(y.copy()).long()
