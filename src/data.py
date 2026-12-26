"""Chargement du dataset PhenoBench (betteraves sucrières + adventices, images RGB de drone).

Classes : 0 = sol, 1 = culture, 2 = adventice
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "phenobench" / "PhenoBench"
CLASSES = ["sol", "culture", "adventice"]
SCALE = 0.5  # le réseau travaille à demi-résolution


def photo(name):
    """Photo de drone d'origine : "05-15_00028_P0030852" -> "05-15_P0030852"."""
    date, _, p = name.split("_")
    return f"{date}_{p}"


def splits():
    """Découpage train / val / test, sous forme de clés "dossier/nom".

    Les annotations du test officiel ne sont pas publiques : la validation officielle sert
    donc de test. Notre validation est prise dans le train, par photo entière, car plusieurs
    images sont découpées dans une même photo.
    """
    names = {d: sorted(p.stem for p in (DATA / d / "images").glob("*.png")) for d in ("train", "val")}
    if not names["train"] or not names["val"]:
        raise FileNotFoundError(f"Dataset absent de {DATA} : suivez les commandes de téléchargement du README.")
    rng, held = np.random.default_rng(0), set()  # graine fixe
    for date in sorted({n.split("_")[0] for n in names["train"]}):  # une photo par date
        held.add(str(rng.choice(sorted({photo(n) for n in names["train"] if n.startswith(date)}))))
    return {"train": [f"train/{n}" for n in names["train"] if photo(n) not in held],
            "val": [f"train/{n}" for n in names["train"] if photo(n) in held],
            "test": [f"val/{n}" for n in names["val"]]}


def _read(key, kind, flag):
    folder, name = key.split("/")
    path = DATA / folder / kind / f"{name}.png"
    a = cv2.imread(str(path), flag)
    if a is None:
        raise FileNotFoundError(f"{path} absent : suivez les commandes de téléchargement du README.")
    return a


def load_image(key):
    return _read(key, "images", cv2.IMREAD_COLOR)  # BGR


def load_label(key):
    y = _read(key, "semantics", cv2.IMREAD_UNCHANGED).astype(np.uint8)
    y[y == 3] = 1  # culture partiellement visible
    y[y == 4] = 2  # adventice partiellement visible
    return y


def exg(img):
    """Indice de végétation Excess Green, 2g - r - b, sur les couleurs normalisées (r + g + b = 1).

    Il remplace le NDVI : les images sont en RGB, sans proche infrarouge.
    """
    f = img.astype(np.float32)
    return 3 * f[..., 1] / (f.sum(-1) + 1e-6) - 1


def to_input(small):
    """Image BGR déjà réduite -> tenseur 4 canaux (rouge, vert, bleu, ExG)."""
    rgb = small[..., ::-1].astype(np.float32) / 255.0
    return np.concatenate([rgb.transpose(2, 0, 1), exg(small)[None]], 0)


def shrink(img):
    return cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


class CropWeedPatches(Dataset):
    """Patchs aléatoires avec augmentation (retournements, rotations, luminosité)."""

    def __init__(self, keys, patch=256, per_image=4):
        self.x = [shrink(load_image(k)) for k in keys]  # uint8, pour tenir en mémoire
        self.y = [cv2.resize(load_label(k), x.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                  for k, x in zip(keys, self.x)]
        # positions des pixels d'adventice, la classe la plus rare
        self.weed_px = [np.argwhere(y == 2).astype(np.int16) for y in self.y]
        self.patch, self.per_image = patch, per_image

    def __len__(self):
        return len(self.x) * self.per_image

    def __getitem__(self, k):
        n = k % len(self.x)
        x, y, p = self.x[n], self.y[n], self.patch
        h, w = y.shape
        r = lambda m: int(torch.randint(0, m, (1,)))
        if len(self.weed_px[n]) and torch.rand(1) < 0.5:  # une fois sur deux, centré sur une adventice
            cy, cx = self.weed_px[n][r(len(self.weed_px[n]))]
            t, l = int(np.clip(cy - p // 2, 0, h - p)), int(np.clip(cx - p // 2, 0, w - p))
        else:
            t, l = r(h - p + 1), r(w - p + 1)
        x, y = to_input(x[t:t + p, l:l + p]), y[t:t + p, l:l + p]
        q = r(4)
        x, y = np.rot90(x, q, (1, 2)), np.rot90(y, q)
        if torch.rand(1) < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        x = x.copy()
        x[:3] *= 0.8 + 0.4 * float(torch.rand(1))  # luminosité (l'ExG n'en dépend pas)
        return torch.from_numpy(x), torch.from_numpy(y.copy()).long()
