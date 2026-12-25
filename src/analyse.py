"""Calcule les indicateurs utilisés par le tableau de bord : python src/analyse.py

Chaque image est découpée en 3 x 4 zones. Le dataset ne fournit pas de position GPS :
les images sont donc placées le long de rangs SIMULÉS, dans l'ordre de leur numéro.
"""
import cv2
import numpy as np
import pandas as pd

from data import ROOT, load_image, splits
from model import load_model, predict

IMAGES_PAR_RANG, ZONES_Y, ZONES_X = 7, 3, 4


def main():
    model = load_model(ROOT / "results" / "unet.pt")
    pred_dir = ROOT / "results" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, i in enumerate(splits()["test"]):  # uniquement des images jamais vues par le modèle
        p = predict(model, load_image(i))
        cv2.imwrite(str(pred_dir / f"{i:03d}.png"), p)
        rang, pos = divmod(k, IMAGES_PAR_RANG)
        for zy, band in enumerate(np.array_split(p, ZONES_Y, 0)):
            for zx, cell in enumerate(np.array_split(band, ZONES_X, 1)):
                rows.append({"image": i, "rang": rang + 1, "x": pos * ZONES_X + zx, "y": rang * ZONES_Y + zy,
                             "couvert_pct": (cell > 0).mean() * 100, "culture_pct": (cell == 1).mean() * 100,
                             "adventices_pct": (cell == 2).mean() * 100})
    pd.DataFrame(rows).round(2).to_csv(ROOT / "results" / "zones.csv", index=False)
    print(f"{len(rows)} zones écrites dans results/zones.csv")


if __name__ == "__main__":
    main()
