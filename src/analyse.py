"""Calcule les indicateurs utilisés par le tableau de bord : python src/analyse.py

Chaque image est découpée en 3 x 4 zones (zy, zx).
"""
import cv2
import numpy as np
import pandas as pd

from data import ROOT, load_image, splits
from model import load_model, predict

ZONES_Y, ZONES_X = 3, 4


def main():
    model = load_model(ROOT / "results" / "unet.pt")
    pred_dir = ROOT / "results" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in splits()["test"]:  # uniquement des images jamais vues par le modèle
        name = key.split("/")[1]
        date = name.split("_")[0]
        p = predict(model, load_image(key))
        cv2.imwrite(str(pred_dir / f"{name}.png"), p)
        for zy, band in enumerate(np.array_split(p, ZONES_Y, 0)):
            for zx, cell in enumerate(np.array_split(band, ZONES_X, 1)):
                rows.append({"image": name, "date": date, "zy": zy, "zx": zx,
                             "couvert_pct": (cell > 0).mean() * 100, "culture_pct": (cell == 1).mean() * 100,
                             "adventices_pct": (cell == 2).mean() * 100})
    pd.DataFrame(rows).round(2).to_csv(ROOT / "results" / "zones.csv", index=False)
    print(f"{len(rows)} zones écrites dans results/zones.csv")


if __name__ == "__main__":
    main()
