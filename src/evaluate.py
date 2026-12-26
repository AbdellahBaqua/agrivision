"""Évaluation sur le test, à lancer une fois le modèle choisi : python src/evaluate.py

Produit dans results/ : scores.csv, confusion.csv, par_image.csv et exemples.png
(les 2 meilleures et les 2 pires images parmi celles qui ont au moins 0,1 % d'adventices).
"""
import argparse

import cv2
import matplotlib
import numpy as np
import pandas as pd

from baseline import predict_baseline
from data import CLASSES, ROOT, load_image, load_label, splits
from metrics import confusion, iou
from model import load_model, predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = np.array([[0, 0, 0], [46, 160, 67], [214, 69, 65]], np.uint8)  # RGB


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="results", help="dossier contenant unet.pt")
    out = ROOT / a.parse_args().out
    model = load_model(out / "unet.pt")
    cms = {"OpenCV (ExG + Otsu)": np.zeros((3, 3), int), "U-Net": np.zeros((3, 3), int)}
    rows = []
    for i in splits()["test"]:
        img, y = load_image(i), load_label(i)
        p = predict(model, img)
        cms["OpenCV (ExG + Otsu)"] += confusion(y, predict_baseline(img))
        c = confusion(y, p)
        cms["U-Net"] += c
        rows.append({"image": i.split("/")[1], "cle": i, "iou_culture": iou(c)[1], "iou_adventice": iou(c)[2],
                     "couvert_reel": (y > 0).mean() * 100, "couvert_predit": (p > 0).mean() * 100,
                     "adventices_reel": (y == 2).mean() * 100, "adventices_predit": (p == 2).mean() * 100})

    table = []
    for name, cm in cms.items():
        v = iou(cm)
        tp = cm[1:, 1:].sum()  # plantes contre sol, sans distinguer le type
        table.append({"methode": name, **{f"IoU {c}": x for c, x in zip(CLASSES, v)}, "IoU moyen": v.mean(),
                      "IoU vegetation": tp / (cm.sum() - cm[0, 0])})
    scores = pd.DataFrame(table).round(3)
    scores.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(cms["U-Net"], index=CLASSES, columns=CLASSES).to_csv(out / "confusion.csv")
    df = pd.DataFrame(rows).round(3)
    df.drop(columns="cle").to_csv(out / "par_image.csv", index=False)
    print(scores.to_string(index=False))
    print("\nErreur absolue moyenne, en points de % de surface :")
    print(f"  couvert végétal {(df.couvert_reel - df.couvert_predit).abs().mean():.2f}"
          f"   adventices {(df.adventices_reel - df.adventices_predit).abs().mean():.2f}")

    order = df[df.adventices_reel > 0.1].assign(m=df[["iou_culture", "iou_adventice"]].mean(axis=1)).sort_values("m").cle.tolist()
    pick = order[-2:][::-1] + order[:2][::-1]
    fig, ax = plt.subplots(4, 3, figsize=(10.5, 10.8))
    for r, i in enumerate(pick):
        img = load_image(i)
        views = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB), COLORS[load_label(i)], COLORS[predict(model, img)]]
        for c, v in enumerate(views):
            ax[r, c].imshow(v)
            ax[r, c].set_xticks([]), ax[r, c].set_yticks([])
        ax[r, 0].set_ylabel(f"{i.split('/')[1]} ({'réussie' if r < 2 else 'difficile'})")
    for c, t in enumerate(["Image", "Annotation", "Prédiction U-Net"]):
        ax[0, c].set_title(t)
    fig.suptitle("Vert : culture    Rouge : adventice", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "exemples.png", dpi=110)


if __name__ == "__main__":
    main()
