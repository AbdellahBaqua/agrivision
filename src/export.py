"""Prépare les fichiers lus par le tableau de bord React : python src/export.py

À lancer après evaluate.py et analyse.py. Produit dans dashboard/public/data/ : data.json,
les images réduites, et les masques transparents (prédiction et annotation).
"""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from data import ROOT, load_image, load_label

OUT = ROOT / "dashboard" / "public" / "data"
TAILLE = 640
# BGRA : sol transparent, culture, adventice. Mêmes couleurs que dashboard/src/style.css
COULEURS = np.array([[0, 0, 0, 0], [124, 149, 0, 255], [15, 72, 217, 255]], np.uint8)


def ecrire(path, img, qualite):
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_WEBP_QUALITY, qualite]):
        raise OSError(f"Écriture impossible : {path}")


def exporter(name):
    img = cv2.resize(load_image(f"val/{name}"), (TAILLE, TAILLE), interpolation=cv2.INTER_AREA)
    ecrire(OUT / "images" / f"{name}.webp", img, 72)
    pred = cv2.imread(str(ROOT / "results" / "predictions" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    if pred is None:
        raise FileNotFoundError(f"Prédiction absente pour {name} : lancez d'abord src/analyse.py")
    for dossier, y in (("predictions", pred), ("annotations", load_label(f"val/{name}"))):
        y = cv2.resize(y, (TAILLE, TAILLE), interpolation=cv2.INTER_NEAREST)
        ecrire(OUT / dossier / f"{name}.webp", COULEURS[y], 101)  # au-dessus de 100 : sans perte


def main():
    for d in ("images", "predictions", "annotations"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    zones = pd.read_csv(ROOT / "results" / "zones.csv", dtype={"date": str}).sort_values(["image", "zy", "zx"])
    scores = pd.read_csv(ROOT / "results" / "scores.csv")
    par_image = pd.read_csv(ROOT / "results" / "par_image.csv").set_index("image")

    images = []
    for name, z in zones.groupby("image"):
        p = par_image.loc[name]
        images.append({"id": name, "date": z.date.iloc[0],
                       "culture": z.culture_pct.tolist(), "adventices": z.adventices_pct.tolist(),
                       "iouCulture": None if pd.isna(p.iou_culture) else p.iou_culture,
                       "iouAdventice": None if pd.isna(p.iou_adventice) else p.iou_adventice,
                       "couvertReel": p.couvert_reel, "couvertPredit": p.couvert_predit,
                       "adventicesReel": p.adventices_reel, "adventicesPredit": p.adventices_predit})
    data = {"images": images,
            "scores": [{"methode": s["methode"], "sol": s["IoU sol"], "culture": s["IoU culture"],
                        "adventice": s["IoU adventice"], "moyen": s["IoU moyen"]} for _, s in scores.iterrows()]}
    (OUT / "data.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(exporter, [i["id"] for i in images]))
    print(f"{len(images)} images exportées dans {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
