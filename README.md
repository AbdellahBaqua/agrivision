# AgriVision : culture ou adventice ?

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbdellahBaqua/agrivision/blob/main/entrainement_colab.ipynb)

**Python · PyTorch · OpenCV · Streamlit**

Segmentation d'images de plein champ en trois classes (sol, culture, adventice), puis tableau de bord du couvert végétal et des adventices par zone.

Le couvert végétal est lié aux besoins en eau de la culture. La part d'adventices indique où intervenir.

![Tableau de bord : adventices par zone](docs/tableau_de_bord.png)

## Méthode

1. **Données** : [CWFID](https://github.com/cwfid/dataset), 60 images de carottes et d'adventices prises par un robot de champ, en rouge et proche infrarouge.
2. **Référence OpenCV** : NDVI et seuil d'Otsu. Cette méthode sépare les plantes du sol, mais ne distingue pas culture et adventice.
3. **U-Net (PyTorch)** : environ 0,5 M de paramètres, entrées rouge + NIR + NDVI, patchs augmentés, perte entropie croisée + Dice.
4. **Évaluation** : IoU par classe sur les 21 images du test officiel.
5. **Tableau de bord Streamlit** : indicateurs par zone, seuil d'alerte et vérification image par image.

Un doublon a été corrigé dans le découpage officiel : l'image 28 figure à la fois dans le train et dans le test. Elle est gardée uniquement dans le test.

## Résultats

Scores sur les 21 images du test. Les deux entraînements ont les mêmes réglages (200 epochs) ; seule la graine aléatoire change.

| Méthode | IoU sol | IoU culture | IoU adventice | IoU moyen |
|---|---|---|---|---|
| OpenCV (NDVI + Otsu) | 0,984 | 0,000 | 0,642 | 0,542 |
| U-Net, seed 0 | 0,991 | 0,562 | 0,797 | 0,783 |
| U-Net, seed 1 | 0,991 | 0,668 | 0,829 | 0,829 |
| **U-Net, moyenne** | **0,991** | **0,615** | **0,813** | **0,806** |

- La méthode OpenCV trouve les plantes, mais ne peut pas reconnaître la culture : son IoU culture est nul.
- Le couvert végétal est estimé à 0,7 point de surface près en moyenne, avec les deux graines.
- Erreur principale : 18 % (seed 1) à 36 % (seed 0) des pixels de culture sont pris pour des adventices, surtout quand les plantes se chevauchent ou ont des feuilles découpées semblables.
- L'écart entre les deux graines vient du hasard de l'entraînement, pas d'une amélioration. Avec si peu d'images, il faut donc comparer des moyennes sur plusieurs graines.

La validation (6 images) ne départage pas les deux modèles : 0,829 pour seed 0 et 0,819 pour seed 1. Une validation croisée serait l'étape suivante.

`results/` contient le modèle et les scores de seed 1, utilisés par le tableau de bord. Les scores de seed 0 sont dans `results/seed0/`.

## Utilisation

**Tableau de bord** (le modèle entraîné est déjà dans `results/`) :

```bash
git clone https://github.com/AbdellahBaqua/agrivision.git
cd agrivision
pip install -r requirements.txt
git clone --depth 1 https://github.com/cwfid/dataset.git data/cwfid
streamlit run app.py
```

**Entraînement et évaluation** : ouvrir le notebook dans Colab avec le bouton en haut de page et activer le GPU, ou lancer :

```bash
python src/train.py --epochs 200 --seed 1   # entraînement, meilleur modèle choisi sur la validation
python src/evaluate.py                      # scores sur le test
python src/analyse.py                       # indicateurs par zone pour le tableau de bord
```

Sur GPU, les scores peuvent varier légèrement d'une exécution à l'autre.

Sous Windows, placer le projet dans un dossier dont le chemin ne contient pas d'accents, sinon OpenCV ne lit pas les images.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `src/data.py` | lecture des images, NDVI, découpage, augmentation |
| `src/baseline.py` | méthode OpenCV de référence |
| `src/model.py` | U-Net et prédiction |
| `src/train.py` | entraînement |
| `src/evaluate.py`, `src/metrics.py` | IoU, matrice de confusion, exemples |
| `src/analyse.py` | indicateurs par zone |
| `app.py` | tableau de bord Streamlit |

## Limites

- 60 images, une seule culture, un seul champ : le modèle n'est pas validé sur d'autres conditions.
- Le dataset ne contient pas de GPS : les positions du tableau de bord sont **simulées**.

## Données

CWFID est réservé à la recherche non commerciale. Les images ne sont pas redistribuées ici, et le modèle entraîné suit la même restriction.
S. Haug, J. Ostermann, *A Crop/Weed Field Image Dataset for the Evaluation of Computer Vision Based Precision Agriculture Tasks*, ECCV 2014 Workshops.
