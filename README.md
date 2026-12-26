# AgriVision : culture ou adventice ?

**Python · PyTorch · OpenCV · React**

Segmentation d'images de drone en trois classes (sol, culture, adventice), puis tableau de bord du couvert végétal et des adventices par zone.

Le couvert végétal est lié aux besoins en eau de la culture. La part d'adventices indique où intervenir.

![Tableau de bord : adventices par zone](docs/tableau_de_bord.png)

## Méthode

1. **Données** : [PhenoBench](https://www.phenobench.org), 2 179 images annotées de betteraves sucrières et d'adventices, prises par drone en RGB à trois dates.
2. **Référence OpenCV** : indice de végétation Excess Green (ExG) et seuil d'Otsu. Cette méthode ne distingue pas culture et adventice.
3. **U-Net (PyTorch)** : environ 0,5 M de paramètres, entrées RGB + ExG, patchs augmentés, perte entropie croisée + Dice.
4. **Évaluation** : IoU par classe sur 772 images jamais vues pendant l'entraînement.
5. **Tableau de bord React** : indicateurs par zone et par date, seuil d'alerte, comparaison de chaque image avec la prédiction et l'annotation.

| Jeu | Origine | Images | Photos de drone |
|---|---|---|---|
| Entraînement | train officiel | 1 225 | 18 |
| Validation | train officiel, une photo par date | 182 | 3 |
| Test | validation officielle | 772 | 12 |

Les annotations du test officiel ne sont pas publiques : la validation officielle sert donc de test. Plusieurs images sont découpées dans une même photo ; le découpage se fait par photo entière, et aucune photo n'est partagée entre deux jeux.

## Résultats

Scores sur les 772 images du test. Les deux entraînements ont les mêmes réglages (40 epochs) ; seule la graine aléatoire change.

| Méthode | IoU sol | IoU culture | IoU adventice | IoU moyen |
|---|---|---|---|---|
| OpenCV (ExG + Otsu) | 0,872 | 0,435 | 0,000 | 0,435 |
| U-Net, seed 0 | 0,993 | 0,945 | 0,676 | 0,871 |
| U-Net, seed 1 | 0,994 | 0,950 | 0,718 | 0,887 |
| **U-Net, moyenne** | **0,994** | **0,947** | **0,697** | **0,879** |

- La culture est très bien reconnue : plus de 98 % de ses pixels sont retrouvés, avec les deux graines.
- Le couvert végétal est estimé à 0,3 point de surface près en moyenne.
- Les adventices restent la classe la plus difficile : 84 % (seed 0) à 86 % (seed 1) de leurs pixels sont retrouvés. Les pixels manqués sont surtout pris pour du sol (8 à 10 %), puis pour de la culture (6 %).
- Les adventices jeunes sont les plus difficiles : leur IoU moyen par image passe d'environ 0,42 le 15 mai à 0,55 le 26 mai et 0,73 le 5 juin.
- L'écart entre les deux graines (0,04 d'IoU sur les adventices) vient du hasard de l'entraînement. La validation ne départage pas les deux modèles : 0,879 pour seed 0 et 0,880 pour seed 1.

![Exemples : deux images réussies et deux images difficiles](results/exemples.png)

`results/` contient le modèle et les scores de seed 0, utilisés par le tableau de bord. Les scores de seed 1 sont dans `results/seed1/`.

## Utilisation

**Tableau de bord** (le modèle entraîné et ses prédictions sont déjà dans `results/`). Il faut Python et [Node.js](https://nodejs.org) 22.12 ou plus récent :

```bash
git clone https://github.com/AbdellahBaqua/agrivision.git
cd agrivision
pip install -r requirements.txt

# dataset : archive de 7,6 Go
mkdir -p data/phenobench && cd data/phenobench
wget -c https://www.phenobench.org/data/PhenoBench-v110.zip
unzip -q PhenoBench-v110.zip "*/images/*" "*/semantics/*"
cd ../..

python src/export.py          # prépare les images du tableau de bord
cd dashboard
npm install
npm run dev                   # puis ouvrir l'adresse affichée
```

**Entraînement et évaluation**, une fois le dataset téléchargé :

```bash
python src/train.py --epochs 40 --seed 0 --verbose   # entraînement, meilleur modèle choisi sur la validation
python src/evaluate.py                               # scores sur le test
python src/analyse.py                                # indicateurs par zone
python src/export.py                                 # données du tableau de bord
```

L'entraînement utilise le GPU (environ 35 minutes sur une Tesla T4) ; sans GPU, ajouter `--device cpu`, beaucoup plus lent. Les scores peuvent varier légèrement d'une exécution à l'autre.

Sous Windows, placer le projet dans un dossier dont le chemin ne contient pas d'accents, sinon OpenCV ne lit pas les images.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `src/data.py` | lecture des images, ExG, découpage, augmentation |
| `src/baseline.py` | méthode OpenCV de référence |
| `src/model.py` | U-Net et prédiction |
| `src/train.py` | entraînement |
| `src/evaluate.py`, `src/metrics.py` | IoU, matrice de confusion, exemples |
| `src/analyse.py` | indicateurs par zone |
| `src/export.py` | données et images du tableau de bord |
| `dashboard/` | tableau de bord React (Vite) |

## Limites

- Une seule culture et trois dates : le modèle n'est pas validé sur d'autres conditions.
- Les 2 179 images viennent de 33 photos de drone et peuvent se chevaucher : la diversité réelle est plus faible que le nombre d'images ne le suggère.
- Les images ne sont pas géolocalisées ici : la mosaïque du tableau de bord suit le nom des fichiers, **pas la position dans le champ**.

## Données et licence

PhenoBench est distribué sous licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Les images d'exemple, les prédictions et le modèle entraîné de ce dépôt en sont dérivés et suivent la même licence.

J. Weyler et al., *PhenoBench: A Large Dataset and Benchmarks for Semantic Image Interpretation in the Agricultural Domain*, IEEE T-PAMI, vol. 46, n° 12, p. 9583-9594, 2024.
