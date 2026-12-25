"""Tableau de bord AgriVision : streamlit run app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from data import load_image  # noqa: E402

st.set_page_config(page_title="AgriVision", layout="wide")
st.title("AgriVision")
st.caption("Couvert végétal et adventices détectés par U-Net sur des images de plein champ")

if not (ROOT / "results" / "zones.csv").exists():
    st.error("Lancez d'abord : python src/train.py puis python src/analyse.py")
    st.stop()
df = pd.read_csv(ROOT / "results" / "zones.csv")

MESURES = {"Adventices": ("adventices_pct", "Reds"), "Couvert végétal": ("couvert_pct", "Greens"),
           "Culture": ("culture_pct", "Greens")}
c1, c2 = st.columns(2)
nom = c1.radio("Mesure affichée", list(MESURES), horizontal=True)
seuil = c2.slider("Seuil d'alerte adventices (% de la surface d'une zone)", 0, 50, 15)
col, palette = MESURES[nom]
alertes = df[df.adventices_pct > seuil]

k = st.columns(4)
k[0].metric("Couvert végétal moyen", f"{df.couvert_pct.mean():.1f} %".replace(".", ","))
k[1].metric("Part de culture", f"{df.culture_pct.mean():.1f} %".replace(".", ","))
k[2].metric("Part d'adventices", f"{df.adventices_pct.mean():.1f} %".replace(".", ","))
k[3].metric("Zones en alerte", f"{len(alertes)} / {len(df)}")

st.subheader(f"{nom} par zone")
st.caption("Positions simulées : le dataset ne contient pas de coordonnées GPS. "
           "Chaque image couvre 4 x 3 zones. Contour noir : zone au-dessus du seuil d'alerte.")
grid = df.pivot(index="y", columns="x", values=col)
ids = df.pivot(index="y", columns="x", values="image")
fig = go.Figure(go.Heatmap(z=grid.values, x=grid.columns, y=grid.index, customdata=ids.values, colorscale=palette,
                           zmin=0, xgap=1, ygap=1, colorbar_title="%",
                           hovertemplate="Image %{customdata}<br>%{z:.1f} %<extra></extra>"))
for _, a in alertes.iterrows():
    fig.add_shape(type="rect", x0=a.x - .46, x1=a.x + .46, y0=a.y - .46, y1=a.y + .46, line=dict(color="black", width=2))
rangs = sorted(df.rang.unique())
fig.update_yaxes(tickvals=[3 * (r - 1) + 1 for r in rangs], ticktext=[f"Rang {r}" for r in rangs],
                 autorange="reversed", showgrid=False)
fig.update_xaxes(title="Avancement du robot", showticklabels=False, showgrid=False)
fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig)

st.subheader("Vérifier une image")
par_image = df.groupby("image").adventices_pct.mean().sort_values(ascending=False)
i = st.selectbox("Image (les plus envahies d'abord)", par_image.index,
                 format_func=lambda n: f"Image {n} : {par_image[n]:.1f} % d'adventices".replace(".", ","))
img = cv2.cvtColor(load_image(i), cv2.COLOR_BGR2RGB)
p = cv2.imread(str(ROOT / "results" / "predictions" / f"{i:03d}.png"), 0)
sup = (img * 0.45).astype(np.uint8)
sup[p == 1], sup[p == 2] = (70, 200, 90), (235, 80, 70)
a, b = st.columns(2)
a.image(img, caption="Image d'origine (rouge + proche infrarouge)")
b.image(sup, caption="Prédiction. Vert : culture. Rouge : adventice.")
