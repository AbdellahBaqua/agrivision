import { useState } from "react";
import { nomLisible, pct, nombre } from "./format.js";

const VUES = [["predictions", "Prédiction"], ["annotations", "Annotation"]];

export default function Inspecteur({ image, seuil }) {
  const [coupe, setCoupe] = useState(50);
  const [vue, setVue] = useState("predictions");
  const enAlerte = image.adventices.filter((v) => v > seuil).length;
  const predit = vue === "predictions";
  return (
    <section className="carte inspecteur">
      <div className="titre">
        <h2>{nomLisible(image.id)}</h2>
        <p>{enAlerte ? `${enAlerte} zone${enAlerte > 1 ? "s" : ""} en alerte sur 12` : "Aucune zone en alerte"}</p>
      </div>
      <div className="comparateur" style={{ "--coupe": `${coupe}%` }}>
        <img src={`data/images/${image.id}.webp`} alt="Image de drone d'origine" />
        <div className="masque">
          <img key={vue + image.id} src={`data/${vue}/${image.id}.webp`}
            alt={predit ? "Classes prédites par le modèle" : "Classes annotées à la main"} />
        </div>
        <span className="trait" />
        <input type="range" min="0" max="100" value={coupe} onChange={(e) => setCoupe(Number(e.target.value))}
          aria-label="Comparer l'image et les classes" />
      </div>
      <div className="sous-image">
        <div className="bascule" role="group" aria-label="Classes affichées">
          {VUES.map(([id, nom]) => (
            <button key={id} type="button" aria-pressed={vue === id} onClick={() => setVue(id)}>{nom}</button>
          ))}
        </div>
        <span><i className="cle" style={{ background: "var(--culture)" }} />Culture</span>
        <span><i className="cle" style={{ background: "var(--adventice)" }} />Adventice</span>
      </div>
      <table>
        <thead><tr><th>Part de la surface</th><th>Prédite</th><th>Réelle</th></tr></thead>
        <tbody>
          <tr><th>Adventices</th><td>{pct(image.adventicesPredit, 2)}</td><td>{pct(image.adventicesReel, 2)}</td></tr>
          <tr><th>Couvert végétal</th><td>{pct(image.couvertPredit, 2)}</td><td>{pct(image.couvertReel, 2)}</td></tr>
        </tbody>
      </table>
      <p className="note">
        IoU sur cette image : culture {image.iouCulture === null ? "non définie" : nombre(image.iouCulture, 2)},
        adventice {image.iouAdventice === null ? "non définie (aucune adventice)" : nombre(image.iouAdventice, 2)}.
      </p>
    </section>
  );
}
