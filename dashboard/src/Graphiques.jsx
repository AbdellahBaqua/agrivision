import { useMemo } from "react";
import { dateLisible, moyenne, nombre, pct } from "./format.js";

function Barres({ titre, couleur, lignes, actif }) {
  const max = Math.max(...lignes.map((l) => l.valeur));
  return (
    <figure className="barres">
      <figcaption>{titre}</figcaption>
      {lignes.map((l) => (
        <div key={l.nom} className={l.id === actif ? "actif" : ""} title={`${l.nom} : ${pct(l.valeur, 2)}`}>
          <span>{l.nom}</span>
          <div><i style={{ width: `${(l.valeur / max) * 100}%`, background: couleur }} /></div>
          <b>{pct(l.valeur)}</b>
        </div>
      ))}
    </figure>
  );
}

export function Evolution({ data, dates, date }) {
  const lignes = useMemo(() => {
    const par = (cle) => dates.map((d) => ({
      id: d, nom: dateLisible(d), valeur: moyenne(data.images.filter((i) => i.date === d).map((i) => i[cle])),
    }));
    return { culture: par("moyCulture"), adventices: par("moyAdventices") };
  }, [data, dates]);
  return (
    <section className="carte">
      <div className="titre">
        <h2>Évolution entre les vols</h2>
        <p>Part moyenne de la surface. Chaque graphique a sa propre échelle.</p>
      </div>
      <div className="paire">
        <Barres titre="Culture" couleur="var(--culture)" lignes={lignes.culture} actif={date} />
        <Barres titre="Adventices" couleur="var(--adventice)" lignes={lignes.adventices} actif={date} />
      </div>
    </section>
  );
}

const CLASSES = [["sol", "Sol"], ["culture", "Culture"], ["adventice", "Adventice"], ["moyen", "Moyenne"]];

export function Scores({ scores }) {
  const unet = scores.find((s) => s.methode === "U-Net");
  const ref = scores.find((s) => s.methode !== "U-Net");
  return (
    <section className="carte">
      <div className="titre">
        <h2>Fiabilité du modèle</h2>
        <p>IoU sur les images de test, toutes dates confondues. 1 correspond à un accord parfait avec l'annotation.</p>
      </div>
      <div className="scores">
        {CLASSES.map(([id, nom]) => (
          <div key={id} title={`${nom} : U-Net ${nombre(unet[id], 3)}, OpenCV ${nombre(ref[id], 3)}`}>
            <span>{nom}</span>
            <div className="piste">
              <i style={{ width: `${unet[id] * 100}%` }} />
              <em style={{ left: `${ref[id] * 100}%` }} />
            </div>
            <b>{nombre(unet[id], 2)}</b>
            <small>{nombre(ref[id], 2)}</small>
          </div>
        ))}
        <p className="legende"><span><i className="cle barre" />U-Net</span><span><i className="cle repere" />OpenCV, sans apprentissage</span></p>
      </div>
    </section>
  );
}
