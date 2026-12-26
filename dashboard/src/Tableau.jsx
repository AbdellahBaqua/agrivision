import { useMemo, useState } from "react";
import { nomLisible, nombre, pct } from "./format.js";

const PAR_PAGE = 10;
const COLONNES = [
  ["moyAdventices", "Adventices", (i) => pct(i.moyAdventices, 2)],
  ["moyCulture", "Culture", (i) => pct(i.moyCulture, 1)],
  ["alertes", "Zones en alerte", (i) => i.alertes],
  ["ecart", "Écart avec l'annotation", (i) => `${nombre(i.ecart, 2)} pt`],
];

export default function Tableau({ images, seuil, image, onChoisir }) {
  const [tri, setTri] = useState("moyAdventices");
  const [page, setPage] = useState(0);
  const lignes = useMemo(() => images.map((i) => ({
    ...i, alertes: i.adventices.filter((v) => v > seuil).length, ecart: Math.abs(i.adventicesPredit - i.adventicesReel),
  })).sort((a, b) => b[tri] - a[tri] || a.id.localeCompare(b.id)), [images, seuil, tri]);
  const pages = Math.ceil(lignes.length / PAR_PAGE);
  const p = Math.min(page, pages - 1);
  return (
    <section className="carte">
      <div className="titre">
        <h2>Images à vérifier</h2>
        <p>Choisissez une colonne pour trier. L'écart compare les adventices prédites et annotées, en points de surface.</p>
      </div>
      <div className="defile">
        <table className="liste">
          <thead>
            <tr>
              <th>Image</th>
              {COLONNES.map(([id, nom]) => (
                <th key={id} aria-sort={tri === id ? "descending" : "none"}>
                  <button type="button" onClick={() => { setTri(id); setPage(0); }}>{nom}{tri === id && " ↓"}</button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {lignes.slice(p * PAR_PAGE, (p + 1) * PAR_PAGE).map((i) => (
              <tr key={i.id} className={i.id === image.id ? "actif" : ""} onClick={() => onChoisir(i.id)}>
                <th>
                  <button type="button">
                    <img src={`data/images/${i.id}.webp`} alt="" loading="lazy" />{nomLisible(i.id)}
                  </button>
                </th>
                {COLONNES.map(([id, , f]) => <td key={id}>{f(i)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <nav aria-label="Pages du tableau">
        <button type="button" disabled={p === 0} onClick={() => setPage(p - 1)}>Précédent</button>
        <span>Page {p + 1} sur {pages}</span>
        <button type="button" disabled={p >= pages - 1} onClick={() => setPage(p + 1)}>Suivant</button>
      </nav>
    </section>
  );
}
