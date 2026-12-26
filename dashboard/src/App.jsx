import { useEffect, useMemo, useState } from "react";
import Mosaique from "./Mosaique.jsx";
import Inspecteur from "./Inspecteur.jsx";
import { Evolution, Scores } from "./Graphiques.jsx";
import Tableau from "./Tableau.jsx";
import { dateLisible, moyenne, nombre, pct } from "./format.js";

export const MESURES = {
  adventices: { nom: "Adventices", zones: (i) => i.adventices },
  couvert: { nom: "Couvert végétal", zones: (i) => i.couvert },
  culture: { nom: "Culture", zones: (i) => i.culture },
};

function Choix({ legende, options, valeur, onChange }) {
  return (
    <fieldset className="choix">
      <legend>{legende}</legend>
      <div>
        {options.map(([id, nom]) => (
          <label key={id}>
            <input type="radio" name={legende} checked={id === valeur} onChange={() => onChange(id)} />
            <span>{nom}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function Indicateur({ nom, valeur, detail, couleur }) {
  return (
    <div className="indicateur">
      <dt>{couleur && <i className="cle" style={{ background: couleur }} />}{nom}</dt>
      <dd>{valeur}</dd>
      <p>{detail}</p>
    </div>
  );
}

const preparer = (brut) => ({
  ...brut,
  images: brut.images.map((i) => ({
    ...i,
    couvert: i.culture.map((c, k) => c + i.adventices[k]),
    moyAdventices: moyenne(i.adventices),
    moyCulture: moyenne(i.culture),
  })),
});

export default function App() {
  const [data, setData] = useState(null);
  const [erreur, setErreur] = useState(false);
  useEffect(() => {
    fetch("data/data.json")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.status))))
      .then((d) => setData(preparer(d)))
      .catch(() => setErreur(true));
  }, []);
  if (erreur)
    return (
      <main className="message">
        <h1>Données absentes</h1>
        <p>Lancez <code>python src/export.py</code> à la racine du projet, puis rechargez la page.</p>
      </main>
    );
  if (!data) return <main className="message"><p>Chargement des données…</p></main>;
  return <TableauDeBord data={data} />;
}

function TableauDeBord({ data }) {
  const dates = useMemo(() => [...new Set(data.images.map((i) => i.date))].sort(), [data]);
  const [date, setDate] = useState(dates.at(-1));
  const [mesure, setMesure] = useState("adventices");
  const [seuil, setSeuil] = useState(5);
  const [choisie, setChoisie] = useState(null);

  const images = useMemo(() => data.images.filter((i) => i.date === date), [data, date]);
  const pire = useMemo(() => images.reduce((a, b) => (b.moyAdventices > a.moyAdventices ? b : a)), [images]);
  const image = images.find((i) => i.id === choisie) ?? pire;

  const adventices = moyenne(images.map((i) => i.moyAdventices));
  const culture = moyenne(images.map((i) => i.moyCulture));
  const alertes = images.reduce((s, i) => s + i.adventices.filter((v) => v > seuil).length, 0);
  const touchees = images.filter((i) => i.adventices.some((v) => v > seuil)).length;
  const zones = images.length * 12;

  return (
    <>
      <header>
        <h1>AgriVision</h1>
        <p>Couvert végétal et adventices dans un champ de betteraves, détectés par un U-Net sur des images de drone.</p>
      </header>
      <main>
        <section className="filtres" aria-label="Filtres">
          <Choix legende="Date de vol" options={dates.map((d) => [d, dateLisible(d)])} valeur={date} onChange={setDate} />
          <Choix legende="Mesure affichée" options={Object.entries(MESURES).map(([k, m]) => [k, m.nom])}
            valeur={mesure} onChange={setMesure} />
          <label className="seuil">
            <span>Alerte au-dessus de <b>{seuil} %</b> d'adventices</span>
            <input type="range" min="1" max="30" value={seuil} onChange={(e) => setSeuil(Number(e.target.value))} />
          </label>
        </section>

        <dl className="indicateurs">
          <Indicateur nom="Zones en alerte" valeur={nombre(alertes, 0)}
            detail={`sur ${nombre(zones, 0)} zones, dans ${touchees} images`} />
          <Indicateur nom="Adventices" couleur="var(--adventice)" valeur={pct(adventices)} detail="de la surface photographiée" />
          <Indicateur nom="Culture" couleur="var(--culture)" valeur={pct(culture)} detail="de la surface photographiée" />
          <Indicateur nom="Couvert végétal" valeur={pct(adventices + culture)} detail="culture et adventices" />
        </dl>

        <div className="principal">
          <div className="colonne">
            <Mosaique images={images} mesure={mesure} seuil={seuil} image={image} onChoisir={setChoisie} />
            <Evolution data={data} dates={dates} date={date} />
            <Scores scores={data.scores} />
          </div>
          <Inspecteur image={image} seuil={seuil} />
        </div>

        <Tableau images={images} seuil={seuil} image={image} onChoisir={setChoisie} />
      </main>
      <footer>
        Images et annotations : <a href="https://www.phenobench.org">PhenoBench</a>, Weyler et al., 2024, licence CC BY-SA 4.0.
      </footer>
    </>
  );
}
