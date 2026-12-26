import { useEffect, useRef, useState } from "react";
import { MESURES } from "./App.jsx";
import { nomLisible, pct } from "./format.js";

// Une image = une tuile de 4 x 3 zones.
const ECART = 3;

const lire = (el, nom) => getComputedStyle(el).getPropertyValue(nom).trim();
const rgb = (hex) => [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16));

function rampe(etapes) {
  const c = etapes.map(rgb);
  return (t) => {
    const p = Math.min(Math.max(t, 0), 1) * (c.length - 1);
    const k = Math.min(Math.floor(p), c.length - 2);
    return `rgb(${c[k].map((v, n) => Math.round(v + (c[k + 1][n] - v) * (p - k))).join(",")})`;
  };
}

export default function Mosaique({ images, mesure, seuil, image, onChoisir }) {
  const cadre = useRef(null);
  const toile = useRef(null);
  const [largeur, setLargeur] = useState(0);
  const [survol, setSurvol] = useState(null);
  const [theme, setTheme] = useState(0);

  useEffect(() => {
    const o = new ResizeObserver(([e]) => setLargeur(Math.floor(e.contentRect.width)));
    o.observe(cadre.current);
    const m = matchMedia("(prefers-color-scheme: dark)");
    const change = () => setTheme((t) => t + 1);
    m.addEventListener("change", change);
    return () => { o.disconnect(); m.removeEventListener("change", change); };
  }, []);

  const colonnes = largeur < 480 ? 12 : 20;
  const pas = largeur / colonnes;
  const cw = (pas - ECART) / 4;
  const ch = cw;
  const pasY = ch * 3 + ECART;
  const hauteur = Math.ceil(images.length / colonnes) * pasY;
  const { zones, nom } = MESURES[mesure];
  const max = Math.max(...images.flatMap(zones));
  const teinte = mesure === "adventices" ? "adventice" : "culture";

  useEffect(() => {
    const el = toile.current;
    if (!largeur) return;
    const r = window.devicePixelRatio || 1;
    el.width = largeur * r;
    el.height = hauteur * r;
    const c = el.getContext("2d");
    c.scale(r, r);
    const couleur = rampe([0, 1, 2, 3].map((k) => lire(el, `--${teinte}-${k}`)));
    const encre = lire(el, "--encre");
    images.forEach((im, n) => {
      const x0 = (n % colonnes) * pas, y0 = Math.floor(n / colonnes) * pasY;
      zones(im).forEach((v, k) => {
        // racine carrée : les faibles valeurs, très majoritaires, restent distinguables
        c.fillStyle = couleur(Math.sqrt(v / max));
        const x = x0 + (k % 4) * cw, y = y0 + Math.floor(k / 4) * ch;
        c.fillRect(x, y, cw - 0.5, ch - 0.5);
        if (im.adventices[k] > seuil) {
          c.strokeStyle = encre;
          c.lineWidth = 1.25;
          c.strokeRect(x + 0.4, y + 0.4, cw - 1.3, ch - 1.3);
        }
      });
    });
  }, [images, zones, seuil, largeur, hauteur, colonnes, pas, cw, ch, pasY, max, teinte, theme]);

  const sous = (e) => {
    const b = toile.current.getBoundingClientRect();
    const x = e.clientX - b.left, y = e.clientY - b.top;
    const col = Math.floor(x / pas), lig = Math.floor(y / pasY), n = lig * colonnes + col;
    if (x < 0 || y < 0 || col >= colonnes || n >= images.length) return null;
    const k = Math.min(Math.floor((y - lig * pasY) / ch), 2) * 4 + Math.min(Math.floor((x - col * pas) / cw), 3);
    return { n, k, x, y };
  };

  const clavier = (e) => {
    const saut = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: colonnes, ArrowUp: -colonnes }[e.key];
    if (!saut) return;
    e.preventDefault();
    const suivante = images[images.indexOf(image) + saut];
    if (suivante) onChoisir(suivante.id);
  };

  const n = images.indexOf(image);
  const s = survol && images[survol.n] ? survol : null;
  return (
    <section className="carte">
      <div className="titre">
        <h2>{nom} par zone</h2>
        <p>Chaque tuile est une image, découpée en 12 zones. Cliquez pour l'ouvrir. L'ordre suit le nom des fichiers, pas la position dans le champ.</p>
      </div>
      <div className="mosaique" ref={cadre} style={{ height: hauteur }}>
        <canvas ref={toile} tabIndex={0} role="application" style={{ width: largeur, height: hauteur }}
          aria-label={`${images.length} images. ${nomLisible(image.id)} sélectionnée. Flèches pour changer d'image.`}
          onPointerMove={(e) => setSurvol(sous(e))} onPointerLeave={() => setSurvol(null)}
          onClick={(e) => { const p = sous(e); if (p) onChoisir(images[p.n].id); }} onKeyDown={clavier} />
        {largeur > 0 && (
          <div className="selection" style={{ width: pas - ECART + 4, height: pasY - ECART + 4,
            transform: `translate(${(n % colonnes) * pas - 2.5}px, ${Math.floor(n / colonnes) * pasY - 2.5}px)` }} />
        )}
        {s && (
          <div className="bulle" style={{ left: Math.min(Math.max(s.x, 95), largeur - 95), top: s.y }}>
            <b>{pct(images[s.n].adventices[s.k])}</b> adventices<br />
            <b>{pct(images[s.n].culture[s.k])}</b> culture
            <small>{nomLisible(images[s.n].id)}</small>
          </div>
        )}
      </div>
      <div className="legende">
        <span>0 %</span><i className={`degrade ${teinte}`} /><span>{pct(max, 0)}</span>
        <span className="alerte"><i />zone en alerte</span>
      </div>
    </section>
  );
}
