export const nombre = (v, d = 1) => v.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
export const pct = (v, d = 1) => `${nombre(v, d)} %`;
export const moyenne = (t) => t.reduce((s, v) => s + v, 0) / t.length;

const MOIS = { "05": "mai", "06": "juin" };
export const dateLisible = (d) => {
  const [mois, jour] = d.split("-");
  return `${Number(jour)} ${MOIS[mois] ?? mois}`;
};

// "05-15_00052_P0030859" -> "Image 52, photo P0030859"
export const nomLisible = (id) => {
  const [, numero, photo] = id.split("_");
  return `Image ${Number(numero)}, photo ${photo}`;
};
