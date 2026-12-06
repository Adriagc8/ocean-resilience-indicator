// node tests/web_check.mjs : the page's JavaScript reproduces the thesis numbers
import { readFileSync } from "node:fs";
import { ori, spearman, cellMap } from "../docs/ori.js";
const d = JSON.parse(readFileSync(new URL("../docs/data.json", import.meta.url)));
const h = d.hauls, nC = d.cells.lat.length;
const expect = { W4: [0.054, 0.359, 0.056], W5: [0.204, 0.449, 0.243] };
let ok = true;
for (const [k, want] of Object.entries(expect)) {
  const v = ori(h, d.weights[k]);
  const got = ["lfi", "mean_len", "mml"].map(i => +spearman(v, h[i]).toFixed(3));
  const pass = got.every((g, j) => Math.abs(g - want[j]) < 0.0015);
  ok &&= pass; console.log(k, got, pass ? "OK" : `FAIL (want ${want})`);
}
const m4 = cellMap(ori(h, d.weights.W4), h.cell, h.year, nC), m2 = cellMap(ori(h, d.weights.W2), h.cell, h.year, nC);
const r = spearman(m2, m4); console.log("cells", nC, "rho W2-W4 cells", r.toFixed(3));
process.exit(ok ? 0 : 1);
