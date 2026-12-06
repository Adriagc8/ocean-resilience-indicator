// Pure computations of the results page; no DOM. Tested by tests/web_check.mjs.

export function ori(h, w) {
  const n = h.C.length, v = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = h.C[i] ** w.C * h.S[i] ** w.S * h.R[i] ** w.R;
  return v;
}

export function ranks(x) {
  const idx = Array.from(x, (_, i) => i).sort((a, b) => x[a] - x[b]);
  const r = new Float64Array(x.length);
  for (let i = 0; i < idx.length;) {
    let j = i;
    while (j + 1 < idx.length && x[idx[j + 1]] === x[idx[i]]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) r[idx[k]] = avg;
    i = j + 1;
  }
  return r;
}

export function spearman(x, y) {
  const xs = [], ys = [];
  for (let i = 0; i < x.length; i++) {
    if (x[i] == null || y[i] == null || Number.isNaN(x[i]) || Number.isNaN(y[i])) continue;
    xs.push(x[i]); ys.push(y[i]);
  }
  const a = ranks(xs), b = ranks(ys), n = a.length;
  let ma = 0, mb = 0;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - ma, db = b[i] - mb;
    sab += da * db; saa += da * da; sbb += db * db;
  }
  return sab / Math.sqrt(saa * sbb);
}

export function median(a) {
  const s = Float64Array.from(a).sort(), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Median per cell and year, then median over years (as in the thesis map).
export function cellMap(v, cell, year, nCells) {
  const groups = new Map();
  for (let i = 0; i < v.length; i++) {
    if (v[i] == null) continue;
    const k = cell[i] * 10000 + year[i];
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(v[i]);
  }
  const perCell = Array.from({ length: nCells }, () => []);
  for (const [k, vals] of groups) perCell[Math.floor(k / 10000)].push(median(vals));
  return perCell.map(a => (a.length ? median(a) : null));
}

export function hauls(cell, nCells) {
  const n = new Array(nCells).fill(0);
  for (const c of cell) n[c]++;
  return n;
}
