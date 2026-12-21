// Morfologie invatata din feedback: compune radacina + sufix; logit = pondere pe (ultima litera a radacinii) + pondere pe (radacina).
// Modelul nu stie ce forme sunt valide: aceasta stie doar "profesorul" (functia de feedback, in afara modelului).
export class MorphLM {
  constructor({ suffixes, eta = 0.8, T = 1 }) {
    this.suffixes = [...suffixes]; this.eta = eta; this.T = T;
    this.feat = new Map(); this.root = new Map(); // cheie -> Float64Array(suffixes) ; fara intrari = 0
    this.log = [];
  }
  _w(m, key) { let w = m.get(key); if (!w) m.set(key, (w = new Float64Array(this.suffixes.length))); return w; }
  featureOf(root) { return root[root.length - 1]; }
  probs(root) {
    const f = this._w(this.feat, this.featureOf(root)), r = this._w(this.root, root);
    const z = this.suffixes.map((_, i) => (f[i] + r[i]) / this.T), mx = Math.max(...z), e = z.map((x) => Math.exp(x - mx)), s = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / s);
  }
  propose(root, rnd) { // esantionare din probabilitati
    const p = this.probs(root); let r = rnd(), i = p.length - 1;
    for (let k = 0; k < p.length; k++) if ((r -= p[k]) < 0) { i = k; break; }
    return { root, suffix: this.suffixes[i], form: root + this.suffixes[i], probs: p };
  }
  // kind: "accept" | "reject" (gradient de politica cu recompensa +1/-1) | "fix" (profesorul da sufixul corect: gradient de entropie incrucisata)
  feedback(root, suffix, kind, correct = null) {
    const p = this.probs(root), upd = [];
    const target = kind === "fix" ? this.suffixes.indexOf(correct) : this.suffixes.indexOf(suffix);
    if (target < 0) throw new Error("sufix necunoscut");
    const sign = kind === "reject" ? -1 : 1;
    for (const [name, m, key] of [["feat", this.feat, this.featureOf(root)], ["root", this.root, root]]) {
      const w = this._w(m, key);
      this.suffixes.forEach((_, i) => {
        const d = this.eta * sign * ((i === target ? 1 : 0) - p[i]);
        if (d !== 0) { w[i] += d; upd.push({ table: name, key, suffix: this.suffixes[i], delta: d }); }
      });
    }
    this.log.push({ root, suffix, kind, correct, updates: upd });
    return upd;
  }
  exportState() { return { suffixes: this.suffixes, feat: [...this.feat].map(([k, w]) => [k, [...w]]), root: [...this.root].map(([k, w]) => [k, [...w]]) }; }
  importState(s) {
    if (JSON.stringify(s.suffixes) !== JSON.stringify(this.suffixes)) throw new Error("sufixe diferite");
    this.feat = new Map(s.feat.map(([k, w]) => [k, Float64Array.from(w)])); this.root = new Map(s.root.map(([k, w]) => [k, Float64Array.from(w)]));
  }
}
