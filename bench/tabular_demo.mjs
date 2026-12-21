// Procente per litera. Rulare: node bench/tabular_demo.mjs [prefix] [T]
import { TabularLM, DEMO_CORPUS } from "../src/tabular.js";
const [prefix = "he", T = "0.15"] = process.argv.slice(2);
const m = new TabularLM().train(DEMO_CORPUS);
const ids = [...prefix].map((c) => m._enc(c)); let pos = 0; for (const id of ids) pos = m._adv(pos, id);
for (let n = 0; n < 30; n++) {
  const ps = m.probs(ids, pos, Number(T)); if (!ps.length) break;
  console.log(JSON.stringify([...prefix, ...ids.slice(prefix.length).map((i) => m.id2sym[i])].join("")).padEnd(16) + ps.slice(0, 3).map((p) => `${p.symbol === "<eos>" ? "EOS" : JSON.stringify(p.symbol)} ${(p.prob * 100).toFixed(1)}%`).join("   "));
  if (ps[0].sym === 1) break; ids.push(ps[0].sym); pos = m._adv(pos, ps[0].sym);
}
