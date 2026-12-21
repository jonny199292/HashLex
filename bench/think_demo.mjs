// Bucla de gandire cu trace. Rulare: node bench/think_demo.mjs
import { TabularLM } from "../src/tabular.js";
import { think } from "../src/thinking.js";
const lm = new TabularLM().train(["ha ha ha ha ha ha"]);
console.log("greedy :", JSON.stringify(lm.generate("ha").text.slice(0, 40)), "...");
const r = think(lm, "ha", { rules: [{ type: "no_cycle", maxRepeat: 2, maxPeriod: 4 }] });
console.log("gandire:", JSON.stringify(r.text), r.status, `expansions=${r.expansions}`);
for (const e of r.trace.slice(-4)) console.log(JSON.stringify(e));
