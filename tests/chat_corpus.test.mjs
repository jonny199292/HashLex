import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { WordLM } from "../src/word_tabular.js";
import { TemplateIndex } from "../src/template_index.js";
import { NeuronStore, innerLoop } from "../src/inner_loop.js";

const rd = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const base = rd("../corpus/base_en.json");
const chat = rd("../corpus/chat_en.json");
const defs = rd("../corpus/defs_en.json");

test("vocabular de baza: base_en.json are >= 500 cuvinte unice curate si acopera cuvinte basic", () => {
  assert.ok(base.length >= 500, `prea putine cuvinte: ${base.length}`);
  assert.equal(base.length, new Set(base).size, "duplicate in base_en.json");
  for (const w of base) assert.ok(/^[a-z]+$/.test(w), `cuvant invalid: ${w}`);
  for (const must of ["yes", "no", "good", "bad", "morning", "night", "water", "food", "house", "cat", "dog", "time", "day", "please", "sorry", "love", "like", "help", "know", "speak", "english", "alphabet", "number", "one", "two", "three", "ten", "red", "blue", "green"]) {
    assert.ok(base.includes(must), `lipseste cuvantul de baza: ${must}`);
  }
});

test("chat_en.json + defs_en.json: WordLM genereaza raspunsuri valide pentru toate intentiile si definitiile", () => {
  const items = [...defs, ...Object.entries(chat).flatMap(([ctx, lines]) => lines.map((text) => ({ ctx: "chat:" + ctx, text })))];
  const wm = new WordLM({ soft: 0.1 }).train(items);
  for (const d of defs) {
    const g = wm.generate("is", d.ctx, { maxLen: 40 });
    assert.equal(g.stop, "eos", `${d.ctx} nu s-a oprit la eos`);
    assert.equal(g.text, d.text, d.ctx);
  }
  for (const [ctx, lines] of Object.entries(chat)) {
    const pre = lines[0].split(" ").slice(0, 2).join(" ");
    const g = wm.generate(pre, "chat:" + ctx, { maxLen: 40 });
    assert.equal(g.stop, "eos", `chat:${ctx} nu s-a oprit la eos`);
    assert.ok(/[.?]$/.test(g.text), `chat:${ctx} fara punctuatie finala: ${g.text}`);
  }
});

test("calibrare inner voice cu base_en.json extins: gunoiul e eliminat fara variante", () => {
  const ti = new TemplateIndex(base.filter((w) => w.length >= 2)), known = new Set(base);
  for (const bad of ["xqzvj", "qwrty", "boooat", "qazwsx", "aaaa", "kqzt", "zxcvb"]) {
    const s = new NeuronStore(); s.ingest(bad, known);
    for (let i = 0; i < 4 && s.nodes.has(bad); i++) innerLoop(s, ti, { maxTicks: 1 });
    assert.ok(!s.nodes.has(bad), `${bad} nu a fost eliminat cu lexiconul extins`);
    assert.equal(s.nodes.size, 0, `au ramas variante din ${bad}: ${[...s.nodes.keys()].join(", ")}`);
  }
});
