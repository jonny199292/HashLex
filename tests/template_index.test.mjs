import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { TemplateIndex, skeleton } from "../src/template_index.js";

const words = JSON.parse(readFileSync(new URL("../corpus/words.json", import.meta.url)));
const mk = () => new TemplateIndex(words);

test("sablon: far%%%%% (8 litere) si Fr%%%%, fara diferenta de majuscule; lungimea conteaza", () => {
  const t = mk();
  assert.deepEqual(t.match("far%%%%%"), ["farewell", "farmland", "farmyard", "farthest", "farthing"]);
  assert.ok(t.match("Fr%%%%").includes("france") && t.match("Fr%%%%").includes("friend") && !t.match("Fr%%%%").includes("farewell"));
  assert.ok(!t.match("far%%%%").includes("farewell"));
});

test("masca de biti: has / forbid reduc ambiguitatea (Fr%%%% -> mai putini candidati)", () => {
  const t = mk(), all = t.match("Fr%%%%").length;
  const withE = t.match("Fr%%%%", { has: "e" }).length, withEN = t.match("Fr%%%%", { has: "en" }).length, noE = t.match("Fr%%%%", { forbid: "e" }).length;
  assert.ok(all > withE && withE > withEN && withEN >= 1, `${all} ${withE} ${withEN}`);
  assert.equal(withE + noE, all);
  assert.equal(skeleton("farewell").split("|")[0], "8");
});

test("metrica: prefix de 2 litere + literele din interior ca masca -> nimereste cuvantul corect", () => {
  const t = mk(); let hit = 0, n = 0, left = 0;
  for (const w of words) {
    const has = [...new Set(w.slice(2))].join(""), r = t.complete(w.slice(0, 2) + "%".repeat(w.length - 2), { has, K: 1 });
    n++; left += r.after_mask; if (r.results[0]?.word === w) hit++;
  }
  console.log(`      top-1 ${hit}/${n}, candidati ramasi dupa masca (medie) ${(left / n).toFixed(2)}`);
  assert.ok(hit / n >= 0.9 && left / n < 2);
});

test("cuvinte noi: sablon fara niciun cuvant cunoscut -> formeaza cuvinte care respecta sablonul", () => {
  const t = mk(), r = t.complete("zq%%%%", {});
  assert.equal(r.after_mask, 0);
  assert.ok(r.results.length >= 3);
  for (const x of r.results) { assert.equal(x.source, "generated"); assert.ok(x.novel); assert.match(x.word, /^zq[a-z]{4}$/); }
  const g = t.complete("fr%%%%", { has: "z", forbid: "e" }); // niciun cuvant din lexicon nu are z+fr; generatul respecta mastile
  for (const x of g.results) { assert.ok(x.word.includes("z")); assert.ok(!x.word.includes("e")); }
});

test("invata si forme gresite: 'farewel' intra in lexicon si in model, fara validare", () => {
  const t = mk(), before = t.wordScore("farewel").total;
  for (let i = 0; i < 3; i++) t.learn("farewel");
  assert.ok(t.lex.get("farewel").status === "learned");
  assert.ok(t.wordScore("farewel").total > before, "modelul a memorat forma gresita");
  assert.ok(t.complete("far%%%%").results.some((x) => x.word === "farewel"));
});

test("tabel de corectii: gresit -> corect; forma gresita iese din modele, cea corecta e intarita", () => {
  const t = mk(); for (let i = 0; i < 3; i++) t.learn("farewel");
  const learned = t.wordScore("farewel").total, good = t.wordScore("farewell").total;
  t.correct("farewel", "farewell");
  assert.equal(t.corrections.get("farewel"), "farewell");
  assert.ok(t.wordScore("farewel").total < learned, "scorul formei gresite scade dupa corectie");
  assert.ok(t.wordScore("farewell").total >= good - 1e-9);
  assert.ok(!t.complete("far%%%%").results.some((x) => x.word === "farewel"));
  const r = t.complete("far%%%%%").results.find((x) => x.word === "farewell");
  assert.ok(r && r.source === "lexicon");
});

test("corectia se aplica si pe cuvinte generate (tabel gresit -> corect)", () => {
  const t = mk(); t.correct("zqabcd", "zqabce");
  const r = t.complete("zqabc%", { K: 20 });
  assert.ok(!r.results.some((x) => x.word === "zqabcd"));
  const fixed = r.results.find((x) => x.word === "zqabce");
  if (fixed) assert.ok(fixed.novel || fixed.count > 0);
});

test("cuvant invalid = eroare; export/import pastreaza lexiconul si corectiile; determinism", () => {
  const t = mk(); assert.throws(() => t.learn("Ab1"), /cuvant invalid/);
  t.learn("farewel"); t.correct("farewel", "farewell");
  const t2 = new TemplateIndex([]); t2.importState(JSON.parse(JSON.stringify(t.exportState())));
  assert.deepEqual(t2.complete("far%%%%%"), t.complete("far%%%%%"));
  assert.deepEqual(mk().complete("fr%%%%"), mk().complete("fr%%%%"));
});
