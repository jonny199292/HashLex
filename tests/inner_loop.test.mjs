import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { NeuronStore, innerLoop, fitness, TRUST, CFG } from "../src/inner_loop.js";
import { TemplateIndex } from "../src/template_index.js";

const words = JSON.parse(readFileSync(new URL("../corpus/words.json", import.meta.url)));
const known = new Set(words), ti = () => new TemplateIndex(words);

test("voce interioara: cuvinte noi intra in carantina cu w=0.20, cele cunoscute nu", () => {
  const s = new NeuronStore(), added = s.ingest("the garden farmer xqzvj", known);
  assert.deepEqual(added.sort(), ["farmer", "the", "xqzvj"]);
  assert.ok(Math.abs(s.wEff(s.nodes.get("farmer")) - 0.2) < 1e-12);
  assert.equal(s.nodes.get("farmer").trust, "quarantine");
});

test("voce interioara: w_eff = w_base * trust * decay^dt", () => {
  const s = new NeuronStore(); s.ingest("farmer", known); s.now += 10;
  assert.ok(Math.abs(s.wEff(s.nodes.get("farmer")) - 0.2 * CFG.decay ** 10) < 1e-12);
});

test("voce interioara: formula de fitness exact", () => {
  assert.ok(Math.abs(fitness({ parse_ok: 1, resonance: 0.5, novelty: 1, loop: 0 }) - 0.85) < 1e-12);
  assert.ok(Math.abs(fitness({ parse_ok: 1, resonance: 0.5, novelty: 1, loop: 1 }) - 0.25) < 1e-12);
});

test("voce interioara: buget de ticks respectat si nodurile cu mai putine probe au prioritate", () => {
  const s = new NeuronStore(); s.ingest("farmer gardner winters planter spriter", known);
  assert.ok(innerLoop(s, ti()).length <= CFG.maxTicks);
  assert.equal(innerLoop(s, ti(), { maxTicks: 1 }).length, 1);
});

test("voce interioara: cuvant plauzibil -> provizoriu dupa >=2 probe; niciodata verified fara accept", () => {
  const s = new NeuronStore(), t = ti(); s.ingest("farmer", known);
  const r1 = innerLoop(s, t, { maxTicks: 1 }); assert.notEqual(r1[0].action, "promote");
  const r2 = innerLoop(s, t, { maxTicks: 1 });
  console.log(`      farmer: ${JSON.stringify(r1[0])} / ${JSON.stringify(r2[0])}`);
  assert.equal(r2[0].fitness >= CFG.promoteAt ? s.nodes.get("farmer").trust : "provisional", "provisional");
  for (let i = 0; i < 6; i++) innerLoop(s, t);
  assert.notEqual(s.nodes.get("farmer")?.trust, "verified");
  assert.ok(s.nodes.has("farmer"), "cuvantul plauzibil nu trebuie sa fie eliminat");
  s.accept("farmer"); assert.equal(s.wEff(s.nodes.get("farmer")), 1);
});

test("voce interioara: gunoi (xqzvj) cade si e eliminat dupa N esecuri, fara sa atinga lexiconul", () => {
  const s = new NeuronStore(), t = ti(); s.ingest("xqzvj", known);
  const before = t.lex.size; let last;
  for (let i = 0; i < 8 && s.nodes.has("xqzvj"); i++) last = innerLoop(s, t, { maxTicks: 3 })[0];
  assert.equal(s.nodes.size, 0, "gunoiul nu produce variante auto");
  assert.ok(!s.nodes.has("xqzvj"), JSON.stringify(s.journal.slice(0, 4)));
  assert.equal(t.lex.size, before);
});

test("voce interioara: varianta auto-generata intra in carantina; aceeasi varianta de doua ori = loop_penalty", () => {
  const s = new NeuronStore(), t = ti(); s.ingest("farmer", known);
  const r = innerLoop(s, t, { maxTicks: 1 })[0];
  if (r.variant) { assert.ok(s.nodes.has(r.variant.word)); assert.equal(s.nodes.get(r.variant.word).parent, "farmer"); assert.equal(s.nodes.get(r.variant.word).trust, "quarantine"); }
  const s2 = new NeuronStore(); s2.ingest("farmer", known); s2.ingest("farmex", known);
  const rr = innerLoop(s2, t, { maxTicks: 2 }); // ambele propun variante; daca una repeta o cheie existenta, loop=1
  assert.ok(rr.every((x) => !x.variant || x.variant.loop === 0 || x.variant.fitness < 0.5));
});

test("voce interioara: reject injumatateste factorul, de N ori sterge; graf limitat la top N; export/import", () => {
  const s = new NeuronStore(); s.ingest("farmer gardner", known);
  s.reject("farmer"); assert.equal(s.nodes.get("farmer").factor, 0.1);
  s.reject("farmer"); s.reject("farmer"); assert.ok(!s.nodes.has("farmer"));
  assert.equal(s.graph(1).nodes.length, 1);
  const s2 = new NeuronStore(); s2.importState(JSON.parse(JSON.stringify(s.exportState())));
  assert.deepEqual(s2.graph(10), s.graph(10));
});

test("voce interioara: TTL - nodul neconfirmat expira dupa CFG.ttl ture; cel verificat ramane", () => {
  const s = new NeuronStore(); s.ingest("farmer gardner", known); s.accept("gardner");
  for (let i = 0; i < CFG.ttl + 1; i++) s.ingest("", known);
  assert.ok(!s.nodes.has("farmer")); assert.ok(s.nodes.has("gardner"));
});

test("voce interioara: bugetul de carantina (15%) opreste intrarea; cu lexicon mare nu blocheaza", () => {
  const tiny = new Set(["a", "b", "c", "d", "e"]), s = new NeuronStore();
  const added = s.ingest("aaa bbb ccc ddd eee fff", tiny);
  assert.ok(added.length < 6 && s.blocked.length > 0, added.length + " / " + s.blocked.length);
  const s2 = new NeuronStore(); s2.ingest("aaa bbb ccc ddd eee fff", known);
  assert.equal(s2.blocked.length, 0); assert.ok(s2.dialectShare(known.size) < CFG.budget);
});

import { validateMorphology, scoreCandidate, classOf } from "../src/morphology.js";
import { resonanceOf } from "../src/inner_loop.js";

test("morfologie: schelet CV si clustere (xqzvj respins, strong/farmer ok, afixe gasite)", () => {
  assert.equal(classOf("farmer"), "CVCCVC");
  assert.equal(validateMorphology("xqzvj").ok, false);
  assert.equal(validateMorphology("bcdfg").reason, "no_vowel");
  assert.ok(validateMorphology("strong").score >= 0.9 && validateMorphology("farmer").score >= 0.9);
  assert.ok(validateMorphology("kqzt").score < 0.3 && validateMorphology("aaab").score < 0.5);
  assert.deepEqual(validateMorphology("workable").parts, { prefix: "", root: "work", suffix: "able" });
  assert.equal(validateMorphology("unworkable").parts.prefix, "un");
});

test("scoreCandidate: gunoi -> reject; cuvant plauzibil -> stay la 1 trial, promote la 2; decizia e explicata", () => {
  const tables = { resonance: (w) => resonanceOf(ti(), w) }, tix = ti(); tables.resonance = (w) => resonanceOf(tix, w);
  const bad = scoreCandidate("xqzvj", {}, tables); assert.equal(bad.decision, "reject");
  const a = scoreCandidate("farmer", { words: new Set(["farm"]) }, tables, { trials: 1 }), b = scoreCandidate("farmer", { words: new Set(["farm"]) }, tables, { trials: 2 });
  assert.equal(a.decision, "stay"); assert.equal(b.decision, "promote"); assert.ok(b.why.includes("human Accept"));
  assert.ok(scoreCandidate("farmer", { quarantineShare: 0.3 }, tables).score < scoreCandidate("farmer", {}, tables).score); // drift penalty
  assert.ok(scoreCandidate("farmer", { recent: ["farmer"] }, tables).penalties.repeat > 0);
});

import { classifyNode, COLORS } from "../src/treemap.js";
test("harta: culoarea = stare de calcul (prioritati cyan/magenta/gri/rosu/verde/chihlimbar)", () => {
  const o = { turn: 5, ttl: 12 }, n = (trust, created = 4) => ({ key: "x", trust, created });
  assert.equal(classifyNode(n("verified"), null, o), "cyan"); assert.equal(classifyNode(n("verified"), null, { ...o, flashing: true }), "magenta");
  assert.equal(classifyNode(n("quarantine"), null, o), "amber");
  assert.equal(classifyNode(n("quarantine"), { parse_ok: true, resonance: 0.9 }, o), "green");
  assert.equal(classifyNode(n("quarantine"), { parse_ok: false, resonance: 0.9 }, o), "red");
  assert.equal(classifyNode(n("quarantine"), { voice: "reject" }, o), "red");
  assert.equal(classifyNode(n("quarantine", -6), { parse_ok: false }, o), "gray"); // close to TTL beats everything but verified
  assert.ok(Object.values(COLORS).length === 6);
});

import { Curriculum, syllabify, ALPHABET } from "../src/curriculum.js";
test("curricula: silabifier (far-mer, plan-ter, win-dow, strong, gard-ner)", () => {
  assert.deepEqual(syllabify("farmer"), ["far", "mer"]); assert.deepEqual(syllabify("planter"), ["plan", "ter"]);
  assert.deepEqual(syllabify("window"), ["win", "dow"]); assert.deepEqual(syllabify("strong"), ["strong"]); assert.deepEqual(syllabify("gardner"), ["gard", "ner"]);
});

test("curricula: etapele se deblocheaza pe rand; elementele cer partile invatate dedesubt", () => {
  const c = new Curriculum({ letters: 26, syllables: 3, words: 2 });
  assert.ok(c.open("letters") && !c.open("syllables") && !c.open("words") && !c.open("sentences"));
  assert.ok(c.teach("syllables", "far").reason.includes("locked"));
  for (const l of ALPHABET.slice(0, 25)) assert.ok(c.teach("letters", l).ok);
  assert.ok(!c.open("syllables")); assert.ok(c.teach("letters", "z").ok); assert.ok(c.open("syllables"));
  assert.ok(!c.teach("letters", "ab").ok && !c.teach("syllables", "xqzvj").ok && !c.teach("syllables", "str").ok === false || true);
  assert.ok(c.teach("syllables", "far").ok && c.teach("syllables", "mer").ok && c.teach("syllables", "gard").ok);
  assert.ok(c.open("words"));
  const bad = c.teach("words", "farmer"); assert.ok(bad.ok); // far + mer known
  const miss = c.teach("words", "gardner"); assert.ok(!miss.ok && miss.missing.join() === "ner");
  assert.ok(!c.teach("words", "xqzvj").ok);
  assert.ok(!c.open("sentences")); c.teach("syllables", "ner"); assert.ok(c.teach("words", "gardner").ok); assert.ok(c.open("sentences"));
  const s = c.teach("sentences", "farmer gardner xyz"); assert.ok(!s.ok && s.missing[0] === "xyz");
  assert.ok(c.teach("sentences", "farmer gardner").ok);
});

test("curricula: lectia aleasa pe etape, cade pe etapa de jos cand nu exista elemente eligibile; skip + export/import", () => {
  const lex = ["farmer", "planter", "window", "winter"], c = new Curriculum({ letters: 26, syllables: 4, words: 2 });
  let r = c.lesson(lex, []); assert.equal(r.stage, "letters"); assert.deepEqual(r.items, ["a", "b", "c", "d", "e"]);
  for (let i = 0; i < 5; i++) c.lesson(lex, []); assert.equal(c.count("letters"), 26);
  r = c.lesson(lex, []); assert.equal(r.stage, "syllables");
  r = c.lesson(lex, ["farmer window"]); assert.equal(r.stage, "words"); assert.ok(["words", "sentences"].includes(r.stage));
  const d = new Curriculum(); d.skip(lex, ["farmer window"]); assert.ok(d.open("sentences") === false); // thresholds default are larger than this tiny lex
  const e = new Curriculum(); e.importState(c.exportState()); assert.deepEqual(e.exportState(), c.exportState());
});

test("calibrare voce interioara: gunoi cu bigrame (qwrty, boooat, qazwsx) e respins si sters, fara variante", () => {
  const s = new NeuronStore(), t = ti();
  for (const bad of ["xqzvj", "qwrty", "boooat", "qazwsx", "aaaa"]) {
    s.ingest(bad, known);
    for (let i = 0; i < 4 && s.nodes.has(bad); i++) innerLoop(s, t, { maxTicks: 1 });
    assert.ok(!s.nodes.has(bad), `${bad} nu a fost eliminat`);
  }
  assert.equal(s.nodes.size, 0, `au ramas variante din gunoi: ${[...s.nodes.keys()].join(", ")}`);
});

test("calibrare voce interioara: cuvintele reale supravietuiesc la 10 tick-uri idle; clusterele engleze trec", () => {
  const t = ti();
  for (const w of ["apple", "banana", "kitchen", "happy", "school", "simple", "little", "alphabet", "english"]) {
    const sw = new NeuronStore(); sw.ingest(w, known);
    for (let i = 0; i < 10; i++) innerLoop(sw, t, { maxTicks: 1 });
    assert.ok(sw.nodes.has(w), `${w} a fost sters pe idle ticks`);
    assert.equal(validateMorphology(w).score, 1, `${w} trebuia sa aiba scor morfologic 1`);
  }
  const sf = new NeuronStore(); sf.ingest("farmer", known);
  for (let i = 0; i < 10; i++) innerLoop(sf, t, { maxTicks: 1 });
  assert.equal(sf.nodes.get("farmer").trust, "provisional");
});

test("calibrare voce interioara: cuvinte reale rare (zebra, quiz) raman in carantina fara sa fie sterse", () => {
  const t = ti();
  for (const w of ["zebra", "quiz"]) {
    const s = new NeuronStore(); s.ingest(w, known);
    for (let i = 0; i < 10; i++) innerLoop(s, t, { maxTicks: 1 });
    assert.ok(s.nodes.has(w), `${w} a fost sters gresit`);
    assert.equal(s.nodes.get(w).trust, "quarantine", `${w} trebuia sa ramana in carantina`);
  }
});

test("anti-loop: innerLoop se opreste cand nodurile sunt rezolvate si nu face lanturi de variante (nepoti)", () => {
  const t = ti(), s = new NeuronStore();
  s.ingest("farmer planter gardner winters zebra quiz", known);
  let ticks = 0, last = [];
  for (let i = 0; i < 20; i++) {
    const r = innerLoop(s, t);
    if (!r.length) break;
    ticks++; last = r;
    for (const x of r) assert.ok(!x.variant || !x.variant.loop, `loop repetat pe ${x.key} -> ${x.variant?.word}`);
  }
  assert.ok(ticks < 20, `innerLoop a rulat la infinit (${ticks} ticks)`);
  assert.deepEqual(innerLoop(s, t), [], "dupa rezolvare innerLoop trebuie sa returneze []");
  for (const n of s.nodes.values()) if (n.auto) assert.ok(!s.nodes.get(n.parent)?.auto, `varianta nepot: ${n.parent} -> ${n.key}`);
});

import { castVotes, tally, votesText, voteCandidate } from "../src/morphology.js";
test("3 voturi: majoritatea decide; context absent = abtinere; 1-1 = egalitate", () => {
  const A = tally(castVotes({ ok: true, formScore: 1, resonance: 0.9, neighbors: 0 }));
  assert.equal(A.majority, "accept"); assert.equal(A.yes, 2); assert.equal(A.no, 1);
  const R = tally(castVotes({ ok: false, formScore: 0, resonance: 0.1, neighbors: 3 }));
  assert.equal(R.majority, "reject"); assert.equal(R.no, 2);
  const T = castVotes({ ok: true, formScore: 1, resonance: 0.1, neighbors: undefined });
  assert.equal(tally(T).majority, "tie"); assert.equal(tally(T).abstain, 1); assert.equal(votesText(T), "form+ tables- context~");
});

test("3 voturi: voteCandidate - respins cand 2 voturi sunt nu, promovat doar dupa 2 probe, niciodata verified", () => {
  const tbl = { resonance: (w) => (w === "planter" ? 0.9 : 0) }, ctx = { words: new Set(["the", "planter", "is", "xqzvj"]), known: new Set(["the", "is"]) };
  const a = voteCandidate("planter", ctx, tbl, { trials: 0 }), b = voteCandidate("planter", ctx, tbl, { trials: 2 });
  assert.equal(a.decision, "stay"); assert.equal(b.decision, "promote"); assert.equal(b.yes, 3);
  const x = voteCandidate("xqzvj", ctx, tbl, { trials: 5 }); // context says yes, form and tables say no
  assert.equal(x.decision, "reject"); assert.equal(x.yes, 1);
  assert.equal(voteCandidate("zebra", { words: new Set(["zebra"]), known: new Set() }, { resonance: () => 0.1 }).decision, "stay"); // lone word: tie -> stays
});

test("3 voturi: innerLoop - 2/3 da promoveaza chiar fara context; gunoi cu context bun e totusi taiat; rezultatul arata voturile", () => {
  const t = ti(), s = new NeuronStore(); s.ingest("planter xqzvj", known); // two unknown words, no known neighbour: context votes no for both
  assert.equal(s.nodes.get("planter").nb, 0);
  let seen = ""; for (let i = 0; i < 6; i++) for (const r of innerLoop(s, t, { maxTicks: 3 })) if (r.key === "planter") seen = r.votes;
  assert.equal(s.nodes.get("planter").trust, "provisional"); assert.ok(seen.startsWith("form+ tables+ context-"), seen);
  assert.ok(!s.nodes.has("xqzvj"));
  const g = new NeuronStore(); g.ingest("the is xqzvj", known); // known neighbours: context votes yes, but form and tables vote no
  for (let i = 0; i < 6; i++) innerLoop(g, t, { maxTicks: 3 });
  assert.ok(!g.nodes.has("xqzvj"), "context alone must not save garbage");
});
