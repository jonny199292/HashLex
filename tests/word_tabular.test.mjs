import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { WordLM } from "../src/word_tabular.js";
import { TabularLM } from "../src/tabular.js";

const items = JSON.parse(readFileSync(new URL("../corpus/defs.json", import.meta.url)));
const wm = new WordLM().train(items);
const sentenceOf = (topic) => items.find((x) => x.ctx === `definitie:${topic}`).text;

test("cuvinte: din subiect + 'este' iese definitia exacta, dar doar prin tabele", () => {
  for (const it of items) {
    const topic = it.ctx.split(":")[1];
    assert.equal(wm.generate("este", it.ctx).text, it.text, topic);
  }
});

test("cuvinte: ctx decide - acelasi prefix 'este', alt subiect, alt raspuns (tabela de context)", () => {
  const a = wm.generate("este", "definitie:ram"), b = wm.generate("este", "definitie:cpu");
  assert.equal(a.text, sentenceOf("ram"));
  assert.notEqual(a.text, b.text);
  assert.ok(a.steps[0].parts.some((p) => p.table === "ctx"));
});

test("cuvinte: coerenta - orice fereastra de 3 cuvinte din rezultat exista in corpus; se termina cu '.'", () => {
  const win = new Set(); for (const it of items) { const w = it.text.split(" "); for (let i = 0; i + 3 <= w.length; i++) win.add(w.slice(i, i + 3).join(" ")); }
  const r = wm.generate("este", "definitie:gpu"), w = r.text.split(" ");
  for (let i = 0; i + 3 <= w.length; i++) assert.ok(win.has(w.slice(i, i + 3).join(" ")), w.slice(i, i + 3).join(" "));
  assert.equal(w[w.length - 1], "."); assert.equal(r.stop, "eos");
});

test("cuvinte: cuvant sau context necunoscut = eroare; fara guard modelul poate repeta/termina prost", () => {
  assert.throws(() => wm.generate("zzz", "definitie:cpu"), /cuvant necunoscut/);
  assert.throws(() => wm.generate("este", "definitie:nu_exista"), /context necunoscut/);
});

test("A vs B: modelul pe litere (fara context) nu poate distinge subiectele, cel pe cuvinte da", () => {
  const ch = new TabularLM().train(items.map((x) => x.text));
  const charOut = ch.generate("este ").text; // aceeasi iesire indiferent de subiect: nu are cum sa primeasca ctx
  const ok = ["ram", "cpu", "gpu", "ssd"].filter((t) => charOut.trim() === sentenceOf(t)).length;
  assert.ok(ok <= 1, "modelul pe litere nu poate potrivi mai multe subiecte cu o singura iesire");
  const wordOk = ["ram", "cpu", "gpu", "ssd"].filter((t) => wm.generate("este", `definitie:${t}`).text === sentenceOf(t)).length;
  assert.equal(wordOk, 4);
});

const dead = [{ ctx: "c:a", text: "x x ." }, { ctx: "c:b", text: "x y ." }];
test("atentie moale: taierea dura da fundatura, penalizarea o evita", () => {
  assert.equal(new WordLM().train(dead).generate("x", "c:a").text, "x y ."); // fara atentie: x e respins de guard, y vine din alte tabele
  const hard = new WordLM({ soft: 0 }).train(dead).generate("x", "c:a");
  assert.equal(hard.stop, "no_context"); assert.equal(hard.text, "x");
  const soft = new WordLM({ soft: 0.1 }).train(dead).generate("x", "c:a");
  assert.equal(soft.text, "x y ."); assert.equal(soft.stop, "eos");
  assert.ok(soft.steps[0].a === 0.1 && soft.steps[0].score > 0);
});

test("atentie moale pe corpusul de definitii: aceleasi rezultate, trace cu a/ordersMatched/maxLevel", () => {
  const sm = new WordLM({ soft: 0.1 }).train(items);
  for (const it of items) assert.equal(sm.generate("este", it.ctx).text, it.text);
  const st = sm.generate("este", "definitie:cpu").steps[0];
  assert.ok(st.a === 1 && st.ordersMatched >= 2 && st.maxLevel === 3);
});

test("clasament in trepte: la scor egal decid rezonanta, specificitatea, frecventa, id", () => {
  const w = new WordLM().train([{ ctx: "k:1", text: "p q ." }, { ctx: "k:1", text: "p r ." }, { ctx: "k:2", text: "p r ." }]);
  assert.equal(w.generate("p", "k:1").text, "p r ."); // r are frecventa globala mai mare decat q
  assert.deepEqual(w.generate("p", "k:1"), w.generate("p", "k:1"));
});
