import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { DocIndex, answer, stem, contentStems, tokens } from "../src/rag.js";

const docs = JSON.parse(readFileSync(new URL("../corpus/docs_en.json", import.meta.url), "utf8")), idx = new DocIndex(docs);
const sentenceWins = (a) => a.slice(0, Math.max(1, a.length - 2)).map((_, i) => a.slice(i, i + 3).join(" "));

test("rag: tokenizare si radacini - cuvintele de umplutura cad, pluralul se unifica", () => {
  assert.deepEqual(contentStems("What does the CPUs do?"), ["cpu", "do"].filter((w) => w !== "do"));
  assert.equal(stem("processors"), "processor"); assert.equal(stem("batteries"), "battery"); assert.equal(stem("glass"), "glass");
  assert.ok(tokens("A b-c").length === 3);
});

test("rag: retrieval - intrebarea ajunge la pasajul potrivit (cpu, backup, ssd) cu scor si acoperire", () => {
  const top = (q) => idx.search(q).hits[0];
  assert.equal(top("what does the cpu do").id, "cpu");
  assert.equal(top("how do i protect my files when a disk breaks").id, "backup");
  assert.equal(top("which disk has no moving parts").id, "ssd");
  const h = idx.search("what does the cpu do").hits[0]; assert.ok(h.coverage >= 0.5 && h.score > 0);
  assert.ok(idx.search("what does the cpu do").hits.length <= 3);
});

test("rag: fara raspuns - subiect absent din documente => no_answer, nu text inventat", () => {
  for (const q of ["who won the football match yesterday", "cpu football match", "hello how are you", "what is the capital of france"]) {
    const a = answer(idx, q); assert.equal(a.status, "no_answer", q); assert.equal(a.text, ""); assert.deepEqual(a.sources, []);
  }
});

test("rag: raspunsul e ancorat - orice fereastra de 3 cuvinte exista in propozitiile regasite, cu surse citate", () => {
  for (const q of ["what does the cpu do", "what is an ssd", "why do I need a backup", "how does a router work", "what is a bug", "tell me about encryption"]) {
    const a = answer(idx, q); assert.equal(a.status, "ok", q);
    const src = a.sources.map((s) => tokens(s.sentence).join(" ")).join(" | "), out = tokens(a.text);
    for (let i = 0; i + 2 < out.length; i++) assert.ok(src.includes(out.slice(i, i + 3).join(" ")), `${q}: fereastra "${out.slice(i, i + 3).join(" ")}" nu e in sursele regasite`);
    assert.ok(a.cited.length >= 1 && a.cited.every((n) => a.sources.some((s) => s.n === n)));
    assert.match(a.text, /[.?!]$/);
  }
  assert.match(answer(idx, "what does the cpu do").text, /central processor/);
});

test("rag: ablatie - fara documentul cpu intrebarea nu mai are raspuns de la cpu; fara hardcoding in sursa", () => {
  const without = new DocIndex(docs.filter((d) => d.id !== "cpu")), a = answer(without, "what does the cpu do");
  assert.ok(a.status === "no_answer" || !a.sources.some((s) => s.id === "cpu"));
  const src = readFileSync(new URL("../src/rag.js", import.meta.url), "utf8");
  assert.ok(!/central processor|spinning platters|flash memory/i.test(src), "sursa contine fraze din documente");
});

test("rag: determinism, add() la runtime face un pasaj gasibil, scor pe acoperire", () => {
  assert.deepEqual(answer(idx, "what is an ssd"), answer(idx, "what is an ssd"));
  const mine = new DocIndex(docs); assert.equal(answer(mine, "what is a zebra").status, "no_answer");
  mine.add({ id: "zebra", title: "Zebra", text: "A zebra is an animal with black and white stripes." });
  const a = answer(mine, "what is a zebra"); assert.equal(a.status, "ok"); assert.equal(a.sources[0].id, "zebra"); assert.match(a.text, /stripes/);
  assert.equal(idx.search("cpu football match").hits.length, 0);
});
