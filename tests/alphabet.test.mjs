import { readFileSync } from "node:fs";
import { test, assert } from "./harness.mjs";
import { TabularLM } from "../src/tabular.js";
import { WordLM } from "../src/word_tabular.js";
import { ALPHABET } from "../src/curriculum.js";

const alphaCorpus = JSON.parse(readFileSync(new URL("../corpus/alphabet_en.json", import.meta.url), "utf8"));
const defsEn = JSON.parse(readFileSync(new URL("../corpus/defs_en.json", import.meta.url), "utf8"));

test("alfabet: TabularLM antrenat pe alphabet_en.json cunoaste toate cele 26 de litere si completeaza a..z", () => {
  const lm = new TabularLM().train(alphaCorpus);
  for (const ch of ALPHABET) assert.ok(lm.sym2id.has(ch), `lipseste litera: ${ch}`);
  assert.equal(lm.generate("a").text, "a b c d e f g h i j k l m n o p q r s t u v w x y z");
  assert.equal(lm.generate("a b").text, "a b c d e f g h i j k l m n o p q r s t u v w x y z");
  assert.equal(lm.generate("ab").text, "abcdefghijklmnopqrstuvwxyz");
  assert.equal(lm.generate("m").text, "m n o p q r s t u v w x y z");
  assert.equal(lm.generate("w x").text, "w x y z");
  assert.equal(lm.generate("z").stop, "eos");
});

test("alfabet: WordLM cu defs_en.json raspunde complet la definition:alphabet (maxLen >= 28)", () => {
  const wm = new WordLM({ soft: 0.1 }).train(defsEn);
  const g = wm.generate("is", "definition:alphabet", { maxLen: 40 });
  assert.equal(g.stop, "eos");
  assert.equal(g.text, "is a b c d e f g h i j k l m n o p q r s t u v w x y z .");
});
