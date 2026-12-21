import { test, assert } from "./harness.mjs";
import { parseDuckDuckGoHtml, parseRedditJson, searchDuckDuckGo, searchReddit, searchWikipedia, searchAuto, extractFacts, cleanDdgUrl } from "../src/websearch.js";
import { WordLM } from "../src/word_tabular.js";

const DDG_FIXTURE = `
<div class="results">
  <div class="result results_links">
    <div class="result__body links_main links_deep">
      <h2 class="result__title">
        <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FLua&amp;rut=1">Lua &amp; Scripting</a>
      </h2>
      <a class="result__snippet">Lua is a <b>lightweight</b> scripting language designed for embedded use.</a>
    </div>
  </div>
  <div class="result results_links">
    <div class="result__body links_main links_deep">
      <h2 class="result__title">
        <a class="result__a" href="https://www.reddit.com/r/lua/comments/abc/why_lua/">Why Lua?</a>
      </h2>
      <div class="result__snippet">Developers like Lua because it is fast &amp; tiny.</div>
    </div>
  </div>
</div>`;

test("websearch: parseaza DuckDuckGo HTML, desface uddg si decodeaza entitati", () => {
  assert.equal(cleanDdgUrl("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1"), "https://example.com/a?b=1");
  const { blocked, results } = parseDuckDuckGoHtml(DDG_FIXTURE, 5);
  assert.equal(blocked, false);
  assert.equal(results.length, 2);
  assert.equal(results[0].url, "https://en.wikipedia.org/wiki/Lua");
  assert.equal(results[0].title, "Lua & Scripting");
  assert.equal(results[0].snippet, "Lua is a lightweight scripting language designed for embedded use.");
  assert.equal(results[1].title, "Why Lua?");
});

test("websearch: detecteaza pagina anti-bot/CAPTCHA si se opreste curat", async () => {
  const challenge = `<html><div class="anomaly-modal">Bots use DuckDuckGo</div></html>`;
  const fakeFetch = async () => ({ ok: true, status: 200, text: async () => challenge });
  const r = await searchDuckDuckGo("lua", { fetchImpl: fakeFetch });
  assert.equal(r.ok, false);
  assert.equal(r.blocked, true);
  assert.deepEqual(r.results, []);
});

test("websearch: redditOnly adauga site:reddit.com in query", async () => {
  let seen = "";
  const fakeFetch = async (url) => { seen = url; return { ok: true, status: 200, text: async () => DDG_FIXTURE }; };
  const r = await searchDuckDuckGo("unreal engine", { redditOnly: true, fetchImpl: fakeFetch });
  assert.equal(r.ok, true);
  assert.ok(seen.includes("site%3Areddit.com"), seen);
});

test("websearch: Reddit JSON parsing si fallback la DuckDuckGo cand Reddit da 429", async () => {
  const sample = { data: { children: [{ data: { title: "UE5 tips", permalink: "/r/unrealengine/comments/1/ue5_tips/", selftext: "Disable Lumen for high FPS on low-end GPUs.", subreddit: "unrealengine", score: 42 } }] } };
  const p = parseRedditJson(sample, 5);
  assert.equal(p.length, 1);
  assert.equal(p[0].url, "https://www.reddit.com/r/unrealengine/comments/1/ue5_tips/");
  assert.equal(p[0].subreddit, "r/unrealengine");

  const fake429 = async (url) => url.includes("reddit.com/search.json")
    ? { ok: false, status: 429, text: async () => "rate limited" }
    : { ok: true, status: 200, text: async () => DDG_FIXTURE };
  const fb = await searchReddit("lua", { fetchImpl: fake429 });
  assert.equal(fb.ok, true);
  assert.equal(fb.source, "reddit-ddg");
  assert.equal(fb.results.length, 2);
});

test("websearch: extractFacts hraneste WordLM si permite recall", () => {
  const { results } = parseDuckDuckGoHtml(DDG_FIXTURE, 5);
  const facts = extractFacts(results, { maxFacts: 2, maxWords: 12 });
  assert.ok(facts.length >= 1);
  const wm = new WordLM({ soft: 0.1 }).train([{ ctx: "topic:lua", text: facts[0].join(" ") + " ." }]);
  const g = wm.generate("lua", "topic:lua", { maxLen: 20 });
  assert.ok(g.text.includes("lightweight"));
});

test("websearch: Wikipedia API si fallback automat din searchAuto cand DDG da bot check", async () => {
  const wikiPayload = { query: { search: [{ title: "Rust (programming language)", snippet: "Rust is a <span class=\"searchmatch\">general-purpose</span> programming language focused on safety." }] } };
  const fake = async (url) => url.includes("duckduckgo.com")
    ? { ok: true, status: 200, text: async () => `<div class="anomaly-modal">Bots use DuckDuckGo</div>` }
    : { ok: true, status: 200, json: async () => wikiPayload };
  const w = await searchWikipedia("rust", { fetchImpl: fake });
  assert.equal(w.ok, true);
  assert.equal(w.results[0].url, "https://en.wikipedia.org/wiki/Rust_(programming_language)");
  assert.equal(w.results[0].snippet, "Rust is a general-purpose programming language focused on safety.");
  const a = await searchAuto("rust", { fetchImpl: fake });
  assert.equal(a.ok, true);
  assert.equal(a.source, "wikipedia");
  assert.ok(a.note.includes("bot check"));
});
