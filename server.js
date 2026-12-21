// HashLex shared server: static files + one shared quarantine store that the inner voice works on in the background.
// Zero dependencies. Env: PORT (3000), HOST (127.0.0.1), ADMIN_TOKEN (enables /api/accept and /api/reject).
import http from "node:http";
import { readFileSync, writeFileSync, renameSync, existsSync, mkdirSync, createReadStream, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { NeuronStore, innerLoop, CFG, resonanceOf } from "./src/inner_loop.js";
import { TemplateIndex } from "./src/template_index.js";
import { voteCandidate, votesText } from "./src/morphology.js";
import { searchDuckDuckGo, searchReddit, searchWikipedia, searchAuto, extractFacts, summarizeResults } from "./src/websearch.js";

const root = path.dirname(fileURLToPath(import.meta.url)), DATA = path.join(root, "data"), FILE = path.join(DATA, "state.json");
const PORT = +(process.env.PORT ?? 3000), HOST = process.env.HOST ?? "127.0.0.1", ADMIN = process.env.ADMIN_TOKEN ?? "";
const rd = (f) => JSON.parse(readFileSync(path.join(root, f), "utf8"));
const defs = rd("corpus/defs_en.json").flatMap((x) => x.text.split(" ")), LEX = [...new Set([...rd("corpus/words.json"), ...rd("corpus/base_en.json"), ...defs].filter((w) => /^[a-z]+$/.test(w)))];
const KNOWN = new Set(LEX), ti = new TemplateIndex(LEX);

const store = new NeuronStore(); let dirty = false, ticks = 0;
if (existsSync(FILE)) { try { store.importState(JSON.parse(readFileSync(FILE, "utf8"))); console.log(`state loaded: ${store.nodes.size} nodes, turn ${store.now}`); } catch (e) { console.error("state file unreadable, starting empty:", e.message); } }
const save = () => { if (!dirty) return; mkdirSync(DATA, { recursive: true }); writeFileSync(FILE + ".tmp", JSON.stringify(store.exportState())); renameSync(FILE + ".tmp", FILE); dirty = false; };

// rate limit per client (kept in memory only, never written to disk)
const hits = new Map(), LIMIT = 20, WINDOW = 60_000;
const allowed = (k) => { const now = Date.now(), a = (hits.get(k) ?? []).filter((t) => now - t < WINDOW); if (a.length >= LIMIT) { hits.set(k, a); return false; } a.push(now); hits.set(k, a); return true; };
setInterval(() => { const now = Date.now(); for (const [k, a] of hits) if (!a.some((t) => now - t < WINDOW)) hits.delete(k); }, 60_000).unref();

function say(text) {
  const toks = (String(text).toLowerCase().match(/[a-z]+/g) ?? []).filter((w) => w.length <= 20).slice(0, 20);
  const added = store.ingest(toks.join(" "), KNOWN), verdicts = [];
  for (const w of added) {
    store.touch("input", w);
    const j = voteCandidate(w, { words: new Set(toks), known: KNOWN }, { resonance: (x) => resonanceOf(ti, x) }, { trials: 0 });
    if (j.decision === "reject") store.reject(w); verdicts.push({ word: w, votes: votesText(j.votes), decision: j.decision });
  }
  dirty = true; return { turn: store.now, added: verdicts, blocked: store.blocked };
}
// the inner voice: runs by itself every 4 s while there is something unverified and the dialect budget is not full
setInterval(() => {
  if (![...store.nodes.values()].some((n) => n.trust !== "verified" && !n.settled)) return;
  if (store.dialectShare(KNOWN.size) >= CFG.budget || store.nodes.size > 150) return;
  const r = innerLoop(store, ti); if (!r.length) return;
  for (const x of r) if (x.variant && !x.variant.loop) store.touch(x.key, x.variant.word);
  store.prune(); ticks++; dirty = true;
}, 4000).unref();
setInterval(save, 15_000).unref();
for (const s of ["SIGINT", "SIGTERM"]) process.on(s, () => { save(); process.exit(0); });

const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8", ".json": "application/json; charset=utf-8", ".css": "text/css", ".md": "text/plain; charset=utf-8" };
const json = (res, code, o) => { res.writeHead(code, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" }); res.end(JSON.stringify(o)); };
const body = (req) => new Promise((ok, no) => { let b = ""; req.on("data", (c) => { b += c; if (b.length > 2048) { no(new Error("too big")); req.destroy(); } }); req.on("end", () => { try { ok(b ? JSON.parse(b) : {}); } catch { no(new Error("bad json")); } }); });
const state = () => ({ turn: store.now, ticks, nodes: store.nodes.size, verified: [...store.nodes.values()].filter((n) => n.trust === "verified").length, dialect_share: +store.dialectShare(KNOWN.size).toFixed(4), budget: CFG.budget, ttl: CFG.ttl, graph: store.graph(150) });
const BLOCK = new Set(["data", "rust", "node_modules", "server.js", "package.json"]);

http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://x"), p = url.pathname;
  try {
    if (p === "/api/health") return json(res, 200, { ok: true, nodes: store.nodes.size, ticks });
    if (p === "/api/state" && req.method === "GET") return json(res, 200, state());
    if (p === "/api/say" && req.method === "POST") {
      const key = req.socket.remoteAddress + "|" + (req.headers["x-forwarded-for"] ?? ""); if (!allowed(key)) return json(res, 429, { error: "slow down" });
      const b = await body(req); if (typeof b.text !== "string" || b.text.length > 300) return json(res, 400, { error: "text must be a string up to 300 chars" });
      return json(res, 200, say(b.text));
    }
    if (p === "/api/search" && (req.method === "GET" || req.method === "POST")) {
      const key = req.socket.remoteAddress + "|" + (req.headers["x-forwarded-for"] ?? ""); if (!allowed(key)) return json(res, 429, { error: "slow down" });
      const b = req.method === "POST" ? await body(req) : { q: url.searchParams.get("q") ?? "", source: url.searchParams.get("source") ?? "web" };
      const q = String(b.q ?? b.query ?? "").trim(), source = String(b.source ?? "web").toLowerCase();
      if (!q || q.length > 120) return json(res, 400, { error: "query must be 1..120 chars" });
      const resp = source === "reddit" ? await searchReddit(q, { maxResults: 5 })
        : source === "wiki" ? await searchWikipedia(q, { maxResults: 5 })
        : source === "ddg" ? await searchDuckDuckGo(q, { maxResults: 5 })
        : await searchAuto(q, { maxResults: 5 });
      const facts = resp.ok ? extractFacts(resp.results, { maxFacts: 3, maxWords: 22 }) : [];
      const learned = b.learn === true && facts.length ? say(facts.map((f) => f.join(" ")).join(" ")) : null;
      return json(res, 200, { ...resp, summary: summarizeResults(resp), facts, added: learned?.added ?? [] });
    }
    if ((p === "/api/accept" || p === "/api/reject") && req.method === "POST") {
      if (!ADMIN || req.headers["x-admin-token"] !== ADMIN) return json(res, 403, { error: "admin only" });
      const b = await body(req), w = String(b.word ?? ""); if (!store.nodes.has(w)) return json(res, 404, { error: "no such word" });
      if (p === "/api/accept") store.accept(w); else store.reject(w); dirty = true; return json(res, 200, { word: w, trust: store.nodes.get(w)?.trust ?? "removed" });
    }
    if (req.method !== "GET" && req.method !== "HEAD") return json(res, 405, { error: "method not allowed" });
    let rel = decodeURIComponent(p); if (rel.endsWith("/")) rel += "index.html";
    const file = path.join(root, rel), parts = path.relative(root, file).split(path.sep);
    if (parts[0] === ".." || parts.some((s) => s.startsWith(".")) || BLOCK.has(parts[0]) || !existsSync(file) || !statSync(file).isFile()) { res.writeHead(404); return res.end("not found"); }
    res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream", "Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff" });
    createReadStream(file).pipe(res);
  } catch (e) { json(res, 400, { error: e.message }); }
}).listen(PORT, HOST, () => console.log(`HashLex server on http://${HOST}:${PORT} (${LEX.length} base words, admin ${ADMIN ? "on" : "off"})`));
