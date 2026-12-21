// Web search helper (DuckDuckGo HTML + Reddit JSON) with zero dependencies.
// Detects anti-bot/CAPTCHA challenges and returns cleanly without bypassing them.

const UA = "Mozilla/5.0 (compatible; HashLexBot/0.1; local-experiment)";
const ENTITIES = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&#x27;": "'", "&nbsp;": " " };

export function decodeHtml(s) {
  return String(s ?? "")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(+n))
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCharCode(parseInt(h, 16)))
    .replace(/&(amp|lt|gt|quot|#39|#x27|nbsp);/g, (m) => ENTITIES[m] ?? m);
}

export function stripTags(s) {
  return decodeHtml(String(s ?? "").replace(/<script[\s\S]*?<\/script>/gi, " ").replace(/<style[\s\S]*?<\/style>/gi, " ").replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
}

export function cleanDdgUrl(raw) {
  let u = decodeHtml(raw ?? "").trim();
  if (u.startsWith("//")) u = "https:" + u;
  try {
    const parsed = new URL(u);
    const uddg = parsed.searchParams.get("uddg");
    if (uddg && /^https?:\/\//i.test(uddg)) return uddg;
    return /^https?:\/\//i.test(parsed.href) ? parsed.href : "";
  } catch {
    return /^https?:\/\//i.test(u) ? u : "";
  }
}

export function isBotChallenge(html) {
  const low = String(html ?? "").toLowerCase();
  return low.includes("anomaly-modal") || low.includes("bots use duckduckgo") || low.includes("select all squares") || low.includes("challenge-form") || (low.includes("captcha") && !low.includes("result__a"));
}

export function parseDuckDuckGoHtml(html, maxResults = 5) {
  if (isBotChallenge(html)) return { blocked: true, results: [] };
  const results = [];
  const blocks = String(html ?? "").split(/class="[^"]*\bresult__body\b[^"]*"/).slice(1);
  for (const b of blocks) {
    if (results.length >= maxResults) break;
    const lm = b.match(/class="[^"]*\bresult__a\b[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i)
      || b.match(/href="([^"]+)"[^>]*class="[^"]*\bresult__a\b[^"]*"[^>]*>([\s\S]*?)<\/a>/i);
    if (!lm) continue;
    const url = cleanDdgUrl(lm[1]);
    const title = stripTags(lm[2]);
    if (!url || !title) continue;
    const sm = b.match(/class="[^"]*\bresult__snippet\b[^"]*"[^>]*>([\s\S]*?)<\/(?:a|div)>/i);
    const snippet = sm ? stripTags(sm[1]) : "";
    results.push({ title, url, snippet });
  }
  return { blocked: false, results };
}

export function parseRedditJson(json, maxResults = 5) {
  const children = json?.data?.children;
  if (!Array.isArray(children)) return [];
  const out = [];
  for (const c of children) {
    if (out.length >= maxResults) break;
    const d = c?.data;
    if (!d?.title) continue;
    const url = d.permalink ? `https://www.reddit.com${d.permalink}` : (d.url ?? "");
    if (!/^https?:\/\//i.test(url)) continue;
    const snippet = String(d.selftext ?? "").replace(/\s+/g, " ").trim().slice(0, 260);
    out.push({ title: String(d.title).trim(), url, snippet, subreddit: d.subreddit ? `r/${d.subreddit}` : "", score: Number(d.score ?? 0) });
  }
  return out;
}

async function fetchWithTimeout(fetchImpl, url, opts, timeoutMs) {
  const ac = new AbortController();
  const id = setTimeout(() => ac.abort(), timeoutMs);
  try { return await fetchImpl(url, { ...opts, signal: ac.signal }); }
  finally { clearTimeout(id); }
}

export async function searchDuckDuckGo(query, { maxResults = 5, redditOnly = false, fetchImpl = fetch, timeoutMs = 8000 } = {}) {
  const q = String(query ?? "").trim();
  if (!q) return { ok: false, source: redditOnly ? "reddit-ddg" : "ddg", query: q, results: [], error: "empty query" };
  const full = redditOnly ? `${q} site:reddit.com` : q;
  const url = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(full)}`;
  try {
    const res = await fetchWithTimeout(fetchImpl, url, { headers: { "User-Agent": UA, "Accept": "text/html" } }, timeoutMs);
    const html = await res.text();
    if (!res.ok) return { ok: false, source: redditOnly ? "reddit-ddg" : "ddg", query: q, results: [], blocked: res.status === 403 || res.status === 429 || isBotChallenge(html), error: `DuckDuckGo HTTP ${res.status}` };
    const parsed = parseDuckDuckGoHtml(html, maxResults);
    if (parsed.blocked) return { ok: false, source: redditOnly ? "reddit-ddg" : "ddg", query: q, results: [], blocked: true, error: "DuckDuckGo returned a bot check/challenge" };
    return { ok: true, source: redditOnly ? "reddit-ddg" : "ddg", query: q, results: parsed.results };
  } catch (e) {
    return { ok: false, source: redditOnly ? "reddit-ddg" : "ddg", query: q, results: [], error: e?.name === "AbortError" ? "DuckDuckGo request timed out" : String(e?.message ?? e) };
  }
}

export async function searchReddit(query, { maxResults = 5, fetchImpl = fetch, timeoutMs = 8000 } = {}) {
  const q = String(query ?? "").trim();
  if (!q) return { ok: false, source: "reddit", query: q, results: [], error: "empty query" };
  const url = `https://www.reddit.com/search.json?q=${encodeURIComponent(q)}&limit=${Math.min(10, Math.max(1, maxResults))}&sort=relevance`;
  try {
    const res = await fetchWithTimeout(fetchImpl, url, { headers: { "User-Agent": UA, "Accept": "application/json" } }, timeoutMs);
    if (res.ok) {
      const data = await res.json();
      const results = parseRedditJson(data, maxResults);
      if (results.length) return { ok: true, source: "reddit", query: q, results };
    }
    // fallback: DuckDuckGo site:reddit.com (stops cleanly if DDG returns a bot check)
    const fb = await searchDuckDuckGo(q, { maxResults, redditOnly: true, fetchImpl, timeoutMs });
    if (fb.ok) return fb;
    return { ok: false, source: "reddit", query: q, results: [], blocked: !!fb.blocked || res.status === 403 || res.status === 429, error: `Reddit HTTP ${res.status}; fallback: ${fb.error}` };
  } catch (e) {
    const fb = await searchDuckDuckGo(q, { maxResults, redditOnly: true, fetchImpl, timeoutMs });
    if (fb.ok) return fb;
    return { ok: false, source: "reddit", query: q, results: [], blocked: !!fb.blocked, error: `Reddit error: ${e?.message ?? e}; fallback: ${fb.error}` };
  }
}

export async function searchWikipedia(query, { maxResults = 5, fetchImpl = fetch, timeoutMs = 8000 } = {}) {
  const q = String(query ?? "").trim();
  if (!q) return { ok: false, source: "wikipedia", query: q, results: [], error: "empty query" };
  const limit = Math.min(10, Math.max(1, maxResults));
  const url = `https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&utf8=1&srlimit=${limit}&srsearch=${encodeURIComponent(q)}`;
  try {
    const res = await fetchWithTimeout(fetchImpl, url, { headers: { "User-Agent": UA, "Accept": "application/json" } }, timeoutMs);
    if (!res.ok) return { ok: false, source: "wikipedia", query: q, results: [], error: `Wikipedia HTTP ${res.status}` };
    const data = await res.json();
    const hits = data?.query?.search ?? [];
    const results = hits.slice(0, maxResults).map((h) => ({
      title: String(h.title ?? "").trim(),
      url: `https://en.wikipedia.org/wiki/${encodeURIComponent(String(h.title ?? "").replace(/ /g, "_"))}`,
      snippet: stripTags(h.snippet ?? ""),
    })).filter((r) => r.title);
    return { ok: true, source: "wikipedia", query: q, results };
  } catch (e) {
    return { ok: false, source: "wikipedia", query: q, results: [], error: e?.name === "AbortError" ? "Wikipedia request timed out" : String(e?.message ?? e) };
  }
}

export async function searchAuto(query, opts = {}) {
  const ddg = await searchDuckDuckGo(query, opts);
  if (ddg.ok && ddg.results.length) return ddg;
  const wiki = await searchWikipedia(query, opts);
  if (wiki.ok) return { ...wiki, note: ddg.ok ? "No DuckDuckGo results; answered via Wikipedia API." : `${ddg.error}; answered via official Wikipedia API.` };
  return ddg;
}

// Extract short lowercase word lists suitable for WordLM topic recall + quarantine ingest.
export function extractFacts(results, { maxFacts = 3, maxWords = 22 } = {}) {
  const out = [];
  for (const r of results ?? []) {
    if (out.length >= maxFacts) break;
    const raw = (r.snippet && r.snippet.length >= 20 ? r.snippet : r.title) ?? "";
    const toks = raw.toLowerCase().match(/[a-z]+/g) ?? [];
    if (toks.length >= 4) out.push(toks.slice(0, maxWords));
  }
  return out;
}

export function summarizeResults(resp) {
  if (!resp.ok) return resp.blocked ? `search blocked (${resp.error})` : `search failed (${resp.error})`;
  if (!resp.results.length) return `no results found for "${resp.query}"`;
  return resp.results.slice(0, 3).map((r, i) => `${i + 1}. ${r.title}${r.snippet ? " — " + r.snippet.slice(0, 140) : ""}`).join(" | ");
}
