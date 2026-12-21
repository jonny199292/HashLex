// Records corpus/replay_en.json: runs the real page (#record) in headless Edge on a temporary local server and saves the frames.
// Run: node bench/make_replay.mjs [path-to-msedge.exe]. The server is closed by this process before it exits.
import http from "node:http";
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
const run = promisify(execFile);
import path from "node:path";
import { fileURLToPath } from "node:url";
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const edge = process.argv[2] ?? ["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe"].find(existsSync);
if (!edge) { console.error("no msedge.exe found; pass its path as argument"); process.exit(2); }
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json" };
const srv = http.createServer((q, r) => { const f = path.join(root, q.url.split("?")[0].split("#")[0].replace(/^\/$/, "/index.html")); if (!f.startsWith(root) || !existsSync(f)) { r.writeHead(404); return r.end(); } r.writeHead(200, { "Content-Type": TYPES[path.extname(f)] ?? "text/plain" }); r.end(readFileSync(f)); });
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
try {
  const url = `http://127.0.0.1:${srv.address().port}/#record`;
  const { stdout: dom } = await run(edge, ["--headless", "--disable-gpu", "--virtual-time-budget=20000", "--dump-dom", url], { encoding: "utf8", maxBuffer: 64 << 20, timeout: 90000 }); // async: the server lives in this process
  const m = [...dom.matchAll(/<pre id="rec">([\s\S]*?)<\/pre>/g)].pop(); if (!m) throw new Error("recorder produced no data (page error?)");
  const json = JSON.parse(m[1].replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&amp;/g, "&"));
  writeFileSync(path.join(root, "corpus", "replay_en.json"), JSON.stringify(json) + "\n");
  console.log(`replay_en.json: ${json.steps.length} steps, ${(JSON.stringify(json).length / 1024).toFixed(1)} KB`);
} finally { srv.close(); }
