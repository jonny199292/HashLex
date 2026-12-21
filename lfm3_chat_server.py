"""Standalone localhost browser chat UI for G:\\ai-models\\LFM3-1.7B-HashLex.

Uses only Python stdlib + PyTorch + Transformers.
Endpoints:
  GET  /               -> dark-mode chat UI with inner-voice badges & quarantine panel
  GET  /api/health     -> { ok, model, layers, device }
  POST /api/chat       -> { prompt, max_new_tokens, allow_retry } -> { final, trace, tok_s }
  GET  /api/quarantine -> { items: [...] }
  POST /api/quarantine -> { word, action: "accept" | "reject" }
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LFM3-1.7B-HashLex Chat</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #111317; color: #e8eaed; height: 100vh; display: flex; flex-direction: column; }
  header { padding: 10px 16px; background: #181c24; border-bottom: 1px solid #2b3240; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  header b { font-size: 15px; color: #7dd3fc; }
  header small { color: #94a3b8; }
  .layout { flex: 1; display: grid; grid-template-columns: minmax(320px, 1fr) 300px; min-height: 0; }
  .chat-col { display: flex; flex-direction: column; min-height: 0; border-right: 1px solid #2b3240; }
  #log { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 820px; padding: 10px 14px; border-radius: 10px; line-height: 1.45; white-space: pre-wrap; word-wrap: break-word; }
  .msg.user { align-self: flex-end; background: #1e3a5f; border: 1px solid #2e568a; }
  .msg.bot { align-self: flex-start; background: #1b1f27; border: 1px solid #2d3442; width: min(100%, 820px); }
  .meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 6px; font-size: 11px; font-family: ui-monospace, monospace; color: #94a3b8; }
  .badge { padding: 2px 7px; border-radius: 999px; font-weight: 700; letter-spacing: 0.3px; }
  .badge.ACCEPT { background: #123823; color: #4ade80; border: 1px solid #166534; }
  .badge.REVISE { background: #113244; color: #38bdf8; border: 1px solid #075985; }
  .badge.ABSTAIN { background: #3b2c10; color: #fbbf24; border: 1px solid #92400e; }
  .badge.REJECT { background: #3d161b; color: #f87171; border: 1px solid #991b1b; }
  .badge.LOOKUP { background: #2d1b4e; color: #c084fc; border: 1px solid #6b21a8; }
  .trace { margin-top: 8px; padding: 8px; background: #0f1116; border: 1px solid #252b36; border-radius: 6px; font-size: 11px; font-family: ui-monospace, monospace; color: #a3b1c6; }
  .trace.hidden { display: none; }
  .composer { padding: 12px; background: #181c24; border-top: 1px solid #2b3240; display: flex; flex-direction: column; gap: 8px; }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  textarea { flex: 1; min-height: 44px; max-height: 140px; resize: vertical; background: #0f1116; color: #e8eaed; border: 1px solid #323a4a; border-radius: 8px; padding: 8px 10px; font: inherit; }
  button, select { background: #232a36; color: #e8eaed; border: 1px solid #384152; border-radius: 7px; padding: 7px 12px; font: inherit; cursor: pointer; }
  button:hover:not(:disabled) { background: #2f3848; }
  button:disabled { opacity: 0.5; cursor: wait; }
  button.primary { background: #0284c7; border-color: #0369a1; font-weight: 600; }
  button.primary:hover:not(:disabled) { background: #0369a1; }
  .side { display: flex; flex-direction: column; min-height: 0; background: #141820; }
  .side h3 { margin: 0; padding: 10px 12px; font-size: 13px; border-bottom: 1px solid #2b3240; display: flex; justify-content: space-between; align-items: center; }
  #qlist { flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 6px; }
  .qitem { background: #1b2029; border: 1px solid #2b3240; border-radius: 7px; padding: 7px 8px; font-size: 12px; display: flex; flex-direction: column; gap: 5px; }
  .qtop { display: flex; justify-content: space-between; gap: 6px; font-family: ui-monospace, monospace; }
  .qbtns { display: flex; gap: 6px; }
  .qbtns button { padding: 3px 8px; font-size: 11px; flex: 1; }
  .qbtns button.ok { border-color: #166534; color: #4ade80; }
  .qbtns button.no { border-color: #991b1b; color: #f87171; }
  @media (max-width: 820px) { .layout { grid-template-columns: 1fr; } .side { max-height: 220px; border-top: 1px solid #2b3240; } }
</style>
</head>
<body>
<header>
  <b>LFM3-1.7B-HashLex</b>
  <small id="status">loading status...</small>
</header>
<div class="layout">
  <div class="chat-col">
    <div id="log"></div>
    <div class="composer">
      <div class="row">
        <textarea id="prompt" placeholder="Ask anything, e.g. What is a CPU? | Compute: 12 lei + 30 MB = | Write a Python function... (Enter = send, Shift+Enter = newline)"></textarea>
        <button id="send" class="primary">Send</button>
      </div>
      <div class="row" style="font-size:12px;color:#94a3b8;">
        <label>Max tokens:
          <select id="maxtok">
            <option value="64">64</option>
            <option value="128" selected>128</option>
            <option value="192">192</option>
          </select>
        </label>
        <label><input type="checkbox" id="retry" checked> Lazy retry</label>
        <label><input type="checkbox" id="showtrace" checked> Show trace</label>
        <button id="clear" style="margin-left:auto;padding:4px 10px;font-size:12px;">Clear chat</button>
      </div>
    </div>
  </div>
  <aside class="side">
    <h3>
      <span>Quarantine</span>
      <button id="qrefresh" style="padding:2px 8px;font-size:11px;">Refresh</button>
    </h3>
    <div id="qlist"></div>
  </aside>
</div>
<script>
const $ = (id) => document.getElementById(id);
const logEl = $("log");

function addUser(text) {
  const d = document.createElement("div");
  d.className = "msg user";
  d.textContent = text;
  logEl.appendChild(d);
  logEl.scrollTop = logEl.scrollHeight;
}

function addBot(data) {
  const tr = data.trace || {};
  const verdict = tr.verdict || "ACCEPT";
  const d = document.createElement("div");
  d.className = "msg bot";

  const meta = document.createElement("div");
  meta.className = "meta";
  const badge = document.createElement("span");
  badge.className = "badge " + verdict;
  badge.textContent = verdict;
  meta.appendChild(badge);

  const stats = document.createElement("span");
  stats.textContent =
    `${tr.votes_summary || ""} | mean_p=${tr.mean_prob ?? "-"} min_p=${tr.min_prob ?? "-"} | ` +
    `att=${tr.attempts ?? 1} | ${tr.draft_tokens ?? 0} tok | ${data.tok_s ?? 0} tok/s | ${tr.elapsed_sec ?? 0}s`;
  meta.appendChild(stats);
  d.appendChild(meta);

  const body = document.createElement("div");
  body.textContent = data.final ?? "";
  d.appendChild(body);

  const trace = document.createElement("div");
  trace.className = "trace" + ($("showtrace").checked ? "" : " hidden");
  const lines = [];
  if (tr.graph_hits && tr.graph_hits.length) lines.push("graph: " + tr.graph_hits.map(h => `${h.source}[${h.rel}:${h.aspect}]`).join(", "));
  if (tr.kb_hits && tr.kb_hits.length) lines.push("kb: " + tr.kb_hits.map(h => `${h.source}:${h.title}`).join(", "));
  if (tr.mean_entropy !== undefined) {
    lines.push(`entropy: H_mean=${tr.mean_entropy} H_max=${tr.max_entropy ?? "-"}${tr.entropy_early_stop ? " (early_stop)" : ""}`);
  }
  if (tr.critique && tr.critique !== "ok") lines.push("critique: " + tr.critique);
  if (tr.draft !== undefined && tr.draft !== data.final) lines.push("draft: " + tr.draft);
  if (tr.first_draft) lines.push("first_draft: " + tr.first_draft);
  if (tr.first_critique) lines.push("first_critique: " + tr.first_critique);
  if (tr.quarantined && tr.quarantined.length) lines.push("quarantined: " + tr.quarantined.join(", "));
  if (!lines.length) lines.push("fast-path: ok");
  trace.textContent = lines.join("\n");
  d.appendChild(trace);

  logEl.appendChild(d);
  logEl.scrollTop = logEl.scrollHeight;
}

$("showtrace").onchange = () => {
  const hide = !$("showtrace").checked;
  for (const el of document.querySelectorAll(".trace")) el.classList.toggle("hidden", hide);
};

async function loadHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    $("status").textContent = `${h.layers} layers | ${h.device} | ${h.model}`;
  } catch (e) {
    $("status").textContent = "offline";
  }
}

async function loadQuarantine() {
  const box = $("qlist");
  box.textContent = "";
  try {
    const q = await (await fetch("/api/quarantine")).json();
    const items = q.items || [];
    if (!items.length) {
      const empty = document.createElement("small");
      empty.style.color = "#94a3b8";
      empty.style.padding = "8px";
      empty.textContent = "No words in quarantine.";
      box.appendChild(empty);
      return;
    }
    for (const it of items) {
      const card = document.createElement("div");
      card.className = "qitem";
      const top = document.createElement("div");
      top.className = "qtop";
      const w = document.createElement("b");
      w.textContent = it.word;
      const st = document.createElement("span");
      st.style.color = it.trust === "verified" ? "#4ade80" : it.trust === "provisional" ? "#38bdf8" : "#fbbf24";
      st.textContent = `${it.trust} (${it.form_score ?? "?"})`;
      top.appendChild(w);
      top.appendChild(st);
      card.appendChild(top);

      if (it.trust !== "verified") {
        const btns = document.createElement("div");
        btns.className = "qbtns";
        const ok = document.createElement("button");
        ok.className = "ok";
        ok.textContent = "Accept";
        ok.onclick = () => actQuarantine(it.word, "accept");
        const no = document.createElement("button");
        no.className = "no";
        no.textContent = "Reject";
        no.onclick = () => actQuarantine(it.word, "reject");
        btns.appendChild(ok);
        btns.appendChild(no);
        card.appendChild(btns);
      }
      box.appendChild(card);
    }
  } catch (e) {
    box.textContent = "Error loading quarantine";
  }
}

async function actQuarantine(word, action) {
  await fetch("/api/quarantine", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ word, action }),
  });
  await loadQuarantine();
}

async function sendPrompt() {
  const prompt = $("prompt").value.trim();
  if (!prompt) return;
  $("prompt").value = "";
  $("send").disabled = true;
  addUser(prompt);
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        max_new_tokens: Number($("maxtok").value),
        allow_retry: $("retry").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) addBot({ final: "Error: " + (data.error || res.status), trace: { verdict: "REJECT", critique: data.error || "http_error" } });
    else addBot(data);
    loadQuarantine();
  } catch (e) {
    addBot({ final: "Request error: " + e.message, trace: { verdict: "REJECT", critique: e.message } });
  } finally {
    $("send").disabled = false;
    $("prompt").focus();
  }
}

$("send").onclick = sendPrompt;
$("qrefresh").onclick = loadQuarantine;
$("clear").onclick = async () => { logEl.textContent = ""; try { await fetch("/api/clear", { method: "POST" }); } catch (e) {} };
$("prompt").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendPrompt();
  }
});

loadHealth();
loadQuarantine();
addBot({
  final: "Ready. Talk to LFM3-1.7B-HashLex — every answer passes through the native 3-vote inner voice (form / confidence / rules).",
  trace: { verdict: "ACCEPT", votes_summary: "system ready", mean_prob: 1, min_prob: 1, attempts: 0, draft_tokens: 0, elapsed_sec: 0, critique: "ok" },
  tok_s: 0,
});
</script>
</body>
</html>
"""


class AppState:
    def __init__(self, model_dir: str, device: str):
        self.model_dir = Path(model_dir)
        self.device = device
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        print(f"Loading {self.model_dir} on {device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            dtype=dtype,
            attn_implementation="eager",
            trust_remote_code=True,
            use_kernels=False,
        ).to(device).eval()
        self.voice = self.model._ensure_inner_voice()
        self.hashlex_dir = self.model_dir / "hashlex"
        self.q_path = self.hashlex_dir / "quarantine.json"
        self.base_path = self.hashlex_dir / "base_en.json"
        self.log_path = self.hashlex_dir / "chat_log.jsonl"
        self.history: list = []
        print(
            f"Ready in {time.perf_counter() - t0:.2f}s | layers={self.model.config.num_hidden_layers} | "
            f"params={sum(p.numel() for p in self.model.parameters()):,}"
        )

    def read_quarantine(self) -> list:
        if not self.q_path.exists():
            return []
        try:
            data = json.loads(self.q_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        items = [{"word": w, **(info if isinstance(info, dict) else {})} for w, info in data.items()]
        items.sort(key=lambda x: (x.get("trust") == "verified", -(x.get("trials") or 0), x["word"]))
        return items

    def update_quarantine(self, word: str, action: str) -> Dict[str, Any]:
        w = word.lower().strip()
        if not re.fullmatch(r"[a-z]+", w):
            return {"ok": False, "error": "invalid word"}
        with self.lock:
            data = {}
            if self.q_path.exists():
                try:
                    data = json.loads(self.q_path.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
            if action == "accept":
                entry = data.get(w, {"trials": 1, "form_score": 1.0, "reason": "human_accept"})
                entry["trust"] = "verified"
                data[w] = entry
                self.q_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                if self.base_path.exists():
                    base = set(json.loads(self.base_path.read_text(encoding="utf-8")))
                else:
                    base = set()
                base.add(w)
                self.base_path.write_text(json.dumps(sorted(base)) + "\n", encoding="utf-8")
                self.voice.base_words.add(w)
                self.voice.quarantine = data
                return {"ok": True, "word": w, "trust": "verified"}
            if action == "reject":
                data.pop(w, None)
                self.q_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                self.voice.quarantine = data
                return {"ok": True, "word": w, "trust": "removed"}
            return {"ok": False, "error": "unknown action"}


def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[{self.address_string()}] {fmt % args}")

        def _json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 65536:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/health":
                self._json(200, {
                    "ok": True,
                    "model": str(state.model_dir),
                    "layers": int(state.model.config.num_hidden_layers),
                    "device": torch.cuda.get_device_name(0) if state.device.startswith("cuda") and torch.cuda.is_available() else state.device,
                })
                return
            if path == "/api/clear":
                with state.lock:
                    state.history = []
                self._json(200, {"ok": True})
                return

            if path == "/api/quarantine":
                self._json(200, {"items": state.read_quarantine()})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception as e:
                self._json(400, {"error": f"bad json: {e}"})
                return

            if path == "/api/chat":
                prompt = str(body.get("prompt") or "").strip()
                if not prompt:
                    self._json(400, {"error": "empty prompt"})
                    return
                max_new = max(8, min(512, int(body.get("max_new_tokens") or 128)))
                allow_retry = bool(body.get("allow_retry", True))
                with state.lock:
                    res = state.model.think_and_answer(
                        state.tokenizer,
                        prompt,
                        max_new_tokens=max_new,
                        allow_retry=allow_retry,
                        history=list(state.history),
                    )
                    tr_v = res["trace"].get("verdict")
                    if tr_v in ("ACCEPT", "LOOKUP"):
                        state.history.append((prompt, res["final"][:180]))
                        state.history = state.history[-3:]
                tr = res["trace"]
                dt = float(tr.get("elapsed_sec") or 0.0)
                n_tok = int(tr.get("draft_tokens") or 0)
                tok_s = round(n_tok / dt, 1) if dt > 0 else 0.0
                try:
                    state.hashlex_dir.mkdir(parents=True, exist_ok=True)
                    rec = {
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "prompt": prompt,
                        "final": res["final"],
                        "verdict": tr.get("verdict"),
                        "votes_summary": tr.get("votes_summary"),
                        "mean_prob": tr.get("mean_prob"),
                        "min_prob": tr.get("min_prob"),
                        "attempts": tr.get("attempts"),
                        "tok_s": tok_s,
                        "critique": tr.get("critique"),
                        "draft": tr.get("draft"),
                    }
                    with state.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except Exception as e:
                    print(f"[log] failed to write chat_log.jsonl: {e}")
                self._json(200, {"final": res["final"], "trace": tr, "tok_s": tok_s})
                return

            if path == "/api/clear":
                with state.lock:
                    state.history = []
                self._json(200, {"ok": True})
                return

            if path == "/api/quarantine":
                word = str(body.get("word") or "")
                action = str(body.get("action") or "")
                out = state.update_quarantine(word, action)
                self._json(200 if out.get("ok") else 400, out)
                return

            self._json(404, {"error": "not found"})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Localhost browser chat server for LFM3-1.7B-HashLex")
    ap.add_argument("--model", default=r"G:\ai-models\LFM3-1.7B-HashLex")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = AppState(args.model, device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}"
    print(f"Serving LFM3-1.7B-HashLex chat at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
