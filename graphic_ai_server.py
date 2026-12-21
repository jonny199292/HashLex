"""Standalone terminal-green ASCII-to-ASCII chat server for LFM3-1.7B-GraphicAI (port 8789)."""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).parent))
from vec3_codec import (
    SAMPLE_CUBE_ASCII,
    SAMPLE_SPHERE_ASCII,
    SAMPLE_TRIANGLE_ASCII,
    render_sdf_ascii,
    to_pure_ascii,
)

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LFM3-1.7B-GraphicAI [ASCII &lt;-&gt; vec3]</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: #070b08; color: #b8ffcb; height: 100vh; display: flex; flex-direction: column; }
  header { padding: 10px 16px; background: #0c140e; border-bottom: 1px solid #1f3d28; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  header b { color: #4ade80; font-size: 14px; }
  header small { color: #6ee7b7; opacity: 0.8; }
  #log { flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 860px; padding: 10px 12px; border: 1px solid #1f3d28; border-radius: 6px; white-space: pre-wrap; }
  .msg.user { align-self: flex-end; background: #0d1f14; color: #d1fae5; }
  .msg.bot { align-self: flex-start; background: #090f0b; color: #b8ffcb; width: min(100%, 860px); }
  .meta { font-size: 11px; color: #34d399; margin-bottom: 6px; }
  .meta.warn { color: #fbbf24; }
  pre.ascii-art { margin: 6px 0 8px 0; padding: 8px; background: #040705; border: 1px dashed #1f3d28; color: #4ade80; line-height: 1.05; font-size: 12px; overflow-x: auto; }
  pre.ascii-art.warn { color: #fb923c; border-color: #7c2d12; }
  .composer { padding: 10px 14px; background: #0c140e; border-top: 1px solid #1f3d28; display: flex; flex-direction: column; gap: 8px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  textarea { flex: 1; min-height: 74px; max-height: 220px; background: #040705; color: #d1fae5; border: 1px solid #245433; border-radius: 4px; padding: 8px; font: inherit; font-size: 12px; }
  button { background: #102418; color: #6ee7b7; border: 1px solid #245433; border-radius: 4px; padding: 6px 11px; font: inherit; font-size: 12px; cursor: pointer; }
  button:hover:not(:disabled) { background: #183825; }
  button.primary { background: #15803d; color: #041008; font-weight: 700; }
  button:disabled { opacity: 0.5; cursor: wait; }
</style>
</head>
<body>
<header>
  <b>LFM3-1.7B-GraphicAI :: ASCII &lt;-&gt; vec3</b>
  <small id="status">loading...</small>
</header>
<div id="log"></div>
<div class="composer">
  <div class="row">
    <textarea id="prompt" placeholder="Type ASCII text OR paste/draw 2D ASCII art (Ctrl+Enter to send)"></textarea>
    <button id="send" class="primary">SEND</button>
  </div>
  <div class="row">
    <button id="bSphere">Send ASCII Sphere</button>
    <button id="bCube">Send ASCII Cube</button>
    <button id="bTri">Send ASCII Triangle</button>
    <button id="bTorus">Draw Tilted Torus</button>
    <button id="bClear" style="margin-left:auto;">Clear</button>
  </div>
</div>
<script>
const $ = (id) => document.getElementById(id);
const logEl = $("log");

const SAMPLE_SPHERE = __SPHERE_JSON__;
const SAMPLE_CUBE = __CUBE_JSON__;
const SAMPLE_TRI = __TRI_JSON__;

function addUser(text) {
  const d = document.createElement("div");
  d.className = "msg user";
  const pre = document.createElement("pre");
  pre.style.margin = "0";
  pre.textContent = text;
  d.appendChild(pre);
  logEl.appendChild(d);
  logEl.scrollTop = logEl.scrollHeight;
}

function addBot(data) {
  const tr = data.trace || {};
  const v = tr.verdict || "ACCEPT";
  const isWarn = (v === "ABSTAIN" || v === "REVISE" || v === "REJECT");
  const d = document.createElement("div");
  d.className = "msg bot";

  const meta = document.createElement("div");
  meta.className = "meta" + (isWarn ? " warn" : "");
  const vec = data.vec3 || tr.vec3 || [0,0,0];
  const iv = data.input_vec3 || tr.input_vec3 || {};
  meta.textContent =
    `[${v}] shape=${data.shape || tr.shape} | vec3=(${vec.join(", ")}) | ` +
    `in=${iv.shape || "text"} | H=${tr.mean_entropy ?? "-"} | path=${tr.path || "-"} | ${tr.elapsed_sec ?? 0}s`;
  d.appendChild(meta);

  if (data.ascii_art) {
    const pre = document.createElement("pre");
    pre.className = "ascii-art" + (isWarn ? " warn" : "");
    pre.textContent = data.ascii_art;
    d.appendChild(pre);
  }

  const txt = document.createElement("div");
  txt.textContent = data.final || "";
  d.appendChild(txt);
  logEl.appendChild(d);
  logEl.scrollTop = logEl.scrollHeight;
}

async function sendText(override) {
  const prompt = (override !== undefined ? override : $("prompt").value).trimEnd();
  if (!prompt.trim()) return;
  if (override === undefined) $("prompt").value = "";
  $("send").disabled = true;
  addUser(prompt);
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, max_new_tokens: 96, allow_retry: true }),
    });
    const data = await res.json();
    addBot(data);
  } catch (e) {
    addBot({ final: "ERR: " + e.message, trace: { verdict: "REJECT" } });
  } finally {
    $("send").disabled = false;
  }
}

$("send").onclick = () => sendText();
$("bSphere").onclick = () => sendText(SAMPLE_SPHERE);
$("bCube").onclick = () => sendText(SAMPLE_CUBE);
$("bTri").onclick = () => sendText(SAMPLE_TRI);
$("bTorus").onclick = () => sendText("draw a tilted torus");
$("bClear").onclick = async () => { logEl.textContent = ""; try { await fetch("/api/clear", { method: "POST" }); } catch (e) {} };
$("prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.ctrlKey) { e.preventDefault(); sendText(); } });

fetch("/api/health").then(r => r.json()).then(h => {
  $("status").textContent = `${h.layers} layers | ${h.device} | ${h.model}`;
}).catch(() => { $("status").textContent = "offline"; });
</script>
</body>
</html>
"""


def build_html() -> str:
    return (
        HTML_PAGE
        .replace("__SPHERE_JSON__", json.dumps(SAMPLE_SPHERE_ASCII))
        .replace("__CUBE_JSON__", json.dumps(SAMPLE_CUBE_ASCII))
        .replace("__TRI_JSON__", json.dumps(SAMPLE_TRIANGLE_ASCII))
    )


class AppState:
    def __init__(self, model_dir: str, device: str):
        self.model_dir = Path(model_dir)
        self.device = device
        self.lock = threading.Lock()
        self.history: list = []
        t0 = time.perf_counter()
        print(f"Loading {self.model_dir} on {device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            dtype=dtype,
            attn_implementation="eager",
            use_kernels=False,
            trust_remote_code=True,
        ).to(device).eval()
        self.model._ensure_inner_voice()
        print(f"Ready in {time.perf_counter() - t0:.2f}s | layers={self.model.config.num_hidden_layers}")


def make_handler(state: AppState, html_bytes: bytes):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[{self.address_string()}] {fmt % args}")

        def _json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=True).encode("ascii")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if path == "/api/health":
                self._json(200, {
                    "ok": True,
                    "model": str(state.model_dir),
                    "layers": int(state.model.config.num_hidden_layers),
                    "device": torch.cuda.get_device_name(0) if state.device.startswith("cuda") and torch.cuda.is_available() else state.device,
                })
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception as e:
                self._json(400, {"error": to_pure_ascii(str(e))})
                return

            if path == "/api/clear":
                with state.lock:
                    state.history = []
                self._json(200, {"ok": True})
                return

            if path == "/api/render_geo":
                shape = str(body.get("shape") or "sphere")
                rx = float(body.get("rx", 0.45))
                ry = float(body.get("ry", 0.65))
                jitter = float(body.get("jitter", 0.0))
                t0 = time.perf_counter()
                art = render_sdf_ascii(shape=shape, rx=rx, ry=ry, jitter=jitter)
                self._json(200, {"shape": shape, "ascii_art": art, "ms": round((time.perf_counter() - t0) * 1000, 2)})
                return

            if path == "/api/chat":
                prompt = str(body.get("prompt") or "")
                if not prompt.strip():
                    self._json(400, {"error": "empty prompt"})
                    return
                max_new = max(8, min(256, int(body.get("max_new_tokens") or 96)))
                allow_retry = bool(body.get("allow_retry", True))
                with state.lock:
                    res = state.model.think_and_answer_ascii(
                        state.tokenizer, prompt, max_new_tokens=max_new, allow_retry=allow_retry, history=list(state.history)
                    )
                    if res["trace"].get("verdict") in ("ACCEPT", "LOOKUP"):
                        state.history.append((to_pure_ascii(prompt)[:120], res["final"][:160]))
                        state.history = state.history[-3:]
                self._json(200, res)
                return

            self._json(404, {"error": "not found"})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\ai-models\LFM3-1.7B-GraphicAI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8789)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = AppState(args.model, device)
    html_bytes = build_html().encode("utf-8")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, html_bytes))
    url = f"http://{args.host}:{args.port}"
    print(f"Serving LFM3-1.7B-GraphicAI at {url}  (Ctrl+C to stop)")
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
