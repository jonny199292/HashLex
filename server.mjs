// Standalone zero-dependency Node.js HTTP server for AI-Gaussian (port 8790).

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { GaussianBrain } from "./src/gaussian_brain.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 8790);
const WEIGHTS_PATH = path.join(__dirname, "weights", "gaussians.json");

const weights = JSON.parse(fs.readFileSync(WEIGHTS_PATH, "utf-8"));
const brain = new GaussianBrain(weights);

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".css": "text/css; charset=utf-8",
};

function sendJson(res, code, obj) {
  const raw = Buffer.from(JSON.stringify(obj), "utf-8");
  res.writeHead(code, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "Content-Length": raw.length,
  });
  res.end(raw);
}

function readJson(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      try {
        const s = Buffer.concat(chunks).toString("utf-8").trim();
        resolve(s ? JSON.parse(s) : {});
      } catch (e) {
        reject(e);
      }
    });
    req.on("error", reject);
  });
}

const server = http.createServer(async (req, res) => {
  const urlPath = (req.url || "/").split("?")[0];

  if (req.method === "GET" && (urlPath === "/" || urlPath === "/index.html")) {
    const raw = fs.readFileSync(path.join(__dirname, "index.html"));
    res.writeHead(200, { "Content-Type": MIME[".html"], "Cache-Control": "no-store" });
    return res.end(raw);
  }

  if (req.method === "GET" && urlPath.startsWith("/src/")) {
    const target = path.resolve(__dirname, "." + urlPath);
    if (!target.startsWith(path.join(__dirname, "src")) || !fs.existsSync(target)) {
      return sendJson(res, 404, { error: "not found" });
    }
    const ext = path.extname(target);
    res.writeHead(200, { "Content-Type": MIME[ext] || "text/plain", "Cache-Control": "no-store" });
    return res.end(fs.readFileSync(target));
  }

  if (req.method === "GET" && urlPath === "/api/health") {
    return sendJson(res, 200, { ok: true, count: brain.gaussians.size, coord_source: brain.coordSource });
  }

  if (req.method === "GET" && urlPath === "/api/gaussians") {
    return sendJson(res, 200, brain.serialize());
  }

  if (req.method === "POST" && urlPath === "/api/chat") {
    try {
      const body = await readJson(req);
      if (body.resonate === true) {
        return sendJson(res, 200, brain.resonate(body.prompt || "", { temperature: body.temperature, steps: body.steps, bounce: body.bounce }));
      }
      return sendJson(res, 200, brain.answer(body.prompt || ""));
    } catch (e) {
      return sendJson(res, 400, { error: String(e) });
    }
  }

  if (req.method === "POST" && urlPath === "/api/resonate") {
    try {
      const body = await readJson(req);
      return sendJson(res, 200, brain.resonate(body.prompt || "", {
        temperature: body.temperature,
        steps: body.steps,
        spontaneous: body.spontaneous,
        bounce: body.bounce,
      }));
    } catch (e) {
      return sendJson(res, 400, { error: String(e) });
    }
  }

  if (req.method === "POST" && urlPath === "/api/learn") {
    try {
      const body = await readJson(req);
      const g = brain.densify(String(body.label || ""), String(body.text || ""), body.nearId || "ai-gaussian");
      return sendJson(res, 200, { ok: Boolean(g), gaussian: g ? { ...g, cov3: undefined, invCov3: undefined } : null });
    } catch (e) {
      return sendJson(res, 400, { error: String(e) });
    }
  }

  if (req.method === "POST" && urlPath === "/api/node_action") {
    try {
      const body = await readJson(req);
      const g = body.action === "accept" ? brain.acceptGaussian(String(body.id || "")) : brain.rejectGaussian(String(body.id || ""));
      return sendJson(res, 200, { ok: Boolean(g), gaussian: g ? { ...g, cov3: undefined, invCov3: undefined } : null });
    } catch (e) {
      return sendJson(res, 400, { error: String(e) });
    }
  }

  if (req.method === "POST" && urlPath === "/api/prune") {
    const removed = brain.prune(0.1);
    return sendJson(res, 200, { ok: true, removed, remaining: brain.gaussians.size });
  }

  sendJson(res, 404, { error: "not found" });
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`AI-Gaussian server running at http://127.0.0.1:${PORT} (${brain.gaussians.size} Gaussians)`);
});
