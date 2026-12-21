// "Christmas tree" neuron map: every colour is a computation state. Pure canvas code, no DOM access.
export const COLORS = {
  cyan: "#3ec6e0",    // verified / base: trusted, goes into the main score
  green: "#5fd068",   // parse OK + high resonance: makes sense to compose
  amber: "#f0a830",   // quarantine / dialect: small budget, must not dominate
  magenta: "#d85ae8", // just promoted / fixed: short flash
  red: "#f04b4b",     // parse FAIL / loop penalty / voice reject: decays
  gray: "#7a7a7a",    // close to TTL: leaving the calculation
};
export const STATE_NAME = { cyan: "VERIFIED", green: "PARSE_OK", amber: "QUARANTINE", magenta: "PROMOTED", red: "REJECTED", gray: "EXPIRING" };

// info = last trace of the node ({parse_ok, resonance, voice, loop}); flashing = it was promoted/fixed a moment ago
export function classifyNode(node, info, { turn, ttl, flashing = false }) {
  if (node.trust === "verified") return flashing ? "magenta" : "cyan";
  if (ttl - (turn - node.created) <= 2) return "gray";
  if (info && (info.parse_ok === false || info.voice === "reject" || info.loop)) return "red";
  if (flashing) return "magenta";
  if (node.trust === "provisional" || (info && info.parse_ok && info.resonance >= 0.6)) return "green";
  return "amber";
}

// v = { nodes:[{key,trust,w,created}], edges:[{k,at,label}], turn, ttl, tMs, flashAt, flashTurn, pos:Map, info:Map, flash:Map(key->ms), sel, glow, W, H }
export function drawChristmasTreeMap(c, v) {
  const { W, H, glow } = v; c.clearRect(0, 0, W, H); c.textBaseline = "middle";
  const placed = [], free = (r) => !placed.some((q) => r.x < q.x + q.w && r.x + r.w > q.x && r.y < q.y + q.h && r.y + r.h > q.y);
  const text = (s, x, y, col) => { c.font = "10px monospace"; const w = c.measureText(s).width, r = { x, y: y - 6, w, h: 12 }; if (r.x + w > W) r.x = W - w - 2; if (!free(r)) return false; placed.push(r); c.fillStyle = col; c.fillText(s, r.x, y); return true; };
  const state = new Map(); for (const n of v.nodes) state.set(n.key, classifyNode(n, v.info.get(n.key), { turn: v.turn, ttl: v.ttl, flashing: (v.tMs - (v.flash.get(n.key) ?? -1e9)) < 1800 }));
  const hub = { x: W / 2, y: H / 2 }, at = (k) => (k === "input" ? hub : v.pos.get(k));
  // edges: dim unless active this turn; active ones carry a travelling pulse in the colour of the target state
  for (const e of v.edges) {
    const [a, b] = e.k.split(">"), pa = at(a), pb = at(b); if (!pa || !pb) continue;
    const lit = e.at === v.flashTurn, col = COLORS[state.get(b)] ?? "#888";
    c.lineWidth = lit ? 2 : 1; c.strokeStyle = lit ? col : "rgba(130,130,130,0.3)"; c.globalAlpha = lit ? 0.9 : 1; c.beginPath(); c.moveTo(pa.x, pa.y); c.lineTo(pb.x, pb.y); c.stroke(); c.globalAlpha = 1;
    if (lit && glow) { const p = ((v.tMs - v.flashAt) / 900) % 1, px = pa.x + (pb.x - pa.x) * p, py = pa.y + (pb.y - pa.y) * p; c.shadowColor = col; c.shadowBlur = 12; c.fillStyle = col; c.beginPath(); c.arc(px, py, 3.5, 0, 7); c.fill(); c.shadowBlur = 0; }
    if (lit && e.label) text(e.label, (pa.x + pb.x) / 2 + 4, (pa.y + pb.y) / 2, col);
  }
  c.fillStyle = "#999"; c.beginPath(); c.arc(hub.x, hub.y, 6, 0, 7); c.fill(); placed.push({ x: hub.x - 16, y: hub.y - 12, w: 32, h: 24 });
  // nodes: dot or ring only; labels only on "lit" ones (selected, verified, touched this turn)
  const order = [...v.nodes].sort((a, b) => (a.key === v.sel) - (b.key === v.sel));
  for (const n of order) {
    const p = v.pos.get(n.key); if (!p) continue; const st = state.get(n.key), col = COLORS[st], rad = 4 + Math.min(9, n.w * 11), selected = n.key === v.sel;
    const dashed = st === "amber", pulse = glow && dashed ? 1 + 0.18 * Math.sin(v.tMs / 250 + n.key.length) : 1;
    c.lineWidth = 2; c.strokeStyle = col; c.fillStyle = col; c.globalAlpha = st === "gray" ? 0.55 : 1;
    if (glow) { c.shadowColor = col; c.shadowBlur = st === "cyan" || st === "magenta" ? 16 : 8; }
    c.beginPath(); c.arc(p.x, p.y, rad * pulse, 0, 7);
    if (dashed) { c.setLineDash(glow ? [3, 3] : []); c.stroke(); c.setLineDash([]); } else if (st === "green") { c.globalAlpha *= 0.35; c.fill(); c.globalAlpha = 1; c.stroke(); } else c.fill();
    c.shadowBlur = 0; c.globalAlpha = 1;
    if (selected) { c.strokeStyle = "#fff"; c.lineWidth = 1; c.beginPath(); c.arc(p.x, p.y, rad + 4, 0, 7); c.stroke(); }
    const hot = selected || n.trust === "verified" || v.info.get(n.key)?.turn === v.turn;
    if (hot) text(n.key + (glow ? " " : " [" + STATE_NAME[st] + "] ") + n.w.toFixed(2), p.x + rad + 4, p.y, selected ? "#fff" : "#ddd");
  }
}
