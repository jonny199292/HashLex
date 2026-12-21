import { hashKey } from "../src/core.js";
const N = 1_000_000;
for (const bits of [32, 64]) {
  const seen = new Set(); let coll = 0; const t0 = performance.now();
  for (let i = 0; i < N; i++) { const k = hashKey("seq-" + i, bits); if (seen.has(k)) coll++; else seen.add(k); }
  console.log(`${bits} biti: ${coll} coliziuni la ${N} chei (aleator ar da ~${bits === 32 ? 116 : 0}), ${(performance.now() - t0).toFixed(0)} ms`);
}
