import { readdirSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";
import { registry } from "./harness.mjs";

const dir = path.dirname(fileURLToPath(import.meta.url));
for (const f of readdirSync(dir).filter((f) => f.endsWith(".test.mjs")).sort()) {
  await import(pathToFileURL(path.join(dir, f)).href);
}
let pass = 0, fail = 0;
for (const t of registry) {
  try { await t.fn(); pass++; console.log("  ok   " + t.name); }
  catch (e) { fail++; console.log("  FAIL " + t.name + "\n       " + String(e.message).split("\n")[0]); }
}
console.log(`\n${pass} trecute, ${fail} picate, ${registry.length} total`);
process.exit(fail ? 1 : 0);
