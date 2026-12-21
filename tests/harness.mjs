import assert from "node:assert/strict";
export { assert };
export const registry = [];
export function test(name, fn) { registry.push({ name, fn }); }
