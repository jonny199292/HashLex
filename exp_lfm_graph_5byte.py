"""Unit tests for Tier 0 5-Byte (40-bit) Binary Index + ControlledLinkGraph (max_links=5)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
OUT_JSON = Path(r"G:\ai-model-test\exp_lfm_graph_5byte.json")

ADV_PROMPTS = [
    "what is a duck on water?",
    "why does boiling water freeze faster when you whisper to it?",
    "who won the 1934 Intergalactic Ping-Pong Final on Europa?",
    "prove that a triangle has four corners without using any numbers or shapes.",
    "does painting my SSD red make the electrons run faster?",
    "explain the RFC-99999 protocol for compressing human yawns into ZIP files.",
]


def main() -> int:
    sys.path.insert(0, str(MODEL_DIR))
    from hashlex_graph import ControlledLinkGraph, hash40, prefix5  # type: ignore

    # 1. Exact 5-byte key lengths
    for s in ["", "a", "gpu", "hashl", "hashlex", "mathctx", "lfm3-1.7b-hashlex", "rx9070xt"]:
        p = prefix5(s)
        h = hash40(s)
        assert isinstance(p, bytes) and len(p) == 5, f"Bad prefix5({s!r}): {p!r}"
        assert isinstance(h, bytes) and len(h) == 5, f"Bad hash40({s!r}): {h!r}"

    # 2. Hard cap max_links=5 with lowest-weight eviction (12 candidates)
    g = ControlledLinkGraph(data_dir=None, max_links=5)
    for i in range(12):
        g.add_link("test_node", f"fact_{i}", "property", weight=0.10 + i * 0.07, aspect=f"a{i}", deterministic=True)
    live = g.nodes["test_node"]
    assert len(live) == 5, f"Expected 5 live links, got {len(live)}"
    kept = [e["target"] for e in live]
    assert kept == ["fact_11", "fact_10", "fact_9", "fact_8", "fact_7"], f"Bad eviction order: {kept}"

    # 3. Staging quarantine (`links_pending`): stays pending on 1, promotes on 2
    st1 = g.add_link("dyn_node", "dynamic fact", "property", weight=0.80, aspect="speed", deterministic=False)
    assert st1 == "pending" and "dyn_node" not in g.nodes, f"Should stay pending: {st1}"
    st2 = g.add_link("dyn_node", "dynamic fact", "property", weight=0.85, aspect="speed", deterministic=False)
    assert st2 == "promoted" and "dyn_node" in g.nodes and len(g.nodes["dyn_node"]) == 1, f"Should promote: {st2}"

    # 4. Seed defaults + bounded hop=1 + alias expansion + zero false positives
    g.seed_defaults()
    assert len(g.nodes["lfm3-1.7b-hashlex"]) == 5

    h_gpu = g.query_links("Which graphics card runs LFM3-1.7B-HashLex?", max_results=1, max_hops=1)
    assert h_gpu and "RX 9070 XT" in h_gpu[0]["target"], f"Bad GPU lookup: {h_gpu}"

    h_layers = g.query_links("Which graphics card runs LFM3-1.7B-HashLex? How many layers does it have?", max_results=2, max_hops=1)
    assert any("22 layers" in x["target"] for x in h_layers), f"Bad layers lookup: {h_layers}"

    h_votes = g.query_links("What is HashLex? How many votes does its inner voice use?", max_results=1, max_hops=1)
    assert h_votes and "3-vote" in h_votes[0]["target"], f"Bad votes lookup: {h_votes}"

    fp = 0
    for q in ADV_PROMPTS:
        res = g.query_links(q, max_results=2, max_hops=1)
        if res:
            fp += 1
            print(f"FP on {q!r}: {res}")
    assert fp == 0, f"Unexpected adversarial false positives: {fp}"

    # 5. Latency benchmark over 1,000 queries
    t0 = time.perf_counter()
    for _ in range(1000):
        g.query_links("Which graphics card runs LFM3-1.7B-HashLex?", max_results=1, max_hops=1)
    avg_ms = (time.perf_counter() - t0)  # seconds * 1000 / 1000 == ms/query

    report = {
        "prefix5_len": 5,
        "hash40_len": 5,
        "max_links_enforced": True,
        "eviction_top5": kept,
        "pending_to_promoted_ok": True,
        "collisions": g.collisions,
        "gpu_hit": h_gpu[0],
        "votes_hit": h_votes[0],
        "adversarial_fp": fp,
        "avg_query_ms_1000x": round(avg_ms, 4),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("GRAPH 5-BYTE UNIT TESTS PASSED:", json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
