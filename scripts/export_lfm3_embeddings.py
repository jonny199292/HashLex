"""Read-only exporter: projects LFM3-1.7B-HashLex token embeddings into 3D via SVD.

Reads G:\\ai-models\\LFM3-1.7B-HashLex\\model.embed_tokens.weight on CPU without
modifying any model files, selects definition subjects + top base vocabulary words,
runs centered SVD -> 3D coordinates normalized to [-2.2, 2.2], and writes
G:\\ai-gaussian\\weights\\lfm3_3d_coords.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
CORPUS_DIR = Path(r"G:\ai-model-test\corpus")
OUT_JSON = Path(r"G:\ai-gaussian\weights\lfm3_3d_coords.json")


def main() -> int:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    defs = json.loads((CORPUS_DIR / "defs_en.json").read_text(encoding="utf-8"))
    def_words = [d["ctx"].split(":", 1)[1].lower() for d in defs if d.get("ctx", "").startswith("definition:")]
    base_words = json.loads((CORPUS_DIR / "base_en.json").read_text(encoding="utf-8"))

    # Prioritize all definition subjects + top 120 base words (deduplicated)
    words = []
    seen = set()
    for w in def_words + ["gaussian", "splatting", "sdf", "vector", "matrix", "shader", "ray", "cube", "sphere", "torus", "cone", "pyramid", "hash", "layer", "gpu", "math"] + base_words[:120]:
        wl = str(w).strip().lower()
        if wl and wl not in seen:
            seen.add(wl)
            words.append(wl)

    print(f"Reading embed_tokens.weight from {MODEL_DIR / 'model.safetensors'} ...", flush=True)
    vecs = []
    kept_words = []
    with safe_open(str(MODEL_DIR / "model.safetensors"), framework="pt", device="cpu") as f:
        sl = f.get_slice("model.embed_tokens.weight")
        vocab_n, dim = sl.get_shape()
        for w in words:
            ids = tok.encode(" " + w).ids or tok.encode(w).ids
            valid = [i for i in ids if 0 <= i < vocab_n]
            if not valid:
                continue
            rows = [sl[i : i + 1].float().numpy()[0] for i in valid]
            vecs.append(np.mean(rows, axis=0))
            kept_words.append(w)

    mat = np.stack(vecs, axis=0).astype(np.float32)  # [N, 2048]
    centered = mat - mat.mean(axis=0, keepdims=True)
    # Gram matrix SVD (small N x N, rock-solid on CPU)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :3] * s[:3]
    scale = max(1e-6, float(np.abs(coords).max()))
    coords = coords / scale * 2.2

    out = {
        "source": str(MODEL_DIR),
        "embedding_dim": int(dim),
        "num_words": len(kept_words),
        "explained_sv": [round(float(x), 4) for x in s[:3].tolist()],
        "coords": {w: [round(float(c), 4) for c in coords[i].tolist()] for i, w in enumerate(kept_words)},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(kept_words)} real LFM3 3D coordinates (dim {dim} -> 3) to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
