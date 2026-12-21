# Graphic-AI (`graphic-ai` branch)

Experimental standalone fork **`G:\ai-models\LFM3-1.7B-GraphicAI`** communicating strictly via **`ASCII <-> vec3 <-> ASCII`**. Neither `main` nor `G:\ai-models\LFM3-1.7B-HashLex` / `G:\ai-models\LFM3-1.7B` are modified.

## How it works

1. **Input (`ASCII -> vec3`):** `vec3_codec.ascii_to_vec3()` detects 2D ASCII drawings, computes a normalized `vec3 = (cx, cy, density)`, and classifies the shape (`sphere`, `cube`, `pyramid`, `torus`, or `text`).
2. **Neural Core (`LFM3-1.7B-GraphicAI`, 22 layers BF16):** Runs the full HashLex pipeline (Tier 0, FTS5, 3-vote inner voice, BLT-lite entropy stop, JSON refiner) and projects the last hidden state (`2048`) through a fixed orthonormal QR matrix (`2048 x 3`, seed `2026`) into a real latent **`vec3 = (vx, vy, vz)`**.
3. **Output (`vec3 -> SDF 3D -> 7-bit ASCII`):** `render_sdf_ascii()` ray-marches 5 real 3D primitives (`sphere`, `cube`, `torus`, `cone`, `pyramid`) driven by `(vx, vy, vz)` and entropy jitter (clean cyan sphere for `LOOKUP`/`ACCEPT`, pyramid for `kb+gpu`, jittered orange/red torus on `ABSTAIN`/`REVISE`/`REJECT`). Every output character satisfies `ord(c) < 128`.

## Launch & Test

- **Browser Terminal UI (`http://127.0.0.1:8789`):** `start_graphic_ai.bat`
- **Build copy:** `build_lfm3_graphic_ai.py`
- **Verification suite:** `exp_graphic_ai_test.py` -> `exp_graphic_ai_test.json`
