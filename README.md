## Citation & Attribution

If you use **AI-Gaussian**, its 3D Gaussian + SDF pipeline, EWA projection notes, or seeded weights (`weights/gaussians.json`) in a video, article, benchmark, or derivative project, please credit the original repository:

```bibtex
@software{stelian_2026_ai_gaussian,
  author  = {Ionuț-Constantin Stelian (jonny199292)},
  title   = {AI-Gaussian: Standalone 3D Gaussian Splatting and SDF AI Engine},
  year    = {2026},
  url     = {[https://github.com/jonny199292/AI-Gaussian](https://github.com/jonny199292/AI-Gaussian)},
  license = {MIT}
}

# AI-Gaussian

Standalone pure-JavaScript (ES modules, **0 npm dependencies**) **3D Gaussian Splatting + Signed Distance Field (SDF)** AI engine seeded from real **`LFM3-1.7B-HashLex`** token embeddings (projected `2048 -> 3` via SVD) and **HashLex** definitions.

## Architecture

- **`src/math3d.js`** — `vec3`, `quatToMat3`, real 3D covariance `Σ = R·S·S^T·R^T`, `Σ^-1`, Mahalanobis distance `(p-μ)^T Σ^-1 (p-μ)`, EWA 2D splat projection `Σ_2d = J·W·Σ·W^T·J^T`, analytical SDF primitives (`sphere`, `box`, `torus`, `cone`, `capsule`), and smooth-min `smin`.
- **`src/gaussian_brain.js`** — Deterministic Tier 0 `vec3_math` + `mathctx` (emitting live 3D vector overlays), Mahalanobis neighborhood retrieval, controlled `max_links = 5` graph, 3-vote gate, and live 3DGS **Densification / Accept / Reject / Opacity Pruning**.
- **`src/sdf_splat_renderer.js`** — Interactive HTML5 Canvas 3D orbit viewport with **Splats**, **SDF**, and **Hybrid** modes plus click-to-inspect Gaussian telemetry.
- **`weights/gaussians.json`** — `140` 3D Gaussians built by `scripts/export_lfm3_embeddings.py` (read-only SVD on `G:\ai-models\LFM3-1.7B-HashLex`) + `scripts/import_hashlex_weights.mjs`.

## Quick Start

```powershell
node tests/run.mjs
.\start_ai_gaussian.bat   # opens http://127.0.0.1:8790
```
