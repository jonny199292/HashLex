# AI-Gaussian (`ai-gaussian` branch of HashLex)

> **Origin and attribution.** **HashLex** by Ionuț-Constantin Stelian (`jonny199292`): deterministic logic tables combined with LFM3-1.7B, an `ASCII <-> vec3 <-> ASCII` model variant (Graphic-AI) and a 3D Gaussian + SDF engine (AI-Gaussian). Development history: https://github.com/jonny199292/HashLex
>
> You are welcome to use it under the licenses in the repository. Keep the copyright notice, and please credit and link the original if you show or build on this work.

A standalone **3D Gaussian Splatting + Signed Distance Field (SDF)** engine in pure JavaScript (ES modules, **0 npm dependencies**), seeded from `LFM3-1.7B-HashLex` token embeddings (projected `2048 -> 3` with SVD) and HashLex definitions.

## Branches

| Branch | What it holds | Run it |
| :--- | :--- | :--- |
| [`main`](https://github.com/jonny199292/HashLex/tree/main) | Table-based engine (JS + Rust), browser lab, LFM3-1.7B-HashLex research | `node tests/run.mjs` |
| [`graphic-ai`](https://github.com/jonny199292/HashLex/tree/graphic-ai) | Everything in `main` plus the `ASCII <-> vec3 <-> ASCII` model variant | `start_graphic_ai.bat` |
| [`ai-gaussian`](https://github.com/jonny199292/HashLex/tree/ai-gaussian) | Separate 3D Gaussian Splatting + SDF engine in pure JavaScript | `node server.mjs` |

## Quick start

```powershell
node tests/run.mjs        # 16 tests
node server.mjs           # http://127.0.0.1:8790 (change with the PORT variable)
```

`start_ai_gaussian.bat` does the same but expects the folder at `G:\ai-gaussian`.

## Architecture

| File | Contents |
| :--- | :--- |
| `src/math3d.js` | `vec3`, `quatToMat3`, covariance `Σ = R·S·Sᵀ·Rᵀ` and its inverse, Mahalanobis distance, EWA projection `Σ_2d = J·W·Σ·Wᵀ·Jᵀ`, SDF primitives (`sphere`, `box`, `torus`, `cone`, `capsule`), smooth-min |
| `src/gaussian_brain.js` | `vec3_math` and `mathctx`, Mahalanobis retrieval, link graph (`max_links = 5`), 3-vote gate, densify / accept / reject / opacity pruning, letter and word bouncing |
| `src/sdf_splat_renderer.js` | Canvas 3D orbit viewport with click-to-inspect |
| `server.mjs`, `index.html` | Local server and interface |
| `weights/gaussians.json` | 140 Gaussians |
| `weights/lfm3_3d_coords.json` | 3D coordinates of 171 words |
| `scripts/` | `export_lfm3_embeddings.py` and `import_hashlex_weights.mjs`, which build the two files above (hard-coded `G:\` paths) |

## Interface

View modes **Splats**, **SDF**, **Hybrid**; switches **Dream**, **Alive**, **Bounce**, **Rays**; node actions **Accept**, **Reject**, **Prune**; input actions **Send**, **Densify**, **Pulse Thought**.

## Server API

| Method | Path |
| :--- | :--- |
| `GET` | `/api/health`, `/api/gaussians` |
| `POST` | `/api/chat`, `/api/resonate`, `/api/learn`, `/api/node_action`, `/api/prune` |

The server listens on `127.0.0.1` only.

## Citation

GitHub's **Cite this repository** button uses [`CITATION.cff`](CITATION.cff) (default branch). BibTeX for this branch:

```bibtex
@software{stelian_2026_ai_gaussian,
  author  = {Stelian, Ionu{\c{t}}-Constantin},
  title   = {AI-Gaussian: Standalone 3D Gaussian Splatting and SDF AI Engine},
  year    = {2026},
  url     = {https://github.com/jonny199292/HashLex/tree/ai-gaussian},
  license = {MIT}
}
```

## License

Copyright (c) 2026 Ionuț-Constantin Stelian (`jonny199292`).

The code and documentation written for this project are released under the [MIT License](LICENSE). Material derived from or generated with `LiquidAI/LFM3-1.7B` is subject to the **LFM Open License v1.0**, which is not MIT and limits commercial use (entities with annual revenue of US$10 million or more are not licensed for it). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
