# Third-party notices

The [MIT License](LICENSE) covers the code and documentation written for HashLex. It does not override the terms below.

## LiquidAI/LFM3-1.7B

- Licensor: Liquid AI, Inc. — https://huggingface.co/LiquidAI/LFM3-1.7B
- License: **LFM Open License v1.0**, full text in [`LICENSES/LFM-Open-License-1.0.txt`](LICENSES/LFM-Open-License-1.0.txt)
- No model weights are distributed in this repository.

Material in this branch that relates to the model:

- `weights/lfm3_3d_coords.json` holds 3D coordinates computed (SVD, `2048 -> 3`) from the token embeddings of the modified model.
- `weights/gaussians.json` is built from those coordinates.

These two files are treated as derived from LFM3-1.7B and are provided under the LFM Open License v1.0, not under MIT. They are modified data: extracted, reduced to 3 dimensions and combined with HashLex text.

Commercial use of the model or of derivative works is limited by that license to entities below US$10,000,000 annual revenue (read the license for the exact terms). "LFM" and "Liquid AI" are names of their owner; this project is not affiliated with or endorsed by Liquid AI.
