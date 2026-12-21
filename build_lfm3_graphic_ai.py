"""Build standalone G:\\ai-models\\LFM3-1.7B-GraphicAI (ASCII <-> vec3 <-> ASCII).

Copies G:\\ai-models\\LFM3-1.7B-HashLex without modifying the base model or HashLex copy,
installs vec3_codec.py, and adds:
  - _ensure_vec3_proj(device): fixed orthonormal hidden_size x 3 QR projection (seed=2026)
  - _hidden_to_vec3(tokenizer, text, device): real neural latent vec3 from last hidden state
  - think_and_answer_ascii(...): ASCII -> vec3 -> think_and_answer -> vec3 -> SDF 3D ASCII
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

SRC_MODEL = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
DST_MODEL = Path(r"G:\ai-models\LFM3-1.7B-GraphicAI")
CODEC_SRC = Path(r"G:\ai-model-test\vec3_codec.py")

GRAPHIC_AI_METHODS = r'''
    def _ensure_vec3_proj(self, device):
        proj = getattr(self, "_vec3_proj", None)
        if proj is None or proj.device != device:
            gen = torch.Generator(device="cpu").manual_seed(2026)
            mat = torch.randn(int(self.config.hidden_size), 3, generator=gen, dtype=torch.float32)
            q, _ = torch.linalg.qr(mat)
            self._vec3_proj = q.to(device=device, dtype=torch.float32)
        return self._vec3_proj

    def _hidden_to_vec3(self, tokenizer, text: str, device):
        proj = self._ensure_vec3_proj(device)
        safe_txt = text.strip() or "hello"
        inp = tokenizer(safe_txt, return_tensors="pt", truncation=True, max_length=128).to(device)
        with torch.no_grad():
            out = self.model(**inp, use_cache=False)
            h_last = out.last_hidden_state[0, -1, :].float()
            raw_v = torch.matmul(h_last, proj)
            norm = raw_v.norm().clamp_min(1e-6)
            v = (raw_v / norm).cpu().tolist()
        return [round(float(x), 3) for x in v]

    def think_and_answer_ascii(
        self,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 96,
        allow_retry: bool = True,
        history=None,
    ):
        """Native GraphicAI pipeline: ASCII input -> vec3 -> Tier 0 vec3_math / LFM3-HashLex -> neural vec3 -> 3D SDF ASCII."""
        import time as _time
        t0 = _time.perf_counter()
        try:
            from .vec3_codec import ascii_to_vec3, choose_shape, render_sdf_ascii, solve_vec_math, to_pure_ascii
        except ImportError:
            from vec3_codec import ascii_to_vec3, choose_shape, render_sdf_ascii, solve_vec_math, to_pure_ascii

        clean_in = to_pure_ascii(prompt)
        in_info = ascii_to_vec3(clean_in)

        # Tier 0 deterministic 3D vector / geometry / quadratic solver (< 0.1 ms, 0 GPU)
        vmath = solve_vec_math(clean_in)
        if vmath is not None:
            vec3 = vmath.get("vec3") or [0.4, -0.6, 0.7]
            shape = vmath.get("shape", "sphere")
            rx = 0.35 + vec3[0] * 0.85
            ry = 0.55 + vec3[1] * 1.15
            light = (-0.5 + vec3[0] * 0.35, -0.65 + vec3[1] * 0.25, -0.45 - abs(vec3[2]) * 0.3)
            art = render_sdf_ascii(shape=shape, rx=rx, ry=ry, light=light, jitter=0.0, w=48, h=18)
            ans = to_pure_ascii(vmath["answer"])
            trace_vm = {
                "draft": "",
                "votes": {"form": "+", "confidence": "+", "rules": "+"},
                "mean_prob": 1.0,
                "min_prob": 1.0,
                "verdict": "LOOKUP",
                "lazy_trigger": False,
                "critique": f"lookup:vec3_math:{vmath['tag']}",
                "path": "lookup:vec3_math",
                "correction": ans,
                "quarantined": [],
                "final": ans,
                "votes_summary": "form+ conf+ rules+ (3+/0-)",
                "attempts": 0,
                "draft_tokens": 0,
                "vec3": vec3,
                "input_vec3": in_info,
                "shape": shape,
                "jitter": 0.0,
                "elapsed_sec": round(_time.perf_counter() - t0, 4),
            }
            return {
                "final": ans,
                "ascii_art": to_pure_ascii(art),
                "vec3": vec3,
                "input_vec3": in_info,
                "shape": shape,
                "trace": trace_vm,
            }

        if in_info["is_ascii_art"]:
            v = in_info["vec3"]
            model_prompt = (
                f"The user sent a 2D ASCII drawing classified by the vec3 encoder as a {in_info['shape']} "
                f"(vec3={v}, size={in_info['width']}x{in_info['lines']}). "
                "Acknowledge the ASCII shape concisely in plain English ASCII."
            )
        else:
            model_prompt = clean_in

        res = self.think_and_answer(
            tokenizer,
            model_prompt,
            max_new_tokens=max_new_tokens,
            allow_retry=allow_retry,
            history=history,
        )
        tr = res["trace"]
        device = next(self.parameters()).device
        vec3 = self._hidden_to_vec3(tokenizer, res["final"] or model_prompt, device)

        h_mean = float(tr.get("mean_entropy", 0.0) or 0.0)
        verdict = str(tr.get("verdict", "ACCEPT"))
        path = str(tr.get("path", "gpu"))
        shape = choose_shape(clean_in, in_info, verdict, path, h_mean)

        jitter = 0.0
        if verdict in ("ABSTAIN", "REVISE", "REJECT") or h_mean >= 2.0:
            jitter = min(0.35, max(0.12, (h_mean - 1.2) * 0.15))

        rx = 0.35 + vec3[0] * 0.85
        ry = 0.55 + vec3[1] * 1.15
        light = (-0.5 + vec3[0] * 0.35, -0.65 + vec3[1] * 0.25, -0.45 - abs(vec3[2]) * 0.3)
        art = render_sdf_ascii(shape=shape, rx=rx, ry=ry, light=light, jitter=jitter, w=48, h=18)

        ascii_final = to_pure_ascii(res["final"])
        tr["vec3"] = vec3
        tr["input_vec3"] = in_info
        tr["shape"] = shape
        tr["jitter"] = round(jitter, 3)

        return {
            "final": ascii_final,
            "ascii_art": to_pure_ascii(art),
            "vec3": vec3,
            "input_vec3": in_info,
            "shape": shape,
            "trace": tr,
        }

'''


def main() -> int:
    t0 = time.perf_counter()
    if not SRC_MODEL.exists():
        raise FileNotFoundError(f"Source model missing: {SRC_MODEL}")

    if DST_MODEL.exists():
        shutil.rmtree(DST_MODEL)
    print(f"Copying {SRC_MODEL} -> {DST_MODEL} ...")
    shutil.copytree(SRC_MODEL, DST_MODEL, ignore=shutil.ignore_patterns("__pycache__", "*.jsonl"))

    # Install vec3_codec.py
    shutil.copy2(CODEC_SRC, DST_MODEL / "vec3_codec.py")

    # Apply algebraic equation guard to extract_compute_expr in the GraphicAI copy
    hv_p = DST_MODEL / "hashlex_voice.py"
    hv_src = hv_p.read_text(encoding="utf-8")
    old_fn = (
        'def extract_compute_expr(prompt: str) -> Optional[str]:\n'
        '    m = re.search(r"Compute:\\s*(.+?)\\s*=?\\s*$", prompt, flags=re.IGNORECASE)\n'
        '    if m:\n'
        '        return m.group(1).strip()'
    )
    new_fn = old_fn + (
        '\n    if re.search(r"\\^|\\bsolve\\s+for\\b|=\\s*0\\b", prompt, flags=re.IGNORECASE):\n'
        '        return None\n'
        '    if re.search(rf"\\b\\d+(?!(?:{_UNIT_ALT})\\b)[a-zA-Z]+\\b", prompt):\n'
        '        return None'
    )
    if old_fn in hv_src and "solve\\s+for" not in hv_src:
        hv_p.write_text(hv_src.replace(old_fn, new_fn, 1), encoding="utf-8")

    # Update config.json
    cfg_p = DST_MODEL / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["graphic_ai_enabled"] = True
    cfg["graphic_ai_base_model"] = str(SRC_MODEL)
    cfg["graphic_ai_codec"] = "vec3_ascii_sdf"
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Patch modeling_lfm3.py in the NEW GraphicAI copy only
    mod_p = DST_MODEL / "modeling_lfm3.py"
    src = mod_p.read_text(encoding="utf-8")
    anchor = '\n__all__ = ["Lfm3ForCausalLM", "Lfm3Model", "Lfm3PreTrainedModel"]'
    if anchor not in src:
        raise RuntimeError("Missing __all__ anchor in modeling_lfm3.py")
    patched = src.replace(anchor, "\n" + GRAPHIC_AI_METHODS + anchor)
    mod_p.write_text(patched, encoding="utf-8")

    size_mb = (DST_MODEL / "model.safetensors").stat().st_size / (1024 * 1024)
    print(f"Built {DST_MODEL} ({size_mb:.1f} MB weights) in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
