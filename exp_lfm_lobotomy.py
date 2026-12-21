"""Baseline & non-destructive layer-poke script for LiquidAI/LFM3-1.7B.

Leaves model files on disk completely untouched; all MLP/conv scaling uses
PyTorch forward hooks in RAM.

Examples:
  python exp_lfm_lobotomy.py --inspect
  python exp_lfm_lobotomy.py --scale-mlp "22:0.0,23:0.0"
  python exp_lfm_lobotomy.py --prompt "What is a CPU?"
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Dict, List, Tuple

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROMPTS: List[Tuple[str, str]] = [
    ("greeting", "Hello! Who are you in one short sentence?"),
    ("cpu", "What is a CPU? Answer in one short sentence."),
    ("alphabet", "List the English alphabet from A to Z separated by spaces."),
    ("math_trap", "Solve or reject this expression with units: 12 lei + 30 MB ="),
]


def parse_scales(spec: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    if not spec.strip():
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Expected layer:scale, got {part!r}")
        idx_s, val_s = part.split(":", 1)
        out[int(idx_s.strip())] = float(val_s.strip())
    return out


def count_params(mod: torch.nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def inspect_model(model: torch.nn.Module) -> None:
    cfg = model.config
    print("=== MODEL ARCHITECTURE ===")
    print(f"model_type: {cfg.model_type} | layers: {cfg.num_hidden_layers} | hidden: {cfg.hidden_size} | inter: {cfg.intermediate_size} | vocab: {cfg.vocab_size}")
    print(f"total params: {count_params(model):,}")
    print(f"tie_word_embeddings: {getattr(cfg, 'tie_word_embeddings', None)} | use_sandwich_norm: {getattr(cfg, 'use_sandwich_norm', None)}")
    print("\nIdx  Type              Children (params)")
    print("---  ----------------  -------------------------------------------------------------")
    for i, layer in enumerate(model.model.layers):
        ltype = cfg.layer_types[i]
        children = ", ".join(f"{name}({count_params(mod) / 1e6:.2f}M)" for name, mod in layer.named_children())
        print(f"{i:3d}  {ltype:16s}  {children}")
    print()


def attach_scale_hooks(model: torch.nn.Module, scales: Dict[int, float], attr: str) -> list:
    handles = []
    layers = model.model.layers
    for idx, scale in sorted(scales.items()):
        if idx < 0 or idx >= len(layers):
            raise IndexError(f"Layer index {idx} out of range (0..{len(layers) - 1})")
        layer = layers[idx]
        if not hasattr(layer, attr):
            raise AttributeError(f"Layer {idx} has no submodule {attr!r}")
        target = getattr(layer, attr)

        def _make_hook(s: float):
            def _hook(_mod, _inp, output):
                if isinstance(output, tuple):
                    return (output[0] * s,) + output[1:]
                return output * s

            return _hook

        handles.append(target.register_forward_hook(_make_hook(scale)))
        print(f"[hook] layer {idx:2d}.{attr} * {scale}")
    return handles


def format_prompt(tokenizer, text: str, think: bool = False) -> str:
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=think,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return text


def run_prompt(
    model,
    tokenizer,
    device: str,
    label: str,
    prompt: str,
    max_new_tokens: int,
    use_cache: bool = False,
    think: bool = False,
) -> None:
    rendered = format_prompt(tokenizer, prompt, think=think)
    inputs = tokenizer(rendered, return_tensors="pt").to(device)
    in_len = inputs["input_ids"].shape[-1]

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=use_cache,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    gen_ids = out[0, in_len:]
    n_tok = int(gen_ids.shape[-1])
    tps = n_tok / dt if dt > 0 else 0.0
    reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    print(f"--- [{label}] ({n_tok} tok in {dt:.2f}s = {tps:.1f} tok/s) ---")
    print(f"PROMPT: {prompt}")
    print(f"OUTPUT: {reply}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="LFM3-1.7B baseline & non-destructive layer-poke runner")
    ap.add_argument("--model", default=r"G:\ai-models\LFM3-1.7B")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--inspect", action="store_true", help="Print all 24 layers and submodule names/params")
    ap.add_argument("--scale-mlp", default="", help='Comma-separated layer:scale for feed_forward, e.g. "22:0.0,23:0.0"')
    ap.add_argument("--scale-op", default="", help='Comma-separated layer:scale for conv/self_attn, e.g. "23:0.0"')
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--attn", choices=["eager", "sdpa"], default="eager")
    ap.add_argument("--use-cache", action="store_true", help="Enable KV/conv cache (currently broken on transformers 5.27.1 + LFM3)")
    ap.add_argument("--think", action="store_true", help="Allow <think> reasoning block in chat template")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--prompt", default="", help="Optional single prompt instead of the 4-prompt baseline suite")
    ap.add_argument("--no-gen", action="store_true", help="Skip generation (only load + inspect)")
    args = ap.parse_args()

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    print(f"python: {sys.version.split()[0]} | torch: {torch.__version__} | transformers: {transformers.__version__}")
    print(f"device: {args.device}" + (f" ({torch.cuda.get_device_name(0)})" if args.device.startswith("cuda") and torch.cuda.is_available() else ""))
    print(f"model:  {args.model} | dtype: {args.dtype} | attn: {args.attn} | cache: {args.use_cache} | think: {args.think}")

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        **{dtype_kw: dtype_map[args.dtype]},
        attn_implementation=args.attn,
        trust_remote_code=True,
    )
    model.to(args.device)
    model.eval()
    print(f"loaded in {time.perf_counter() - t_load:.2f}s\n")

    if args.inspect:
        inspect_model(model)

    handles = []
    if args.scale_mlp:
        handles.extend(attach_scale_hooks(model, parse_scales(args.scale_mlp), "feed_forward"))
    if args.scale_op:
        for idx, scale in sorted(parse_scales(args.scale_op).items()):
            layer = model.model.layers[idx]
            attr = "self_attn" if getattr(layer, "is_attention_layer", False) else "conv"
            handles.extend(attach_scale_hooks(model, {idx: scale}, attr))

    if not args.no_gen:
        prompts = [("custom", args.prompt)] if args.prompt else DEFAULT_PROMPTS
        for label, prompt in prompts:
            run_prompt(model, tokenizer, args.device, label, prompt, args.max_new_tokens, use_cache=args.use_cache, think=args.think)

    for h in handles:
        h.remove()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
