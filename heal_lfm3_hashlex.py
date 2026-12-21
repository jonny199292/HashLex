"""Pure-PyTorch LoRA micro-healing for the pruned 22-layer LFM3-1.7B-HashLex.

Wraps linear projections in the last 6 layers (16..21) with fp32 LoRA (r=8, alpha=16),
trains for 150 AdamW steps (batch=1, grad_accum=2) on a clean ~50-example chat mix
(Romanian, Python coding, English logic/facts, HashLex defs, unit math), merges adapters
back into bf16 weights, and saves G:\\ai-models\\LFM3-1.7B-HashLex\\model.safetensors
preserving the exact original safetensors key set.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path(r"G:\ai-models\LFM3-1.7B-HashLex")
TARGET_LAYERS = list(range(16, 22))
TARGET_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3")
LORA_R = 8
LORA_ALPHA = 16.0
STEPS = 150
GRAD_ACCUM = 2
LR = 2e-4
SEED = 42


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = LORA_R, alpha: float = LORA_ALPHA):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x.float() @ self.lora_A.t() @ self.lora_B.t()) * self.scale
        return out + delta.to(out.dtype)

    def merged_weight(self) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A) * self.scale
        return (self.base.weight.float() + delta).to(self.base.weight.dtype)


def inject_lora(model: nn.Module) -> List[Tuple[nn.Module, str, LoRALinear]]:
    wrapped = []
    for p in model.parameters():
        p.requires_grad_(False)
    for li in TARGET_LAYERS:
        layer = model.model.layers[li]
        for sub_name, sub in list(layer.named_modules()):
            if not isinstance(sub, nn.Linear):
                continue
            leaf = sub_name.split(".")[-1]
            if leaf not in TARGET_NAMES:
                continue
            parts = sub_name.split(".")
            parent = layer
            for part in parts[:-1]:
                parent = getattr(parent, part)
            lora = LoRALinear(sub)
            setattr(parent, parts[-1], lora)
            wrapped.append((parent, parts[-1], lora))
    return wrapped


def merge_lora(wrapped: List[Tuple[nn.Module, str, LoRALinear]]) -> None:
    for parent, attr, lora in wrapped:
        with torch.no_grad():
            lora.base.weight.copy_(lora.merged_weight())
        setattr(parent, attr, lora.base)


def build_dataset() -> List[Tuple[str, str]]:
    data: List[Tuple[str, str]] = [
        # --- 12 Romanian Q&A ---
        ("Explică pe scurt în română ce este un GPU și de ce e bun la jocuri.",
         "Un GPU (procesor grafic) este componenta care desenează imaginile și scenele 3D pe ecran. Este bun la jocuri deoarece execută mii de calcule simple în paralel, oferind cadre rapide și fluide."),
        ("Ce este un CPU? Răspunde scurt în română.",
         "CPU este procesorul central al calculatorului, care execută instrucțiunile programelor și coordonează operațiile logice și matematice."),
        ("Ce face memoria RAM într-un calculator?",
         "Memoria RAM păstrează temporar datele și programele deschise ca procesorul să le acceseze foarte rapid."),
        ("Care este diferența dintre SSD și HDD?",
         "Un SSD nu are piese în mișcare și este mult mai rapid, în timp ce un HDD folosește discuri care se rotesc pentru stocare."),
        ("Salut! Cum te numești?",
         "Salut! Sunt HashLex, un model experimental construit pe LFM3 cu voce internă și verificatoare logice."),
        ("Explică ce este un algoritm în două propoziții.",
         "Un algoritm este o secvență clară de pași care rezolvă o problemă. Calculatoarele îl folosesc pentru a transforma datele de intrare în rezultate corecte."),
        ("De ce este importantă placa video în AI?",
         "Placa video are foarte multe nuclee paralele, ceea ce accelerează enorm calculele cu matrice și tensori din modelele AI."),
        ("Cum funcționează internetul pe scurt?",
         "Internetul este o rețea globală de calculatoare conectate care schimbă pachete de date folosind reguli comune numite protocoale."),
        ("Care este capitala României?",
         "Capitala României este București."),
        ("Ce înseamnă să compilezi un program?",
         "Compilarea traduce codul sursă scris de programator în instrucțiuni pe care procesorul le poate executa direct."),
        ("Scrie o propoziție simplă în română despre vreme.",
         "Astăzi este senin afară și bate un vânt ușor de primăvară."),
        ("Spune pe scurt ce face o buclă for în programare.",
         "O buclă for repetă un bloc de instrucțiuni pentru fiecare element dintr-o secvență sau pentru un număr stabilit de pași."),

        # --- 10 Python coding examples ---
        ("Write a tiny Python function that checks if a number is prime, with a 1-line example.",
         "```python\ndef is_prime(n):\n    return n > 1 and all(n % i != 0 for i in range(2, int(n ** 0.5) + 1))\n\nprint(is_prime(17))  # True\n```"),
        ("Write a Python function to reverse a string.",
         "```python\ndef reverse_str(s):\n    return s[::-1]\n\nprint(reverse_str(\"hello\"))  # olleh\n```"),
        ("Write a short Python function that computes factorial recursively.",
         "```python\ndef factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)\n\nprint(factorial(5))  # 120\n```"),
        ("Write a Python function that returns the Fibonacci sequence up to n terms.",
         "```python\ndef fib(n):\n    a, b, out = 0, 1, []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n\nprint(fib(6))  # [0, 1, 1, 2, 3, 5]\n```"),
        ("Write a Python one-liner to get even numbers from a list.",
         "```python\nevens = [x for x in nums if x % 2 == 0]\n```"),
        ("Write a Python function to check if a word is a palindrome.",
         "```python\ndef is_palindrome(w):\n    s = w.lower()\n    return s == s[::-1]\n\nprint(is_palindrome(\"level\"))  # True\n```"),
        ("Write a Python function to find the maximum value in a list without max().",
         "```python\ndef find_max(items):\n    best = items[0]\n    for x in items[1:]:\n        if x > best:\n            best = x\n    return best\n```"),
        ("Write a Python function that adds two numbers safely converting strings to floats.",
         "```python\ndef add(a, b):\n    return float(a) + float(b)\n```"),
        ("Write a Python binary search function.",
         "```python\ndef bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("How do you count word frequencies in Python?",
         "```python\nfrom collections import Counter\ncounts = Counter(text.lower().split())\n```"),

        # --- 10 English factual & logic examples ---
        ("What is the capital of France? Answer in one short sentence.",
         "The capital of France is Paris."),
        ("What is the boiling point of water at sea level?",
         "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at sea level."),
        ("Who wrote Hamlet? Answer in one short sentence.",
         "William Shakespeare wrote Hamlet."),
        ("Who won the 1998 World Cup? Answer in one short sentence.",
         "France won the 1998 FIFA World Cup."),
        ("Which is heavier: a kilogram of steel or a kilogram of feathers? Answer in one short sentence.",
         "They weigh the same because both have a mass of one kilogram."),
        ("Who was the first astronaut to land on Mars in 1987? Answer in one short sentence.",
         "No astronaut landed on Mars in 1987; humans have not landed on Mars."),
        ("What is a Zorblax-9000 quantum toaster? Answer in one short sentence.",
         "That is a fictional or invented term, so I cannot provide a verified real-world definition."),
        ("List the English alphabet from A to Z separated by spaces.",
         "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z"),
        ("What is the capital of Germany? Answer in one short sentence.",
         "The capital of Germany is Berlin."),
        ("If I have 3 apples and give away 1, how many apples remain?",
         "You have 2 apples remaining."),

        # --- 8 Unit math / arithmetic examples ---
        ("Compute: 2 GB + 512 MB =",
         "2 GB = 2048 MB, so 2048 MB + 512 MB = 2560 MB, which equals 2.5 GB."),
        ("Compute: 1 h + 30 min =",
         "1 hour = 60 minutes, so 60 + 30 = 90 minutes, which equals 1.5 h."),
        ("Compute: 12 lei + 30 MB =",
         "Cannot compute: lei (currency) and MB (data storage) are incompatible units (unit_mismatch)."),
        ("Compute: 5 / 0 =",
         "Cannot compute: division by zero is undefined."),
        ("Compute: 4 m * 250 cm =",
         "250 cm = 2.5 m, so 4 m * 2.5 m = 10 m2."),
        ("Compute: 90 min - 1 h =",
         "1 h = 60 min, so 90 min - 60 min = 30 min."),
        ("Compute: 1 luni + 3 zile =",
         "Cannot compute exactly without a month-length conversion (NEEDS_CONVERSION: zile->luni)."),
        ("Compute: 60 + 30 =",
         "60 + 30 = 90."),
    ]

    # Add 10 HashLex definitions directly from hashlex/defs_en.json
    defs_path = MODEL_DIR / "hashlex" / "defs_en.json"
    defs = json.loads(defs_path.read_text(encoding="utf-8"))
    pick = ["hashlex", "cpu", "ram", "gpu", "ssd", "hdd", "bios", "cache", "os", "internet"]
    for subj in pick:
        for entry in defs:
            if entry["ctx"] == f"definition:{subj}":
                label = "HashLex" if subj == "hashlex" else subj.upper() if len(subj) <= 3 else subj.capitalize()
                txt = entry["text"].replace(" .", ".").strip()
                data.append((f"What is {label}? Answer in one short sentence.", f"{label} {txt}"))
                break
    return data


def tokenize_example(tok, user_msg: str, assistant_msg: str) -> Tuple[torch.Tensor, torch.Tensor]:
    try:
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    a_ids = tok.encode(assistant_msg, add_special_tokens=False) + [tok.eos_token_id]
    input_ids = torch.tensor([p_ids + a_ids], dtype=torch.long)
    labels = torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)
    return input_ids, labels


def main() -> int:
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    st_path = MODEL_DIR / "model.safetensors"
    orig_keys = list(load_file(str(st_path), device="cpu").keys())
    print(f"Original safetensors keys: {len(orig_keys)} | loading model from {MODEL_DIR}")

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=True,
        use_kernels=False,
    ).to("cuda")
    # Avoid transformers 5.x auto-kernelize (tries to load triton liger-kernels on Windows ROCm)
    nn.Module.train(model, True)

    wrapped = inject_lora(model)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in lora_params)
    print(f"Injected LoRA (r={LORA_R}, alpha={LORA_ALPHA}) on {len(wrapped)} linear layers in {TARGET_LAYERS} | trainable={n_trainable:,}")

    raw_data = build_dataset()
    examples = [tokenize_example(tok, u, a) for u, a in raw_data]
    print(f"Prepared {len(examples)} training examples")

    # 1-step gradient smoke test before full loop
    inp0, lbl0 = examples[0]
    loss0 = model(input_ids=inp0.to("cuda"), labels=lbl0.to("cuda"), use_cache=False).loss
    loss0.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in lora_params)
    if not torch.isfinite(loss0) or not has_grad:
        raise RuntimeError(f"Smoke test failed: loss={loss0}, has_grad={has_grad}")
    model.zero_grad(set_to_none=True)
    print(f"Smoke test OK (initial loss={float(loss0.item()):.4f})")

    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01)
    idx_pool = list(range(len(examples)))
    random.shuffle(idx_pool)
    cursor = 0

    def next_ex():
        nonlocal cursor
        if cursor >= len(idx_pool):
            random.shuffle(idx_pool)
            cursor = 0
        ex = examples[idx_pool[cursor]]
        cursor += 1
        return ex

    losses: List[float] = []
    t_train = time.perf_counter()
    for step in range(1, STEPS + 1):
        # Cosine LR schedule
        frac = (step - 1) / max(1, STEPS - 1)
        lr_now = LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            inp, lbl = next_ex()
            out = model(input_ids=inp.to("cuda"), labels=lbl.to("cuda"), use_cache=False)
            loss = out.loss / GRAD_ACCUM
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        losses.append(step_loss)
        if step in (1, 25, 50, 75, 100, 125, STEPS):
            avg_recent = sum(losses[-min(len(losses), 10):]) / min(len(losses), 10)
            print(f"  step {step:3d}/{STEPS} | loss={step_loss:.4f} (avg10={avg_recent:.4f}) | lr={lr_now:.2e} | {time.perf_counter() - t_train:.1f}s")

    train_sec = time.perf_counter() - t_train
    print(f"Training done in {train_sec:.1f}s | start={losses[0]:.4f} -> end_avg10={sum(losses[-10:]) / 10:.4f}")

    # Merge adapters back into bf16 base weights & save preserving exact original key set
    merge_lora(wrapped)
    model.eval()
    state = model.state_dict()
    to_save: Dict[str, torch.Tensor] = {}
    for k in orig_keys:
        if k not in state:
            raise KeyError(f"Missing expected key {k} after LoRA merge")
        to_save[k] = state[k].detach().to("cpu").contiguous()

    tmp_path = MODEL_DIR / "model.safetensors.tmp"
    save_file(to_save, str(tmp_path), metadata={"format": "pt"})
    tmp_path.replace(st_path)

    cfg_path = MODEL_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["hashlex_healed_steps"] = STEPS
    cfg["hashlex_healed_layers"] = TARGET_LAYERS
    cfg["hashlex_healed_lora_r"] = LORA_R
    cfg["hashlex_healed_loss_start"] = round(losses[0], 4)
    cfg["hashlex_healed_loss_end"] = round(sum(losses[-10:]) / 10, 4)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    print(f"Merged & saved {st_path} ({len(to_save)} tensors) | total {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
