"""Run a local Hugging Face chat model on every variant (greedy decoding, batched)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .prompts import messages
from .text import clean
from .transforms import Variant


def generate_all(
    variants: list[Variant],
    model_name: str,
    prompt: str = "strict",
    batch_size: int = 8,
    max_new_tokens: int = 24,
) -> tuple[list[dict], dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, device_map="cuda")
    model.eval()
    texts = [
        tok.apply_chat_template(
            messages(prompt, v.passages, v.question), tokenize=False, add_generation_prompt=True
        )
        for v in variants
    ]
    # longest first: fewer padding tokens per batch and an early out-of-memory if any
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    outputs: dict[int, str] = {}
    n_tokens = 0
    t0 = time.perf_counter()
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        n_tokens += int(enc["attention_mask"].sum())
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        new = gen[:, enc["input_ids"].shape[1] :]
        for i, seq in zip(idx, new, strict=True):
            outputs[i] = clean(tok.decode(seq, skip_special_tokens=True))
        if start // batch_size % 20 == 0:
            print(f"  {start + len(idx)}/{len(order)} done", flush=True)
    seconds = time.perf_counter() - t0
    rows = [
        {
            "case_id": v.case_id,
            "transform": v.transform,
            "output": outputs[i],
            **({"expected": v.expected} if v.expected is not None else {}),
        }
        for i, v in enumerate(variants)
    ]
    info = {
        "model": model_name,
        "prompt": prompt,
        "n_prompts": len(variants),
        "prompt_tokens": n_tokens,
        "gpu_seconds": round(seconds, 1),
        "gpu": torch.cuda.get_device_name(0),
    }
    del model
    torch.cuda.empty_cache()
    return rows, info


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
