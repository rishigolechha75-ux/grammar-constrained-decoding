"""End-to-end: does constraining a small model make its JSON valid, and what does it cost?

SmolLM2-135M-Instruct, greedy decoding, on the first N Glaiveai2K test schemas that gramask
compiles. Each schema is asked for twice: unconstrained, and with gramask masks applied.

Usage: python -m bench.generation --n 40
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from jsonschema.validators import validator_for

from bench.adapters import MODEL, load_schemas, snapshot
from gramask import Engine, GrammarError, Vocabulary
from gramask.generate import generate

PROMPT = "Produce one realistic example value for this schema. Reply with JSON only."


def judge(text: str, schema: dict) -> tuple[bool, bool]:
    """(parses as JSON, validates against the schema)."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return False, False
    return True, validator_for(schema)(schema).is_valid(value)


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", default="reports/generation.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(4)
    path = snapshot(MODEL, need="model.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32).eval()
    vocab = Vocabulary.from_tokenizer_json(path / "tokenizer.json", "<|im_end|>")
    engine = Engine(vocab)  # shared across schemas, as a server would

    rows = []
    for subset, uid, text in load_schemas(["Glaiveai2K"], 200):
        if len(rows) >= args.n:
            break
        schema = json.loads(text)
        t0 = time.perf_counter()
        try:
            compiled = engine.compile_schema(schema)
        except GrammarError:
            continue
        compile_s = time.perf_counter() - t0
        messages = [{"role": "system", "content": "JSON Schema:\n" + json.dumps(schema)},
                    {"role": "user", "content": PROMPT}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                               tokenize=True)
        if not isinstance(prompt, list):
            prompt = prompt["input_ids"]
        row = {"id": uid, "compile_s": compile_s}
        for mode in ("unconstrained", "constrained"):
            matcher = compiled.matcher() if mode == "constrained" else None
            g = generate(model, tokenizer, prompt, matcher, vocab, args.max_new_tokens,
                         eos_id=vocab.eos_id)
            parses, valid = judge(g.text.strip(), schema)
            row[mode] = {"text": g.text, "tokens": g.tokens, "seconds": g.seconds,
                         "mask_seconds": g.mask_seconds, "hit_limit": g.hit_limit,
                         "parses": parses, "valid": valid,
                         "mask_p50_ms": float(np.median(g.mask_times) * 1e3) if g.mask_times
                         else None}
        rows.append(row)
        print(len(rows), uid, row["unconstrained"]["valid"], row["constrained"]["valid"],
              flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"model": MODEL, "n": len(rows),
                                          "max_new_tokens": args.max_new_tokens,
                                          "rows": rows}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
