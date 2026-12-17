"""Greedy generation with a Hugging Face causal LM, optionally constrained by a grammar.

Kept deliberately small: a manual decoding loop with a KV cache, where the only change for
constrained decoding is ``logits[~mask] = -inf`` before the argmax. Needs torch + transformers
(optional dependencies of the package).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Generation:
    text: str
    tokens: int
    seconds: float
    mask_seconds: float = 0.0
    hit_limit: bool = False
    mask_times: list[float] = field(default_factory=list)


def generate(model, tokenizer, prompt_ids, matcher=None, vocab=None, max_new_tokens: int = 256,
             eos_id: int | None = None) -> Generation:
    """Greedy-decode up to ``max_new_tokens``; constrain with ``matcher`` when given."""
    import torch

    eos_id = tokenizer.eos_token_id if eos_id is None else eos_id
    ids = torch.tensor([prompt_ids])
    past = None
    out: list[int] = []
    mask_times: list[float] = []
    start = time.perf_counter()
    hit_limit = True
    with torch.no_grad():
        for _ in range(max_new_tokens):
            result = model(input_ids=ids, cache=past, use_cache=True)
            past = result.cache
            logits = result.logits[0, -1].float()
            if matcher is not None:
                t0 = time.perf_counter()
                allowed = vocab.unpack(matcher.mask())
                mask_times.append(time.perf_counter() - t0)
                full = np.zeros(logits.shape[0], dtype=bool)
                full[: len(allowed)] = allowed
                logits[torch.from_numpy(~full)] = float("-inf")
            token = int(torch.argmax(logits))
            if token == eos_id:
                hit_limit = False
                break
            if matcher is not None and not matcher.accept_token(token):
                raise RuntimeError("matcher rejected a token its own mask allowed")
            out.append(token)
            ids = torch.tensor([[token]])
    seconds = time.perf_counter() - start
    if vocab is not None:
        text = b"".join(vocab.tokens[t] or b"" for t in out).decode("utf-8", "replace")
    else:
        text = tokenizer.decode(out, skip_special_tokens=True)
    return Generation(text, len(out), seconds, sum(mask_times), hit_limit, mask_times)
