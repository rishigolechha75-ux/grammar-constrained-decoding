"""Explain where xgrammar / llguidance masks differ from gramask's, by category.

Replays the same seeded random walks as schemabench on a subset of schemas and puts every
differing token into one bucket:

  special            a special/added token (e.g. <|im_start|>) allowed inside JSON text
  lone-surrogate     the token writes a \\uD800-\\uDFFF escape that is not a valid pair
  non-canonical      gramask allows a token that is a strict prefix of forced text
                     (llguidance only allows the canonical tokenization of forced bytes)
  other-extra        any other token the library allows and gramask does not
  other-missing      any other token gramask allows and the library does not

Usage: python -m bench.disagreements --per-subset 10
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.adapters import (
    GramaskAdapter,
    LLGuidanceAdapter,
    XGrammarAdapter,
    load_schemas,
    load_tokenizer,
)
from bench.schemabench import CLOSERS, SUBSETS, random_walk

SURROGATE = re.compile(rb"\\u[dD][89a-fA-F]|^[89a-fA-F][0-9a-fA-F]{0,2}|^u[dD][89a-fA-F]")


def classify(token: bytes | None, forced: bytes, extra: bool, prefix: bytes) -> str:
    if token is None:
        return "special"
    if extra and (SURROGATE.search(token) and (b"\\u" in prefix[-6:] + token)):
        return "lone-surrogate"
    if not extra and forced and len(token) < len(forced) and forced.startswith(token):
        return "non-canonical"
    return "other-extra" if extra else "other-missing"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-subset", type=int, default=10)
    ap.add_argument("--out", default="reports/disagreements.json")
    args = ap.parse_args()
    hf = load_tokenizer()
    gm = GramaskAdapter(hf)
    libs = [XGrammarAdapter(hf), LLGuidanceAdapter(hf)]
    closer_ids = [gm.vocab.token_id[c.encode()] for c in CLOSERS]
    counts: dict[str, Counter] = defaultdict(Counter)
    samples: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    steps = Counter()
    for subset, uid, text in load_schemas(SUBSETS, args.per_subset):
        try:
            walk = random_walk(gm, gm.compile(text), random.Random(f"0-{uid}"), closer_ids)
        except RuntimeError:
            continue
        if walk is None:
            continue
        for lib in libs:
            try:
                lm = lib.compile(text)
            except Exception:  # noqa: BLE001, S112 - the library cannot compile it
                continue
            m = gm.compile(text)
            prefix = b""
            for i, tok in enumerate(walk):
                ref, got = gm.mask(m), lib.mask(lm)
                steps[lib.name] += 1
                forced = m.forced_bytes()
                for kind, ids in (("extra", np.flatnonzero(got & ~ref)),
                                  ("missing", np.flatnonzero(ref & ~got))):
                    for t in ids:
                        data = gm.vocab.tokens[t] if t < gm.vocab.size else None
                        bucket = classify(data, forced, kind == "extra", prefix)
                        counts[lib.name][bucket] += 1
                        if len(samples[lib.name][bucket]) < 5:
                            samples[lib.name][bucket].append(
                                [prefix[-30:].decode("utf-8", "replace"),
                                 (data or b"<special>").decode("utf-8", "replace")])
                if i == len(walk) - 1:
                    break
                prefix += gm.vocab.tokens[tok]
                gm.accept(m, tok)
                if not lib.accept(lm, tok):
                    counts[lib.name]["rejected-walk"] += 1
                    break
    out = {name: {"steps": steps[name], "tokens_by_cause": dict(counts[name].most_common()),
                  "samples": samples[name]} for name in steps}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v["steps"], v["tokens_by_cause"]) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
