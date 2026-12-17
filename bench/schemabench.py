"""Mask-engine benchmark on JSONSchemaBench (real-world JSON Schemas).

For each schema:
  1. every engine compiles it (coverage, compile time);
  2. gramask samples one token sequence by a seeded random walk over its own masks, and the
     result is validated with the ``jsonschema`` library (soundness check);
  3. the same sequence is replayed through every engine that compiled the schema, timing each
     mask and comparing it bit-for-bit with gramask's mask at that step.

Usage: python -m bench.schemabench --per-subset 50
"""

from __future__ import annotations

import argparse
import json
import random
import signal
import time
from pathlib import Path

import numpy as np
from jsonschema.validators import validator_for

from bench.adapters import (
    GramaskAdapter,
    LLGuidanceAdapter,
    XGrammarAdapter,
    load_schemas,
    load_tokenizer,
)

SUBSETS = ["Glaiveai2K", "Github_easy", "Github_medium", "Github_hard", "Kubernetes", "Snowplow"]
CLOSERS = ['"', "}", "]", "0", "1", "true", "null"]
TIME_LIMIT = 30  # seconds per schema for gramask compile + walk


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def random_walk(adapter, matcher, rng, closer_ids, max_tokens=600):
    """A constrained token sequence ending in EOS, or None if it did not finish."""
    eos = adapter.vocab.eos_id
    tokens = []
    for step in range(max_tokens):
        allowed = np.flatnonzero(adapter.mask(matcher))
        if not len(allowed):
            raise AssertionError("dead end: grammar allowed no token")
        allowed_set = set(allowed.tolist())
        if eos in allowed_set and (len(allowed) == 1 or rng.random() < 0.6 or step > 60):
            tokens.append(eos)
            return tokens
        pick = None
        if step > 60:
            pick = next((t for t in closer_ids if t in allowed_set), None)
        if pick is None:
            choices = [t for t in allowed.tolist() if t != eos]
            pick = rng.choice(choices)
        assert adapter.accept(matcher, pick)
        tokens.append(pick)
    return None


def replay(adapter, schema_text, tokens, reference_masks, vocab=None):
    """Compile, then feed ``tokens``; time masks and compare them to the reference masks."""
    t0 = time.perf_counter()
    m = adapter.compile(schema_text)
    compile_s = time.perf_counter() - t0
    mask_times, mismatched_steps, extra, missing = [], 0, 0, 0
    examples = []
    accepted_all = True
    for i, tok in enumerate(tokens):
        t0 = time.perf_counter()
        mask = adapter.mask(m)
        mask_times.append(time.perf_counter() - t0)
        if reference_masks is not None:
            ref = reference_masks[i]
            if not np.array_equal(mask, ref):
                mismatched_steps += 1
                extra += int((mask & ~ref).sum())
                missing += int((ref & ~mask).sum())
                if vocab is not None and len(examples) < 3:
                    prefix = b"".join(vocab.tokens[t] or b"" for t in tokens[:i])
                    show = [vocab.tokens[t] or b"<special>" for t in np.flatnonzero(mask & ~ref)[:6]]
                    lack = [vocab.tokens[t] or b"<special>" for t in np.flatnonzero(ref & ~mask)[:6]]
                    examples.append({"after": prefix[-40:].decode("utf-8", "replace"),
                                     "only_here": [x.decode("utf-8", "replace") for x in show],
                                     "only_gramask": [x.decode("utf-8", "replace") for x in lack]})
        if i == len(tokens) - 1:
            break  # EOS: checked by its mask bit, not consumed
        if not adapter.accept(m, tok):
            accepted_all = False
            break
    accepted_all = accepted_all and bool(mask[tokens[-1]])
    return {
        "compile_s": compile_s,
        "mask_s": mask_times,
        "accepted": accepted_all,
        "mismatched_steps": mismatched_steps,
        "extra_tokens": extra,
        "missing_tokens": missing,
        "examples": examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-subset", type=int, default=50)
    ap.add_argument("--out", default="reports/schemabench.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    hf = load_tokenizer()
    gm = GramaskAdapter(hf)
    others = [
        GramaskAdapter(hf, use_summaries=False),
        GramaskAdapter(hf, shared=True),
        XGrammarAdapter(hf),
        LLGuidanceAdapter(hf),
    ]
    closer_ids = [gm.vocab.token_id[c.encode()] for c in CLOSERS if c.encode() in gm.vocab.token_id]
    schemas = load_schemas(SUBSETS, args.per_subset)
    signal.signal(signal.SIGALRM, _alarm)

    # Warm up numba and the libraries so the first schema is not charged for JIT start-up.
    warm = json.dumps({"type": "object", "properties": {"a": {"type": "string"}}})
    for a in [gm, *others]:
        m = a.compile(warm)
        a.mask(m)

    rows = []
    for k, (subset, uid, text) in enumerate(schemas):
        row = {"subset": subset, "id": uid, "engines": {}}
        rng = random.Random(f"{args.seed}-{uid}")
        signal.alarm(TIME_LIMIT)
        tokens, masks, status = None, None, "ok"
        try:
            t0 = time.perf_counter()
            matcher = gm.compile(text)
            compile_s = time.perf_counter() - t0
            tokens = random_walk(gm, matcher, rng, closer_ids)
            if tokens is None:
                status = "walk-unfinished"
        except Timeout:
            status = "timeout"
        except RuntimeError as exc:
            status = "unsupported: " + str(exc)[:160]
        finally:
            signal.alarm(0)
        row["gramask_status"] = status
        if tokens is not None:
            data = b"".join(gm.vocab.tokens[t] for t in tokens[:-1])
            value = json.loads(data.decode())
            schema = json.loads(text)
            validator = validator_for(schema)(schema)
            row["valid"] = validator.is_valid(value)
            row["n_tokens"] = len(tokens)
            # Reference masks: replay through a fresh gramask engine (also gives cold timings).
            masks = []
            m = gm.compile(text)
            times = []
            for i, tok in enumerate(tokens):
                t0 = time.perf_counter()
                masks.append(gm.mask(m))
                times.append(time.perf_counter() - t0)
                if i < len(tokens) - 1:
                    gm.accept(m, tok)
            row["engines"]["gramask"] = {"compile_s": compile_s, "mask_s": times, "accepted": True}
        for a in others:
            try:
                if tokens is None:
                    t0 = time.perf_counter()
                    a.compile(text) if a.name in ("xgrammar", "llguidance") else None
                    row["engines"][a.name] = {"compile_s": time.perf_counter() - t0,
                                              "compiled_only": True}
                    continue
                row["engines"][a.name] = replay(a, text, tokens, masks, gm.vocab)
            except Exception as exc:  # noqa: BLE001 - record any library failure
                row["engines"][a.name] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        rows.append(row)
        if k % 25 == 0:
            print(f"[{k + 1}/{len(schemas)}] {subset} {status}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"per_subset": args.per_subset, "subsets": SUBSETS,
                                          "tokenizer": "SmolLM2-135M-Instruct (49,152 tokens)",
                                          "rows": rows}))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
