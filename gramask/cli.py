"""Command line interface.

    gramask check  SCHEMA.json            compile a schema, print automaton size and notes
    gramask ebnf   GRAMMAR.gbnf TEXT      test whether TEXT matches an EBNF grammar
    gramask generate SCHEMA.json PROMPT   constrained greedy generation with a small local LM
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _check(args) -> int:
    from .errors import GrammarError
    from .jsonschema import schema_to_grammar

    schema = json.loads(Path(args.schema).read_text())
    try:
        t0 = time.perf_counter()
        grammar = schema_to_grammar(schema, whitespace=args.whitespace)
        from .automata import Arena

        start = Arena().add_grammar(grammar)
    except GrammarError as exc:
        print(f"{type(exc).__name__}: {exc}")
        return 1
    ms = (time.perf_counter() - t0) * 1e3
    print(f"ok: {len(grammar.rules)} rules, start state {start}, compiled in {ms:.1f} ms")
    for note in grammar.notes:
        print(f"note: {note}")
    return 0


def _ebnf(args) -> int:
    from .automata import Arena
    from .ebnf import parse_ebnf
    from .errors import GrammarError

    try:
        grammar = parse_ebnf(Path(args.grammar).read_text())
        Arena().add_grammar(grammar)
    except GrammarError as exc:
        print(f"{type(exc).__name__}: {exc}")
        return 1
    from .reference import Recogniser

    full, extendable = Recogniser(grammar).run(args.text.encode())
    print("match" if full else "viable prefix" if extendable else "no match")
    return 0 if full else 1


def _generate(args) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import cached_file

    from . import Engine, Vocabulary
    from .generate import generate

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()
    eos = tokenizer.eos_token
    vocab = Vocabulary.from_tokenizer_json(cached_file(args.model, "tokenizer.json"), eos)
    schema = Path(args.schema).read_text()
    matcher = None if args.unconstrained else Engine(vocab).compile_schema(schema).matcher()
    messages = [
        {"role": "system", "content": "Reply with a JSON value that matches this JSON Schema:\n"
                                      + schema},
        {"role": "user", "content": args.prompt},
    ]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if not isinstance(prompt, list):
        prompt = prompt["input_ids"]
    result = generate(model, tokenizer, prompt, matcher, vocab, args.max_new_tokens,
                      eos_id=vocab.eos_id)
    print(result.text)
    print(f"[{result.tokens} tokens, {result.seconds:.2f}s, mask {result.mask_seconds * 1e3:.1f} ms]",
          file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gramask", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="compile a JSON Schema")
    c.add_argument("schema")
    c.add_argument("--whitespace", choices=["compact", "flexible"], default="compact")
    e = sub.add_parser("ebnf", help="match text against an EBNF grammar")
    e.add_argument("grammar")
    e.add_argument("text")
    g = sub.add_parser("generate", help="schema-constrained generation with a local model")
    g.add_argument("schema")
    g.add_argument("prompt")
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--unconstrained", action="store_true")
    args = ap.parse_args(argv)
    return {"check": _check, "ebnf": _ebnf, "generate": _generate}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
