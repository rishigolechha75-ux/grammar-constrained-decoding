"""Slow, independent implementations used as ground truth by tests and baselines."""

from __future__ import annotations

import numpy as np

from .engine import Engine, Matcher
from .ir import Grammar


class Recogniser:
    """Memoised top-down recogniser working directly on grammar expressions.

    It shares no code with the automaton pipeline. ``ends(expr, i)`` is the set of positions
    where ``expr`` can stop when started at i. If a byte class is ever tried at the end of the
    input, some continuation exists, so the input is a viable prefix (assuming every rule can
    match something, which holds for grammars built without empty character classes).
    """

    def __init__(self, grammar: Grammar):
        self.grammar = grammar

    def run(self, data: bytes) -> tuple[bool, bool]:
        """Return (is a full match, can be extended by at least one more byte)."""
        memo: dict[tuple, frozenset[int]] = {}
        extendable = False

        def ends(e: tuple, i: int) -> frozenset[int]:
            nonlocal extendable
            kind = e[0]
            if kind == "cls":
                if i == len(data):
                    extendable = extendable or e[1] != 0
                    return frozenset()
                return frozenset([i + 1]) if e[1] >> data[i] & 1 else frozenset()
            key = (e, i)
            if key in memo:
                return memo[key]
            if kind == "ref":
                out = ends(self.grammar.rules[e[1]], i)
            elif kind == "alt":
                out = frozenset().union(*(ends(p, i) for p in e[1]))
            elif kind == "seq":
                out = frozenset([i])
                for p in e[1]:
                    out = frozenset().union(*(ends(p, j) for j in out))
            elif kind == "fields":
                _, sep, items, extra, nonempty = e
                empty, after = frozenset([i]), frozenset()
                for body, required in items:
                    starts = empty.union(*(ends(sep, j) for j in after))
                    done = frozenset().union(*(ends(body, j) for j in starts))
                    after = done if required else after | done
                    empty = frozenset() if required else empty
                grown = frozenset()
                while extra is not None and grown != after | empty:
                    grown = after | empty
                    starts = empty.union(*(ends(sep, j) for j in after))
                    after = after.union(*(ends(extra, j) for j in starts))
                out = after if nonempty else after | empty
            else:
                _, body, lo, hi = e
                reached: set[int] = {i} if lo == 0 else set()
                layer, n, seen_layers = frozenset([i]), 0, set()
                while layer and (hi is None or n < hi):
                    layer = frozenset().union(*(ends(body, j) for j in layer))
                    n += 1
                    if n >= lo:
                        reached |= layer
                        if layer in seen_layers:
                            break
                        seen_layers.add(layer)
                out = frozenset(reached)
            memo[key] = out
            return out

        return len(data) in ends(("ref", self.grammar.start), 0), extendable


def brute_force_mask(matcher: Matcher) -> np.ndarray:
    """Boolean mask found by trying every token on its own."""
    engine: Engine = matcher.engine
    out = np.zeros(engine.vocab.size, dtype=bool)
    for tid, data in enumerate(engine.vocab.tokens):
        if not data or tid == engine.vocab.eos_id:
            continue
        config = matcher.config
        for b in data:
            config = engine.step(config, b)
            if config == 0:
                break
        out[tid] = config != 0
    out[engine.vocab.eos_id] = matcher.is_complete
    return out
