"""The mask engine: pushdown state tracking and cached per-frame token masks.

A *stack* is an interned linked list of automaton states, with id 0 as the empty bottom. A
*configuration* is the set of stacks that are alive after the bytes consumed so far (a set,
because the grammar may be ambiguous), plus whether the input is already a complete match.

The token mask for a stack is split at frame boundaries. ``_summary(q, N)`` answers, for
automaton state q and a set N of trie nodes: which tokens below N can be consumed without
returning from q's rule, and at which trie nodes does the rule return? That answer does not
depend on the rest of the stack, so it is cached. The mask for a whole stack then follows by
feeding the return nodes to the parent frame, and so on downwards. It is exact: no token is
classified approximately or re-checked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .automata import DEFAULT_STATE_LIMIT, Arena, bytes_of
from .ir import Grammar
from .vocab import Vocabulary

UNKNOWN = -2
DEAD = -1
BOTTOM = 0


@njit(cache=True)
def _walk(roots, states, table, live, popped, node_byte, depth, end, first_token, next_token,
          bits, escapes, missing_node, missing_state, stack):
    """Walk the subtrees at ``roots``; return (number of escapes, number of missing edges).

    ``states[i]`` is the automaton row on arrival at ``roots[i]``. A missing edge is one whose
    target has not been computed yet: its subtree is skipped and reported for a later pass.
    """
    n_escape = 0
    n_missing = 0
    for r in range(len(roots)):
        root = roots[r]
        base = depth[root]
        stop = end[root]
        node = root
        while node < stop:
            d = depth[node] - base
            if node == root:
                state = states[r]
            else:
                state = table[stack[d - 1], node_byte[node]]
                if state == UNKNOWN:
                    missing_node[n_missing] = node
                    missing_state[n_missing] = stack[d - 1]
                    n_missing += 1
                    node = end[node]
                    continue
                if state == DEAD:
                    node = end[node]
                    continue
            if popped[state]:
                escapes[n_escape] = node
                n_escape += 1
            if not live[state]:
                node = end[node]
                continue
            t = first_token[node]
            while t >= 0:
                bits[t >> 5] |= np.uint32(1) << np.uint32(t & 31)
                t = next_token[t]
            stack[d] = state
            node += 1
    return n_escape, n_missing


@dataclass(frozen=True)
class CompiledGrammar:
    """A grammar bound to an engine. Cheap to keep and to share between matchers."""

    engine: Engine
    start: int
    states_added: int

    def matcher(self) -> Matcher:
        return Matcher(self)


class Engine:
    """Compiles grammars for one vocabulary and owns every cache shared between them."""

    def __init__(self, vocab: Vocabulary, use_summaries: bool = True):
        self.vocab = vocab
        self.use_summaries = use_summaries
        self.arena = Arena()
        self.reset_caches()

    def reset_caches(self) -> None:
        """Drop all runtime caches. Existing CompiledGrammar and Matcher objects become invalid."""
        self._stacks: list[tuple[int, int]] = [(-1, -1)]
        self._stack_id: dict[tuple[int, int], int] = {}
        self._configs: list[tuple[tuple[int, ...], bool]] = [((), False)]
        self._config_id: dict[tuple[tuple[int, ...], bool], int] = {((), False): 0}
        self._closure: dict[int, tuple[tuple[int, ...], bool]] = {}
        self._step: dict[tuple[int, int], int] = {}
        self._masks: dict[int, np.ndarray] = {}
        self._stack_masks: dict[tuple[int, int], np.ndarray] = {}
        self._summaries: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
        self._node_sets: list[np.ndarray] = [np.zeros(1, dtype=np.int32)]
        self._node_set_id: dict[bytes, int] = {self._node_sets[0].tobytes(): 0}
        self._row_of: dict[int, int] = {}
        self._row_config: list[int] = []
        self._table = np.full((256, 256), UNKNOWN, dtype=np.int32)
        self._live = np.zeros(256, dtype=np.bool_)
        self._popped = np.zeros(256, dtype=np.bool_)
        n = self.vocab.node_count
        self._escapes = np.empty(n, dtype=np.int32)
        self._missing_node = np.empty(n, dtype=np.int32)
        self._missing_state = np.empty(n, dtype=np.int32)
        self._path = np.empty(self.vocab.max_depth + 2, dtype=np.int32)
        self.walks = 0

    # -- compilation ---------------------------------------------------------------------

    def compile(self, grammar: Grammar, limit: int = DEFAULT_STATE_LIMIT) -> CompiledGrammar:
        before = len(self.arena.final)
        start_state = self.arena.add_grammar(grammar, limit)
        start = self._config(self._close(self._push(start_state, BOTTOM)))
        return CompiledGrammar(self, start, len(self.arena.final) - before)

    def compile_schema(self, schema, **options) -> CompiledGrammar:
        from .jsonschema import schema_to_grammar

        return self.compile(schema_to_grammar(schema, **options))

    def compile_ebnf(self, text: str) -> CompiledGrammar:
        from .ebnf import parse_ebnf

        return self.compile(parse_ebnf(text))

    # -- stacks and configurations -------------------------------------------------------

    def _push(self, state: int, parent: int) -> int:
        key = (state, parent)
        found = self._stack_id.get(key)
        if found is None:
            found = self._stack_id[key] = len(self._stacks)
            self._stacks.append(key)
        return found

    def _close(self, stack: int) -> tuple[tuple[int, ...], bool]:
        """Follow calls and returns until every stack top can consume a byte."""
        cached = self._closure.get(stack)
        if cached is not None:
            return cached
        arena = self.arena
        seen = {stack}
        todo = [stack]
        out = []
        complete = False
        while todo:
            current = todo.pop()
            if current == BOTTOM:
                complete = True
                continue
            state, parent = self._stacks[current]
            if arena.edges[state]:
                out.append(current)
            following = [parent] if arena.final[state] else []
            for rule, back in arena.calls[state]:
                # Tail call: a return state that can only return again needs no frame, which
                # keeps right-recursive rules at constant stack depth.
                frame = parent if arena.pure_final[back] else self._push(back, parent)
                following.append(self._push(arena.rule_start[rule], frame))
            for s in following:
                if s not in seen:
                    seen.add(s)
                    todo.append(s)
        result = (tuple(sorted(out)), complete)
        self._closure[stack] = result
        return result

    def _config(self, key: tuple[tuple[int, ...], bool]) -> int:
        found = self._config_id.get(key)
        if found is None:
            found = self._config_id[key] = len(self._configs)
            self._configs.append(key)
        return found

    def _advance(self, config: int, byte: int) -> tuple[int, int]:
        """Successor configuration and the set of bytes that lead to the same one."""
        same = (1 << 256) - 1
        stacks: set[int] = set()
        complete = False
        for s in self._configs[config][0]:
            state, parent = self._stacks[s]
            for bits, target in self.arena.edges[state]:
                if bits >> byte & 1:
                    same &= bits
                    more, done = self._close(self._push(target, parent))
                    stacks.update(more)
                    complete |= done
                else:
                    same &= ~bits
        return self._config((tuple(sorted(stacks)), complete)), same

    def step(self, config: int, byte: int) -> int:
        """Configuration after one more byte; 0 means the input is rejected."""
        key = (config, byte)
        found = self._step.get(key)
        if found is None:
            found = self._step[key] = self._advance(config, byte)[0]
        return found

    def is_complete(self, config: int) -> bool:
        return self._configs[config][1]

    # -- dense rows for the trie walk ----------------------------------------------------

    def _row(self, config: int) -> int:
        if config == 0:
            return DEAD
        row = self._row_of.get(config)
        if row is None:
            row = self._row_of[config] = len(self._row_config)
            self._row_config.append(config)
            if row == len(self._table):
                grow = np.full_like(self._table, UNKNOWN)
                self._table = np.concatenate([self._table, grow])
                self._live = np.concatenate([self._live, np.zeros_like(self._live)])
                self._popped = np.concatenate([self._popped, np.zeros_like(self._popped)])
            stacks, complete = self._configs[config]
            self._live[row] = bool(stacks)
            self._popped[row] = complete
        return row

    def _edge(self, row: int, byte: int) -> int:
        target = self._table[row, byte]
        if target == UNKNOWN:
            config, same = self._advance(self._row_config[row], byte)
            target = self._row(config)
            self._table[row, list(bytes_of(same))] = target
        return int(target)

    def _scan(self, config: int, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Walk the trie below ``nodes`` from ``config``: (token bits, nodes of completion)."""
        v = self.vocab
        self.walks += 1
        bits = np.zeros(v.words, dtype=np.uint32)
        escapes = []
        states = np.full(len(nodes), self._row(config), dtype=np.int32)
        while len(nodes):
            # Roots can be nested, so one pass may visit a node once per enclosing root.
            visits = int((v.end[nodes] - nodes).sum())
            if visits > len(self._escapes):
                self._escapes = np.empty(visits, dtype=np.int32)
                self._missing_node = np.empty(visits, dtype=np.int32)
                self._missing_state = np.empty(visits, dtype=np.int32)
            n_escape, n_missing = _walk(
                nodes, states, self._table, self._live, self._popped, v.node_byte, v.depth,
                v.end, v.first_token, v.next_token, bits, self._escapes, self._missing_node,
                self._missing_state, self._path,
            )  # fmt: skip
            escapes.append(self._escapes[:n_escape].copy())
            nodes = self._missing_node[:n_missing].copy()
            rows = self._missing_state[:n_missing].copy()
            states = np.empty(n_missing, dtype=np.int32)
            for i in range(n_missing):
                states[i] = self._edge(int(rows[i]), int(v.node_byte[nodes[i]]))
            alive = states != DEAD
            nodes, states = nodes[alive], states[alive]
        return bits, np.unique(np.concatenate(escapes))

    # -- masks ---------------------------------------------------------------------------

    def _intern_nodes(self, nodes: np.ndarray) -> int:
        key = nodes.tobytes()
        found = self._node_set_id.get(key)
        if found is None:
            found = self._node_set_id[key] = len(self._node_sets)
            self._node_sets.append(nodes)
        return found

    def _summary(self, state: int, nodes: int) -> tuple[np.ndarray, int]:
        """Frame-local answer for one automaton state; see the module docstring."""
        key = (state, nodes)
        found = self._summaries.get(key)
        if found is None:
            config = self._config(self._close(self._push(state, BOTTOM)))
            bits, escapes = self._scan(config, self._node_sets[nodes])
            found = (bits, self._intern_nodes(escapes) if len(escapes) else -1)
            self._summaries[key] = found
        return found

    def _add_tokens_at(self, bits: np.ndarray, nodes: np.ndarray) -> None:
        for t in self.vocab.first_token[nodes]:
            while t >= 0:
                bits[t >> 5] |= np.uint32(1 << (t & 31))
                t = self.vocab.next_token[t]

    def _stack_mask(self, stack: int, nodes: int) -> np.ndarray:
        """Tokens below ``nodes`` that this stack can consume. Iterative: stacks can be deep."""
        chain = []
        result = None
        while True:
            key = (stack, nodes)
            result = self._stack_masks.get(key)
            if result is not None:
                break
            if stack == BOTTOM:
                result = np.zeros(self.vocab.words, dtype=np.uint32)
                self._add_tokens_at(result, self._node_sets[nodes])
                self._stack_masks[key] = result
                break
            state, parent = self._stacks[stack]
            bits, escapes = self._summary(state, nodes)
            chain.append((key, bits))
            if escapes < 0:
                result = np.zeros(self.vocab.words, dtype=np.uint32)
                break
            stack, nodes = parent, escapes
        for key, bits in reversed(chain):
            result = result | bits
            self._stack_masks[key] = result
        return result

    def mask(self, config: int) -> np.ndarray:
        """Packed uint32 bitmask of allowed tokens. Treat the returned array as read-only."""
        found = self._masks.get(config)
        if found is not None:
            return found
        stacks, complete = self._configs[config]
        if self.use_summaries:
            bits = np.zeros(self.vocab.words, dtype=np.uint32)
            for s in stacks:
                bits |= self._stack_mask(s, 0)
        elif stacks:
            bits, done = self._scan(config, self._node_sets[0])
            self._add_tokens_at(bits, done)
        else:
            bits = np.zeros(self.vocab.words, dtype=np.uint32)
        if complete:
            bits[self.vocab.eos_id >> 5] |= np.uint32(1 << (self.vocab.eos_id & 31))
        bits.flags.writeable = False
        self._masks[config] = bits
        return bits

    def forced_byte(self, config: int) -> int | None:
        """The only byte that can come next, or None if there is a choice (or end of text)."""
        stacks, complete = self._configs[config]
        if complete:
            return None
        union = 0
        for s in stacks:
            for bits, _ in self.arena.edges[self._stacks[s][0]]:
                union |= bits
        return union.bit_length() - 1 if union and union & (union - 1) == 0 else None

    def stats(self) -> dict[str, int]:
        return {
            "automaton_states": len(self.arena.final),
            "stacks": len(self._stacks),
            "configurations": len(self._configs),
            "dense_rows": len(self._row_config),
            "summaries": len(self._summaries),
            "trie_walks": self.walks,
        }


class Matcher:
    """Tracks one generation. State is a single integer, so rollback costs nothing."""

    def __init__(self, compiled: CompiledGrammar):
        self.engine = compiled.engine
        self._history = [compiled.start]
        self.finished = False

    @property
    def config(self) -> int:
        return self._history[-1]

    @property
    def is_complete(self) -> bool:
        """True if the text so far is a full match (so end-of-text is allowed)."""
        return self.engine.is_complete(self.config)

    def mask(self) -> np.ndarray:
        if self.finished:
            return np.zeros(self.engine.vocab.words, dtype=np.uint32)
        return self.engine.mask(self.config)

    def _run(self, data: bytes) -> int:
        config = self.config
        for b in data:
            config = self.engine.step(config, b)
            if config == 0:
                return 0
        return config

    def accept_bytes(self, data: bytes) -> bool:
        """Consume raw bytes; on rejection the state is unchanged."""
        config = 0 if self.finished else self._run(data)
        if config:
            self._history.append(config)
        return config != 0

    def accept_token(self, token: int) -> bool:
        """Consume a token; on rejection the state is unchanged."""
        if token == self.engine.vocab.eos_id:
            if self.finished or not self.is_complete:
                return False
            self.finished = True
            self._history.append(self.config)
            return True
        data = self.engine.vocab.tokens[token]
        return bool(data) and self.accept_bytes(data)

    def rollback(self, steps: int = 1) -> None:
        """Undo the last accepted tokens, e.g. rejected speculative drafts."""
        if not 0 <= steps < len(self._history):
            raise ValueError(f"cannot roll back {steps} steps")
        if steps:
            del self._history[-steps:]
            self.finished = False

    def forced_bytes(self, limit: int = 256) -> bytes:
        """The longest continuation the grammar leaves no choice about."""
        out = bytearray()
        config = self.config
        while not self.finished and len(out) < limit:
            b = self.engine.forced_byte(config)
            if b is None:
                break
            out.append(b)
            config = self.engine.step(config, b)
        return bytes(out)
