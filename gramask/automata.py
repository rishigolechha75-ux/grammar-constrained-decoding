"""Compile grammar rules into a shared arena of deterministic automaton states.

Each rule becomes its own DFA whose edges are either byte classes or *calls* to other rules
(a recursive transition network). States are hash-consed globally: two states with the same
outgoing behaviour get the same id even when they come from different grammars. The token
masks cached by the engine are keyed on these ids, so grammars share each other's masks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import GrammarError, GrammarTooLarge, LeftRecursion, Unsatisfiable
from .ir import Expr, Grammar

DEFAULT_STATE_LIMIT = 60_000

_bytes_cache: dict[int, tuple[int, ...]] = {}


def bytes_of(bits: int) -> tuple[int, ...]:
    """The byte values present in a 256-bit set."""
    found = _bytes_cache.get(bits)
    if found is None:
        found = tuple(b for b in range(256) if bits >> b & 1)
        _bytes_cache[bits] = found
    return found


@dataclass
class LocalState:
    """A DFA state before it is interned; targets are indices local to the rule."""

    final: bool = False
    edges: list[tuple[int, int]] = field(default_factory=list)  # (byte bitset, target)
    calls: list[tuple[str, int]] = field(default_factory=list)  # (rule name, return state)


class _Nfa:
    """Thompson construction for a single rule."""

    def __init__(self, limit: int):
        self.eps: list[list[int]] = []
        self.edges: list[list[tuple[int, int]]] = []
        self.calls: list[list[tuple[str, int]]] = []
        self.limit = 8 * limit  # Thompson states are mostly epsilon glue

    def new(self) -> int:
        if len(self.eps) >= self.limit:
            raise GrammarTooLarge(f"rule needs more than {self.limit} NFA states")
        self.eps.append([])
        self.edges.append([])
        self.calls.append([])
        return len(self.eps) - 1

    def build(self, e: Expr, src: int) -> int:
        """Add ``e`` starting at ``src`` and return its end state."""
        kind = e[0]
        if kind == "cls":
            dst = self.new()
            self.edges[src].append((e[1], dst))
            return dst
        if kind == "ref":
            dst = self.new()
            self.calls[src].append((e[1], dst))
            return dst
        if kind == "seq":
            for part in e[1]:
                src = self.build(part, src)
            return src
        if kind == "alt":
            dst = self.new()
            for part in e[1]:
                inner = self.new()
                self.eps[src].append(inner)
                self.eps[self.build(part, inner)].append(dst)
            return dst
        if kind == "rep":
            _, body, lo, hi = e
            for _ in range(lo):
                src = self.build(body, src)
            if hi is None:
                loop = self.new()
                self.eps[src].append(loop)
                self.eps[self.build(body, loop)].append(loop)
                dst = self.new()
                self.eps[loop].append(dst)
                return dst
            dst = self.new()
            for _ in range(hi - lo):
                self.eps[src].append(dst)
                inner = self.new()
                self.eps[src].append(inner)
                src = self.build(body, inner)
            self.eps[src].append(dst)
            return dst
        if kind == "fields":
            return self._fields(e, src)
        raise GrammarError(f"unknown expression kind {kind!r}")

    def _fields(self, e: Expr, src: int) -> int:
        """Members of an object, as three parallel chains over the item index.

        ``empty[i]``: nothing emitted yet; ``after[i]``: something emitted, separator still to
        come; ``ready[i]``: separator consumed, so an item with index >= i must follow.
        """
        _, sep, items, extra, nonempty = e
        n = len(items)
        empty: list[int | None] = [src]
        after: list[int | None] = [None]
        ready: list[int | None] = [None]
        for body, required in items:
            e_i, a_i, r_i = empty[-1], after[-1], ready[-1]
            a_next = self.new()
            for s in (e_i, r_i):
                if s is not None:
                    self.eps[self.build(body, s)].append(a_next)
            r_next = self.new()
            self.eps[self.build(sep, a_next)].append(r_next)
            e_next = None
            if not required:
                if a_i is not None:
                    self.eps[a_i].append(a_next)
                    self.eps[r_i].append(r_next)
                if e_i is not None:
                    e_next = self.new()
                    self.eps[e_i].append(e_next)
            empty.append(e_next)
            after.append(a_next)
            ready.append(r_next)
        dst = self.new()
        a_n, r_n = after[n], ready[n]
        if a_n is None:
            a_n, r_n = self.new(), self.new()
            self.eps[self.build(sep, a_n)].append(r_n)
        if extra is not None:
            for s in (empty[n], r_n):
                if s is not None:
                    self.eps[self.build(extra, s)].append(a_n)
        self.eps[a_n].append(dst)
        if empty[n] is not None and not nonempty:
            self.eps[empty[n]].append(dst)
        return dst

    def closure(self, states: frozenset[int]) -> frozenset[int]:
        seen = set(states)
        todo = list(states)
        while todo:
            for t in self.eps[todo.pop()]:
                if t not in seen:
                    seen.add(t)
                    todo.append(t)
        return frozenset(seen)


def rule_to_dfa(expr: Expr, limit: int = DEFAULT_STATE_LIMIT) -> list[LocalState]:
    """Subset construction over byte edges and call edges. State 0 is the start."""
    nfa = _Nfa(limit)
    start = nfa.new()
    end = nfa.build(expr, start)
    first = nfa.closure(frozenset([start]))
    index = {first: 0}
    order = [first]
    out: list[LocalState] = []
    closures: dict[frozenset[int], frozenset[int]] = {}

    def target(raw: frozenset[int]) -> int:
        closed = closures.get(raw)
        if closed is None:
            closed = closures[raw] = nfa.closure(raw)
        if closed not in index:
            if len(order) >= limit:
                raise GrammarTooLarge(f"rule needs more than {limit} automaton states")
            index[closed] = len(order)
            order.append(closed)
        return index[closed]

    i = 0
    while i < len(order):
        subset = order[i]
        i += 1
        state = LocalState(final=end in subset)
        per_byte: dict[int, set[int]] = {}
        per_rule: dict[str, set[int]] = {}
        for s in sorted(subset):
            for bits, dst in nfa.edges[s]:
                for b in bytes_of(bits):
                    per_byte.setdefault(b, set()).add(dst)
            for name, dst in nfa.calls[s]:
                per_rule.setdefault(name, set()).add(dst)
        grouped: dict[frozenset[int], int] = {}
        for b, dsts in per_byte.items():
            key = frozenset(dsts)
            grouped[key] = grouped.get(key, 0) | 1 << b
        merged: dict[int, int] = {}
        for key, bits in sorted(grouped.items(), key=lambda kv: kv[1] & -kv[1]):
            t = target(key)
            merged[t] = merged.get(t, 0) | bits
        state.edges = [(bits, t) for t, bits in merged.items()]
        state.calls = [(name, target(frozenset(d))) for name, d in per_rule.items()]
        out.append(state)
    return out


def _tarjan(n: int, successors) -> list[list[int]]:
    """Strongly connected components in reverse topological order (iterative)."""
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    out: list[list[int]] = []
    counter = 0
    for root in range(n):
        if index[root] != -1:
            continue
        work = [(root, iter(successors(root)))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        while work:
            v, it = work[-1]
            for w in it:
                if index[w] == -1:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, iter(successors(w))))
                    break
                if on_stack[w]:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    out.append(comp)
    return out


def _analyse(dfas: dict[str, list[LocalState]], start: str) -> None:
    """Remove unproductive edges in place, then reject left recursion."""
    productive: dict[str, list[bool]] = {n: [s.final for s in d] for n, d in dfas.items()}
    changed = True
    while changed:
        changed = False
        for name, dfa in dfas.items():
            flags = productive[name]
            for i in range(len(dfa) - 1, -1, -1):
                if flags[i]:
                    continue
                s = dfa[i]
                if any(flags[t] for _, t in s.edges) or any(
                    productive[r][0] and flags[t] for r, t in s.calls
                ):
                    flags[i] = changed = True
    if not productive[start][0]:
        raise Unsatisfiable("the grammar matches no string")
    for name, dfa in dfas.items():
        flags = productive[name]
        for s in dfa:
            s.edges = [(b, t) for b, t in s.edges if flags[t]]
            s.calls = [(r, t) for r, t in s.calls if productive[r][0] and flags[t]]

    nullable = {n: False for n in dfas}

    def left_reach(name: str) -> tuple[set[int], set[str]]:
        seen, todo, called = {0}, [0], set()
        while todo:
            for r, t in dfas[name][todo.pop()].calls:
                called.add(r)
                if nullable[r] and t not in seen:
                    seen.add(t)
                    todo.append(t)
        return seen, called

    changed = True
    while changed:
        changed = False
        for name, dfa in dfas.items():
            if not nullable[name] and any(dfa[i].final for i in left_reach(name)[0]):
                nullable[name] = changed = True
    names = list(dfas)
    pos = {n: i for i, n in enumerate(names)}
    left = [sorted(pos[r] for r in left_reach(n)[1]) for n in names]
    for comp in _tarjan(len(names), lambda i: left[i]):
        if len(comp) > 1 or comp[0] in left[comp[0]]:
            cycle = ", ".join(sorted(names[i] for i in comp))
            raise LeftRecursion(f"left recursion through: {cycle}")


class Arena:
    """Append-only store of interned automaton states shared by all grammars."""

    def __init__(self) -> None:
        self.final: list[bool] = []
        self.edges: list[tuple[tuple[int, int], ...]] = []
        self.calls: list[tuple[tuple[int, int], ...]] = []  # (rule id, return state)
        self.pure_final: list[bool] = []
        self.rule_start: list[int] = []
        self._states: dict[tuple, int] = {}
        self._rules: dict[int, int] = {}
        self._components: dict[tuple, list[int]] = {}

    def _add(self, final: bool, edges: tuple, calls: tuple) -> int:
        self.final.append(final)
        self.edges.append(edges)
        self.calls.append(calls)
        self.pure_final.append(final and not edges and not calls)
        return len(self.final) - 1

    def add_grammar(self, grammar: Grammar, limit: int = DEFAULT_STATE_LIMIT) -> int:
        """Compile every reachable rule; return the start state of the start rule."""
        dfas: dict[str, list[LocalState]] = {}
        todo = [grammar.start]
        total = 0
        while todo:
            name = todo.pop()
            if name in dfas:
                continue
            if name not in grammar.rules:
                raise GrammarError(f"undefined rule {name!r}")
            dfas[name] = rule_to_dfa(grammar.rules[name], limit)
            total += len(dfas[name])
            if total > limit:
                raise GrammarTooLarge(f"grammar needs more than {limit} automaton states")
            todo.extend(r for s in dfas[name] for r, _ in s.calls)
        _analyse(dfas, grammar.start)

        names = list(dfas)
        pos = {n: i for i, n in enumerate(names)}
        succ = [sorted({pos[r] for s in dfas[n] for r, _ in s.calls}) for n in names]
        rule_ids: dict[str, int] = {}
        for comp in _tarjan(len(names), lambda i: succ[i]):
            members = sorted(names[i] for i in comp)
            if len(comp) == 1 and comp[0] not in succ[comp[0]]:
                name = members[0]
                start = self._intern_rule(dfas[name], rule_ids)
                if start not in self._rules:
                    self._rules[start] = len(self.rule_start)
                    self.rule_start.append(start)
                rule_ids[name] = self._rules[start]
                continue
            key = tuple(
                (
                    n,
                    tuple(
                        (
                            s.final,
                            tuple(s.edges),
                            tuple((r if r in members else rule_ids[r], t) for r, t in s.calls),
                        )
                        for s in dfas[n]
                    ),
                )
                for n in members
            )
            ids = self._components.get(key)
            if ids is None:
                ids = []
                for _ in members:
                    ids.append(len(self.rule_start))
                    self.rule_start.append(-1)
                rule_ids.update(zip(members, ids, strict=True))
                for n, rid in zip(members, ids, strict=True):
                    self.rule_start[rid] = self._intern_rule(dfas[n], rule_ids)
                self._components[key] = ids
            rule_ids.update(zip(members, ids, strict=True))
        return self.rule_start[rule_ids[grammar.start]]

    def _intern_rule(self, dfa: list[LocalState], rule_ids: dict[str, int]) -> int:
        """Intern a rule's states bottom-up, one strongly connected component at a time.

        Acyclic states and self-loops are merged exactly. Larger cycles are keyed on their
        whole shape, which is enough to share identical rules between grammars.
        """
        succ = [[t for _, t in s.edges] + [t for _, t in s.calls] for s in dfa]
        final_id: dict[int, int] = {}
        for comp in _tarjan(len(dfa), lambda i: succ[i]):
            comp.sort()
            local = {s: -k - 1 for k, s in enumerate(comp)}  # negative = inside this component

            def resolve(t: int, local=local) -> int:
                return local[t] if t in local else final_id[t]

            shape = []
            for i in comp:
                merged: dict[int, int] = {}
                for bits, t in dfa[i].edges:
                    t = resolve(t)
                    merged[t] = merged.get(t, 0) | bits
                edges = tuple(sorted((b, t) for t, b in merged.items()))
                calls = tuple(sorted({(rule_ids[r], resolve(t)) for r, t in dfa[i].calls}))
                shape.append((dfa[i].final, edges, calls))
            key = tuple(shape)
            base = self._states.get(key)
            if base is None:
                base = len(self.final)
                self._states[key] = base

                def absolute(pairs: tuple, base=base) -> tuple:
                    return tuple((a, base - t - 1 if t < 0 else t) for a, t in pairs)

                for final, edges, calls in shape:
                    self._add(final, absolute(edges), absolute(calls))
            for k, s in enumerate(comp):
                final_id[s] = base + k
        return final_id[0]
