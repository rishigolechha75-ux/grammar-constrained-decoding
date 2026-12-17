"""Automaton compilation and the mask engine, checked against independent references."""

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from gramask import Engine, GrammarError, LeftRecursion, Unsatisfiable, Vocabulary
from gramask.ebnf import parse_ebnf
from gramask.ir import EPS, Grammar, alt, byte_range, lit, ref, rep, seq
from gramask.reference import Recogniser, brute_force_mask

# -- random grammars ---------------------------------------------------------------------

ALPHA = b"abc"


def atoms(names):
    leaf = st.one_of(
        st.sampled_from([lit(chr(c)) for c in ALPHA]),
        st.just(byte_range(ord("a"), ord("b"))),
        st.sampled_from([ref(n) for n in names]) if names else st.nothing(),
    )
    return st.recursive(
        leaf,
        lambda inner: st.one_of(
            st.lists(inner, min_size=1, max_size=3).map(lambda xs: seq(*xs)),
            st.lists(inner, min_size=2, max_size=3).map(lambda xs: alt(*xs)),
            st.tuples(inner, st.integers(0, 2), st.sampled_from([None, 0, 1, 2])).map(
                lambda t: rep(t[0], t[1], None if t[2] is None else t[1] + t[2])
            ),
        ),
        max_leaves=6,
    )


@st.composite
def grammars(draw):
    """Grammars whose rule references only appear after a consumed byte (no left recursion)."""
    names = ["r0", "r1"]
    rules = {}
    for n in names:
        rules[n] = alt(draw(atoms([])), seq(lit("a"), draw(atoms(names))))
    rules["root"] = draw(atoms(names))
    return Grammar(rules, "root")


def matcher_run(engine, compiled, data):
    m = compiled.matcher()
    ok = m.accept_bytes(data)
    return ok, ok and m.is_complete


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(grammars(), st.lists(st.binary(min_size=0, max_size=7).map(
    lambda b: bytes(ALPHA[x % 3] for x in b)), min_size=1, max_size=6))
def test_automaton_agrees_with_recogniser(g, inputs):
    engine = Engine(Vocabulary([b"a", None], eos_id=1))  # only stepping is used here
    try:
        compiled = engine.compile(g)
    except Unsatisfiable:
        assert not Recogniser(g).run(b"")[0]
        return
    rec = Recogniser(g)
    for data in inputs:
        full, extendable = rec.run(data)
        viable, complete = matcher_run(engine, compiled, data)
        assert complete == full, data
        assert viable == (full or extendable), data


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow,
          HealthCheck.function_scoped_fixture])
@given(g=grammars(), walk=st.lists(st.integers(0, 10_000), max_size=12))
def test_masks_equal_brute_force_along_random_walks(vocab, g, walk):
    """Exactness: every mask on a random constrained walk equals trying every token."""
    for use_summaries in (True, False):
        engine = Engine(vocab, use_summaries=use_summaries)
        try:
            m = engine.compile(g).matcher()
        except Unsatisfiable:
            return
        for choice in walk:
            mask = vocab.unpack(m.mask())
            assert np.array_equal(mask, brute_force_mask(m))
            allowed = np.flatnonzero(mask)
            if not len(allowed):
                break
            assert m.accept_token(int(allowed[choice % len(allowed)]))
            if m.finished:
                break


def test_json_like_grammar_masks(vocab, engine):
    g = engine.compile_ebnf(
        """
        root  ::= value
        value ::= obj | arr | str | num | "true" | "false" | "null"
        obj   ::= "{" (str ":" value ("," str ":" value)*)? "}"
        arr   ::= "[" (value ("," value)*)? "]"
        str   ::= "\\"" [a-f]* "\\""
        num   ::= "-"? [0-9]+
        """
    )
    m = g.matcher()
    for chunk in [b'{"', b'ab', b'":', b"[1,", b'"c"', b"]", b"}"]:
        assert np.array_equal(vocab.unpack(m.mask()), brute_force_mask(m))
        assert m.accept_bytes(chunk), chunk
    assert m.is_complete
    assert vocab.unpack(m.mask())[vocab.eos_id]
    assert m.accept_token(vocab.eos_id) and m.finished
    assert not m.accept_bytes(b" ")


def test_deep_recursion_uses_constant_python_stack(vocab, engine):
    g = engine.compile_ebnf('root ::= "[" root "]" | "x"')
    m = g.matcher()
    assert m.accept_bytes(b"[" * 3000)
    assert m.mask().any()
    assert m.accept_bytes(b"x" + b"]" * 3000) and m.is_complete


def test_rejection_leaves_state_unchanged_and_rollback(engine, vocab):
    m = engine.compile_ebnf('root ::= "ab" "c"+').matcher()
    assert m.accept_bytes(b"a")
    before = m.config
    assert not m.accept_bytes(b"x")
    assert m.config == before
    assert m.accept_bytes(b"bc")
    m.rollback(2)  # undo "bc" and "a"
    assert m.accept_bytes(b"a") and m.config == before
    assert m.forced_bytes() == b"bc"
    with pytest.raises(ValueError):
        m.rollback(99)


def test_forced_bytes_stops_at_choice(engine):
    m = engine.compile_ebnf('root ::= "{\\"name\\": " ("1" | "2")').matcher()
    assert m.forced_bytes() == b'{"name": '


def test_masks_are_shared_between_grammars(vocab):
    engine = Engine(vocab)
    a = engine.compile_ebnf('root ::= "[" [0-9]+ "]"')
    a.matcher().mask()
    walks = engine.walks
    b = engine.compile_ebnf('root ::= "[" [0-9]+ "]"')
    assert b.states_added == 0
    b.matcher().mask()
    assert engine.walks == walks


@pytest.mark.parametrize(
    "text, error",
    [
        ("root ::= root \"a\" | \"b\"", LeftRecursion),
        ("root ::= a\na ::= \"x\"? root | \"y\"", LeftRecursion),
        ("root ::= \"a\" root", Unsatisfiable),
        ("root ::= missing", GrammarError),
        ("root ::= \"a\"\nroot ::= \"b\"", GrammarError),
        ("root ::= [z-a]", GrammarError),
        ("root ::= (\"a\"", GrammarError),
        ("other ::= \"a\"", GrammarError),
    ],
)
def test_grammar_errors(engine, text, error):
    with pytest.raises(error):
        engine.compile(parse_ebnf(text))


def test_ebnf_features(engine):
    g = engine.compile_ebnf(
        'root ::= [^"\\n]{2,3} "\\x41" . "é"? # comment\n'
    )
    for data, ok in [(b"abA\x00", True), (b"aA\x00", False), (b'ab"A1', False),
                     ("abcAzé".encode(), True)]:
        m = g.matcher()
        assert (m.accept_bytes(data) and m.is_complete) == ok, data


def test_empty_grammar_and_eps(vocab, engine):
    m = engine.compile(Grammar({"root": EPS})).matcher()
    mask = vocab.unpack(m.mask())
    assert mask.sum() == 1 and mask[vocab.eos_id]
