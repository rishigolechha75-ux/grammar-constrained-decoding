"""JSON Schema compiler: soundness (never emits invalid JSON) and exactness on ranges."""

import json
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator

from gramask import Engine, Unsatisfiable, UnsupportedSchema
from gramask.jsonschema import schema_to_grammar

SCHEMAS = [
    {"type": "object", "properties": {"name": {"type": "string", "maxLength": 8},
     "age": {"type": "integer", "minimum": 0, "maximum": 120}},
     "required": ["name", "age"], "additionalProperties": False},
    {"type": "array", "items": {"enum": ["red", "green", 3, None]}, "minItems": 1, "maxItems": 4},
    {"anyOf": [{"type": "boolean"}, {"type": "number", "minimum": -5, "maximum": 5}]},
    {"type": "object", "properties": {"v": {"type": "integer"},
     "kids": {"type": "array", "items": {"$ref": "#"}, "maxItems": 2}},
     "required": ["v"], "additionalProperties": False},
    {"type": "string", "pattern": "^[a-c]{2}-[0-9]+$"},
    {"type": "string", "format": "date"},
    {"type": "object", "properties": {"a": {"const": {"x": [1, 2]}}, "b": {"type": "null"}},
     "additionalProperties": {"type": "integer", "minimum": 0, "maximum": 9}},
    {"$defs": {"pt": {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "integer"}],
     "items": False}}, "type": "object", "properties": {"p": {"$ref": "#/$defs/pt"}},
     "required": ["p"], "additionalProperties": False},
    {"oneOf": [{"type": "object", "properties": {"kind": {"const": "a"}}, "required": ["kind"]},
               {"type": "object", "properties": {"kind": {"const": "b"}}, "required": ["kind"]}]},
    {"allOf": [{"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
               {"properties": {"y": {"type": "string", "minLength": 1, "maxLength": 3}},
                "required": ["y"]}]},
    {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
    {},
]  # fmt: skip

# Bytes that tend to close open structures, so random walks finish instead of growing.
CLOSERS = [b'"', b"}", b"]", b"0", b"1", b"null", b"true"]


def random_walk(engine, compiled, rng, max_tokens=300):
    """Sample a constrained token sequence; return the text, or None if it ran too long."""
    vocab = engine.vocab
    m = compiled.matcher()
    out = bytearray()
    for step in range(max_tokens):
        allowed = vocab.ids(m.mask())
        assert len(allowed), f"dead end after {bytes(out)!r}"
        if vocab.eos_id in allowed and rng.random() < 0.5:
            return out.decode()
        closing = step > 40
        pick = None
        if closing:
            for c in CLOSERS:
                tid = vocab.token_id.get(c)
                if tid is not None and tid in allowed:
                    pick = tid
                    break
        if pick is None:
            pick = int(rng.choice(list(allowed)))
        if pick == vocab.eos_id:
            return out.decode()
        assert m.accept_token(pick)
        out += vocab.tokens[pick]
    return None


@pytest.mark.parametrize("index", range(len(SCHEMAS)))
def test_random_walks_always_validate(vocab, index):
    schema = SCHEMAS[index]
    engine = Engine(vocab)
    compiled = engine.compile_schema(schema)
    validator = Draft202012Validator(schema)
    rng = random.Random(index)
    finished = 0
    for _ in range(40):
        text = random_walk(engine, compiled, rng)
        if text is None:
            continue
        finished += 1
        value = json.loads(text)
        assert validator.is_valid(value), (text, list(validator.iter_errors(value)))
    assert finished >= 20


@pytest.mark.parametrize(
    "index, value",
    [(0, {"name": "Ann", "age": 7}), (1, ["red", None, 3]), (2, -4.5), (2, True),
     (3, {"v": 1, "kids": [{"v": 2}, {"v": 3, "kids": []}]}), (4, "ab-12"),
     (5, "2024-02-28"), (6, {"a": {"x": [1, 2]}, "q": 3}), (7, {"p": [1, -2]}),
     (8, {"kind": "b"}), (9, {"x": 1, "y": "é"}), (10, 0.25), (10, 1), (11, {"k": [1, "x"]})],
)  # fmt: skip
def test_canonical_dumps_are_accepted(vocab, index, value):
    engine = Engine(vocab)
    m = engine.compile_schema(SCHEMAS[index]).matcher()
    assert m.accept_bytes(json.dumps(value, ensure_ascii=False).encode())
    assert m.is_complete


@pytest.mark.parametrize(
    "index, text",
    [(0, '{"name": "Ann"}'), (0, '{"name": "Ann", "age": 121}'), (1, "[]"),
     (2, "6"), (4, '"ad-1"'), (5, '"2024-13-01"'), (6, '{"q": 10}'), (7, '{"p": [1, 2, 3]}'),
     (10, "0"), (10, "1.5"), (0, '{"name": "Ann", "age": 01}')],
)  # fmt: skip
def test_invalid_texts_are_rejected(vocab, index, text):
    m = Engine(vocab).compile_schema(SCHEMAS[index]).matcher()
    assert not (m.accept_bytes(text.encode()) and m.is_complete)


def _accepts(compiled, value) -> bool:
    m = compiled.matcher()
    return m.accept_bytes(json.dumps(value).encode()) and m.is_complete


@settings(max_examples=40, deadline=None)
@given(
    lo=st.one_of(st.none(), st.integers(-300, 300)),
    span=st.integers(0, 400),
    lo_open=st.booleans(),
    hi_open=st.booleans(),
    probes=st.lists(st.integers(-800, 800), min_size=5, max_size=15),
)
def test_integer_and_number_ranges_are_exact(vocab, lo, span, lo_open, hi_open, probes):
    hi = None if lo is None else lo + span
    schema = {}
    if lo is not None:
        schema["exclusiveMinimum" if lo_open else "minimum"] = lo
        schema["exclusiveMaximum" if hi_open else "maximum"] = hi
    engine = Engine(vocab)
    for kind in ("integer", "number"):
        s = {"type": kind, **schema}
        validator = Draft202012Validator(s)
        try:
            compiled = engine.compile_schema(s)
        except Unsatisfiable:
            assert not any(validator.is_valid(p) for p in range(-800, 801))
            continue
        for p in probes:
            assert _accepts(compiled, p) == validator.is_valid(p), (s, p)
        if kind == "number":
            for p in probes:
                x = p + 0.5
                assert _accepts(compiled, x) == validator.is_valid(x), (s, x)


@pytest.mark.parametrize(
    "schema",
    [{"not": {"type": "string"}}, {"type": "array", "uniqueItems": True},
     {"type": "integer", "multipleOf": 3}, {"type": "string", "pattern": "(?=x)"},
     {"$ref": "https://example.com/s.json"},
     {"oneOf": [{"type": "integer"}, {"type": "number"}]},
     {"type": "object", "dependentRequired": {"a": ["b"]}}],
)  # fmt: skip
def test_unsupported_constraints_raise(schema):
    with pytest.raises(UnsupportedSchema):
        schema_to_grammar(schema)


def test_unsatisfiable_schemas():
    for schema in [False, {"enum": [1], "type": "string"},
                   {"type": "integer", "minimum": 5, "maximum": 4},
                   {"type": "object", "properties": {"a": False}, "required": ["a"]},
                   # additionalProperties only sees properties declared beside it, not in allOf
                   {"type": "object", "allOf": [{"properties": {"x": {}}, "required": ["x"]}],
                    "additionalProperties": False}]:
        with pytest.raises(Unsatisfiable):
            schema_to_grammar(schema)


def test_flexible_whitespace_and_coerced_one_of(vocab):
    engine = Engine(vocab)
    g = engine.compile_schema(SCHEMAS[0], whitespace="flexible")
    m = g.matcher()
    assert m.accept_bytes(b'{ "name" :"x" ,\n "age":3 }') and m.is_complete
    grammar = schema_to_grammar({"oneOf": [{"type": "integer"}, {"type": "number"}]},
                                coerce_one_of=True)
    assert "oneOf treated as anyOf" in grammar.notes


def test_undeclared_key_cannot_spell_a_declared_one(vocab):
    schema = {"type": "object", "properties": {"ab": {"type": "integer"}},
              "additionalProperties": {"type": "string"}}
    m = Engine(vocab).compile_schema(schema).matcher()
    assert not (m.accept_bytes(b'{"ab": "x"}') and m.is_complete)
    m = Engine(vocab).compile_schema(schema).matcher()
    assert m.accept_bytes(b'{"ab": 1, "abc": "x", "a": "y"}') and m.is_complete
