"""IR helpers and the JSON-Schema regex translator, checked against Python's re module."""

import json
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gramask.errors import UnsupportedSchema
from gramask.ir import Grammar, chars, normalise_ranges, subtract_ranges
from gramask.reference import Recogniser
from gramask.regex import regex_to_expr


def full_match(expr, data: bytes) -> bool:
    return Recogniser(Grammar({"root": expr})).run(data)[0]


def test_normalise_and_subtract_ranges():
    assert normalise_ranges([(5, 9), (1, 3), (4, 4), (20, 19)]) == [(1, 9)]
    assert subtract_ranges([(0, 10)], [(3, 5)]) == [(0, 2), (6, 10)]
    assert subtract_ranges([(0, 10)], [(0, 10)]) == []


@given(st.characters(exclude_categories=["Cs"]))
def test_chars_accepts_exactly_its_utf8_encoding(c):
    cp = ord(c)
    expr = chars([(cp, cp)])
    assert full_match(expr, c.encode())


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 0x10FFFF), st.integers(0, 0x10FFFF), st.integers(0, 0x10FFFF))
def test_chars_range_membership(a, b, probe):
    lo, hi = min(a, b), max(a, b)
    if 0xD800 <= probe <= 0xDFFF:
        return
    expr = chars([(lo, hi)])
    assert full_match(expr, chr(probe).encode()) == (lo <= probe <= hi)


PATTERNS = [
    r"^[a-z]+$",
    r"^\d{3}-\d{4}$",
    r"^(foo|bar)?baz$",
    r"ab+c",
    r"^[^\s]{2,5}$",
    r"^\w+@\w+\.com$",
    r"^[A-Z][a-z]*( [A-Z][a-z]*)*$",
    r'^a"b\\c$',
    r"^x.y$",
    r"^é+$",
]


@pytest.mark.parametrize("pattern", PATTERNS)
@settings(max_examples=80, deadline=None)
@given(text=st.text(alphabet='abcxyzABZ019 -_@."\\é\n', max_size=10))
def test_regex_agrees_with_python_re(pattern, text):
    expr = regex_to_expr(pattern)
    encoded = json.dumps(text, ensure_ascii=False)[1:-1].encode()
    # ECMAScript '$' only matches at the very end; Python's also matches before a final '\n'.
    python_pattern = pattern[:-1] + r"\Z" if pattern.endswith("$") else pattern
    assert full_match(expr, encoded) == (re.search(python_pattern, text) is not None)


@pytest.mark.parametrize("pattern", [r"(?=a)b", r"(a)\1", r"\bword", r"a**", r"a^b"])
def test_regex_rejects_unsupported(pattern):
    with pytest.raises(UnsupportedSchema):
        regex_to_expr(pattern)
