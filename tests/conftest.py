"""Shared fixtures: a small synthetic vocabulary so tests run without any download."""

import itertools
import string

import pytest

from gramask import Engine, Vocabulary


def make_vocab() -> Vocabulary:
    """All single bytes, common JSON pieces and some multi-byte tokens, plus EOS at the end."""
    pieces = {bytes([b]) for b in range(256)}
    alphabet = string.ascii_lowercase[:6] + string.digits[:4] + '",:{}[] '
    for a, b in itertools.product(alphabet, repeat=2):
        pieces.add((a + b).encode())
    pieces.update(
        x.encode()
        for x in ['{"', '":', '": ', '", "', "true", "false", "null", "name", "age", '"]',
                  "123", "é", "ab\"", "\\n", "\\u00", ", ", "::=", "[1,", "],"]
    )  # fmt: skip
    pieces.add("é".encode()[:1])  # a token ending inside a UTF-8 character
    tokens = sorted(pieces) + [None]
    return Vocabulary(tokens, eos_id=len(tokens) - 1)


@pytest.fixture(scope="session")
def vocab() -> Vocabulary:
    return make_vocab()


@pytest.fixture()
def engine(vocab) -> Engine:
    return Engine(vocab)
