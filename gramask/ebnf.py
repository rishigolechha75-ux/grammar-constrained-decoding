"""Parser for a small EBNF dialect, close to the GBNF used by llama.cpp.

    root  ::= "[" item ("," item)* "]"   # comment
    item  ::= [0-9]+ | [^\\]\\n] | root | "x"{2,4}
"""

from __future__ import annotations

import re

from .errors import GrammarError
from .ir import EPS, MAX_CODEPOINT, Expr, Grammar, alt, chars, lit, ref, rep, seq, subtract_ranges

_TOKEN = re.compile(
    r"""(?P<skip>\s+|\#[^\n]*)
      | (?P<define>::=)
      | (?P<name>[A-Za-z_][A-Za-z0-9_-]*)
      | (?P<string>"(?:[^"\\\n]|\\.)*")
      | (?P<cls>\[(?:[^\]\\]|\\.)*\])
      | (?P<repeat>\{\s*\d+\s*(?:,\s*\d*\s*)?\})
      | (?P<op>[|()*+?.])""",
    re.VERBOSE,
)
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "0": "\0"}


def _characters(body: str) -> list[tuple[str, bool]]:
    """Decode escapes; the flag says whether the character was escaped."""
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c != "\\":
            out.append((c, False))
            i += 1
            continue
        e = body[i + 1]
        width = {"x": 2, "u": 4, "U": 8}.get(e)
        if width:
            digits = body[i + 2 : i + 2 + width]
            if not re.fullmatch(rf"[0-9A-Fa-f]{{{width}}}", digits):
                raise GrammarError(f"bad escape \\{e}{digits}")
            out.append((chr(int(digits, 16)), True))
            i += 2 + width
        else:
            out.append((_ESCAPES.get(e, e), True))
            i += 2
    return out


def _class(body: str) -> Expr:
    negate = body.startswith("^")
    items = _characters(body[1:] if negate else body)
    ranges, i = [], 0
    while i < len(items):
        lo = items[i][0]
        if i + 2 < len(items) and items[i + 1] == ("-", False):
            hi = items[i + 2][0]
            if hi < lo:
                raise GrammarError(f"reversed range {lo}-{hi}")
            ranges.append((ord(lo), ord(hi)))
            i += 3
        else:
            ranges.append((ord(lo), ord(lo)))
            i += 1
    return chars(subtract_ranges([(0, MAX_CODEPOINT)], ranges) if negate else ranges)


def parse_ebnf(text: str, start: str = "root") -> Grammar:
    """Parse grammar text into rules. Raises GrammarError with a position on bad input."""
    tokens: list[tuple[str, str, int]] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise GrammarError(f"unexpected character {text[pos]!r} at offset {pos}")
        if m.lastgroup != "skip":
            tokens.append((m.lastgroup, m.group(), pos))
        pos = m.end()
    tokens.append(("end", "", pos))
    i = 0

    def at_rule_start() -> bool:
        return tokens[i][0] == "name" and tokens[i + 1][0] == "define"

    def alternatives() -> Expr:
        nonlocal i
        parts = [sequence()]
        while tokens[i][1] == "|" and tokens[i][0] == "op":
            i += 1
            parts.append(sequence())
        return alt(*parts)

    def sequence() -> Expr:
        nonlocal i
        parts = []
        while True:
            kind, value, offset = tokens[i]
            if kind == "end" or at_rule_start() or (kind == "op" and value in "|)"):
                return seq(*parts) if parts else EPS
            i += 1
            if kind == "name":
                atom = ref(value)
            elif kind == "string":
                atom = lit("".join(c for c, _ in _characters(value[1:-1])))
            elif kind == "cls":
                atom = _class(value[1:-1])
            elif value == ".":
                atom = chars([(0, 9), (11, MAX_CODEPOINT)])
            elif value == "(":
                atom = alternatives()
                if tokens[i][1] != ")":
                    raise GrammarError(f"missing ')' at offset {tokens[i][2]}")
                i += 1
            else:
                raise GrammarError(f"unexpected {value!r} at offset {offset}")
            while True:
                kind, value, _ = tokens[i]
                if kind == "op" and value in "*+?":
                    atom = rep(atom, int(value == "+"), 1 if value == "?" else None)
                elif kind == "repeat":
                    lo, comma, hi = value[1:-1].partition(",")
                    upper = int(lo) if not comma else int(hi) if hi.strip() else None
                    if upper is not None and upper < int(lo):
                        raise GrammarError(f"bad repeat {value}")
                    atom = rep(atom, int(lo), upper)
                else:
                    break
                i += 1
            parts.append(atom)

    rules: dict[str, Expr] = {}
    while tokens[i][0] != "end":
        if not at_rule_start():
            raise GrammarError(f"expected 'name ::=' at offset {tokens[i][2]}")
        name = tokens[i][1]
        if name in rules:
            raise GrammarError(f"rule {name!r} is defined twice")
        i += 2
        rules[name] = alternatives()
    if start not in rules:
        raise GrammarError(f"no {start!r} rule")
    return Grammar(rules, start)
