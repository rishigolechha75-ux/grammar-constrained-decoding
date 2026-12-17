"""Translate the ECMAScript regex subset used in JSON Schema ``pattern`` to grammar IR.

Patterns describe the *decoded* string, while the grammar produces JSON source text, so every
character is emitted in its JSON-escaped form (a quote becomes backslash-quote and so on).
Look-around, backreferences and word boundaries are not regular or not supported and raise.
"""

from __future__ import annotations

from .errors import UnsupportedSchema
from .ir import MAX_CODEPOINT, NEVER, Expr, alt, chars, lit, rep, seq, subtract_ranges

ALL = [(0, MAX_CODEPOINT)]
_SHORT = {0x22: '"', 0x5C: "\\", 8: "b", 9: "t", 10: "n", 12: "f", 13: "r"}
_NEEDS_ESCAPE = [(0, 0x1F), (0x22, 0x22), (0x5C, 0x5C)]
_CLASSES = {
    "d": [(48, 57)],
    "w": [(48, 57), (65, 90), (95, 95), (97, 122)],
    "s": [(9, 13), (32, 32), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A),
          (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000)],
}  # fmt: skip
_CONTROL = {"n": 10, "r": 13, "t": 9, "f": 12, "v": 11, "0": 0}


def json_chars(ranges) -> Expr:
    """One character from ``ranges``, written the way json.dumps(ensure_ascii=False) does."""
    ranges = list(ranges)
    parts = [chars(subtract_ranges(ranges, _NEEDS_ESCAPE))]
    short = 0
    hexes: dict[str, int] = {}
    for lo, hi in _NEEDS_ESCAPE:
        for cp in range(lo, hi + 1):
            if not any(a <= cp <= b for a, b in ranges):
                continue
            if cp in _SHORT:
                short |= 1 << ord(_SHORT[cp])
            else:
                first, second = f"{cp:02x}"
                hexes[first] = hexes.get(first, 0) | 1 << ord(second)
    escapes = [("cls", short)] if short else []
    escapes += [seq(lit("u00" + first), ("cls", bits)) for first, bits in hexes.items()]
    if escapes:
        parts.append(seq(lit("\\"), alt(*escapes)))
    return alt(*(p for p in parts if p != NEVER))


ANY_CHAR = json_chars(ALL)


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.i = 0

    def fail(self, what: str):
        raise UnsupportedSchema(f"regex {self.text!r}: {what}")

    def peek(self) -> str:
        return self.text[self.i] if self.i < len(self.text) else ""

    def take(self) -> str:
        c = self.peek()
        if not c:
            self.fail("unexpected end")
        self.i += 1
        return c

    def alternatives(self, outer: bool) -> Expr:
        """``outer`` is true where an unanchored side may match anything."""
        parts = [self.branch(outer)]
        while self.peek() == "|":
            self.i += 1
            parts.append(self.branch(outer))
        return alt(*parts)

    def branch(self, outer: bool) -> Expr:
        start = end = False
        if outer and self.peek() == "^":
            self.i += 1
            start = True
        parts = []
        while self.peek() not in ("", "|", ")"):
            if outer and self.peek() == "$" and self.text[self.i + 1 : self.i + 2] in ("", "|"):
                self.i += 1
                end = True
                break
            parts.append(self.quantified())
        body = seq(*parts)
        if outer:
            anything = rep(ANY_CHAR)
            body = seq(*([] if start else [anything]), body, *([] if end else [anything]))
        return body

    def quantified(self) -> Expr:
        atom = self.atom()
        c = self.peek()
        if c and c in "*+?":
            self.i += 1
            atom = rep(atom, int(c == "+"), 1 if c == "?" else None)
        elif c == "{":
            close = self.text.find("}", self.i)
            lo, comma, hi = self.text[self.i + 1 : close].partition(",")
            if close < 0 or not lo.isdigit() or (hi and not hi.isdigit()):
                self.fail("unsupported use of '{'")
            self.i = close + 1
            atom = rep(atom, int(lo), int(lo) if not comma else int(hi) if hi else None)
        else:
            return atom
        if self.peek() == "?":  # laziness does not change the language
            self.i += 1
        if self.peek() and self.peek() in "*+{":
            self.fail("stacked quantifiers")
        return atom

    def atom(self) -> Expr:
        c = self.take()
        if c == "(":
            if self.peek() == "?":
                if self.text[self.i : self.i + 2] != "?:":
                    self.fail("look-around and named groups are not supported")
                self.i += 2
            inner = self.alternatives(outer=False)
            if self.take() != ")":
                self.fail("missing ')'")
            return inner
        if c == "[":
            return json_chars(self.char_class())
        if c == ".":
            return json_chars(
                subtract_ranges(ALL, [(10, 10), (13, 13), (0x2028, 0x2029)])
            )
        if c == "\\":
            return json_chars(self.escape())
        if c in "^$":
            self.fail("anchor in the middle of a pattern")
        if c in "*+?{":
            self.fail(f"unexpected {c!r}")
        return json_chars([(ord(c), ord(c))])

    def escape(self) -> list[tuple[int, int]]:
        c = self.take()
        if c in _CLASSES:
            return _CLASSES[c]
        if c in "DWS":
            return subtract_ranges(ALL, _CLASSES[c.lower()])
        if c in _CONTROL:
            return [(_CONTROL[c], _CONTROL[c])]
        if c in "xu":
            width = 2 if c == "x" else 4
            digits = self.text[self.i : self.i + width]
            try:
                cp = int(digits, 16) if len(digits) == width else -1
            except ValueError:
                cp = -1
            if cp < 0 or 0xD800 <= cp <= 0xDFFF:
                self.fail(f"unsupported escape \\{c}{digits}")
            self.i += width
            return [(cp, cp)]
        if c.isalnum():
            self.fail(f"unsupported escape \\{c}")
        return [(ord(c), ord(c))]

    def char_class(self) -> list[tuple[int, int]]:
        negate = self.peek() == "^"
        if negate:
            self.i += 1
        ranges: list[tuple[int, int]] = []
        while self.peek() != "]":
            lo = self.class_item()
            if self.peek() == "-" and self.text[self.i + 1 : self.i + 2] not in ("]", ""):
                self.i += 1
                hi = self.class_item()
                if len(lo) != 1 or len(hi) != 1 or lo[0][0] != lo[0][1] or hi[0][0] < lo[0][0]:
                    self.fail("bad range in character class")
                lo = [(lo[0][0], hi[0][1])]
            ranges.extend(lo)
        self.i += 1
        return subtract_ranges(ALL, ranges) if negate else ranges

    def class_item(self) -> list[tuple[int, int]]:
        c = self.take()
        if c != "\\":
            return [(ord(c), ord(c))]
        if self.peek() == "b":
            self.i += 1
            return [(8, 8)]
        return self.escape()


def regex_to_expr(pattern: str) -> Expr:
    """JSON string *contents* (no quotes) whose decoded form matches ``pattern``."""
    parser = _Parser(pattern)
    expr = parser.alternatives(outer=True)
    if parser.i != len(pattern):
        parser.fail(f"unexpected {parser.peek()!r}")
    return expr
