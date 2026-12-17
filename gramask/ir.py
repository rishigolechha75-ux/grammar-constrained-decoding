"""Grammar intermediate representation.

Expressions are plain hashable tuples over *bytes*, not characters, because language-model
tokens are byte strings that may end in the middle of a UTF-8 character:

    ("cls", bitset)         one byte whose bit is set in the 256-bit integer
    ("seq", (e1, e2, ...))  concatenation; the empty sequence is epsilon
    ("alt", (e1, e2, ...))  alternation; the empty alternation matches nothing
    ("rep", e, lo, hi)      between lo and hi copies, hi=None for unbounded
    ("ref", name)           call another rule
    ("fields", sep, items, extra, nonempty)
        the members of a JSON object: ``items`` is a tuple of (expr, required) that appear in
        order, separated by ``sep``; then any number of ``extra`` (or None)

``fields`` exists because spelling the separator logic out with alternations needs a number of
states quadratic in the number of optional properties.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

Expr = tuple

EPS: Expr = ("seq", ())
NEVER: Expr = ("alt", ())
MAX_CODEPOINT = 0x10FFFF
SURROGATES = (0xD800, 0xDFFF)


@dataclass
class Grammar:
    """Named rules plus the name of the start rule."""

    rules: dict[str, Expr]
    start: str = "root"
    notes: tuple[str, ...] = ()  # places where a schema compiler accepts less than the schema


def seq(*parts: Expr) -> Expr:
    out: list[Expr] = []
    for p in parts:
        if p == NEVER:
            return NEVER
        if p[0] == "seq":
            out.extend(p[1])
        else:
            out.append(p)
    return out[0] if len(out) == 1 else ("seq", tuple(out))


def alt(*parts: Expr) -> Expr:
    out: list[Expr] = []
    for p in parts:
        for q in p[1] if p[0] == "alt" else (p,):
            if q not in out[-8:]:
                out.append(q)
    return out[0] if len(out) == 1 else ("alt", tuple(out))


def rep(e: Expr, lo: int = 0, hi: int | None = None) -> Expr:
    if hi is not None and hi < lo:
        return NEVER
    if hi == 0:
        return EPS
    if e == NEVER:
        return EPS if lo == 0 else NEVER
    return e if (lo, hi) == (1, 1) else ("rep", e, lo, hi)


def opt(e: Expr) -> Expr:
    return rep(e, 0, 1)


def ref(name: str) -> Expr:
    return ("ref", name)


def byte_range(lo: int, hi: int) -> Expr:
    return ("cls", (1 << (hi + 1)) - (1 << lo))


def lit(text: str | bytes) -> Expr:
    data = text.encode() if isinstance(text, str) else text
    return seq(*(("cls", 1 << b) for b in data))


def normalise_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge inclusive ranges."""
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(r for r in ranges if r[0] <= r[1]):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


def subtract_ranges(
    ranges: Iterable[tuple[int, int]], remove: Iterable[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Code points in ``ranges`` but not in ``remove``."""
    current = normalise_ranges(ranges)
    for rlo, rhi in remove:
        nxt = []
        for lo, hi in current:
            if rhi < lo or rlo > hi:
                nxt.append((lo, hi))
                continue
            if lo < rlo:
                nxt.append((lo, rlo - 1))
            if hi > rhi:
                nxt.append((rhi + 1, hi))
        current = nxt
    return current


def chars(ranges: Iterable[tuple[int, int]]) -> Expr:
    """One UTF-8 encoded character from inclusive code point ranges (surrogates removed)."""
    parts: list[Expr] = []
    ascii_bits = 0
    for lo, hi in subtract_ranges(ranges, [SURROGATES]):
        if lo <= 0x7F:
            top = min(hi, 0x7F)
            ascii_bits |= (1 << (top + 1)) - (1 << lo)
            lo = top + 1
        for a, b in ((0x80, 0x7FF), (0x800, 0xFFFF), (0x10000, MAX_CODEPOINT)):
            s, e = max(lo, a), min(hi, b)
            if s <= e:
                parts.extend(_utf8_split(chr(s).encode(), chr(e).encode()))
    if ascii_bits:
        parts.insert(0, ("cls", ascii_bits))
    return alt(*parts) if parts else NEVER


def _utf8_split(lo: bytes, hi: bytes) -> list[Expr]:
    """Byte-class sequences covering the same-length encodings from lo to hi."""
    if len(lo) == 1:
        return [byte_range(lo[0], hi[0])]
    if lo[0] == hi[0]:
        return [seq(byte_range(lo[0], lo[0]), t) for t in _utf8_split(lo[1:], hi[1:])]
    n = len(lo) - 1
    lowest, highest = b"\x80" * n, b"\xbf" * n
    out: list[Expr] = []
    first, last = lo[0], hi[0]
    if lo[1:] != lowest:
        out += [seq(byte_range(first, first), t) for t in _utf8_split(lo[1:], highest)]
        first += 1
    tail: list[Expr] = []
    if hi[1:] != highest:
        tail = [seq(byte_range(last, last), t) for t in _utf8_split(lowest, hi[1:])]
        last -= 1
    if first <= last:
        out.append(seq(byte_range(first, last), *[byte_range(0x80, 0xBF)] * n))
    return out + tail
