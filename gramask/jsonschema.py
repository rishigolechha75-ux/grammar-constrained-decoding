"""Compile JSON Schema to a grammar.

Design rule: never produce text the schema rejects. A constraint that cannot be enforced
raises UnsupportedSchema. Where the grammar accepts *less* than the schema does (for example
object members only in declaration order, or integers never written as 1.0) the output is still
valid; the cases that depend on the schema are listed in ``Grammar.notes``.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any
from urllib.parse import unquote

from jsonschema.validators import validator_for

from .errors import GrammarError, Unsatisfiable, UnsupportedSchema
from .ir import EPS, NEVER, Expr, Grammar, alt, byte_range, chars, lit, opt, ref, rep, seq
from .regex import ANY_CHAR, json_chars, regex_to_expr

TYPES = ("null", "boolean", "integer", "number", "string", "array", "object")
MAX_STRING = 1024
MAX_DEPTH = 60
UNSUPPORTED = {
    "object": ("dependencies", "dependentRequired", "dependentSchemas", "propertyNames",
               "unevaluatedProperties"),
    "array": ("contains", "unevaluatedItems"),
}  # fmt: skip
ANNOTATIONS = {
    "$schema", "$id", "id", "$comment", "title", "description", "default", "examples",
    "definitions", "$defs", "readOnly", "writeOnly", "deprecated", "$anchor", "format",
}  # fmt: skip
CONSTRAINTS = {
    "type", "enum", "const", "properties", "required", "additionalProperties", "items",
    "patternProperties", "additionalItems", "prefixItems", "minItems", "maxItems", "minLength",
    "maxLength", "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "anyOf", "oneOf", "allOf", "not", "if", "then", "else", "multipleOf", "uniqueItems",
    "minProperties", "maxProperties", "minContains", "maxContains", "$ref", "format",
    *UNSUPPORTED["object"], *UNSUPPORTED["array"],
}  # fmt: skip

DIGIT = byte_range(48, 57)
NONZERO = byte_range(49, 57)
HEX = chars([(48, 57), (65, 70), (97, 102)])
_DATE = r"[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|1[0-9]|2[0-8])"
_TIME = r"([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]{1,9})?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])"
_OCTET = r"(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
FORMATS = {
    "date": f"^{_DATE}$",
    "time": f"^{_TIME}$",
    "date-time": f"^{_DATE}T{_TIME}$",
    "uuid": "^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$",
    "ipv4": rf"^{_OCTET}(\.{_OCTET}){{3}}$",
    "email": r"^[A-Za-z0-9_+-]+(\.[A-Za-z0-9_+-]+)*@[A-Za-z0-9]+(-[A-Za-z0-9]+)*(\.[A-Za-z0-9]+(-[A-Za-z0-9]+)*)+$",
}


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _digits_between(lo: str, hi: str) -> Expr:
    """Digit strings of equal length from lo to hi."""
    if not lo:
        return EPS
    a, b = int(lo[0]), int(hi[0])
    n = len(lo) - 1
    if a == b:
        return seq(lit(lo[0]), _digits_between(lo[1:], hi[1:]))
    parts = []
    if lo[1:] != "0" * n:
        parts.append(seq(lit(lo[0]), _digits_between(lo[1:], "9" * n)))
        a += 1
    last = []
    if hi[1:] != "9" * n:
        last = [seq(lit(hi[0]), _digits_between("0" * n, hi[1:]))]
        b -= 1
    if a <= b:
        parts.append(seq(byte_range(48 + a, 48 + b), *[DIGIT] * n))
    return alt(*parts, *last)


def _natural_range(lo: int, hi: int | None) -> Expr:
    """Decimal integers n with 0 <= lo <= n <= hi, without leading zeros."""
    if hi is not None and hi < lo:
        return NEVER
    parts = []
    width = len(str(lo))
    if hi is None:
        parts = [_digits_between(str(lo), "9" * width), seq(NONZERO, rep(DIGIT, width))]
        return alt(*parts)
    while width <= len(str(hi)):
        low = max(lo, 10 ** (width - 1) if width > 1 else 0)
        parts.append(_digits_between(str(low), str(min(hi, 10**width - 1))))
        width += 1
    return alt(*parts)


def _integer_range(lo: int | None, hi: int | None) -> Expr:
    if lo is None and hi is None:
        return seq(opt(lit("-")), alt(lit("0"), seq(NONZERO, rep(DIGIT))))
    parts = []
    if hi is None or hi >= 0:
        parts.append(_natural_range(max(lo or 0, 0), hi))
    if lo is None or lo < 0:
        negative = _natural_range(max(1, -hi if hi is not None else 1), None if lo is None else -lo)
        parts.append(seq(lit("-"), negative) if negative != NEVER else NEVER)
    return alt(*parts)


def _magnitude_range(lo: int, lo_open: bool, hi: int | None, hi_open: bool) -> Expr:
    """Non-negative decimals between two integer bounds."""
    whole = _natural_range(lo + lo_open, None if hi is None else hi - hi_open)
    parts = [whole]
    fraction = seq(lit("."), rep(DIGIT, 1))
    if lo_open:
        if hi is None or hi > lo:
            parts.append(seq(lit(f"{lo}."), rep(DIGIT), NONZERO, rep(DIGIT)))
        lo += 1
    body = _natural_range(lo, None if hi is None else hi - 1)
    parts.append(seq(body, fraction))
    if hi is not None and not hi_open and hi >= lo:
        parts.append(seq(lit(f"{hi}."), rep(lit("0"), 1)))
    return alt(*parts)


class _Compiler:
    def __init__(self, root: Any, whitespace: str, closed_objects: bool, coerce_one_of: bool):
        if whitespace not in ("compact", "flexible"):
            raise ValueError("whitespace must be 'compact' or 'flexible'")
        self.root = root
        self.closed = closed_objects
        self.coerce_one_of = coerce_one_of
        flexible = whitespace == "flexible"
        self.ws = rep(("cls", 1 << 32 | 1 << 9 | 1 << 10 | 1 << 13)) if flexible else EPS
        self.comma = seq(self.ws, lit(","), self.ws) if flexible else lit(", ")
        self.colon = seq(self.ws, lit(":"), self.ws) if flexible else lit(": ")
        cls = validator_for(root if isinstance(root, dict) else {})
        self.validator = cls(root)
        self.legacy_ref = "unevaluatedProperties" not in cls.VALIDATORS  # draft 7 and older
        self.rules: dict[str, Expr] = {}
        self.notes: dict[str, None] = {}
        self.by_ref: dict[str, Expr] = {}
        self.building: set[str] = set()
        self.depth = 0
        self._library()

    def _library(self) -> None:
        def h(lo, hi=None):
            return chars([(ord(lo), ord(hi or lo))])

        low = alt(seq(alt(h("0", "9"), h("A", "C"), h("a", "c"), h("E", "F"), h("e", "f")),
                      rep(HEX, 3, 3)),
                  seq(alt(h("D"), h("d")), h("0", "7"), rep(HEX, 2, 2)))  # fmt: skip
        d = alt(h("D"), h("d"))
        pair = seq(d, alt(h("8", "9"), h("A", "B"), h("a", "b")), rep(HEX, 2, 2), lit("\\u"), d,
                   alt(h("C", "F"), h("c", "f")), rep(HEX, 2, 2))  # fmt: skip
        unescaped = chars([(0x20, 0x21), (0x23, 0x5B), (0x5D, 0x10FFFF)])
        simple = ("cls", sum(1 << ord(c) for c in '"\\/bfnrt'))
        char = alt(unescaped, seq(lit("\\"), alt(simple, seq(lit("u"), alt(low, pair)))))
        value = [ref("string"), ref("number"), lit("true"), lit("false"), lit("null")]
        member = seq(ref("string"), self.colon, ref("json"))
        self.rules |= {
            "string": seq(lit('"'), rep(char), lit('"')),
            "number": seq(
                _integer_range(None, None),
                opt(seq(lit("."), rep(DIGIT, 1))),
                opt(seq(alt(lit("e"), lit("E")), opt(alt(lit("+"), lit("-"))), rep(DIGIT, 1))),
            ),
            "json": alt(*value, ref("json_object"), ref("json_array")),
            "json_object": self._wrap(
                "{", opt(seq(member, rep(seq(self.comma, member)))), "}"
            ),
            "json_array": self._wrap(
                "[", opt(seq(ref("json"), rep(seq(self.comma, ref("json"))))), "]"
            ),
            "key_rest": seq(rep(ANY_CHAR), lit('"')),
            "char_multibyte": chars([(0x80, 0x10FFFF)]),
            "char_escaped": json_chars([(0, 0x1F), (0x22, 0x22), (0x5C, 0x5C)]),
        }

    def _wrap(self, left: str, body: Expr, right: str) -> Expr:
        return seq(lit(left), self.ws, body, self.ws, lit(right))

    def note(self, text: str) -> None:
        self.notes[text] = None

    # -- schema normalisation ------------------------------------------------------------

    def resolve(self, pointer: Any) -> Any:
        if not isinstance(pointer, str) or not pointer.startswith("#"):
            raise UnsupportedSchema(f"only local $ref is supported, got {pointer!r}")
        node = self.root
        if pointer == "#":
            return node
        if not pointer.startswith("#/"):
            raise UnsupportedSchema(f"named anchors are not supported: {pointer!r}")
        for part in pointer[2:].split("/"):
            part = unquote(part).replace("~1", "/").replace("~0", "~")
            try:
                node = node[int(part)] if isinstance(node, list) else node[part]
            except (KeyError, IndexError, ValueError, TypeError):
                raise GrammarError(f"unresolvable $ref {pointer!r}") from None
        return node

    def flatten(self, schema: Any, depth: int = 0) -> dict | bool:
        """Remove top-level $ref and allOf by merging them into one schema object."""
        if depth > MAX_DEPTH:
            raise UnsupportedSchema("$ref or allOf nesting is circular or too deep")
        if schema is True or schema == {}:
            return {}
        if schema is False:
            return False
        if not isinstance(schema, dict):
            raise GrammarError(f"a schema must be an object or boolean, got {schema!r}")
        if "$ref" in schema:
            target = self.flatten(self.resolve(schema["$ref"]), depth + 1)
            rest = {k: v for k, v in schema.items() if k in CONSTRAINTS and k != "$ref"}
            if self.legacy_ref or not rest:
                return target
            return self.merge(target, self.flatten(rest, depth + 1))
        if "allOf" in schema:
            out: dict | bool = self.flatten(
                {k: v for k, v in schema.items() if k != "allOf"}, depth + 1
            )
            for part in schema["allOf"]:
                out = self.merge(out, self.flatten(part, depth + 1))
            return out
        return schema

    def merge(self, a: dict | bool, b: dict | bool) -> dict | bool:
        """Conjunction of two flattened schemas."""
        if a is False or b is False:
            return False
        a = {k: v for k, v in a.items() if k in CONSTRAINTS}
        b = {k: v for k, v in b.items() if k in CONSTRAINTS}
        out = {k: v for k, v in (a | b).items() if not (k in a and k in b)}
        object_keys = ("properties", "additionalProperties", "patternProperties")
        if any(k in a for k in object_keys) and any(k in b for k in object_keys):
            self._merge_objects(a, b, out)
        for k in a:
            if k not in b or k in object_keys:
                continue
            x, y = a[k], b[k]
            if x == y:
                out[k] = x
            elif k == "type":
                out[k] = [t for t in TYPES if t in self.types(a) and t in self.types(b)]
                if not out[k]:
                    return False
            elif k == "required":
                out[k] = [*x, *(r for r in y if r not in x)]
            elif k in ("minimum", "minLength", "minItems", "minProperties"):
                out[k] = max(x, y)
            elif k in ("maximum", "maxLength", "maxItems", "maxProperties"):
                out[k] = min(x, y)
            elif k in ("exclusiveMinimum", "exclusiveMaximum") and not isinstance(x, bool):
                out[k] = max(x, y) if k == "exclusiveMinimum" else min(x, y)
            elif k == "enum":
                out[k] = [v for v in x if any(_dumps(v) == _dumps(w) for w in y)]
                if not out[k]:
                    return False
            elif k == "const":
                return False
            elif k == "items" and isinstance(x, (dict, bool)) and isinstance(y, (dict, bool)):
                out[k] = {"allOf": [x, y]}
            elif k == "format":
                raise UnsupportedSchema("two different formats on one value")
            elif k in ("anyOf", "oneOf") and len(x) * len(y) <= 64:
                out[k] = [{"allOf": [p, q]} for p in x for q in y]
            else:
                raise UnsupportedSchema(f"cannot combine two different {k!r} constraints")
        return out

    @staticmethod
    def _merge_objects(a: dict, b: dict, out: dict) -> None:
        if "patternProperties" in a or "patternProperties" in b:
            raise UnsupportedSchema("cannot combine patternProperties across schemas")
        pa, pb = a.get("properties", {}), b.get("properties", {})
        xa, xb = a.get("additionalProperties", True), b.get("additionalProperties", True)

        def both(p: Any, q: Any) -> Any:
            if p is False or q is False:
                return False
            if p in (True, {}) or q in (True, {}) or p == q:
                return q if p in (True, {}) else p
            return {"allOf": [p, q]}

        out["properties"] = {n: both(pa.get(n, xa), pb.get(n, xb)) for n in [*pa, *pb]}
        out["additionalProperties"] = both(xa, xb)

    @staticmethod
    def types(schema: dict) -> tuple[str, ...]:
        """Allowed types; "number" implies "integer" is listed too."""
        declared = schema.get("type", TYPES)
        declared = (declared,) if isinstance(declared, str) else tuple(declared)
        if any(t not in TYPES for t in declared):
            raise GrammarError(f"unknown type in {declared!r}")
        return tuple(t for t in TYPES if t in declared or (t == "integer" and "number" in declared))

    def disjoint(self, a: Any, b: Any, depth: int = 0) -> bool:
        """Sound but incomplete proof that no value satisfies both schemas."""
        a, b = self.flatten(a), self.flatten(b)
        if a is False or b is False:
            return True
        common = set(self.types(a)) & set(self.types(b))
        if not common:
            return True
        values = []
        for s in (a, b):
            if "const" in s:
                values.append([s["const"]])
            elif "enum" in s:
                values.append(s["enum"])
        if len(values) == 2 and not any(x == y for x in values[0] for y in values[1]):
            return True
        if common != {"object"} or depth > 3:
            return False
        for s, t in ((a, b), (b, a)):
            for name in s.get("required", []):
                if not isinstance(name, str):
                    return False
                theirs = t.get("properties", {}).get(name)
                if theirs is None:
                    if t.get("additionalProperties") is False and "patternProperties" not in t:
                        return True
                elif self.disjoint(s.get("properties", {}).get(name, True), theirs, depth + 1):
                    return True
        return False

    # -- values --------------------------------------------------------------------------

    def value(self, schema: Any) -> Expr:
        """Expression for any value allowed by ``schema``; raises Unsatisfiable if none is."""
        pointer = schema.get("$ref") if isinstance(schema, dict) else None
        if isinstance(pointer, str) and (
            self.legacy_ref or not any(k in CONSTRAINTS for k in schema if k != "$ref")
        ):
            if pointer not in self.by_ref:
                self.by_ref[pointer] = self._value(self.flatten(schema))
            return self.by_ref[pointer]
        return self._value(self.flatten(schema))

    def _value(self, schema: dict | bool) -> Expr:
        if schema is False:
            raise Unsatisfiable("schema is false")
        schema = {k: v for k, v in schema.items() if k in CONSTRAINTS}
        if not schema and not self.closed:
            return ref("json")
        name = "v_" + hashlib.sha1(_dumps(schema).encode()).hexdigest()[:16]
        if name in self.building:
            return ref(name)  # a recursive schema: the rule is finished further up the stack
        if name not in self.rules:
            self.building.add(name)
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise UnsupportedSchema("schema nesting is too deep")
            try:
                self.rules[name] = self._body(schema)
            except Unsatisfiable:
                self.rules[name] = NEVER
                raise
            finally:
                self.building.discard(name)
                self.depth -= 1
        elif self.rules[name] == NEVER:
            raise Unsatisfiable("schema matches nothing")
        return ref(name)

    def _body(self, schema: dict) -> Expr:
        if "not" in schema:
            raise UnsupportedSchema("'not' is not supported")
        if "if" in schema and ("then" in schema or "else" in schema):
            raise UnsupportedSchema("'if' is not supported")
        for key in ("anyOf", "oneOf"):
            if key in schema:
                return self._choice(schema, key)
        if "const" in schema or "enum" in schema:
            return self._enum(schema)
        makers = {
            "null": lambda s: lit("null"),
            "boolean": lambda s: alt(lit("true"), lit("false")),
            "integer": self._integer,
            "number": self._number,
            "string": self._string,
            "array": self._array,
            "object": self._object,
        }
        types = self.types(schema)
        if "number" in types:
            types = tuple(t for t in types if t != "integer")
        return self._any(types, lambda t: makers[t](schema))

    @staticmethod
    def _any(options, build) -> Expr:
        parts = []
        for o in options:
            try:
                parts.append(build(o))
            except Unsatisfiable:
                continue
        if not parts:
            raise Unsatisfiable("no alternative can be satisfied")
        return alt(*parts)

    def _choice(self, schema: dict, key: str) -> Expr:
        rest = {k: v for k, v in schema.items() if k != key}
        branches = [self.merge(self.flatten(rest), self.flatten(b)) for b in schema[key]]
        branches = [b for b in branches if b is not False]
        if key == "oneOf":
            for i, a in enumerate(branches):
                for b in branches[i + 1 :]:
                    if self.disjoint(a, b):
                        continue
                    if not self.coerce_one_of:
                        raise UnsupportedSchema("oneOf branches are not provably exclusive")
                    self.note("oneOf treated as anyOf")
        return self._any(branches, self.value)

    def _enum(self, schema: dict) -> Expr:
        values = [schema["const"]] if "const" in schema else schema["enum"]
        rest = {k: v for k, v in schema.items() if k != "format"}
        check = self.validator.evolve(schema=rest)
        kept = [v for v in values if check.is_valid(v)]
        if not kept:
            raise Unsatisfiable("no enum value satisfies the other constraints")
        return alt(*(self._literal(v) for v in kept))

    def _literal(self, value: Any) -> Expr:
        if isinstance(value, dict) and value:
            members = [seq(lit(_dumps(k)), self.colon, self._literal(v)) for k, v in value.items()]
            return self._wrap("{", self._join(members), "}")
        if isinstance(value, list) and value:
            return self._wrap("[", self._join([self._literal(v) for v in value]), "]")
        return lit(_dumps(value))

    def _join(self, parts: list[Expr]) -> Expr:
        return seq(parts[0], *(seq(self.comma, p) for p in parts[1:]))

    @staticmethod
    def _bounds(schema: dict) -> tuple:
        """(low, low is exclusive, high, high is exclusive) for either draft's spelling."""
        lo, hi = schema.get("minimum"), schema.get("maximum")
        xlo, xhi = schema.get("exclusiveMinimum"), schema.get("exclusiveMaximum")
        lo_open, hi_open = xlo is True, xhi is True
        if xlo is not None and not isinstance(xlo, bool) and (lo is None or xlo >= lo):
            lo, lo_open = xlo, True
        if xhi is not None and not isinstance(xhi, bool) and (hi is None or xhi <= hi):
            hi, hi_open = xhi, True
        return lo, lo_open and lo is not None, hi, hi_open and hi is not None

    def _integer(self, schema: dict) -> Expr:
        if schema.get("multipleOf", 1) != 1:
            raise UnsupportedSchema("multipleOf is not supported")
        lo, lo_open, hi, hi_open = self._bounds(schema)
        if lo is not None:
            whole = int(lo // 1)
            lo = whole + 1 if lo != whole or lo_open else whole
        if hi is not None:
            whole = int(hi // 1)
            hi = whole - 1 if hi == whole and hi_open else whole
        out = _integer_range(lo, hi)
        if out == NEVER:
            raise Unsatisfiable("empty integer range")
        return out

    def _number(self, schema: dict) -> Expr:
        if "multipleOf" in schema:
            raise UnsupportedSchema("multipleOf is not supported")
        lo, lo_open, hi, hi_open = self._bounds(schema)
        if lo is None and hi is None:
            return ref("number")
        if any(b is not None and b != int(b) for b in (lo, hi)):
            raise UnsupportedSchema("non-integer bounds on a number")
        lo = None if lo is None else int(lo)
        hi = None if hi is None else int(hi)
        parts = []
        if hi is None or hi > 0 or (hi == 0 and not hi_open):
            start, start_open = (lo, lo_open) if lo is not None and lo >= 0 else (0, False)
            parts.append(_magnitude_range(start, start_open, hi, hi_open))
        if lo is None or lo < 0:
            start, start_open = (-hi, hi_open) if hi is not None and hi <= 0 else (0, True)
            stop = None if lo is None else -lo
            parts.append(seq(lit("-"), _magnitude_range(start, start_open, stop, lo_open)))
        out = alt(*(p for p in parts if p != NEVER))
        if out == NEVER:
            raise Unsatisfiable("empty number range")
        return out

    def _string(self, schema: dict) -> Expr:
        lo, hi = int(schema.get("minLength", 0)), schema.get("maxLength")
        pattern, fmt = schema.get("pattern"), schema.get("format")
        bounded = lo > 0 or hi is not None
        if pattern is not None:
            if bounded and (lo > 1 or hi is not None or re.search(pattern, "")):
                raise UnsupportedSchema("pattern combined with a length bound")
            if fmt in FORMATS:
                raise UnsupportedSchema("pattern combined with format")
            body = regex_to_expr(pattern)
        elif fmt in FORMATS:
            if bounded:
                raise UnsupportedSchema("format combined with a length bound")
            body = regex_to_expr(FORMATS[fmt])
        else:
            if fmt is not None:
                self.note(f"format {fmt!r} is treated as an annotation")
            if not bounded:
                return ref("string")
            if hi is not None and int(hi) > MAX_STRING:
                self.note(f"maxLength capped at {MAX_STRING}")
                hi = max(MAX_STRING, lo)
            body = rep(ANY_CHAR, lo, None if hi is None else int(hi))
        if body == NEVER:
            raise Unsatisfiable("no string matches")
        return seq(lit('"'), body, lit('"'))

    def _array(self, schema: dict) -> Expr:
        self._reject(schema, "array")
        if schema.get("uniqueItems"):
            raise UnsupportedSchema("uniqueItems is not supported")
        items = schema.get("items", True)
        prefix = schema.get("prefixItems", [])
        if isinstance(items, list):
            prefix, items = items, schema.get("additionalItems", True)
        lo, hi = int(schema.get("minItems", 0)), schema.get("maxItems")
        hi = None if hi is None else int(hi)
        parts: list[Expr] = []
        rest: Expr | None = None
        try:
            for p in prefix:
                parts.append(self.value(p))
            rest = self.value(items)
        except Unsatisfiable:
            hi = len(parts) if hi is None else min(hi, len(parts))
        if hi is not None:
            parts = parts[:hi]
            if hi < lo:
                raise Unsatisfiable("not enough array items are possible")
        n = len(parts)
        body = EPS
        if rest is not None and (hi is None or hi > n):
            room = None if hi is None else hi - n
            need = max(lo - n, 0)
            if n:
                body = rep(seq(self.comma, rest), need, room)
            else:
                more = None if room is None else room - 1
                body = seq(rest, rep(seq(self.comma, rest), max(need - 1, 0), more))
                body = body if need else opt(body)
        for i in range(n - 1, -1, -1):
            body = seq(*([self.comma] if i else []), parts[i], body)
            body = body if i < lo else opt(body)
        return self._wrap("[", body, "]")

    def _reject(self, schema: dict, kind: str) -> None:
        for key in UNSUPPORTED[kind]:
            if key in schema:
                raise UnsupportedSchema(f"{key!r} is not supported")

    def _object(self, schema: dict) -> Expr:
        self._reject(schema, "object")
        declared: dict[str, Any] = dict(schema.get("properties", {}))
        required = schema.get("required", [])
        required = [r for r in required if isinstance(r, str)] if isinstance(required, list) else []
        patterns: dict[str, Any] = schema.get("patternProperties", {})
        additional = schema.get("additionalProperties", not self.closed)
        if "additionalProperties" not in schema and self.closed:
            self.note("objects closed to undeclared properties")
            if not declared and not patterns:
                additional = True  # a free-form object would otherwise always be {}
        for pattern in patterns:
            try:
                clash = [n for n in {*declared, *required} if re.search(pattern, n)]
            except re.error:
                raise UnsupportedSchema(f"invalid pattern {pattern!r}") from None
            if clash:
                raise UnsupportedSchema("patternProperties overlaps a declared property")
        for name in required:
            if name not in declared:
                declared[name] = additional

        fields = []
        for name, sub in declared.items():
            try:
                member = seq(lit(_dumps(name)), self.colon, self.value(sub))
            except Unsatisfiable:
                if name in required:
                    raise
                continue
            fields.append((self._rule("p", member), name in required))
        extra = None
        if patterns:
            if len(patterns) > 1:
                raise UnsupportedSchema("more than one patternProperties entry")
            if additional is not False:
                self.note("undeclared properties must match patternProperties")
            (pattern, sub) = next(iter(patterns.items()))
            key = seq(lit('"'), regex_to_expr(pattern), lit('"'))
            extra = self._extra(key, sub)
        elif additional is not False:
            extra = self._extra(seq(lit('"'), self._key_except(list(declared))), additional)

        low, high = int(schema.get("minProperties", 0)), schema.get("maxProperties")
        if low > max(1, len(required)):
            raise UnsupportedSchema("minProperties above 1")
        if high is not None and (extra is not None or high < len(fields)):
            raise UnsupportedSchema("maxProperties is not supported here")
        if low and not fields and extra is None:
            raise Unsatisfiable("no property is possible")
        body = ("fields", self.comma, tuple(fields), extra, low > 0)
        return self._wrap("{", body, "}")

    def _extra(self, key: Expr, schema: Any) -> Expr | None:
        try:
            return self._rule("x", seq(key, self.colon, self.value(schema)))
        except Unsatisfiable:
            return None

    def _rule(self, prefix: str, expr: Expr) -> Expr:
        name = f"{prefix}_{hashlib.sha1(repr(expr).encode()).hexdigest()[:16]}"
        self.rules[name] = expr
        return ref(name)

    def _key_except(self, names: list[str]) -> Expr:
        """The rest of a property name (with closing quote) that is none of ``names``.

        Names use one canonical spelling here, so "\\u0061" cannot smuggle in a declared "a".
        """
        if not names:
            return ref("key_rest")
        children: dict[str, list[str]] = {}
        for n in names:
            if n:
                children.setdefault(n[0], []).append(n[1:])
        firsts = [ord(c) for c in children]
        parts = [] if "" in names else [lit('"')]
        other = chars(_without([(0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F)], firsts))
        parts.append(seq(other, ref("key_rest")))
        for lo, hi, rule in ((0x80, 0x10FFFF, "char_multibyte"), (0, 0x5C, "char_escaped")):
            special = [c for c in firsts if lo <= c <= hi and (c > 0x7F or c in (0x22, 0x5C) or c < 32)]
            whole = [(lo, hi)] if rule == "char_multibyte" else [(0, 31), (0x22, 0x22), (0x5C, 0x5C)]
            unit = json_chars(_without(whole, special)) if special else ref(rule)
            parts.append(seq(unit, ref("key_rest")))
        for c, tails in children.items():
            parts.append(seq(lit(_dumps(c)[1:-1]), self._rule("k", self._key_except(tails))))
        return alt(*parts)


def _without(ranges: list[tuple[int, int]], points: list[int]) -> list[tuple[int, int]]:
    from .ir import subtract_ranges

    return subtract_ranges(ranges, [(p, p) for p in points])


def schema_to_grammar(
    schema: Any,
    *,
    whitespace: str = "compact",
    closed_objects: bool = False,
    coerce_one_of: bool = False,
) -> Grammar:
    """Compile a JSON Schema (parsed, or as JSON text).

    whitespace: "compact" writes ", " and ": " like json.dumps; "flexible" allows any.
    closed_objects: treat a missing additionalProperties as false.
    coerce_one_of: accept oneOf as anyOf when exclusivity cannot be proven (not sound).
    """
    if isinstance(schema, str):
        schema = json.loads(schema)
    compiler = _Compiler(schema, whitespace, closed_objects, coerce_one_of)
    try:
        start = compiler.value(schema)
    except RecursionError:
        raise UnsupportedSchema("schema nesting is too deep") from None
    compiler.rules["root"] = start
    return Grammar(compiler.rules, "root", tuple(compiler.notes))
