"""Small reproducible cases behind the disagreement buckets. Writes reports/spot_checks.json.

Each case feeds a byte string through every engine and records whether the engine accepts it
as a complete value, next to what ``json.loads`` + ``jsonschema`` say about it.
"""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from bench.adapters import GramaskAdapter, LLGuidanceAdapter, XGrammarAdapter, load_tokenizer

CASES = [
    ("raw control byte in a length-bounded string",
     {"type": "string", "minLength": 1, "maxLength": 5}, b'"a\x01b"'),
    ("raw control byte in a plain string", {"type": "string"}, b'"a\x01b"'),
    ("day 31 in a date", {"type": "string", "format": "date"}, b'"2024-01-31"'),
    ("leap second in date-time", {"type": "string", "format": "date-time"},
     b'"2016-12-31T23:59:60Z"'),
    ("negative zero integer", {"type": "integer"}, b"-0"),
    ("lone surrogate escape", {"type": "string"}, b'"\\udc00"'),
    ("DEL character in a string", {"type": "string"}, b'"a\x7fb"'),
]


def truth(schema, data: bytes):
    try:
        value = json.loads(data)
    except ValueError:
        return "invalid JSON"
    return "valid" if Draft202012Validator(schema).is_valid(value) else "fails schema"


def accepts(adapter, gm, schema, data: bytes) -> bool:
    m = adapter.compile(json.dumps(schema))
    tokens = gm.vocab.greedy_tokenize(data)
    for t in tokens:
        if not adapter.mask(m)[t] or not adapter.accept(m, t):
            return False
    return bool(adapter.mask(m)[gm.vocab.eos_id])


def main() -> None:
    hf = load_tokenizer()
    gm = GramaskAdapter(hf)
    engines = [gm, XGrammarAdapter(hf), LLGuidanceAdapter(hf)]
    rows = []
    for label, schema, data in CASES:
        row = {"case": label, "schema": schema, "text": data.decode("utf-8", "replace"),
               "python_json_and_jsonschema": truth(schema, data)}
        for e in engines:
            row[e.name] = accepts(e, gm, schema, data)
        rows.append(row)
        print(row)
    Path("reports/spot_checks.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
