# gramask

Grammar-constrained decoding from scratch: given a JSON Schema or an EBNF grammar and a tokenizer, compute at every decoding step the exact set of tokens that keep the output inside the grammar. The engine is a pushdown automaton run over a byte-level trie of the vocabulary, with a Numba kernel for the trie walk and caches keyed on interned automaton states.

It is compared against two production libraries, [xgrammar](https://github.com/mlc-ai/xgrammar) and [llguidance](https://github.com/guidance-ai/llguidance), on 240 real-world schemas from JSONSchemaBench. Every mask it produces is checked against brute force in the tests.

## Key results

All numbers are from `reports/summary.json`, produced by the scripts in `bench/`. Setup: SmolLM2-135M-Instruct tokenizer (49,152 tokens), first 40 test-split schemas from each of 6 JSONSchemaBench subsets (240 schemas), Apple M5 laptop CPU, single thread.

**Soundness.** For each schema gramask compiled, a seeded random walk sampled one token sequence from gramask's own masks. All **196 of 196** finished walks parse as JSON and validate with the `jsonschema` library (19 more walks did not finish within 600 tokens).

**Schema coverage** (share of schemas the engine compiles):

| Subset | gramask | xgrammar | llguidance |
|---|---|---|---|
| Glaiveai2K | 92.5% | 100.0% | 92.5% |
| Github_easy | 87.5% | 100.0% | 95.0% |
| Github_medium | 82.5% | 97.5% | 80.0% |
| Github_hard | 87.5% | 100.0% | 75.0% |
| Kubernetes | 100.0% | 100.0% | 97.5% |
| Snowplow | 87.5% | 100.0% | 97.5% |
| **All 240** | **89.6%** | **99.6%** | **89.6%** |

gramask refuses a schema rather than approximate it: 22 refusals are `UnsupportedSchema` (for example `uniqueItems`, `multipleOf`, non-integer number bounds, `oneOf` branches it cannot prove exclusive) and 3 are `GrammarTooLarge`. xgrammar has the highest coverage partly because it relaxes some constraints. It warns, for example, that it treats non-exclusive `oneOf` as `anyOf`.

**Speed**, on the 184 schemas all three engines compiled (13,610 replayed tokens):

| Engine | compile p50 | compile p90 | mask p50 | mask p99 | mask mean | mask max |
|---|---|---|---|---|---|---|
| gramask | 7.15 ms | 187.30 ms | 0.0146 ms | 1.0234 ms | 0.0887 ms | 31.42 ms |
| xgrammar | 35.36 ms | 294.09 ms | 0.0072 ms | 0.0331 ms | 0.0088 ms | 0.46 ms |
| llguidance | 0.52 ms | 1.53 ms | 0.0096 ms | 0.0735 ms | 0.0136 ms | 0.83 ms |

gramask compiles faster than xgrammar but is about 10x slower per mask on average. It is about 30x slower at p99, where a mask needs a fresh trie walk instead of a cache hit. llguidance, a lazy Earley-style parser in Rust, is the best overall. Mask time is still small for a CPU model: in the generation run below, masks were 0.40% of decoding time.

Ablations (same schemas): turning off frame summaries leaves the mean almost unchanged (0.0997 ms vs 0.0887 ms) but raises the worst mask from 31.42 ms to 94.06 ms. Sharing one engine and its caches across all schemas lowers the mean to 0.0553 ms. Both variants produce masks identical to the default on all 16,071 steps.

![coverage](reports/coverage.png)
![mask latency](reports/mask_latency_cdf.png)

**Agreement with the other libraries.** On the same token sequences, xgrammar's mask equals gramask's on 56.25% of steps and llguidance's on 28.97%. `bench/disagreements.py` (10 schemas per subset) and `bench/spot_checks.py` explain the differences:

| Cause | Who differs | Spot check |
|---|---|---|
| Special tokens such as `<\|im_start\|>` allowed inside strings | xgrammar allows them | - |
| Only the canonical tokenization of forced text (`{"` but not `{` then `"`) | llguidance forbids the split; this is most of its gap | - |
| Raw control byte in a length-bounded string, `"a\x01b"` | xgrammar **accepts it; it is invalid JSON** | `reports/spot_checks.json` |
| Day 29-31 in `format: date`, leap second `:60` | gramask rejects them (conservative date regex) | valid per `jsonschema`, accepted by both libraries |
| Lone surrogate escape `"\udc00"` | xgrammar accepts it, gramask and llguidance reject it | - |
| DEL (0x7F) inside strings | llguidance rejects it | valid JSON |
| `-0` as an integer | xgrammar rejects it | valid JSON |

xgrammar's largest bucket ("other-extra", 344,595 token-steps) comes 96% from three Github_medium schemas and was not fully diagnosed. xgrammar also rejected 12 of the 196 schema-valid sequences, also not diagnosed.

**End to end** (`bench/generation.py`): SmolLM2-135M-Instruct, greedy decoding, the first 40 Glaiveai2K schemas gramask compiles, at most 256 new tokens.

| | parses as JSON | schema-valid | hit 256-token limit | tokens/s |
|---|---|---|---|---|
| unconstrained | 6 / 40 | 0 / 40 | 4 | 71.49 |
| gramask-constrained | 24 / 40 | 24 / 40 | 16 | 68.85 |

Every constrained output that finished is valid. The 16 failures are outputs cut off at the token limit, typically a 135M model looping inside a free-text string. Constraints guarantee validity only if generation is allowed to end.

## How it works

```mermaid
flowchart LR
    S[JSON Schema] --> C[jsonschema.py<br/>schema to grammar IR]
    E[EBNF / GBNF] --> P[ebnf.py]
    R[regex in pattern] --> X[regex.py]
    X --> C
    C --> IR[byte-level IR<br/>cls / seq / alt / rep / ref / fields]
    P --> IR
    IR --> A[automata.py<br/>per-rule DFA, hash-consed arena]
    T[tokenizer.json] --> V[vocab.py<br/>preorder byte trie]
    A --> EN[engine.py<br/>stack sets, configurations, masks]
    V --> EN
    EN --> M[Matcher<br/>mask / accept / rollback / forced bytes]
    M --> G[generate.py<br/>logits -inf outside mask]
```

1. **Grammar IR over bytes.** Tokens are byte strings that can end in the middle of a UTF-8 character, so the grammar is expressed over bytes. A code-point range becomes a small set of byte-class sequences (`ir.chars`).
2. **Schema compiler.** Translates JSON Schema into rules: integer and number ranges become digit automata, `pattern` regexes are translated with JSON escaping, `$ref`/`allOf` are flattened and merged, and recursive schemas become recursive rules. A constraint that cannot be enforced exactly raises `UnsupportedSchema`, so the output never violates the schema.
3. **Automata.** Each rule becomes a DFA whose edges are byte classes or calls to other rules (a recursive transition network). States are interned globally, so identical sub-automata from different grammars share one id. Unproductive edges are pruned, and left recursion is detected with Tarjan's SCC algorithm.
4. **Engine.** A configuration is a set of stacks of automaton states. A token's mask is found by walking the vocabulary trie depth-first: each trie edge is one byte step, and a dead state prunes the whole subtree. The walk is split at frame boundaries. A summary answers, for one automaton state, which tokens it consumes and at which trie nodes its rule returns. It does not depend on the rest of the stack, so it is cached and reused across stacks and grammars.
5. **Matcher.** The state is one integer, so rollback (for speculative decoding) is free. `forced_bytes()` returns text the grammar leaves no choice about.

## Setup

```bash
uv venv --python 3.12 && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
```

For benchmarks and generation:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-bench.txt
```

On macOS, if a library complains about `libomp`, run `brew install libomp`.

## Usage

```bash
gramask check examples/person.json
gramask ebnf examples/list.gbnf "[1,-2,30]"
gramask generate examples/person.json "Describe a software engineer called Asha."
```

```python
from gramask import Engine, Vocabulary

vocab = Vocabulary.from_tokenizer_json("tokenizer.json", eos_token="<|im_end|>")
engine = Engine(vocab)
matcher = engine.compile_schema({"type": "object", "properties": {"n": {"type": "integer"}}}).matcher()
mask = matcher.mask()          # packed uint32 bitmask over the vocabulary
matcher.accept_token(token_id) # advance; returns False (state unchanged) if not allowed
matcher.rollback(1)
```

## Reproduce

```bash
pytest -q                                      # 86 tests
python -m bench.schemabench --per-subset 40
python -m bench.generation --n 40
python -m bench.disagreements --per-subset 10
python -m bench.spot_checks
python -m bench.summarise                      # writes reports/summary.json and charts
```

Downloads at run time (not committed): [JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench) (MIT) and [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache-2.0). The full benchmark has about 1,000 schemas per large subset; pass a larger `--per-subset` to run more.

## Tests

- `test_regex_ir.py`: UTF-8 range encoding and the regex translator checked against Python's `re` (property-based with Hypothesis).
- `test_engine.py`: random grammars checked against an independent memoised recogniser, and masks along random walks compared with brute force (trying every token), with and without summaries. Also left recursion, deep nesting (3,000 levels), rollback, forced bytes and cache sharing.
- `test_jsonschema.py`: random constrained walks over 12 schemas always validate; canonical `json.dumps` output is accepted; invalid texts are rejected; integer and number ranges are exact against `jsonschema`; unsupported constraints raise.
- `test_cli.py`: the CLI commands.

## Project structure

```
gramask/
  ir.py          byte-level grammar expressions, UTF-8 range splitting
  regex.py       ECMAScript regex subset -> IR (JSON-escaped)
  jsonschema.py  JSON Schema -> grammar
  ebnf.py        GBNF-style grammar parser
  automata.py    per-rule DFAs, productivity and left-recursion analysis, interned arena
  vocab.py       tokenizer.json -> byte strings and a preorder trie
  engine.py      stacks, configurations, Numba trie walk, cached masks, Matcher
  reference.py   independent recogniser and brute-force mask (ground truth for tests)
  generate.py    greedy decoding loop with masking
  cli.py         command line
bench/           adapters for xgrammar/llguidance, benchmarks, summariser
reports/         benchmark outputs and charts
tests/
```

## Limitations

- Pure Python plus Numba: masks that miss the cache are 10-30x slower than xgrammar or llguidance.
- Coverage is 89.6%. Not supported: `uniqueItems`, `multipleOf`, `not`, `if/then/else`, `contains`, non-integer number bounds, `minProperties` above 1, patterns combined with length bounds, and `oneOf` without provably exclusive branches (unless `coerce_one_of=True`, which is not sound).
- Object members are produced in declaration order and output is compact (`", "`, `": "`) unless `whitespace="flexible"`, so the grammar accepts less than the schema allows (always a subset).
- `format: date` allows days up to 28 only and `date-time` has no leap second: always valid, but some valid dates cannot be produced.
- Strings without `maxLength` are unbounded, so a weak model can run to the token limit (16 of 40 generation cases).
- Results use one tokenizer and one machine; timings vary with hardware.

## License

MIT
