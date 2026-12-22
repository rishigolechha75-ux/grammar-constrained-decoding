# gramask

Makes a language model produce JSON that fits a schema, by blocking every token that would
break it.

A model picks its next token from about 49,000 options. If you're expecting
`{"age": <integer>}` and it has just written `{"age": `, most of those options are wrong. gramask
works out exactly which ones are still allowed, and the rest are given zero probability before
the model chooses. It takes a JSON Schema or a grammar file.

[xgrammar](https://github.com/mlc-ai/xgrammar) and
[llguidance](https://github.com/guidance-ai/llguidance) already do this well, and they're what you
should use in production. I built this to understand how they work, then compared all three.

## Try it

```bash
uv venv --python 3.12 && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps

gramask check examples/person.json
gramask ebnf examples/list.gbnf "[1,-2,30]"
```

To generate text you also need a model:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-bench.txt
gramask generate examples/person.json "Describe a software engineer called Asha."
```

From Python:

```python
from gramask import Engine, Vocabulary

vocab = Vocabulary.from_tokenizer_json("tokenizer.json", eos_token="<|im_end|>")
matcher = Engine(vocab).compile_schema(
    {"type": "object", "properties": {"n": {"type": "integer"}}}).matcher()
mask = matcher.mask()            # which tokens are allowed now
matcher.accept_token(token_id)   # False if that token wasn't allowed
matcher.rollback(1)
```

## Why it's harder than it sounds

Tokens don't line up with the grammar. A single token can be `"},{"`, crossing several rules at
once, or half of a multi-byte character. So everything here works on bytes.

JSON also nests, which means tracking a stack, not just a position. Testing all 49,152 tokens
against that stack at every step would be far too slow. Instead the vocabulary is stored as a
tree of shared prefixes, and when a byte isn't allowed the whole branch under it is skipped.
Results are cached and reused wherever the same grammar state comes up again.

## How it compares

240 real schemas from JSONSchemaBench, using the SmolLM2-135M tokenizer on an Apple M5, one
thread. Timings cover the 184 schemas that all three could handle.

| | Schemas handled | Setup time (median) | Time per token (average) | Slowest token |
|---|---|---|---|---|
| gramask | 89.6% | 7.15 ms | 0.089 ms | 31.4 ms |
| xgrammar | 99.6% | 35.36 ms | 0.009 ms | 0.46 ms |
| llguidance | 89.6% | 0.52 ms | 0.014 ms | 0.83 ms |

So mine is about ten times slower per token than xgrammar, and llguidance is the best all round.
With a small model on a CPU it hardly matters, since masks took 0.4% of the generation time.

If gramask can't enforce part of a schema exactly, it refuses the schema. That accounts for most
of the ones it doesn't handle.

![coverage](reports/coverage.png)
![mask latency](reports/mask_latency_cdf.png)

I also ran a real model on 40 schemas, with a limit of 256 tokens:

| | Valid for the schema | Tokens per second |
|---|---|---|
| Model on its own | 0 of 40 | 71.5 |
| With gramask | 24 of 40 | 68.9 |

All 16 failures hit the token limit, usually because this very small model got stuck repeating
itself inside a string. Everything that finished was valid.

### Where the three disagree

On the same text, gramask and xgrammar allow the same tokens 56% of the time, and gramask and
llguidance 29%. Most of the llguidance gap is a deliberate choice on its side about how forced
text gets split into tokens. Some differences are bugs or shortcuts:

- xgrammar accepts a raw control character inside a length-limited string, which isn't valid JSON.
- xgrammar rejects `-0`, and llguidance rejects the DEL character. Both are valid JSON.
- gramask rejects days 29 to 31 in dates. That one is my shortcut.

I didn't get to the bottom of all of it. Three schemas cause most of the remaining xgrammar
difference, and xgrammar rejected 12 of 196 valid outputs for reasons I haven't worked out.

## Testing

86 tests. The important ones build random grammars and check each mask against a brute-force
version that tries every token. I also had it generate output at random for every schema it
handles: 196 runs finished and all 196 were valid.

```bash
pytest -q
python -m bench.schemabench --per-subset 40
python -m bench.generation --n 40
python -m bench.disagreements --per-subset 10
python -m bench.spot_checks
python -m bench.summarise
```

The benchmarks download
[JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench) (MIT) and
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache-2.0).
If macOS complains about `libomp`, run `brew install libomp`.

## Limits

- No `uniqueItems`, `multipleOf`, `not`, `if/then/else` or `contains`. `oneOf` only works when the
  options clearly can't overlap.
- Object fields always come out in the order the schema lists them.
- Strings with no maximum length can run on until the token limit.
- Tested with one tokenizer on one machine.

`gramask/engine.py` is where the masks are computed. [WALKTHROUGH.md](WALKTHROUGH.md) explains
the design.

MIT licensed.
