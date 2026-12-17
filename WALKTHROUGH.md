# Walkthrough

A guide to understanding this project well enough to explain and defend every part of it.

## 1. The problem

A language model picks one token at a time from a vocabulary of about 50k byte strings. When an application needs JSON that matches a schema (tool calls, structured extraction, API responses), sampling freely gives no guarantee: in our run, a 135M model produced 0 schema-valid outputs out of 40 without constraints.

Constrained decoding fixes this at the source. Before each sampling step, compute the set of tokens that keep the output a valid prefix of *some* string in the grammar, and set every other logit to minus infinity. If the grammar is right and the mask is exact, every finished output is valid by construction.

Three things make this hard:

- **Tokens do not line up with grammar symbols.** A token like `", "` spans the end of a string, a comma and a space; a token can end in the middle of a UTF-8 character. So the grammar works on bytes and each token is checked byte by byte.
- **JSON is not regular.** Nested objects and arrays need a stack, so a plain DFA is not enough: we need a pushdown automaton.
- **Speed.** Checking 49,152 tokens against the grammar at every step, in Python, is far too slow unless almost all of the work is shared or cached.

## 2. Architecture and data flow

```
schema/EBNF -> IR (bytes) -> per-rule DFAs (interned) -> engine (stacks + trie walk) -> mask
                                                    tokenizer.json -> byte trie --^
```

1. `jsonschema.py` / `ebnf.py` produce a `Grammar`: named rules, each an expression over bytes.
2. `automata.py` turns each rule into a DFA whose edges are byte classes or *calls* to other rules, then interns the states in a global `Arena`.
3. `vocab.py` builds a trie of all token byte strings in preorder, so a subtree is a contiguous range of node ids.
4. `engine.py` keeps the decoding state as a *configuration*: the set of possible stacks after the bytes so far. To get a mask it walks the trie; each trie edge is one byte step of the automaton; a dead state prunes the subtree.
5. `Matcher` wraps one generation: `mask()`, `accept_token()`, `rollback()`, `forced_bytes()`.
6. `generate.py` puts it in a decoding loop with a Hugging Face model.

## 3. File-by-file tour

**`gramask/ir.py`** - Expressions are tuples: `("cls", bitset)` one byte from a 256-bit set; `seq`, `alt`, `rep(lo, hi)`, `ref`; and `fields` for object members. The smart constructors (`seq`, `alt`, `rep`) simplify as they build (empty alternation = matches nothing). `chars()` converts code-point ranges into UTF-8 byte-class sequences by splitting each range into chunks whose encodings have the same length and leading bytes (the same idea as RE2 and Rust's `regex-syntax` UTF-8 sequences). The `fields` node exists because writing "optional members separated by commas" with plain alternation needs a number of states quadratic in the number of optional properties.

**`gramask/regex.py`** - Parses the ECMAScript subset used in JSON Schema `pattern`. Two subtleties: patterns describe the *decoded* string but we generate JSON *source*, so a `"` in the pattern must be emitted as `\"`; and patterns are unanchored by default, so a missing `^` or `$` adds `.*` on that side. Look-around and backreferences are not regular and raise.

**`gramask/jsonschema.py`** - The schema compiler. Key pieces:
- `flatten`/`merge`: resolve `$ref` and fold `allOf` into one schema (intersection of constraints).
- `_integer_range` / `_digits_between`: build a digit automaton for `lo <= n <= hi` without leading zeros, the standard "numeric range to regex" construction.
- `_object`: required and optional properties in declaration order, plus additional properties whose key must *not* spell a declared name (`_key_except` builds a trie-shaped complement).
- `disjoint`: a sound but incomplete proof that two `oneOf` branches cannot both match (different types, different consts, a required property with disjoint schemas). If it cannot prove exclusivity, the schema is refused.
- The design rule: never produce text the schema rejects; it is fine to accept less (fixed key order, compact separators).

**`gramask/automata.py`** - Thompson construction per rule, then subset construction. Call edges are kept as edges, so each rule stays a finite automaton and recursion lives in the engine's stack. `_analyse` removes unproductive edges (those that can never reach a final state) and rejects left recursion, which would make the stack grow without consuming input. `Arena._intern_rule` hash-conses states bottom-up over strongly connected components, so the same sub-automaton compiled twice gets the same ids. That is what lets caches be shared between grammars.

**`gramask/vocab.py`** - Reads `tokenizer.json`. Byte-level BPE tokenizers store bytes as printable characters (the GPT-2 byte-to-unicode table), so this inverts that table. The trie is built by sorting token byte strings; preorder numbering means `end[node]` marks the end of the subtree, so skipping a dead subtree is `node = end[node]`.

**`gramask/engine.py`** - The core.
- *Stacks* are interned linked lists `(state, parent)`; id 0 is the empty stack.
- `_close` follows calls and returns until every stack top can consume a byte (an epsilon-closure for the pushdown automaton). A tail-call trick drops frames whose return state can only return, so right recursion stays at constant depth.
- `_walk` (Numba) is the trie walk. It uses a dense table `row x byte -> row`. Missing edges are reported back to Python, computed, and the walk resumes, so the table fills in lazily.
- `_summary(state, nodes)`: the frame-local mask for one automaton state, plus the trie nodes where the rule *returns*. The parent frame continues the walk from those nodes. Because a summary does not depend on what is below it on the stack, it is cached and reused.
- `mask(config)` is cached per configuration, so repeated states (for example "inside a string") cost a dictionary lookup.

**`gramask/reference.py`** - Two slow, independent implementations used only as ground truth: a memoised recogniser that works directly on the IR (no automata), and a brute-force mask that tries every token. Tests compare the fast path against these.

**`gramask/generate.py`, `gramask/cli.py`** - A 40-line greedy decoding loop and the command line.

**`bench/`** - `adapters.py` wraps gramask, xgrammar and llguidance behind one interface; `schemabench.py` runs coverage, soundness, timing and mask comparison; `disagreements.py` and `spot_checks.py` explain differences; `generation.py` runs the model; `summarise.py` writes `reports/summary.json` and the charts.

## 4. Design decisions and trade-offs

| Decision | Alternative | Why this choice |
|---|---|---|
| Byte-level grammar | Character-level grammar with token decoding | Tokens split UTF-8 characters; bytes make the token check exact and simple. |
| DFA per rule + runtime stack (RTN) | Earley parser (llguidance), full PDA compiled ahead of time (xgrammar) | Simple to build and reason about; DFAs make byte steps cheap and cacheable. Cost: ambiguity becomes sets of stacks. |
| Trie walk with subtree pruning | Check every token independently | One shared prefix is stepped once; a dead prefix kills thousands of tokens at once. |
| Frame summaries | Walk the whole stack each time | A summary is independent of the stack below, so it is reused. The ablation shows it mostly cuts the worst case (94.06 ms -> 31.42 ms max). |
| Hash-consed states across grammars | Per-grammar ids | Lets a server reuse mask work across schemas (mean 0.0887 -> 0.0553 ms with a shared engine). |
| Refuse unsupported constraints | Approximate them (as xgrammar does for some `oneOf`) | Soundness: a constrained output should never be invalid. Cost: 89.6% coverage vs 99.6%. |
| Lazy mask computation | Precompute masks at compile time (xgrammar's adaptive token mask cache) | Compile is fast (7.15 ms p50 vs 35.36 ms) but cache misses during decoding are slow. |
| Numba for the hot loop | C++/Rust extension | Stays in one language and is easy to read; the price is 10-30x slower masks than the Rust/C++ libraries. |

## 5. How the evaluation works and how to read it

- **Soundness**: for each schema, a seeded random walk picks tokens from gramask's own masks (biased towards closing brackets after 60 steps so it ends). The finished text is validated by the independent `jsonschema` library. 196/196 valid means no counterexample was found. It is evidence, not a proof.
- **Exactness**: in the tests, masks along random walks are compared bit-for-bit with brute force. This checks that the fast path computes exactly what the automaton defines.
- **Coverage**: share of schemas each engine compiles. Higher is not automatically better: an engine can reach high coverage by relaxing constraints.
- **Speed**: compile time and per-token mask time on the 184 schemas all engines compiled, replaying the *same* token sequences. Look at p50 *and* p99/max: cached steps are fast for everyone; the tail is where designs differ.
- **Agreement**: where masks differ, `disagreements.py` buckets the differing tokens and `spot_checks.py` reduces each cause to one input, judged by `json.loads` + `jsonschema`. The xgrammar control-character case is a real validity bug in that configuration; the date/time cases are gramask being too strict.
- **End to end**: the generation run shows the practical effect. Constraints turn 0/40 valid into 24/40, and every finished output is valid; the remaining 16 hit the token limit.

## 6. Likely interview questions

1. **Why can't you just validate the output afterwards and retry?** Retries cost full generations and can fail repeatedly; a small model almost never produced valid JSON here (0/40). Masking guarantees validity of every finished output in one pass.
2. **How do you handle a token like `", "` that spans several grammar symbols?** The grammar is over bytes; a token is accepted if stepping the automaton through all its bytes never hits a dead state.
3. **Why a pushdown automaton and not a regex/DFA?** JSON nests arbitrarily deep, which is not regular. Each rule is a DFA, and calls between rules use a stack.
4. **What is a configuration and why is it a set of stacks?** The grammar may be ambiguous (several parses of the same prefix), so we track every stack still alive. Configurations are interned so equal states share an id and a cached mask.
5. **How is the mask computed quickly?** Depth-first walk over a byte trie of the vocabulary, pruning dead subtrees, with the transition table filled lazily and the walk in Numba. Masks are cached per configuration and per frame summary.
6. **What is a frame summary?** For one automaton state and a set of trie nodes: which tokens it can consume without returning, and where in the trie its rule returns. It does not depend on the rest of the stack, so it is reusable.
7. **How do you know the masks are correct?** Property-based tests compare them with brute force on random grammars and walks, and the automaton with an independent recogniser. On real schemas, 196/196 sampled outputs validate.
8. **What does left recursion break and how is it detected?** A rule that calls itself before consuming input would push frames forever. Compute which rules can be called at the left edge (through nullable rules) and look for cycles with Tarjan's SCC.
9. **Why did you refuse schemas that xgrammar accepts?** To keep the guarantee that output always satisfies the schema; for example non-exclusive `oneOf` cannot be expressed exactly in a context-free grammar in general.
10. **How do integer ranges become a grammar?** Split `[lo, hi]` by digit count, then build digit-by-digit alternatives with shared tails, the standard numeric-range-to-regex construction.
11. **What happens with a token that ends halfway through a UTF-8 character?** It is fine: the automaton is in an intermediate state waiting for continuation bytes, and the next token must supply them.
12. **Why is gramask slower than xgrammar per token, and what would you change?** xgrammar precomputes which tokens are context-independent per state at compile time, and is C++. I would precompute summaries for common states (strings, numbers) at compile time and move the walk to Rust.
13. **What does rollback cost and why does it matter?** The matcher state is one integer, so rollback is a list pop. Speculative decoding drafts several tokens and must undo the rejected ones.
14. **Why does constrained generation still fail 16/40 times?** The model never closed a free-text string before 256 tokens. The grammar allows ending but does not force it; fixes are `maxLength`, a larger budget, or biasing towards closing.
15. **What is a non-canonical tokenization and why does llguidance forbid it?** Forced text like `{"` could be emitted as `{` then `"`, a token sequence the model rarely saw in training. llguidance only allows the canonical one to keep the model in-distribution; gramask allows both.

## 7. Concepts to study further

- XGrammar paper (Dong et al., 2024), pushdown automata and the adaptive token mask cache: https://arxiv.org/abs/2411.15100
- llguidance design notes (Earley parsing with a lexer, token-level masks): https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md
- Outlines paper, "Efficient Guided Generation for Large Language Models" (Willard and Louf, 2023): https://arxiv.org/abs/2307.09702
- JSONSchemaBench paper (Geng et al., 2025): https://arxiv.org/abs/2501.10868
- Russ Cox, "Regular Expression Matching Can Be Simple And Fast" (Thompson NFA): https://swtch.com/~rsc/regexp/regexp1.html
- Recursive transition networks and pushdown automata: Sipser, *Introduction to the Theory of Computation*, chapter 2.
- Tarjan's SCC algorithm: https://en.wikipedia.org/wiki/Tarjan%27s_strongly_connected_components_algorithm
- Hash-consing: https://en.wikipedia.org/wiki/Hash_consing
- JSON grammar, RFC 8259: https://www.rfc-editor.org/rfc/rfc8259
- Byte-level BPE (GPT-2 byte-to-unicode table): https://github.com/openai/gpt-2/blob/master/src/encoder.py
- Hypothesis property-based testing: https://hypothesis.readthedocs.io/
