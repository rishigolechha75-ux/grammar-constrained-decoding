"""Uniform wrappers around gramask and the two reference libraries (xgrammar, llguidance).

Every adapter compiles a JSON Schema with the same output conventions (no free whitespace,
", " between items and ": " after keys, like ``json.dumps``) and exposes:

    compile(schema_text) -> matcher state      (raises on unsupported / failed schemas)
    mask(state) -> bool array of length vocab_size
    accept(state, token_id) -> bool
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np

from gramask import Engine, GrammarError, Vocabulary

HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
EOS = "<|im_end|>"


def snapshot(repo: str, kind: str = "models", need: str = "tokenizer.json") -> Path:
    """Local snapshot folder of a Hugging Face repo holding ``need``, downloading if needed.

    For models only tokenizer and config files are fetched unless ``need`` asks for weights.
    """
    pattern = HF_HOME / "hub" / f"{kind}--{repo.replace('/', '--')}" / "snapshots" / "*"
    found = [Path(p) for p in glob.glob(str(pattern)) if (Path(p) / need).exists()]
    if found:
        return found[0]
    from huggingface_hub import snapshot_download

    allow = None
    if kind == "models" and not need.endswith(".safetensors"):
        allow = ["*.json", "*.txt", "*.model"]
    return Path(snapshot_download(repo, repo_type=kind[:-1], allow_patterns=allow))


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(snapshot(MODEL)))


def unpack_int32(words: np.ndarray, size: int) -> np.ndarray:
    return np.unpackbits(words.view(np.uint8), bitorder="little", count=size).astype(bool)


class GramaskAdapter:
    name = "gramask"

    def __init__(self, hf_tokenizer, use_summaries: bool = True, shared: bool = False):
        path = snapshot(MODEL) / "tokenizer.json"
        self.vocab = Vocabulary.from_tokenizer_json(path, EOS)
        self.size = len(hf_tokenizer)
        self.use_summaries = use_summaries
        self.shared = shared
        self.engine = Engine(self.vocab, use_summaries=use_summaries)
        if use_summaries is False:
            self.name = "gramask-no-summaries"
        if shared:
            self.name = "gramask-shared-cache"

    def compile(self, schema_text: str):
        if not self.shared:
            self.engine = Engine(self.vocab, use_summaries=self.use_summaries)
        try:
            return self.engine.compile_schema(schema_text).matcher()
        except GrammarError as exc:
            raise RuntimeError(f"{type(exc).__name__}: {exc}") from None

    def mask(self, m) -> np.ndarray:
        out = np.zeros(self.size, dtype=bool)
        out[: self.vocab.size] = self.vocab.unpack(m.mask())
        return out

    def accept(self, m, token: int) -> bool:
        return m.accept_token(token)


class XGrammarAdapter:
    name = "xgrammar"

    def __init__(self, hf_tokenizer):
        import xgrammar as xgr

        self.xgr = xgr
        eos = hf_tokenizer.convert_tokens_to_ids(EOS)
        self.size = len(hf_tokenizer)
        info = xgr.TokenizerInfo.from_huggingface(
            hf_tokenizer, vocab_size=self.size, stop_token_ids=[eos]
        )
        self.compiler = xgr.GrammarCompiler(info, cache_enabled=False)
        self.bitmask = xgr.allocate_token_bitmask(1, self.size)

    def compile(self, schema_text: str):
        compiled = self.compiler.compile_json_schema(
            schema_text, any_whitespace=False, separators=(", ", ": "), strict_mode=False
        )
        return self.xgr.GrammarMatcher(compiled)

    def mask(self, m) -> np.ndarray:
        m.fill_next_token_bitmask(self.bitmask)
        return unpack_int32(self.bitmask[0].numpy(), self.size)

    def accept(self, m, token: int) -> bool:
        return m.accept_token(token)


class LLGuidanceAdapter:
    name = "llguidance"

    def __init__(self, hf_tokenizer):
        import llguidance
        import llguidance.hf
        import llguidance.numpy

        self.ll = llguidance
        self.fill = llguidance.numpy.fill_next_token_bitmask
        self.size = len(hf_tokenizer)
        self.tokenizer = llguidance.hf.from_tokenizer(hf_tokenizer, n_vocab=self.size)
        self.bitmask = llguidance.numpy.allocate_token_bitmask(1, self.tokenizer.vocab_size)

    def compile(self, schema_text: str):
        grammar = self.ll.LLMatcher.grammar_from_json_schema(
            schema_text,
            defaults={"whitespace_flexible": False, "item_separator": ", ", "key_separator": ": "},
        )
        m = self.ll.LLMatcher(self.tokenizer, grammar, log_level=0)
        if m.is_error():
            raise RuntimeError(m.get_error())
        return m

    def mask(self, m) -> np.ndarray:
        self.fill(m, self.bitmask, 0)
        return unpack_int32(self.bitmask[0], self.size)

    def accept(self, m, token: int) -> bool:
        return m.consume_token(token) and not m.is_error()


def load_schemas(subsets: list[str], per_subset: int) -> list[tuple[str, str, str]]:
    """(subset, unique_id, schema text) from the JSONSchemaBench test split, in file order."""
    import pandas as pd

    root = snapshot("epfl-dlab/JSONSchemaBench", "datasets", need="README.md")
    out = []
    for name in subsets:
        df = pd.read_parquet(root / name / "test-00000-of-00001.parquet")
        for row in df.head(per_subset).itertuples():
            json.loads(row.json_schema)  # every row is valid JSON
            out.append((name, row.unique_id, row.json_schema))
    return out
