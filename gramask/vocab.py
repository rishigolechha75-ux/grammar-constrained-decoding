"""Tokenizer vocabulary as byte strings, laid out as a flat preorder trie."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def _gpt2_char_to_byte() -> dict[str, int]:
    """Inverse of the printable-character mapping used by byte-level BPE tokenizers."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in printable}
    extra = 0
    for b in range(256):
        if b not in printable:
            table[chr(256 + extra)] = b
            extra += 1
    return table


class Vocabulary:
    """Token byte strings plus the trie arrays the mask kernel walks.

    Nodes are numbered in preorder, so a subtree is the contiguous range
    ``node .. end[node]`` and a depth-first walk is a single forward scan.
    Tokens whose bytes are ``None`` (special tokens) are never allowed by a grammar.
    """

    def __init__(self, tokens: Sequence[bytes | None], eos_id: int):
        self.tokens = list(tokens)
        self.eos_id = eos_id
        self.size = len(self.tokens)
        self.words = (self.size + 31) // 32
        usable = sorted((t, i) for i, t in enumerate(self.tokens) if t and i != eos_id)
        self.token_id = {t: i for t, i in reversed(usable)}

        node_byte, depth, first_token = [0], [0], [-1]
        next_token = np.full(self.size, -1, dtype=np.int32)
        path = [0]
        previous = b""
        for data, tid in usable:
            common = 0
            for a, b in zip(previous, data, strict=False):
                if a != b:
                    break
                common += 1
            del path[common + 1 :]
            for b in data[common:]:
                path.append(len(node_byte))
                node_byte.append(b)
                depth.append(len(path) - 1)
                first_token.append(-1)
            node = path[-1]
            next_token[tid] = first_token[node]
            first_token[node] = tid
            previous = data
        n = len(node_byte)
        end = np.full(n, n, dtype=np.int32)
        open_nodes: list[int] = []
        for i, d in enumerate(depth):
            while len(open_nodes) > d:
                end[open_nodes.pop()] = i
            open_nodes.append(i)
        self.node_byte = np.array(node_byte, dtype=np.uint8)
        self.depth = np.array(depth, dtype=np.int32)
        self.end = end
        self.first_token = np.array(first_token, dtype=np.int32)
        self.next_token = next_token
        self.max_depth = int(self.depth.max())

    @property
    def node_count(self) -> int:
        return len(self.node_byte)

    @classmethod
    def from_tokenizer_json(cls, path: str | Path, eos_token: str) -> Vocabulary:
        """Load a Hugging Face ``tokenizer.json`` (byte-level BPE or byte-fallback style)."""
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab: dict[str, int] = dict(spec["model"]["vocab"])
        added = {t["content"]: t["id"] for t in spec.get("added_tokens", [])}
        size = max([*vocab.values(), *added.values()]) + 1
        byte_level = "ByteLevel" in json.dumps([spec.get("decoder"), spec.get("pre_tokenizer")])
        table = _gpt2_char_to_byte()
        tokens: list[bytes | None] = [None] * size
        for text, tid in vocab.items():
            if text in added:
                continue
            if byte_level:
                if all(c in table for c in text):
                    tokens[tid] = bytes(table[c] for c in text)
            elif m := re.fullmatch(r"<0x([0-9A-F]{2})>", text):
                tokens[tid] = bytes([int(m.group(1), 16)])
            else:
                tokens[tid] = text.replace("▁", " ").encode()
        eos = added.get(eos_token, vocab.get(eos_token))
        if eos is None:
            raise ValueError(f"eos token {eos_token!r} is not in the vocabulary")
        return cls(tokens, eos)

    def ids(self, mask: np.ndarray) -> np.ndarray:
        """Token ids whose bit is set in a packed mask."""
        return np.flatnonzero(self.unpack(mask))

    def unpack(self, mask: np.ndarray) -> np.ndarray:
        """Packed uint32 mask to a boolean array of length ``size``."""
        bits = np.unpackbits(mask.view(np.uint8), bitorder="little", count=self.size)
        return bits.astype(bool)

    def greedy_tokenize(self, data: bytes) -> list[int] | None:
        """Longest-match tokenization; None if some byte has no token."""
        out, i = [], 0
        while i < len(data):
            for j in range(min(len(data), i + self.max_depth), i, -1):
                tid = self.token_id.get(data[i:j])
                if tid is not None:
                    out.append(tid)
                    i = j
                    break
            else:
                return None
        return out
