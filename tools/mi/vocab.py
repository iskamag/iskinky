#!/usr/bin/env python3
"""Inkling tokenizer/vocab lookup without heavy dependencies.

Reads token strings straight out of GGUF metadata (`tokenizer.ggml.tokens`, merges,
special-token ids) or from a HuggingFace `tokenizer.json`, so logit biases, probe token
ids and reported strings can be mapped on either backend.

The byte-level BPE mapping is GPT-2/llama.cpp style: a token string carries unicode
stand-ins for raw bytes (`'Ġ'` = 0x20), so `decode` maps back to bytes before UTF-8.

CLI:
  python3 -m tools.mi.vocab --gguf M id:1234 "hello world"
  python3 -m tools.mi.vocab --gguf M --ids "hello"      # token ids for a string
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

try:
    from tools.mi.probe_io import GgufFile
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.mi.probe_io import GgufFile


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


class Vocab:
    """Token strings, ids, merges and special-token ids for one model."""

    def __init__(self, tokens: Sequence[str], *, merges: Sequence[str] | None = None,
                 token_types: Sequence[int] | None = None, special: dict[str, int] | None = None,
                 source: str = ""):
        self.tokens = list(tokens)
        self.merges = list(merges) if merges else None
        self.token_types = list(token_types) if token_types else None
        self.special = dict(special or {})
        self.source = source
        self._id = {tok: i for i, tok in enumerate(self.tokens)}
        self._ranks = None

    # ------------------------------------------------------------ loading
    @classmethod
    def from_gguf(cls, path: str | Path) -> "Vocab":
        with GgufFile(path) as g:
            toks = g.kv.get("tokenizer.ggml.tokens")
            if not isinstance(toks, list):
                raise ValueError(f"{path}: no tokenizer.ggml.tokens metadata")
            merges = g.kv.get("tokenizer.ggml.merges")
            types = g.kv.get("tokenizer.ggml.token_type")
            special = {}
            for k, val in g.kv.items():
                if k.startswith("tokenizer.ggml.") and k.endswith("_token_id") and isinstance(val, int):
                    special[k[len("tokenizer.ggml."):-len("_token_id")]] = int(val)
        return cls(toks, merges=merges, token_types=types, special=special, source=str(path))

    @classmethod
    def from_tokenizer_json(cls, path: str | Path) -> "Vocab":
        doc = json.loads(Path(path).read_text())
        model = doc.get("model", doc)
        vocab = model.get("vocab")
        if isinstance(vocab, dict):
            tokens = [None] * len(vocab)
            for tok, idx in vocab.items():
                tokens[idx] = tok
            if any(t is None for t in tokens):
                raise ValueError(f"{path}: non-contiguous vocab ids")
        elif isinstance(vocab, list):
            tokens = list(vocab)
        else:
            raise ValueError(f"{path}: no model.vocab")
        raw_merges = model.get("merges") or []
        merges = [" ".join(m) if isinstance(m, (list, tuple)) else str(m) for m in raw_merges]
        special = {}
        for added in doc.get("added_tokens", []):
            if added.get("special") and "content" in added:
                special[added["content"].strip("<|>").lower()] = int(added["id"])
        return cls(tokens, merges=merges or None, special=special, source=str(path))

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        p = Path(path)
        if p.suffix == ".json":
            return cls.from_tokenizer_json(p)
        return cls.from_gguf(p)

    # ------------------------------------------------------------ lookup
    def __len__(self) -> int:
        return len(self.tokens)

    def __iter__(self):
        return iter(self.tokens)

    def token(self, idx: int) -> str:
        return self.tokens[int(idx)]

    def id(self, token: str, default: int | None = None) -> int | None:
        return self._id.get(token, default)

    def ids(self, tokens: Iterable[str], *, strict: bool = True) -> list[int]:
        out = []
        for tok in tokens:
            idx = self._id.get(tok)
            if idx is None:
                if strict:
                    raise KeyError(f"unknown token {tok!r}")
                continue
            out.append(idx)
        return out

    def ids_for_text(self, text: str, *, strict: bool = True) -> list[int]:
        """Greedy longest-match ids for inspection when no merges are available.

        This is not a tokenizer: it picks the longest vocab entry that tiles the text
        instead of applying merges. Use `encode()` for reproducible tokenization.
        """
        out, i = [], 0
        while i < len(text):
            match = None
            for end in range(len(text), i, -1):
                cand = self._encoded_form(text[i:end])
                if cand in self._id:
                    match = (cand, end)
                    break
            if match is None:
                if strict:
                    raise KeyError(f"no vocab token at {text[i:i + 16]!r}")
                i += 1
                continue
            out.append(self._id[match[0]])
            i = match[1]
        return out

    @staticmethod
    def _encoded_form(text: str) -> str:
        return "".join(_B2U[b] for b in text.encode("utf-8"))

    # ------------------------------------------------------------ decode
    def decode_token(self, token: int | str) -> str:
        if isinstance(token, int):
            token = self.tokens[token]
        try:
            return bytes(_U2B[c] for c in token).decode("utf-8", "replace")
        except KeyError:
            return token.replace("Ġ", " ")

    def decode(self, tokens: Iterable[int]) -> str:
        return "".join(self.decode_token(t) for t in tokens)

    def decode_with_offsets(self, tokens: Iterable[int]) -> tuple[str, list[tuple[int, int]]]:
        text, offsets = "", []
        for t in tokens:
            piece = self.decode_token(t)
            offsets.append((len(text), len(text) + len(piece)))
            text += piece
        return text, offsets

    # ------------------------------------------------------------ encode
    def _merge_ranks(self) -> dict[tuple[str, str], int]:
        if self._ranks is None:
            if not self.merges:
                raise NotImplementedError("vocab has no BPE merges; use ids_for_text()")
            self._ranks = {}
            for rank, merge in enumerate(self.merges):
                a, _, b = merge.partition(" ")
                self._ranks[(a, b)] = rank
        return self._ranks

    def encode(self, text: str, *, strict: bool = True) -> list[int]:
        """Byte-level BPE encode (requires merges). Unknown pieces raise unless `strict=False`."""
        ranks = self._merge_ranks()
        symbols = list(self._encoded_form(text))
        while len(symbols) > 1:
            best, best_rank = None, None
            for i in range(len(symbols) - 1):
                rank = ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best, best_rank = i, rank
            if best is None:
                break
            symbols[best:best + 2] = [symbols[best] + symbols[best + 1]]
        out = []
        for sym in symbols:
            idx = self._id.get(sym)
            if idx is None:
                if strict:
                    raise KeyError(f"unknown BPE piece {sym!r} (token {self.decode_token(sym)!r})")
                continue
            out.append(idx)
        return out

    # ------------------------------------------------------------ reporting
    def describe(self) -> str:
        specials = ", ".join(f"{k}={v}" for k, v in sorted(self.special.items())) or "-"
        return (f"vocab={len(self.tokens)} merges={len(self.merges) if self.merges else 0} "
                f"special=({specials}) source={self.source}")


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vocab", description=__doc__.splitlines()[0])
    ap.add_argument("--gguf", required=True, help="GGUF checkpoint or tokenizer.json")
    ap.add_argument("--ids", action="store_true", help="encode each argument instead of looking it up")
    ap.add_argument("--special", action="store_true", help="print special-token ids only")
    ap.add_argument("terms", nargs="*")
    args = ap.parse_args(argv)
    v = Vocab.load(args.gguf)
    if not args.terms or args.special:
        print(v.describe())
    for term in args.terms:
        if term.startswith("id:"):
            idx = int(term[3:])
            print(f"{idx} -> {v.token(idx)!r} -> {v.decode_token(idx)!r}")
        elif args.ids:
            try:
                print(f"{term!r} -> {v.encode(term)} -> {v.ids_for_text(term)}")
            except (KeyError, NotImplementedError) as exc:
                print(f"{term!r} -> {exc}", file=sys.stderr)
        else:
            tok = v._encoded_form(term)
            print(f"{term!r} -> id {v.id(tok)} (encoded {tok!r}), with-space {v.id('Ġ' + tok.lstrip())}")
    return 0


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        __package__ = "tools.mi"
    sys.exit(_cli())
