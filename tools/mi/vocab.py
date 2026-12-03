#!/usr/bin/env python3
"""Inkling tokenizer/vocab lookup without heavy dependencies.

Reads token strings straight out of GGUF metadata (`tokenizer.ggml.tokens`, merges,
token types, special-token ids) or from a HuggingFace `tokenizer.json`, so logit biases,
probe token ids and reported strings can be mapped on either backend.

Decode and encode mirror `src/tokenizer.rs`:
  * `decode` concatenates the raw bytes of the tokens and UTF-8-decodes the stream, so a
    codepoint split across two tokens still renders (the engine emits only the valid
    prefix at each step and keeps the tail buffered);
  * `encode` applies the GPT-4o/o200k pre-tokenizer split (`f` in that file) before
    rank-ordered BPE, and registers a merge only when the merged string is itself a token
    -- both are engine behaviours, not preferences;
  * a token's bytes are its GPT-2 byte-level stand-ins (`'Ġ'` = 0x20) when it has them and
    its literal UTF-8 otherwise, which covers special tokens.

CLI:
  python3 -m tools.mi.vocab --gguf M id:1234 "hello world"
  python3 -m tools.mi.vocab --gguf M --ids "hello"          # token ids for a string
"""
from __future__ import annotations

import argparse
import codecs
import json
import sys
import unicodedata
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
_B2U_CHARS = [_B2U[b] for b in range(256)]
_U2B = {v: k for k, v in _B2U.items()}

# Pre-tokenizer flags, same definition as `tools/gen_unicode.py` -> `src/unicode_tables.rs`
_U_LU, _U_LL, _U_LT, _U_LM, _U_LO, _U_M, _U_N, _U_WS = 1, 2, 4, 8, 16, 32, 64, 128
_U_LET = _U_LU | _U_LL | _U_LT | _U_LM | _U_LO
_U_UCLS = _U_LU | _U_LT | _U_LM | _U_LO | _U_M
_U_LCLS = _U_LL | _U_LM | _U_LO | _U_M
_LETTER_CATS = {"Lu": _U_LU, "Ll": _U_LL, "Lt": _U_LT, "Lm": _U_LM, "Lo": _U_LO}
_WS_CHARS = frozenset([0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2028,
                       0x2029, 0x202F, 0x205F, 0x3000] + list(range(0x2000, 0x200B)))


def _uflags(ch: str) -> int:
    cat = unicodedata.category(ch)
    f = _LETTER_CATS.get(cat, 0)
    if cat[0] == "M":
        f |= _U_M
    if cat[0] == "N":
        f |= _U_N
    if ord(ch) in _WS_CHARS:
        f |= _U_WS
    return f


def _ascii_lower(ch: str) -> str:
    return chr(ord(ch) + 32) if "A" <= ch <= "Z" else ch


def pretokenize(text: str) -> list[tuple[int, int]]:
    """GPT-4o pre-tokenizer spans `(start, end)` in code points (`Tokenizer::split`)."""
    chars = list(text)
    n = len(chars)
    f = [_uflags(c) for c in chars]

    def is_letter(i: int) -> bool:
        return f[i] & _U_LET != 0

    def is_num(i: int) -> bool:
        return f[i] & _U_N != 0

    def is_space(i: int) -> bool:
        return f[i] & _U_WS != 0

    def is_upper_like(i: int) -> bool:
        return f[i] & _U_UCLS != 0

    def is_lower_like(i: int) -> bool:
        return f[i] & _U_LCLS != 0

    def contraction(e: int) -> int:
        if e < n and chars[e] == "'" and e + 1 < n:
            a = _ascii_lower(chars[e + 1])
            b = _ascii_lower(chars[e + 2]) if e + 2 < n else "\0"
            if (a, b) in {("r", "e"), ("v", "e"), ("l", "l")}:
                return e + 3
            if a in "stmd":
                return e + 2
        return e

    def is_punct(i: int) -> bool:
        return (i < n and chars[i] not in "\r\n" and not is_letter(i) and not is_num(i))

    def body_lower_first(k: int) -> int | None:
        u = k
        while u < n and is_upper_like(u):
            u += 1
        t = u + 1
        while t > k:
            t -= 1
            if t < n and is_lower_like(t):
                e = t
                while e < n and is_lower_like(e):
                    e += 1
                return e
        return None

    def body_upper_first(k: int) -> int | None:
        u = k
        while u < n and is_upper_like(u):
            u += 1
        if u == k:
            return None
        e = u
        while e < n and is_lower_like(e):
            e += 1
        return e

    spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        end: int | None = None
        for alt in range(2):
            body = body_lower_first if alt == 0 else body_upper_first
            if is_punct(i):
                e = body(i + 1)
                if e is not None:
                    end = contraction(e)
                    break
            e = body(i)
            if e is not None:
                end = contraction(e)
                break
        if end is None and is_num(i):
            e = i
            while e < n and e < i + 3 and is_num(e):
                e += 1
            end = e
        if end is None:
            def is_piece(j: int) -> bool:
                return j < n and not is_space(j) and not is_letter(j) and not is_num(j)

            k = i
            if chars[k] == " " and is_piece(k + 1):
                k += 1
            if is_piece(k):
                e = k
                while is_piece(e):
                    e += 1
                while e < n and chars[e] in "\r\n/":
                    e += 1
                end = e
        if end is None and is_space(i):
            w = i
            while w < n and is_space(w):
                w += 1
            last = next((j for j in range(w - 1, i - 1, -1) if chars[j] in "\r\n"), None)
            if last is not None:
                end = last + 1
            elif w == n:
                end = w
            elif w - i >= 2:
                end = w - 1
            else:
                end = w
        e = end if end is not None and end > i else i + 1
        spans.append((i, e))
        i = e
    return spans


class Vocab:
    """Token strings, ids, merges, token types and special tokens for one model."""

    def __init__(self, tokens: Sequence[str], *, merges: Sequence[str] | None = None,
                 token_types: Sequence[int] | None = None, special: dict[str, int] | None = None,
                 special_tokens: Sequence[tuple[str, int]] | None = None,
                 source: str = ""):
        self.tokens = list(tokens)
        if any(t is None for t in self.tokens):
            raise ValueError("vocab has non-contiguous token ids")
        self.merges = list(merges) if merges else None
        self.token_types = list(token_types) if token_types else None
        self.special = dict(special or {})
        self.special_tokens = sorted(special_tokens or (), key=lambda s: -len(s[0]))
        self.source = source
        self._id = {tok: i for i, tok in enumerate(self.tokens)}
        self._ranks: dict[tuple[str, str], int] | None = None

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
        # type 3 == control/special, the same test as `Tokenizer::is_special`
        literal = [(t, i) for i, t in enumerate(toks)
                   if types is not None and i < len(types) and types[i] == 3]
        return cls(toks, merges=merges, token_types=types, special=special,
                   special_tokens=literal, source=str(path))

    @classmethod
    def from_tokenizer_json(cls, path: str | Path) -> "Vocab":
        doc = json.loads(Path(path).read_text())
        model = doc.get("model", doc)
        vocab = model.get("vocab")
        if isinstance(vocab, dict):
            tokens: list[str | None] = [None] * len(vocab)
            for tok, idx in vocab.items():
                if not 0 <= idx < len(tokens) or tokens[idx] is not None:
                    raise ValueError(f"{path}: non-contiguous vocab ids")
                tokens[idx] = tok
        elif isinstance(vocab, list):
            tokens = list(vocab)
        else:
            raise ValueError(f"{path}: no model.vocab")
        special: dict[str, int] = {}
        literal: list[tuple[str, int]] = []
        for added in doc.get("added_tokens", []):
            if "content" not in added:
                continue
            idx, content = int(added["id"]), str(added["content"])
            if idx >= len(tokens):
                tokens.extend([None] * (idx - len(tokens) + 1))
            tokens[idx] = content                       # added tokens own their id
            if added.get("special"):
                special[content.strip("<|>").lower()] = idx
                literal.append((content, idx))
        if any(t is None for t in tokens):
            raise ValueError(f"{path}: non-contiguous vocab ids")
        raw_merges = model.get("merges") or []
        merges = [" ".join(m) if isinstance(m, (list, tuple)) else str(m) for m in raw_merges]
        return cls(tokens, merges=merges or None, special=special, special_tokens=literal,
                   source=str(path))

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
    def token_bytes(self, token: int | str) -> bytes:
        """Raw bytes of one token (byte-level stand-ins first, literal UTF-8 otherwise)."""
        tok = self.tokens[int(token)] if isinstance(token, int) else str(token)
        try:
            return bytes(_U2B[c] for c in tok)
        except KeyError:
            return tok.encode("utf-8")

    def decode_token(self, token: int | str) -> str:
        """Best-effort text of a single token (a codepoint split across tokens shows U+FFFD)."""
        return self.token_bytes(token).decode("utf-8", "replace")

    def decode(self, tokens: Iterable[int]) -> str:
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        out = [dec.decode(self.token_bytes(t)) for t in tokens]
        out.append(dec.decode(b"", final=True))
        return "".join(out)

    def decode_with_offsets(self, tokens: Iterable[int]) -> tuple[str, list[tuple[int, int]]]:
        """Text plus each token's character span; a token holding only a partial codepoint
        contributes an empty span (the codepoint lands on the token that completes it)."""
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        text, offsets = "", []
        for t in tokens:
            piece = dec.decode(self.token_bytes(t))
            offsets.append((len(text), len(text) + len(piece)))
            text += piece
        tail = dec.decode(b"", final=True)
        text += tail
        return text, offsets

    # ------------------------------------------------------------ encode
    def _merge_ranks(self) -> dict[tuple[str, str], int]:
        if self._ranks is None:
            if not self.merges:
                raise NotImplementedError("vocab has no BPE merges; use ids_for_text()")
            self._ranks = {}
            for rank, merge in enumerate(self.merges):
                a, _, b = merge.partition(" ")
                # engine parity: a merge only exists if `a + b` is itself a token
                if a in self._id and b in self._id and a + b in self._id:
                    self._ranks[(a, b)] = rank
        return self._ranks

    def _bpe(self, piece: str, *, strict: bool) -> list[int]:
        whole = self._id.get(self._encoded_form(piece))
        if whole is not None:
            return [whole]
        ranks = self._merge_ranks()
        symbols = list(self._encoded_form(piece))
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

    def _encode_plain(self, text: str, *, strict: bool) -> list[int]:
        if not text:
            return []
        chars = list(text)
        out: list[int] = []
        for start, end in pretokenize(text):
            out.extend(self._bpe("".join(chars[start:end]), strict=strict))
        return out

    def encode(self, text: str, *, strict: bool = True, parse_special: bool = False) -> list[int]:
        """Engine-faithful byte-level BPE; unknown pieces raise unless `strict=False`.

        `parse_special` turns literal special-token strings into their ids, scanning left to
        right and preferring the longest match, like `Tokenizer::encode`.
        """
        if not (parse_special and self.special_tokens):
            return self._encode_plain(text, strict=strict)
        out: list[int] = []
        plain_start, pos = 0, 0
        while pos < len(text):
            if text[pos] == "<":
                hit = next(((s, i) for s, i in self.special_tokens
                            if text.startswith(s, pos)), None)
                if hit is not None:
                    out.extend(self._encode_plain(text[plain_start:pos], strict=strict))
                    out.append(hit[1])
                    pos += len(hit[0])
                    plain_start = pos
                    continue
            pos += 1
        out.extend(self._encode_plain(text[plain_start:], strict=strict))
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
    ap.add_argument("--parse-special", action="store_true",
                    help="with --ids, treat literal special-token strings as their ids")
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
                print(f"{term!r} -> {v.encode(term, parse_special=args.parse_special)}")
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
