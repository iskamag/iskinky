#!/usr/bin/env python3
"""`tools/mi/vocab.py` against the semantics of `src/tokenizer.rs`.

The engine never decodes token-by-token and never merges across a pre-tokenizer boundary,
so both properties are pinned here on synthetic vocabs (no model, no network).
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import vocab as V  # noqa: E402


def _byte_vocab(extra: list[str], *, merges: list[str] | None = None) -> V.Vocab:
    """All 256 byte tokens first (ids 0..255), then `extra`."""
    return V.Vocab(V._B2U_CHARS + list(extra), merges=merges or [])


def _ids(v: V.Vocab, strings: list[str]) -> list[int]:
    return [v.id(s) for s in strings]


def _token_json(dir_: Path, doc: dict) -> Path:
    p = dir_ / "tokenizer.json"
    p.write_text(json.dumps(doc))
    return p


class DecodeStreamTest(unittest.TestCase):
    def test_codepoint_split_across_two_tokens_is_not_replaced(self):
        raw = "你".encode("utf-8")                                  # 3 bytes
        head = "".join(V._B2U[b] for b in raw[:2])                  # byte-level stand-ins
        tail = V._B2U[raw[2]]
        v = _byte_vocab([head])
        h, t, o = v.id(head), v.id(tail), v.id("o")
        self.assertEqual(v.decode([h, t, o]), "你o")
        self.assertEqual(v.decode_token(h), "\ufffd")               # single-token view only
        text, offsets = v.decode_with_offsets([h, t, o])
        self.assertEqual(text, "你o")
        self.assertEqual(offsets[0], (0, 0))                        # holds no complete char
        self.assertEqual(offsets[1], (0, 1))                        # completing token owns it
        self.assertEqual(offsets[2], (1, 2))

    def test_decode_of_ascii_tokens(self):
        v = _byte_vocab(["hello", "Ġworld"], merges=["h e", "he l", "l o", "hel lo"])
        self.assertEqual(v.decode(_ids(v, ["hello", "Ġworld"])), "hello world")

    def test_decode_with_offsets_matches_text(self):
        v = _byte_vocab(["ab", "c"])
        text, offsets = v.decode_with_offsets(_ids(v, ["ab", "c"]))
        self.assertEqual(text, "abc")
        self.assertEqual(offsets, [(0, 2), (2, 3)])

    def test_special_token_renders_literally(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _token_json(Path(tmp), {
                "model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
                "added_tokens": [{"id": 3, "content": "<|end|>", "special": True}]})
            v = V.Vocab.load(p)
        self.assertEqual(v.decode([0, 3]), "a<|end|>")
        self.assertEqual(v.token_bytes(3), b"<|end|>")


class PretokenizerTest(unittest.TestCase):
    def test_ascii_words_keep_their_leading_space(self):
        self.assertEqual(V.pretokenize("hello world"), [(0, 5), (5, 11)])

    def test_digit_runs_are_at_most_three(self):
        self.assertEqual(["1234"[a:b] for a, b in V.pretokenize("1234")], ["123", "4"])

    def test_contractions_stay_attached(self):
        for text in ("don't", "we're", "I'll"):
            self.assertEqual(["".join(text[a:b]) for a, b in V.pretokenize(text)],
                             [text], text)

    def test_trailing_space_is_its_own_piece(self):
        self.assertEqual(["a "[a:b] for a, b in V.pretokenize("a ")], ["a", " "])

    def test_span_covers_the_whole_string(self):
        for text in ("", "hi", "a  b\tc", "42 apples, 3 pears.", "Ünicode 東京", "x\ny"):
            spans = V.pretokenize(text)
            if not text:
                self.assertEqual(spans, [])
                continue
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], len(text))
            for (a, b), (c, _) in zip(spans, spans[1:]):
                self.assertEqual(b, c)


class EncodeTest(unittest.TestCase):
    def test_encode_does_not_merge_across_a_pretoken_boundary(self):
        # "12 34" and "1234" exist, so a whole-string BPE would emit [1234]
        v = _byte_vocab(["1", "2", "3", "4", "12", "34", "1234"],
                        merges=["1 2", "3 4", "12 34"])
        self.assertEqual(v.encode("1234"), _ids(v, ["12", "3", "4"]))
        self.assertEqual(v.encode("12 34"), _ids(v, ["12", "Ġ", "34"]))

    def test_whole_piece_fast_path(self):
        v = _byte_vocab(["hello"])
        self.assertEqual(v.encode("hello"), _ids(v, ["hello"]))

    def test_merge_without_a_target_token_is_skipped(self):
        # the engine registers a merge only when `a + b` is itself a token
        v = _byte_vocab(["a", "b"], merges=["a b"])
        self.assertEqual(v.encode("ab"), _ids(v, ["a", "b"]))

    def test_strict_false_skips_unknown_bytes(self):
        v = V.Vocab(["a"], merges=["a z"])          # merge target "az" is not a token
        self.assertEqual(v.encode("az", strict=False), [0])
        with self.assertRaises(KeyError):
            v.encode("az")

    def test_parse_special_takes_longest_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _token_json(Path(tmp), {
                "model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
                "added_tokens": [
                    {"id": 3, "content": "<|end|>", "special": True},
                    {"id": 4, "content": "<|end|>x", "special": True}]})
            v = V.Vocab.load(p)
        self.assertEqual(v.encode("a<|end|>b", parse_special=True), [0, 3, 1])
        self.assertEqual(v.encode("<|end|>xa", parse_special=True), [4, 0])
        # without parse_special the literal is pre-tokenized like any other text
        with self.assertRaises(KeyError):
            v.encode("<|end|>")
        with self.assertRaises(KeyError):
            v.encode("<|end|>", parse_special=False)

    def test_encode_round_trips_through_decode(self):
        v = _byte_vocab(["hello", "Ġworld"], merges=["h e", "he l", "l o", "hel lo", "Ġ w",
                                                     "w o", "o r", "or l", "orl d",
                                                     "Ġw orld"])
        for text in ("hello", "hello world", "hello  world"):
            self.assertEqual(v.decode(v.encode(text)), text)

    def test_no_merges_raises_for_text_needing_bpe(self):
        with self.assertRaises(NotImplementedError):
            V.Vocab(["a"]).encode("ab")

    def test_zero_length_input(self):
        self.assertEqual(_byte_vocab([]).encode(""), [])


class TokenizerJsonLayoutTest(unittest.TestCase):
    def test_added_tokens_extend_the_id_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _token_json(Path(tmp), {"model": {"vocab": {"a": 0}, "merges": []},
                                        "added_tokens": [{"id": 1, "content": "<|x|>",
                                                          "special": True}]})
            v = V.Vocab.load(p)
        self.assertEqual(v.token(1), "<|x|>")
        self.assertEqual(v.id("<|x|>"), 1)
        self.assertEqual(v.special["x"], 1)

    def test_gap_in_added_ids_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _token_json(Path(tmp), {"model": {"vocab": {"a": 0}, "merges": []},
                                        "added_tokens": [{"id": 2, "content": "<|x|>",
                                                          "special": True}]})
            with self.assertRaises(ValueError):
                V.Vocab.load(p)

    def test_non_contiguous_vocab_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _token_json(Path(tmp), {"model": {"vocab": {"a": 0, "b": 2}, "merges": []}})
            with self.assertRaises(ValueError):
                V.Vocab.load(p)


if __name__ == "__main__":
    unittest.main()
