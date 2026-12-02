"""Quantitative thinking-trace style analyzer for diagnosing neuralese vs truncation.

Measures:
- Token count, character count, chars/token (shorthand/symbol density)
- Symbol/math density: fraction of non-space chars in {=, +, -, *, /, ^, %, (, ), [, ], <, >, :, ;, ->, =>, 0-9}
- Hedging / re-check / filler phrase counts ('Wait', 'Let me', "Let's", 'check', 'verify', 'double', 'Actually', 'Hmm', 'So,', 'Therefore')
- Prose filler ratio (common English function words per 100 words)
- Structural compression ratio (reasoning steps / tokens)
"""
import re
import numpy as np

HEDGES = [
    r"\bwait\b", r"\bhmm\b", r"\bactually\b", r"\blet me\b", r"\blet's\b", r"\blet us\b",
    r"\bdouble[- ]?check\b", r"\bverify\b", r"\bcheck\b", r"\bmake sure\b",
    r"\bcarefully\b", r"\bstep by step\b", r"\bhold on\b", r"\bre-?read\b",
]
FILLER_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "that", "this", "these", "those",
    "we", "i", "our", "you", "they", "it", "of", "to", "in", "for", "with", "on", "at",
    "from", "by", "about", "as", "into", "so", "then", "now", "here", "there", "also",
    "just", "very", "really", "actually", "basically", "clearly", "simply", "need",
}
MATH_CHARS = set("0123456789=+-*/^%()[]<>:;,.|&~")


def analyze_trace(think_text: str, n_think_tokens: int) -> dict:
    if not think_text:
        return {
            "n_think_tokens": n_think_tokens,
            "n_chars": 0,
            "n_words": 0,
            "symbol_ratio": 0.0,
            "filler_word_ratio": 0.0,
            "hedge_count": 0,
            "hedge_per_100tok": 0.0,
            "newlines": 0,
            "chars_per_tok": 0.0,
        }
    non_ws = [c for c in think_text if not c.isspace()]
    sym_ratio = sum(1 for c in non_ws if c in MATH_CHARS) / max(len(non_ws), 1)
    words = re.findall(r"[A-Za-z']+", think_text.lower())
    filler_ratio = sum(1 for w in words if w in FILLER_WORDS) / max(len(words), 1)
    low = think_text.lower()
    hedges = sum(len(re.findall(pat, low)) for pat in HEDGES)
    return {
        "n_think_tokens": n_think_tokens,
        "n_chars": len(think_text),
        "n_words": len(words),
        "symbol_ratio": round(sym_ratio, 4),
        "filler_word_ratio": round(filler_ratio, 4),
        "hedge_count": hedges,
        "hedge_per_100tok": round(100.0 * hedges / max(n_think_tokens, 1), 2),
        "newlines": think_text.count("\n"),
        "chars_per_tok": round(len(think_text) / max(n_think_tokens, 1), 2),
    }


def summarize_traces(rows: list[dict]) -> dict:
    ms = [analyze_trace(r.get("think_text", ""), r.get("n_think_tokens", 0)) for r in rows]
    return {
        "mean_symbol_ratio": round(float(np.mean([m["symbol_ratio"] for m in ms])), 4),
        "mean_filler_ratio": round(float(np.mean([m["filler_word_ratio"] for m in ms])), 4),
        "mean_hedge_count": round(float(np.mean([m["hedge_count"] for m in ms])), 2),
        "mean_hedge_per_100tok": round(float(np.mean([m["hedge_per_100tok"] for m in ms])), 2),
        "mean_chars_per_tok": round(float(np.mean([m["chars_per_tok"] for m in ms])), 2),
    }
