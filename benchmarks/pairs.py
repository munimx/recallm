"""Where does semantic matching go wrong? Score paraphrases vs. lookalikes.

Usage:
    PYTHONPATH=src python -m benchmarks.pairs [threshold]

SAME pairs should score at or above your threshold (a hit is correct).
DIFF pairs need different answers, so any of them at or above it is a wrong
hit. Add pairs from your own traffic before choosing a threshold.
"""
from __future__ import annotations

import sys

import numpy as np

from llm_semantic_cache.embeddings import FastEmbedEmbedder

SAME = [
    ("How do I reset my password?", "I forgot my password, how do I reset it?"),
    ("What are your business hours?", "When are you open?"),
    ("What is the capital of France?", "what's the capital city of France"),
    ("How do I cancel my subscription?", "I want to cancel my subscription"),
    ("Write a Python function to reverse a string", "python function that reverses a string"),
    ("Summarize this article", "Give me a summary of this article"),
]
DIFF = [
    ("What is the capital of France?", "What is the capital of Germany?"),
    ("How do I reset my password?", "How do I change my email address?"),
    ("Write a Python function to reverse a string", "Write a Python function to reverse a list"),
    ("How do I cancel my subscription?", "How do I upgrade my subscription?"),
    ("Convert 10 miles to km", "Convert 10 km to miles"),
    ("Is it safe to take ibuprofen with alcohol?", "Is it safe to take ibuprofen with coffee?"),
    ("What's the weather in Paris today?", "What's the weather in Paris tomorrow?"),
    ("Translate 'hello' to French", "Translate 'hello' to Spanish"),
]


def main() -> None:
    threshold = float(sys.argv[1]) if len(sys.argv) > 1 else 0.92
    embedder = FastEmbedEmbedder()
    for label, pairs in (("SAME", SAME), ("DIFF", DIFF)):
        for a, b in pairs:
            score = float(np.dot(embedder.embed(a), embedder.embed(b)))
            hit = score >= threshold
            verdict = ("ok" if hit else "missed") if label == "SAME" else (
                "WRONG HIT" if hit else "ok"
            )
            print(f"{label} {score:.3f} {verdict:9} {a!r} / {b!r}")


if __name__ == "__main__":
    main()
