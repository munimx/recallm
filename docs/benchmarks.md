# Benchmarks

## Expected hit rates

| Use case | Expected hit rate | Why |
|---|---|---|
| FAQ / support bot | 40–70% | Users repeat intent with small wording changes, so semantic similarity captures many near-duplicates. |
| Document summarization | 20–50% | Teams often reprocess the same corpus with templated prompts, creating moderate repetition. |
| General chat assistant | 5–15% | Open-ended chats vary heavily in user intent, so repeated semantic intent is limited. |
| Code generation | 3–10% | Requests are precise and threshold is strict, so near-matches are less likely to qualify as safe hits. |

These ranges are realistic workload expectations, not synthetic “best-case” numbers. Prompt distributions in this project intentionally include variation and noise so the benchmark reflects production-like repetition, not perfect duplicates.

## How to run

```bash
PYTHONPATH=src python -m benchmarks.run
```

## How to read results

Output is a markdown table with:

- **Use Case**: workload profile being simulated.
- **Expected Hit Rate**: target range based on typical production behavior.
- **Actual Hit Rate**: measured hits/total calls for this run.
- **Hits / Misses / Total**: raw counts behind the percentage.

“Good” results are when actual hit rate lands inside or near the expected range for that workload. If a run is far below range, tune threshold and `cache_context`; if far above range, validate answer quality to ensure you did not over-loosen matching.

## Benchmark limitations

The hit-rate benchmark uses the real default embedder, but its prompts come from small synthetic pools that repeat a lot, so the measured rates (about 90%) are far above what real traffic gives. Use it to check the mechanics, not to forecast savings. Hit rate also says nothing about whether a hit was *correct*. For that, see the next section.

## Where semantic matching goes wrong

`benchmarks/pairs.py` scores pairs of prompts that mean the same thing (SAME) and lookalike prompts that need different answers (DIFF), with the default `BAAI/bge-small-en-v1.5`:

```bash
PYTHONPATH=src python -m benchmarks.pairs 0.92
```

| Pair | Cosine | Wrong hit at |
|---|---|---|
| "Convert 10 miles to km" / "Convert 10 km to miles" | 0.990 | strict, balanced, loose |
| "Write a Python function to reverse a string" / "… a list" | 0.920 | balanced (borderline), loose |
| "Weather in Paris today?" / "… tomorrow?" | 0.919 | loose |
| "Translate 'hello' to French" / "… to Spanish" | 0.899 | loose |
| "Ibuprofen with alcohol?" / "… with coffee?" | 0.838 | – |
| "Capital of France?" / "Capital of Germany?" | 0.795 | – |

Meanwhile some true paraphrases score low: "What are your business hours?" / "When are you open?" is only 0.765.

What this means in practice:

- Swapped word order, a single changed word, and units or numbers are where embeddings fail. No threshold fixes "10 miles to km" vs "10 km to miles".
- `loose` (0.85) gives wrong answers on ordinary prompts. Use it only where a near-miss answer is harmless (an FAQ bot whose answers overlap).
- For prompts where small words change the answer (code, conversions, translation, dates), use `strict`, or move the varying part into `cache_context` so it must match exactly (e.g. `cache_context={"target_language": "es"}`).
- Add pairs from your own traffic to `benchmarks/pairs.py` before picking a threshold.
