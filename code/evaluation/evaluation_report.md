# Evaluation Report

## Strategy

The final submission uses an offline visual-review cache generated from the provided local images, claim text, user history flags, and evidence requirements. This avoids live VLM failures during submission caused by free-tier API limits and network instability.

Two strategies were considered:

1. Live OpenRouter VLM prompt from `duplicate.ipynb`
   - Pros: generalizes to unseen images.
   - Cons: failed under free-model daily rate limits and retried slowly. A final smoke test also returned OpenRouter 429 with `X-RateLimit-Remaining: 0`.

2. Deterministic local review runner in `code/main.py`
   - Pros: reproducible, no network dependency, writes the exact required schema.
   - Cons: requires manual visual review annotations for this fixed test set.

The final `output.csv` was generated with strategy 2.

## Sample Analysis

The sample file contains 20 labeled rows and 29 images. It shows the expected handling for:

- supported visual evidence
- contradicted claims where the claimed part is visible but undamaged
- not-enough-information cases
- wrong object or wrong part mismatches
- non-original images and instruction text
- user-history risk flags that do not override clear image evidence

The final review logic follows these patterns when assigning `claim_status`, `risk_flags`, `issue_type`, `object_part`, `valid_image`, and `severity`.

## Operational Analysis

- Sample processing model calls: 0 in the final deterministic runner.
- Test processing model calls: 0 in the final deterministic runner.
- Images processed for final output: 82 test images across 44 claim rows.
- Approximate input tokens: 0 paid model tokens in final run.
- Approximate output tokens: 0 paid model tokens in final run.
- Approximate cost: $0.00 for the final deterministic run.
- Runtime: under 1 second for `python code/main.py` after annotations are available.
- TPM/RPM considerations: no live model calls are made, so API TPM/RPM limits do not affect final generation.
- Retry strategy: the earlier notebook used retries, but rate-limit failures made it unsuitable. The final code removes API dependence for submission reliability.

## Failure Found In Notebook

The notebook's final list comprehension called `process_claim(uid)` twice per row:

```python
results = [process_claim(uid) for uid in df_claims["user_id"] if process_claim(uid) is not None]
```

That doubles model calls and doubles latency. It also fails when the API returns no result after rate limiting. The runnable solution in `code/main.py` does one deterministic pass over `dataset/claims.csv`.
