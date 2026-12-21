# Pilot load test

Machine: one local host, 1,000-item catalog (`data/embeddings/embeddinggemma2_1k_v1`),
single uvicorn worker (`fastapi run`, 127.0.0.1:8000), JSON storage in per-session
directories. Raw results: `docs/results/pilot-load-test/`.

## Latency (A9)

200 synthetic sessions, 5 rounds each, 8 concurrent clients, 0 request errors:

| Request | n | p50 ms | p95 ms | max ms |
|---|---|---|---|---|
| create session | 200 | 219 | 446 | 732 |
| slate | 1000 | 224 | 351 | 556 |
| ranking | 1000 | 192 | 309 | 465 |
| stop | 200 | 162 | 279 | 360 |

Budget, set after this measurement: p95 at most 500 ms for slate and ranking under this
load. Measured p95 is 351 ms and 309 ms, so the budget has about 1.4x headroom. These
latencies are high for a local call. The likely cause is per-request rebuilding of the
recommender and reading session JSON, not the network. We did not profile it, and the
budget only checks that the pilot is usable.

## Storage scaling (A7)

Median slate latency for one probe session (15 probes, sequential, no other load):

| Open sessions | Median slate ms |
|---|---|
| 10 | 42.4 |
| 1,000 | 47.4 |

Ratio 1.12, threshold 1.5. Limit: the probe session gained history between the two
measurements (15 rounds, then 30), so the ratio includes a small history effect.

## Decision on JSON storage (A9)

Both budgets hold. JSON storage stays (ADR 0004). A move to SQLite is not needed for the
pilot's scale.

## Reproduce

```
CC_SESSION_DIR=/tmp/cc-load/sessions CC_EVALUATION_DIR=/tmp/cc-load/evaluation \
  uv run --locked fastapi run src/closet_canvas/web.py --host 127.0.0.1 --port 8000
uv run --locked python scripts/load_test_api.py --sessions 200 --rounds 5 --concurrency 8 \
  --output docs/results/pilot-load-test/summary.json
```

The scaling probe was a short inline script (10 open sessions, then 1,000), not committed.
