# Pilot load test

These numbers are for the JSON storage that Postgres replaced (ADR 0011). The app has not been
load tested on Postgres.

Measured on 2026-12-14 at commit 8ec6913. Machine: one local host, 1,000-item catalog
(`data/embeddings/embeddinggemma2_1k_v1`), single uvicorn worker (`fastapi run
app/recommender_main.py`, 127.0.0.1:8000), JSON storage in per-session directories. The
server ran its defaults of that commit: every session on the learned arm (BT-UCB), every
slate the argmax (temperature 0). Each synthetic session created a session, ranked 5 slates
in the displayed order and stopped. Raw results: `docs/results/pilot-load-test/`.

## Latency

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
recommender and reading session JSON, not the network. It was not profiled, and the
budget only checks that the pilot is usable.

## Storage scaling

Median slate latency for one probe session (15 probes, sequential, no other load):

| Open sessions | Median slate ms |
|---|---|
| 10 | 42.4 |
| 1,000 | 47.4 |

Ratio 1.12, threshold 1.5. Limit: the probe session gained history between the two
measurements (15 rounds, then 30), so the ratio includes a small history effect.

## Running it again

`lab/src/closet_lab/scripts/load_test_api.py` drives a running server. It adds sessions to that server's database and
deletes each one when it finishes, so point it at a database without real sessions.

The scaling probe was a short inline script (10 open sessions, then 1,000), not committed.
