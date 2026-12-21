# Pilot runbook (local)

## Start

Development (two processes, loopback only):

```bash
make dev              # API on http://127.0.0.1:8000, UI on http://127.0.0.1:5173
```

Container (one process, loopback only):

```bash
make up               # docker compose --profile local up --build recommender
```

Check health: `curl -fsS http://127.0.0.1:8000/health` returns `{"status":"ok"}`.

Run one worker only. The server refuses to start if `WEB_CONCURRENCY` is greater than 1.

## Pilot arms

For the randomized comparison, start with `make pilot` (same servers as `make dev`, with
`CC_ARM_MODE=ab`, `CC_DISPLAY_ORDER=ab` and `CC_SIM_ENABLED=false` set for that run). Each
session is then assigned `learned` or `random` by HMAC, and independently `model` or `random`
display order (amendment 3). Neither assignment can be recomputed from the logs. The Simulator
page and its API are off. For normal local use, run `make dev`; the app default is `learned`,
so no arm split happens.

With the container, set the same three in the shell before `make up`:
`CC_ARM_MODE=ab CC_DISPLAY_ORDER=ab CC_SIM_ENABLED=false make up`.

The browser tests (`make test`, `npm run e2e`) start their own servers on ports 8001 and 5174
with a temporary evaluation log, so they never write to a running pilot's log.

## Pilot start

Before the first tester session:

- Cache the product images: `uv run --locked python scripts/cache_images.py`. A product without
  a cached image is loaded from the image host (Amazon's CDN), which then sees the tester's IP
  address.
- Record the pilot-start timestamp below, in UTC with its offset (for example
  `2026-12-22T09:00:00+00:00`). The analysis excludes every row before it (amendment 3).

Pilot start: not yet recorded.

## Stop

- Testers press Stop: their session data is deleted.
- Stop the server (Ctrl-C, or `docker compose --profile local down`): all session data is
  deleted at shutdown, and again at the next start.
- The evaluation log is never deleted by the app.

## Session data

Location: `data/local/sessions/`. One directory per session, named by the SHA-256 of
the session ID. You should not need to inspect it. Deletion uses `rmtree`, which removes the
files but is not a secure erase. Do not rely on it for sensitive data.

## Evaluation log

Location: `data/local/evaluation/`. Append-only JSON Lines.

Back up (copies only the log files):

```bash
uv run --locked python scripts/backup_evaluation_log.py data/local/evaluation data/local/backups
```

Restore into an empty directory (refuses to overwrite existing files):

```bash
uv run --locked python scripts/restore_evaluation_log.py data/local/backups/evaluation-<stamp> data/local/evaluation
```

## Reset

To reset the app, stop the server and delete `data/local/sessions/`. Do not delete
`data/local/evaluation/` during a pilot. Move it aside with the backup script first, and
record the move in the pilot notes.

## Analysis

Only after the pre-registered completion count is reached (`docs/pilot-protocol.md`), with the
pilot-start timestamp recorded above. `--since` rejects a timestamp without a UTC offset.

```bash
uv run --locked python scripts/analyze_pilot.py data/local/evaluation --since <pilot-start>
```

Record the git commit of the code used for the run.

## Container notes

- The container runs as uid 10001. The host directory `data/local/evaluation` must be writable
  by that uid, or the first ranking fails with a permission error.
- The catalog is mounted read-only from `data/embeddings/embeddinggemma2_1k_v1`.
