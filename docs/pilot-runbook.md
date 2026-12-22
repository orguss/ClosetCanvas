# Pilot runbook (local)

## Start

Development (two processes, loopback only):

```bash
make dev              # API on http://127.0.0.1:8000, UI on http://127.0.0.1:5173
```

`make dev` runs the API with `fastapi dev`, which restarts the server when a Python file
changes. A restart deletes every session. Do not use it for tester sessions.

Container (one process, loopback only):

```bash
make up               # docker compose up --build
```

Check health: `curl -fsS http://127.0.0.1:8000/health` returns `{"status":"ok"}`.

Run one worker only. The server refuses to start if `WEB_CONCURRENCY` is greater than 1.

## Pilot arms

For the randomized comparison, start with `make pilot`. It runs the same UI as `make dev`,
serves the API with `fastapi run` (no reload), and sets `CC_ARM_MODE=ab`,
`CC_DISPLAY_ORDER=ab` and `CC_SIM_ENABLED=false` for that run. Each session is then assigned
`learned` or `random` by HMAC, and independently `model` or `random` display order
(`docs/evaluation.md`). Neither assignment can be recomputed from the logs. The Simulator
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
  `2026-12-22T09:00:00+00:00`). The analysis excludes every row before it.

Pilot start: not yet recorded.

## Stop

- Testers press Stop: their session data is deleted.
- Stop the server (Ctrl-C, or `docker compose down`): all session data is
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
`data/local/evaluation/` during a pilot. Move it aside with the backup script first.

## Analysis

Pass the pilot-start timestamp recorded above. `--since` rejects a timestamp without a UTC
offset. What the script compares and excludes: `docs/evaluation.md`.

```bash
uv run --locked python scripts/analyze_pilot.py --evaluation-dir data/local/evaluation --since <pilot-start>
```

## Container notes

- The container runs as uid 10001. The host directory `data/local/evaluation` must be writable
  by that uid, or the first ranking fails with a permission error.
- The catalog is mounted read-only from `data/embeddings/embeddinggemma2_1k_v1`.
