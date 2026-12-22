# Pilot runbook

## Start

The app needs Postgres with the catalog loaded. `README.md` has the setup.

```bash
make up               # Postgres, the API and the UI in containers, on http://127.0.0.1:8000
```

From source:

```bash
make catalog          # Postgres in a container, with the catalog loaded
make dev              # API on http://127.0.0.1:8000, UI on http://127.0.0.1:5173
```

`make dev` restarts the API when a Python file changes, which fails a request in progress. Use
`make pilot` for tester sessions.

Check health: `curl -fsS http://127.0.0.1:8000/health` returns `{"status":"ok"}`.

## Pilot arms

For the randomized comparison, start with `make pilot`. It runs the same UI as `make dev`,
serves the API with `fastapi run` (no reload), and sets `CC_ARM_MODE=ab` and
`CC_DISPLAY_ORDER=ab` for that run. Each new session is then assigned
`learned` or `random`, and independently `model` or `random` display order
(`docs/evaluation.md`). The app default is `learned`, so
`make dev` runs no split.

With the containers, set the same two in the shell before `make up`:
`CC_ARM_MODE=ab CC_DISPLAY_ORDER=ab make up`.

The browser tests write sessions to the database in `CC_E2E_DATABASE_URL`. Never set it to the
pilot's database.

## Pilot start

Record the pilot-start timestamp below, in UTC with its offset (for example
`2026-12-22T09:00:00+00:00`). The analysis excludes every row before it.

Pilot start: not yet recorded.

## Stop

Testers press Stop, which ends their session and keeps it. The server can be stopped and started
at any time: open sessions continue where they were.

## Delete a session

Testers can delete their session on the page after Stop. For a tester who has left that page,
find the session by its time and delete it:

```bash
docker compose exec db psql -U closetcanvas -c \
  "SELECT session_id, created_at, ended_at, department, round_count FROM sessions ORDER BY created_at"
curl -X DELETE http://127.0.0.1:8000/api/v1/sessions/<session_id>
```

## Back up and restore

Rankings exist only in the database. Keep the copy on another machine.

```bash
docker compose exec -T db pg_dump -U closetcanvas -Fc closetcanvas > closetcanvas.dump
docker compose exec -T db pg_restore -U closetcanvas -d closetcanvas --clean --if-exists < closetcanvas.dump
```

Run this after every restore, and on a new server before it too:

```bash
docker compose run --rm --build migrate
```

It creates the two database logins, which a backup leaves out, and gives them access to the restored
tables.

`docker compose down` keeps the database. `docker compose down --volumes` deletes it.

## Analysis

Pass the pilot-start timestamp recorded above. `--since` rejects a timestamp without a UTC
offset. What the script compares and excludes: `docs/evaluation.md`.

```bash
uv run --locked python -m closet_lab.scripts.analyze_pilot --since <pilot-start>
```
