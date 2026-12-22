# ADR 0009: Session-scoped local data, no login, loopback only

Status: Superseded by ADR 0011.

## Context

The pilot runs on one machine with invited testers. The user chose: no login, no saved
profiles, data lives only for a session, and nothing is hosted.

## Decision

- One session is one directory, `data/local/sessions/<sha256(session_id)>/`. It holds the
  preference state, slates, interactions, feedback and the policy state for that session.
- Stop deletes the directory. Starting and stopping the server also clear `sessions/`.
  Deletion uses `rmtree`, which removes files but is not a secure erase.
- Per-request cost does not depend on other sessions, because no request reads another
  session's directory.
- The app refuses to start when the `WEB_CONCURRENCY` environment variable is above 1,
  because the request lock and the salt (ADR 0008) live in one process's memory.
- `make dev`, `make pilot` and `make api` bind `127.0.0.1`; `make up` publishes the
  container's port on `127.0.0.1` only. There is no authentication. Do not change the bind
  address without adding authentication first.
- Simulation routes are on by default for local use. `CC_SIM_ENABLED=false` removes them,
  and `make pilot` sets it.

## Consequences

- Returning users start cold. The early rounds carry the cold-start cost on every visit.
- Nothing about a user persists after Stop, except the anonymized evaluation log (ADR 0008).
