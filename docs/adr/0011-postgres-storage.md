# ADR 0011: Live data in Postgres, photos on disk

Status: Accepted. Supersedes ADR 0004 and ADR 0009, and the evaluation-log and survey
decisions of ADR 0008.

## Context

ADR 0004 and ADR 0009 were written for a test tool on one machine: session state lives in
JSON files, and Stop and every restart delete it. The app is going to be hosted for people
who come back to it, and its catalog is going to grow through a data build that can be rerun.

## Decision

| Data | Home | Written by | Removed |
|---|---|---|---|
| Amazon source files and the working set | Hugging Face, frozen | nobody | never |
| Products and their embeddings | Postgres | the catalog load | never; marked inactive |
| Product photos | a folder, `<product_id>.jpg` | the data build | never; stored slates still show them |
| Sessions, slates, rankings, survey scores | Postgres | the app | when their owner deletes them |

- The database is PostgreSQL 18.
- Data flows one way. The catalog load writes products and the app reads them. The app writes
  user data and the catalog load never touches it.
- A catalog load is one transaction: a load that fails changes nothing. A product missing from
  a load is marked inactive. Its row stays because stored slates refer to it.
- Every product carries the name of the model that made its embedding. A load whose model
  differs from the stored one is refused, because saved tastes are vectors in that model's
  space. A new model needs a new database.
- Embeddings are stored as float32 bytes. The app reads them into memory at startup and scores
  there; the database does no similarity search.
- A request that reads or changes a session runs in one transaction that locks the session's
  row. A ranking, the taste it updates and the round count are saved together or not at all.
- Schema changes are Alembic migrations, applied by `python -m closet_canvas migrate`.
- The simulator and the benchmark keep their state in memory and need no database.

## Consequences

- The app and its tests need a Postgres server.
- Sessions survive a restart, and Stop keeps them. `DELETE /api/v1/sessions/{id}` removes a
  session with its slates, rankings and survey score.
- The evaluation log is gone. The pilot analysis reads rounds and survey scores from the
  database, where a score belongs to its session.
- The app refuses to start with `WEB_CONCURRENCY` above 1 only while the simulator is on,
  because simulator runs live in one process's memory.

## Before the app is public

- Login. A session ID is the only credential, so the app stays on loopback until accounts
  exist.
- A nightly database dump stored on another machine, and a rehearsed restore.
