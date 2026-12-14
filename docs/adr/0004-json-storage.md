# ADR 0004: JSON record storage

Status: accepted for the 1,000-item, single-process scope.

## Context

Slates, interactions, feedback and policy state must be written atomically and replayed.
The project has no database dependency yet.

## Decision

- Records are JSON files under a storage directory with `SCHEMA_VERSION = 1`.
  Optional fields may be added, and old records must load.
- Feedback writes use a claim per recommendation (`feedback_claim`) and roll back on failure.

## Limits

- One process at a time. There is no cross-process locking beyond the claim.
- `list_interactions` and `list_pending_interactions` scan the directory. Cost grows with
  history, so a database (SQLite or Postgres) is deferred with scalability.
- Policy state is shared per policy name and version, not per user.

## Revision (session layout)

Each session now has its own directory (ADR 0009), so a request reads only its session's
files. The per-record JSON format is unchanged. The pilot's speed gate (`docs/pilot-load-test.md`)
decides whether this holds. A move to SQLite would need a separate decision.
