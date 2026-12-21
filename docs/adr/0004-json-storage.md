# ADR 0004: JSON record storage

Status: Accepted for the 1,000-item, single-process scope.

## Context

Slates, interactions, feedback and policy state must be written atomically and replayed.
The project has no database dependency yet.

## Decision

- Records are JSON files under a storage directory. Each record carries `schema_version`:
  writes use 2, and reads accept 1 and 2 (a version 1 preference record has no onboarding
  prior and loads without one). Optional fields may be added, and old records must load.
- Feedback writes use a claim per recommendation (`feedback_claim`) and roll back on failure.

## Limits

- One process at a time. There is no cross-process locking beyond the claim.
- `list_interactions` and `list_pending_interactions` scan the storage directory. Cost grows
  with the stored history, so a database (SQLite or Postgres) is deferred with scalability.
- Policy state is one record per policy name and version in the storage directory.

## Revision (session layout)

Each session now has its own directory (ADR 0009). A request reads only its session's files,
the policy-state record holds that session's state alone, and a scan reads at most the
session's 30 slates. The per-record JSON format is unchanged. The load test
(`docs/pilot-load-test.md`, `docs/results/pilot-load-test/scaling.json`) measured a median
slate latency of 42.4 ms with 10 open sessions and 47.4 ms with 1,000, and JSON storage stays
for the pilot. A move to SQLite would need a separate decision.
