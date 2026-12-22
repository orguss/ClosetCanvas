# ADR 0012: The live site and the data pipeline are separate programs

Status: Accepted.

## Context

The live app and the batch work shared one Python package, one dependency list and one image.
The app's image was 1.95 GB, most of it OCR libraries that only size-chart extraction uses. The
app could run extraction jobs and simulator runs in the process that serves users, and nothing but
convention kept either side out of the other's data.

## Decision

The repository is a uv workspace of four packages.

| Package | Holds | Runs |
|---|---|---|
| `shared` | products in memory, tables, migrations | inside the others |
| `site` | recommender, session API, UI | always, on the server |
| `pipeline` | photos, size charts, catalog load, data preparation | on demand, on any machine |
| `lab` | simulator, benchmarks, pilot analysis | in development |

- `site` and `pipeline` depend on `shared` and never on each other. `lab` may use all three.
- Each side has its own image. The pipeline's OCR libraries are the `sizing` extra.
- They meet only in the database. The site logs in as `closet_site`, which reads products and reads
  and writes sessions. The pipeline logs in as `closet_pipeline`, which reads and writes products
  and cannot see sessions. Only the owner's login changes tables.
- Size extraction has a command and no web routes. The simulator's routes and page are in `lab`.

## Consequences

- The site's image is 266 MB and the pipeline's, without OCR, 460 MB (built with Podman 6.2).
- uv installs every workspace package in development, where any of them can import any other. CI
  runs the site's and the pipeline's tests with only that package installed, so an import across the
  split fails there.
- Roles belong to the database server, so a backup leaves them out. `python -m closet_shared.db`
  creates the missing ones and grants their privileges on every run, outside the migrations.
- Loading a catalog is its own step (`make catalog`). The site reads products when it starts, so it
  serves a newly loaded catalog after a restart.
