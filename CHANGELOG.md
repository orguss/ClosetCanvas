# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions match the `version`
field in `pyproject.toml`. Bumping that version on `main` publishes a Docker image tagged with
it and creates a GitHub Release whose notes are that version's section below.

## [Unreleased]

### Added

- Ruff lint and format configuration (line length 88) with a pre-commit config that runs it.
- GitHub Actions CI: ruff check/format and pytest on every push and PR, and a Docker image
  build on every PR. Pushes to `main` publish the image to GHCR as `latest` and
  `sha-<commit>`; bumping the version adds a version tag and a GitHub Release.
- PR titles are validated against Conventional Commits.
- Test for `GET /health`.

## [0.1.0] - 2026-09-08

### Added

- FastAPI app with `GET /health`, a Dockerfile, and the dataset converter script.
