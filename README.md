# Closet Canvas

Closet Canvas is a recommendation system designed to help users choose outfits based on fashion trends, personal preferences, and fit. This system leverages computer vision models to analyze clothing items and provide personalized outfit suggestions.

## Development

Requires [uv](https://docs.astral.sh/uv/). `uv sync` installs the app plus the dev tools
(ruff, pytest, pre-commit).

```sh
uv sync
uv run python -m pytest   # unit tests
uv run ruff check .       # lint
uv run ruff format .      # format
uv run fastapi dev main.py
```

Install the git hooks once so ruff runs on every commit:

```sh
uv run pre-commit install
```

## Commit messages

PR titles follow [Conventional Commits](https://www.conventionalcommits.org/)
(`feat: ...`, `fix: ...`, `ci: ...`); CI rejects a PR whose title does not. PRs are
squash-merged, so the title becomes the commit subject on `main`.

## CI

Every push and PR runs ruff (check + format) and pytest, then builds the Docker image.
Pushes to `main` publish it to `ghcr.io/orguss/closetcanvas` as `latest` and
`sha-<commit>`, so any run can be traced to the exact image that produced it.

## Versioning and CHANGELOG.md

Bumping `version` in `pyproject.toml` on `main` also tags the image with that version and
creates a GitHub Release. The release notes are that version's section of `CHANGELOG.md`,
and the publish fails if the section is missing. In the same PR as the bump: add the
section (`## [x.y.z] - YYYY-MM-DD`, newest first) and run `uv lock`, since `uv.lock`
records the project version and `uv sync --locked` fails when the two disagree.
