# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-05-18

### Added

- `ailog init` — sets up `.ailog`, `ailog.toml`, and gitignores the cache.
- `ailog reindex` — rebuilds the local embedding cache (run after a fresh clone).
- Dual storage modes (`ailog.toml`): `cache` (default, embeddings in a gitignored
  `.ailog.cache/` SQLite index) and `inline` (embeddings committed in `.ailog`).
- `--json` output for `add`, `search`, `log`, and `stats`.
- GitHub Actions CI: tests on Python 3.11/3.12, plus `ruff` and `mypy` linting.

### Changed

- Split the single `cli.py` into focused modules (`config`, `storage`,
  `embeddings`, `index`, `search`, `cli`).
- `search` now scores entries with a single vectorized matmul.
- `.ailog` discovery resolves the git repository root.

### Fixed

- Voyage API failures now exit with a friendly message instead of a traceback.
- `append_entry` takes an advisory file lock so concurrent writes can't interleave.
- Malformed log lines emit a warning (or raise in strict mode) instead of being
  silently dropped.
- `ailog install-hook` is idempotent.
- License is consistently MIT (the `LICENSE` file previously contained GPLv3).

## [0.1.0]

- Initial release: `add`, `search`, `log`, `stats`, and `install-hook` commands.
