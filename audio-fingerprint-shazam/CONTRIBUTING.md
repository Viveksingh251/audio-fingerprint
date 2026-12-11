# Contributing

Thanks for helping improve `audio-fingerprint-shazam`! This guide covers
setup, conventions, and what a good pull request looks like.

## Development setup

```bash
git clone <your fork>
cd audio-fingerprint-shazam
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"
cp .env.example .env
make test                     # or: pytest -q
```

Python **3.11+** is required. The test suite is self-contained — all audio
is synthesized in fixtures, no assets or network needed; the full run takes
under two minutes.

## Common commands (see the `Makefile`)

| Command | What it does |
|---|---|
| `make install` | Editable install with dev extras |
| `make test` | Full test suite |
| `make lint` | ruff over `src` and `tests` |
| `make typecheck` | mypy |
| `make check` | lint + typecheck + tests |
| `make index-sample` | Generate + index the sample library |
| `make run-api` | uvicorn on port 8000 with reload |
| `make run-demo` | Streamlit demo |

## Project layout conventions

* Package lives under `src/afshazam/` — stages are layered
  `audio → signal → fingerprint → database → matching`, with
  `pipelines/`, `api/`, `cli/`, `demo/` composing them. New DSP code
  belongs in its stage's package; cross-stage glue goes in `pipelines/`.
* **Config**: every tunable is a validated field in `config.py`, exposed
  via env/.env. Never read `os.environ` directly in feature code.
* **Logging**: `from ..logging_setup import get_logger` — structured JSON
  with `extra={...}` key/values, no f-strings in log messages.
* Heavy numeric paths should be vectorized NumPy; Python loops are
  acceptable only over small collections (peaks, matches).

## Testing conventions

* Every new feature ships with tests; bug fixes ship with a failing-test-
  first commit.
* Touching DSP parameters? Add a case to `tests/test_comprehensive.py`
  (sine-wave peak positions, determinism, noise robustness).
* Touching the matcher? Cover both a positive match and a noise
  no-match case.
* DB tests use the shared `repo` fixture (per-test temp SQLite) — never
  point tests at the real database.
* API tests use the `client` fixture with dependency overrides.

## Code style

* ruff with `line-length = 100` (`make lint` before every push).
* Type hints everywhere; `from __future__ import annotations` at top.
* Docstrings: first line imperative, explain *why* over *what*.
* Commits: short imperative subject (`peaks: replace min filter with
  scipy.ndimage`), details in the body.

## Pull request checklist

- [ ] `make check` passes locally (lint + typecheck + tests)
- [ ] New/changed parameters are documented in `docs/PARAMETERS.md`
- [ ] Behavior changes are reflected in `docs/ALGORITHM.md` or
      `docs/PRODUCTION.md` when they affect accuracy/performance claims
- [ ] No new dependencies without justification (core should stay
      numpy/scipy/sqlalchemy/fastapi)
- [ ] Fingerprint-space changes call out the re-index requirement
- [ ] Public API changes update the FastAPI OpenAPI docs (docstrings)

## Reporting bugs

Include: version (`afshazam --version`), settings dump
(`afshazam stats`), a minimal repro (audio snippet + query), and the
matched output (`is_match`, confidence, timings). For recognition-quality
reports, state the SNR conditions and preset — see PRODUCTION.md §7.
