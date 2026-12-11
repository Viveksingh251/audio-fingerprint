# Verification Checklist

Run this after cloning the repo (or after pulling changes) to confirm the
whole system works on your machine. Every step should pass; if one fails,
the "if it fails" note points at the likely cause.

Total time: **~3 minutes**.

## 0. Prerequisites

- [ ] Python **3.11+** (`python --version`)
- [ ] A shell in the repo root (`audio-fingerprint-shazam/`)

## 1. Install

```bash
make install          # pip install -e ".[dev]"
```

- [ ] Installs without errors (numpy, scipy, soundfile, librosa,
      sqlalchemy, fastapi, uvicorn, click, rich, streamlit).

*If it fails:* check you're in a virtualenv and that `pip` is ≥ 23.

## 2. Test suite

```bash
make test             # pytest -q
```

- [ ] **248+ tests pass, 0 failures** (takes ~1–2 min). Includes:
  - unit tests for every pipeline stage,
  - the **known-answers regression set** (`tests/test_demo_regression.py`,
    5 tests) that recognizes each demo song by name,
  - performance smoke tests, API tests, production-concern tests.

*If it fails:* note which test file — `test_demo_regression.py` failures
mean recognition accuracy regressed (see step 4 for the data flow);
`test_api.py` failures usually mean a dependency version mismatch.

## 3. Lint & types

```bash
make lint             # ruff check src tests
```

- [ ] No new errors (a handful of pre-existing `B008`/`BLE001` warnings in
      the API layer are accepted FastAPI idioms).

## 4. Demo package: generate → index → verify (the full loop)

```bash
python examples/make_demo_package.py   # generates data/demo/
python examples/run_demo.py            # indexes + verifies 7 known answers
```

- [ ] `make_demo_package.py` writes `data/demo/library/*.wav` (3 songs),
      `data/demo/queries/*.wav` (7 excerpts) and `known_answers.json`.
- [ ] `run_demo.py` prints **`7/7 checks passed`** with confidences ≥ ~60%:
      three clean excerpts, two noisy excerpts, one quiet (0.25× gain)
      excerpt — all matching their source song by name — and one pure-noise
      query correctly *not* matching anything.

*If it fails:* delete `data/` and regenerate (settings may have changed —
the fingerprints and manifest must match your `QUALITY_PRESET`).
`python examples/run_demo.py --strict` additionally requires ≥40%
confidence on every match.

## 5. CLI end-to-end

```bash
afshazam list-songs                   # shows 3 demo songs
afshazam recognize data/demo/queries/q_midnight_drive_clean.wav
afshazam recognize data/demo/queries/q_unknown_noise.wav
```

- [ ] First command matches `midnight_drive` with a confidence and
      offset; second correctly reports no match.
- [ ] `afshazam stats` shows tracks, total fingerprints, backend, DSP knobs.

*If it fails:* confirm `data/` exists and you ran the indexing in step 4
in the same working directory (the SQLite DB is `data/fingerprints.db`).

## 6. API service

```bash
make run-api          # uvicorn on :8000
# in another shell:
curl http://localhost:8000/health
curl -F "file=@data/demo/queries/q_crystal_waltz_clean.wav" http://localhost:8000/recognize
```

- [ ] `/health` returns `"status": "ok"` with `database_ok: true`.
- [ ] `/recognize` returns `is_match: true` for `crystal_waltz`.
- [ ] Responses carry an `X-Request-ID` header.

*If it fails:* port 8000 may be taken — change `--port`; with
`API_KEYS` set in `.env`, add `-H "X-API-Key: <key>"`.

## 7. Web demo

```bash
make run-demo         # streamlit on :8501
```

- [ ] Three tabs render: Index, Recognize (upload **or mic record**),
      Explore; the spectrogram+peaks plot appears for a query.

## 8. Known-answers test set (regression anchor)

The ground truth lives in two places that must stay in sync:

* `examples/make_demo_package.py` → `QUERY_SCHEDULE` (source of truth)
* `data/demo/known_answers.json` (generated manifest)

- [ ] `pytest tests/test_demo_regression.py -q` → **5 passed** in ~2 s
      (renders the catalog in-memory; no `data/` dependency).

To extend: add a row to `QUERY_SCHEDULE` (song, offset, duration, noise,
gain), regenerate, and confirm the new case passes both the CLI verifier
and the pytest suite.

## 9. Optional: quality presets

```bash
QUALITY_PRESET=fast  python examples/run_demo.py
QUALITY_PRESET=accurate python examples/run_demo.py
```

- [ ] Both presets also pass 7/7 (they generate their own data; the
      default `data/` was built with `balanced`, so `run_demo.py`
      regenerates the library under the active preset — this is expected
      and prints a notice).

## Clean up

```bash
make clean            # removes data/ and caches
```

## Summary table

| # | Check | Command | Expected |
|---|---|---|---|
| 1 | install | `make install` | no errors |
| 2 | tests | `make test` | 248+ passed |
| 3 | lint | `make lint` | no new errors |
| 4 | demo loop | `python examples/run_demo.py` | 7/7 checks |
| 5 | CLI | `afshazam list-songs` | 3 songs |
| 6 | API | `curl :8000/health` | `"ok"` |
| 7 | demo UI | `make run-demo` | renders |
| 8 | regression | `pytest tests/test_demo_regression.py` | 5 passed |
