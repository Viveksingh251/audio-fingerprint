# audio-fingerprint-shazam

A Shazam-like music recognition system based on audio fingerprinting:
spectrogram peak extraction + combinatorial hashing (the classic
Wang 2003 / Dejavu-style approach), exposed as a FastAPI service with an
offline indexing pipeline and a Streamlit demo.

## High-level architecture

```
                ┌─────────────┐      ┌──────────────────┐
  audio file ──▶│   audio     │─────▶│     signal       │
  / mic stream  │ loader      │ mono │  STFT -> abs     │
                │ (resample,  │ 16k  │  magnitude       │
                │  normalize) │      │  spectrogram     │
                └─────────────┘      └────────┬─────────┘
                                              │ log-spectrogram
                                              ▼
                                     ┌──────────────────┐
                                     │   fingerprint    │
                                     │  peak finding    │
                                     │  (2D local max)  │
                                     │  pair/hash gen   │
                                     └────────┬─────────┘
                                              │ (hash, t_offset) pairs
                                              ▼
        ┌───────────────────────┐    ┌──────────────────┐
        │     matching          │◀───│     database     │
        │  histogram of         │    │  SQLite/Postgres │
        │  (track_id, Δt) votes │    │  hash tables +   │
        │  -> best track        │    │  track metadata  │
        └───────────┬───────────┘    └──────────────────┘
                    ▼
             ┌─────────────┐     ┌─────────────────┐
             │  api (Fast) │     │  cli / demo     │
             │  /index     │     │  index a folder │
             │  /recognize │     │  recognize a file│
             └─────────────┘     └─────────────────┘
```

### Pipeline stages (each independently testable)

1. **audio** — decode any input (file/mic bytes) to mono float32, resample to
   the configured rate (22 050 Hz by default), normalize. No fingerprinting
   logic lives here.
2. **signal** — windowed STFT → magnitude spectrogram → log compression.
   Pure NumPy/SciPy; testable against reference frames.
3. **fingerprint** — find spectral peaks (local maxima above a time/frequency
   adaptive threshold), build combinatorial hashes by pairing each peak with
   up to `FAN_VALUE` later peaks within a `TARGET_ZONE` window. Hashes are
   64-bit integers `(f1, f2, Δt)`.
4. **database** — SQLAlchemy models for `tracks` and `fingerprints`
   (hash → list of `(track_id, t_offset)`). Supports SQLite (default) and
   PostgreSQL; optional Redis cache of hot hashes.
5. **matching** — lookup candidate hashes, compute `(track_id, Δt)` vote
   histogram, return top matches with confidence.
6. **api** — thin FastAPI layer: `POST /index/song`, `POST /recognize`,
   `GET /songs`, `GET /songs/{id}`, `DELETE /tracks/{id}`, `GET /health`
   (plus API keys, rate limiting and request IDs — see the production guide).
7. **cli / demo** — `afshazam index <dir>`, `afshazam recognize <file|--mic>`,
   `afshazam list-songs`, `afshazam stats`; Streamlit app for drag-and-drop
   recognition with mic recording and peak visualization.

## Documentation

| Doc | Contents |
|-----|----------|
| [docs/ALGORITHM.md](docs/ALGORITHM.md) | How the pipeline works, stage by stage |
| [docs/PARAMETERS.md](docs/PARAMETERS.md) | Every parameter: what it controls, recommended values |
| [docs/PRODUCTION.md](docs/PRODUCTION.md) | Performance, parallel indexing, LSH, auth, presets, accuracy vs. noise |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Future improvements: landmarks, embeddings, quantization, DB scaling |
| [docs/VERIFICATION.md](docs/VERIFICATION.md) | Post-clone verification checklist (3 min, all steps runnable) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Dev setup, testing conventions, PR checklist |
| [examples/](examples/) | Demo package: 3 synthetic songs, 7 known-answer queries, one-command verify |

## Layout

```
audio-fingerprint-shazam/
├── README.md
├── pyproject.toml
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── .gitignore
├── data/
│   ├── index/          # songs to index offline
│   └── queries/        # sample query snippets
├── src/afshazam/
│   ├── config.py       # pydantic-settings Settings
│   ├── audio/          # loader.py, preprocessing.py
│   ├── signal/         # windows.py, stft.py, spectrogram.py
│   ├── fingerprint/    # peaks.py, hashing.py, fingerprinter.py
│   ├── database/       # models.py, session.py, repository.py
│   ├── matching/       # matcher.py
│   ├── api/            # main.py, routes/, schemas.py, dependencies.py
│   ├── cli/            # main.py (click/typer)
│   ├── demo/           # streamlit_app.py
│   └── pipelines/      # index_pipeline.py, recognize_pipeline.py
└── tests/              # unit + integration tests
```

## Quickstart

```bash
# 1. Install (Python 3.11+)
python -m venv .venv && .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env

# 2. The demo package: 3 synthetic songs -> index -> verify 7 known answers
python examples/make_demo_package.py      # generates data/demo/ + known_answers.json
python examples/run_demo.py               # indexes + verifies; expect 7/7 checks

# 3. Or use the CLI / UI directly
afshazam index data/demo/library
afshazam recognize data/demo/queries/q_midnight_drive_clean.wav
make run-api        # FastAPI on :8000
make run-demo       # Streamlit on :8501

# 4. Full post-clone verification (3 min)
#    See docs/VERIFICATION.md
make check
```

```bash
# Docker
docker compose up --build
```

## Configuration

All knobs live in `src/afshazam/config.py` and can be overridden via
environment / `.env` — see `.env.example`.

## References

- Wang, A. (2003). *An Industrial Strength Audio Search Algorithm* (Shazam).
- Ellis, D. *A Phase Vocoder in Matlab* (STFT conventions).
- The open-source `dejavu` project.

## License

MIT

## Production deployment

See [docs/PRODUCTION.md](docs/PRODUCTION.md) for the full operations guide:
performance profile and the 2× pipeline speedup, parallel indexing
(`workers=N`), optional LSH bucketing for very large catalogs, API keys +
rate limiting + request IDs, quality/speed presets (`fast` / `balanced` /
`accurate`), memory budgets for long songs, and measured accuracy versus
recording noise level.
