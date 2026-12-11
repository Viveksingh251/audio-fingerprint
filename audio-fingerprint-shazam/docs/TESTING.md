# Testing & Debugging Guide

Everything you need to run, extend and troubleshoot the test suite and the
pipeline-debugging toolkit.

---

## 1. Running tests

```powershell
pip install -e ".[dev]"        # once
pytest tests/unit/test_peak_finding.py -v   # one file
make test-unit                    # make targets (Git Bash/WSL) or run pytest directly
```

| Make target | What it runs |
|---|---|
| `make test` | full structured suite (unit + integration + e2e + api) |
| `make test-unit` | `tests/unit` — fast, isolated |
| `make test-integration` | pipeline tests (indexing / recognition) |
| `make test-e2e` | full flow + FastAPI TestClient tests |
| `make test-perf` | benchmarks & robustness (`-s` prints timing tables) |
| `make coverage` | suite with coverage; HTML report in `htmlcov/` |
| `make fixtures` | regenerate deterministic WAV fixtures |

### Markers

Tests carry markers declared in `pyproject.toml`:

`unit`, `integration`, `e2e`, `api`, `noise`, `performance`, `slow`, `gpu`, `debug`.

Select with `-m`, e.g. run everything except slow tests:

```powershell
pytest -m "not slow and not performance"
```

`performance` tests are **excluded from `make test`** (they live in
`tests/performance` and are additionally marked `slow`). CI runs the
structured suite only; benchmarks run on demand or on a nightly job.

---

## 2. Layout

```
tests/
├── unit/                 one file per core module (fast, no shared state)
├── integration/          load → fingerprint → store / recognize flows
├── e2e/                  full library round trips + FastAPI endpoints
├── performance/          benchmarks, noise-accuracy curves, memory checks
├── fixtures/
│   ├── audio/            checked-in deterministic WAVs (see manifest)
│   ├── expected/         fixtures_manifest.json (input reference)
│   └── generate_fixtures.py
├── utils/
│   ├── audio_generator.py  sines, mixes, chirps, noise, reverb, songs
│   └── debug_helpers.py    plotting + intermediate dumps
└── conftest.py           env isolation, repo fixture, wav_factory, ...
```

Every test gets a **clean temporary SQLite database** (conftest sets
`DATABASE_URL` before imports) — tests never touch `data/fingerprints.db`.

---

## 3. Test-audio generators (`tests/utils/audio_generator.py`)

| Generator | Purpose |
|---|---|
| `sine_wave(f, dur)` | pure tone — spectrogram-bin assertions |
| `sine_mix([...])` | harmonic chords |
| `chirp(f0, f1, dur)` | broadband sweep |
| `white_noise / pink_noise` | "unknown song" negatives |
| `silence / near_silence` | silent edge cases |
| `add_white_noise(sig, snr_db)` | noise robustness at exact SNR |
| `add_reverb` | simple comb-filter reverb |
| `change_speed / change_volume` | speed & gain distortions |
| `structured_song` | deterministic 4-section mini-song |
| `write_wav` | 16-bit PCM persistence |

All are seeded → byte-identical across runs.

---

## 4. Debugging toolkit

### CLI

```powershell
python -m debug.recognize path/to/query.wav --show-plots
python -m debug.recognize path/to/query.wav --dump-dir dumps -v
python -m debug.inspect dumps/<name> --plot
```

`debug.recognize` prints per-stage statistics + timings (samples, peak
density, hash count, match candidates), saves every intermediate to
`--dump-dir`, and optionally renders figures.

### From Python / tests (`tests/utils/debug_helpers.py`)

```python
from tests.utils import debug_helpers as dbg

dbg.plot_waveform_spectrogram_peaks(samples, rate, peaks, save_path="dbg.png")
dbg.plot_constellation(peaks, save_path="constellation.png")
dbg.plot_time_delta_histogram(query_hashes, db_hits, save_path="dthist.png")
dbg.dump_pipeline_state("dumps", name="run1", samples=..., s_db=..., peaks=..., hashes=...)
```

`dump_pipeline_state` writes `samples.npy`, `spectrogram.npy`,
`peaks.npy`, `hashes.npy` + `meta.json`; `debug.inspect` reloads them.

### Logging toggles

```powershell
# per-stage debug logs for the whole pipeline
$env:LOG_LEVEL="DEBUG"; uvicorn afshazam.api.main:app --reload
# or in code:
from afshazam.logging_setup import get_logger; get_logger("afshazam.fingerprint").setLevel("DEBUG")
```

---

## 5. Diagnosing common failures

### No peaks found (`EmptyFingerprintError: silent` / 0 peaks)
1. Check the waveform: `dbg.plot_waveform_spectrogram_peaks(samples, rate)`.
   Flat line → silence or a bad decode (gain near zero).
2. Peak threshold too high? Default `peak_threshold_db=-20` is relative to
   the spectrogram max, but a floor at the noise floor kills quiet music —
   lower it or switch `threshold_mode="local_mean"`.
3. Clip shorter than 0.25 s cannot fingerprint by design
   (`MIN_QUERY_SECONDS`).

### Very few peaks / sparse constellation
- Window too large for the content (raise `hop_length` overlap, or lower
  `n_fft` for percussive material).
- `top_n_per_frame` / `top_n_per_band` caps set too tight.
- Compare density: `len(peaks) / n_frames` should be roughly ≥ 0.3/frame
  for music at default settings.

### Low confidence / "no match" for a song you indexed
1. Run the query through `python -m debug.recognize query.wav` — the
   stage-5 printout tells you whether `matched_hashes == 0` (nothing in the
   DB matches) or votes exist but scatter.
2. `matched_hashes == 0` → different DSP settings between index and query
   time (`sample_rate`, `n_fft`, `hop_length`), or the track truly isn't
   indexed (`afshazam` CLI `tracks` list).
3. Votes exist but low confidence → inspect the Δt histogram
   (`dbg.plot_time_delta_histogram`). One sharp spike = good; smeared
   spikes = noise or timing drift. Consider `tolerance=2`.

### Wrong match
- Two songs too similar (same dominant tones) → check the Δt histograms of
  both candidates; a true match has a single dominant bin.
- Speed-perturbed queries pitch-shift the constellation; only near-±2 %
  survives hashing — that is by design (see noise tests).
- `match_max_candidates` cap truncating lookups on huge libraries → raise
  `settings.match_max_candidates`.

### Database-related failures
- Tests failing with "no such table" → the conftest env vars must be set
  *before* importing `afshazam` (they are; don't import the package at
  module top-level in test helpers).
- Lookup slow → verify the covering index `(hash, track_id, offset)` exists
  (`alembic upgrade head`).

### Failed-test artifacts
Tests that touch the pipeline write debug dumps under
`tests/.debug_dumps/` on demand; inspect with
`python -m debug.inspect tests/.debug_dumps/<name> --plot`.

---

## 6. CI notes

- `.github/workflows/ci.yml` runs lint, typecheck and the structured suite;
  add `make coverage` there for coverage gates.
- The suite is Windows-safe (no POSIX-only calls); benchmark tests use
  generous ceilings so slow CI machines don't flake.
