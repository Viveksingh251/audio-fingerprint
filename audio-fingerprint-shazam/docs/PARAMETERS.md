# Parameters Reference

Every knob, what it controls, its default, and when to change it. All are
overridable via environment variables or `.env` (names are the uppercased
field names from `src/afshazam/config.py`).

## Quality presets (start here)

`QUALITY_PRESET` sets a coherent bundle of DSP parameters:

| Preset | sample_rate | n_fft | win | hop | Cost | Use |
|---|---:|---:|---:|---:|---:|---|
| `fast` | 8 000 | 1024 | 1024 | 512 | ~0.15× | Mobile/edge, clean audio |
| `balanced` | 22 050 | 4096 | 4096 | 512 | 1× | Default, general use |
| `accurate` | 44 100 | 8192 | 8192 | 256 | ~7× | Noisy venues, max recall |

Individual env vars (e.g. `N_FFT=2048`) always win over the preset.
**Changing any DSP parameter changes the fingerprint space — re-index.**

## Audio / DSP

| Parameter | Default | Controls | Tune when |
|---|---:|---|---|
| `sample_rate` | 22050 | Analysis rate; everything downstream | `accurate` preset or 8 kHz-only sources |
| `n_fft` | 4096 | FFT size → frequency resolution (≈5.4 Hz/bin) | Smaller (1024–2048) for faster/more time-precise; larger for pitch-dense music |
| `win_length` | 4096 | Window length (≤ n_fft; smaller = smoother spectra) | Rarely separate from n_fft |
| `hop_length` | 512 | Time resolution (43 fps); also density of hashes | Smaller (256) for short/noisy queries; larger (1024) to shrink the DB ~2× |
| `window` | hamming | Spectral leakage control | `hann` slightly narrower main lobe; never `box` for music |

## Peak finding

| Parameter | Default | Controls | Tune when |
|---|---:|---|---|
| `peak_threshold_db` | −20 | Absolute floor below the recording's own peak (dB) | Raise (−15) for very noisy sources; lower (−25) for quiet/low-dynamic content |
| `peak_neighborhood_size` | 10 | Local-max radius (frames × bins); bigger = sparser, more reliable peaks | 6–8 for short queries (more peaks per second) |
| `min_peak_distance` | 3 | Legacy symmetric radius fallback | Leave at default |
| `top_n_per_frame` | — (off) | Cap peaks per time frame | Set 3–5 to bound DB density on dense mixes |
| `top_n_per_band` + `freq_bands` | — (off) | Cap per frequency band (6 bands default) | Set to keep bass drops from dominating |

## Hashing

| Parameter | Default | Controls | Tune when |
|---|---:|---|---|
| `fan_value` | 5 | Target peaks paired per anchor → hashes/peak | Raise to 8–10 for noisy sources (more redundancy, ~2× DB); lower to 3 to shrink DB |
| `min_hash_time_delta` | 1 | Minimum Δt between paired peaks | Raise to 2 to skip near-duplicate pairs |
| `max_hash_time_delta` | 200 | Maximum Δt (≈4.6 s span) | Larger = more distinctive hashes but more DB rows |
| `target_zone_size` | 200 | Zone horizon (≤ max delta) | Keep ≥ max_hash_time_delta (validated) |

Per-song DB footprint at defaults: ~1–2 MB; halve via `hop_length=1024`
or `fan_value=3`.

## Matching

| Parameter | Default | Controls | Tune when |
|---|---:|---|---|
| `match_min_confidence` | 0.35 | Acceptance gate: `aligned_votes / query_hashes` | 0.2–0.3 for recall-biased deployments (more false matches); 0.5+ for precision-biased |
| `match_delta_tolerance` | 0 | ± frames around the Δt histogram peak | 1–2 for noisy recordings / resampled queries; costs a little discrimination |
| `match_min_aligned_hashes` | 7 | Minimum coherent votes for any candidate | Raise for large catalogs (more evidence per claim); lower for tiny catalogs / very short queries |
| `match_max_candidates` | 5000 | DB rows scanned per query (cost bound) | Raise for very large catalogs with slow storage |

## API / infrastructure

| Parameter | Default | Controls | Tune when |
|---|---:|---|---|
| `api_max_upload_mb` | 25 | Upload size cap | Raise for long file indexing |
| `cors_origins` | `*` | Allowed browser origins | Always set explicit origins in production |
| `api_keys` | (empty) | API-key auth (disabled when empty) | Always set in production |
| `rate_limit_per_minute` | 0 (off) | Per-key/IP request budget | Set for public deployments |
| `redis_enabled` / `redis_url` / `redis_ttl_seconds` | false / localhost / 3600 | Hot-hash cache in front of SQL | Multi-instance deployments with shared Redis |
| `database_url` | derived SQLite | Any SQLAlchemy URL | PostgreSQL for concurrency |
| `fingerprint_db_path` | `data/fingerprints.db` | Default SQLite location | — |

## App / logging

| Parameter | Default | Controls |
|---|---:|---|
| `app_env` | dev | dev / test / prod (JSON logs when not dev) |
| `log_level`, `log_json` | INFO / true | Verbosity and format |
| `quality_preset` | balanced | See top of page |

## Suggested starting points by deployment

* **Quiet listening-room recognition (phone mic):** defaults (balanced),
  5 s queries.
* **Noisy bar / event venue:** `QUALITY_PRESET=accurate`,
  `match_delta_tolerance=2`, `fan_value=8`, 10 s queries.
* **Cheap VPS, 100k-song catalog:** `hop_length=1024`, `fan_value=3`,
  PostgreSQL, Redis cache on, `match_max_candidates=20000`.
* **Mobile on-device:** `QUALITY_PRESET=fast`, `fan_value=4`,
  `match_min_confidence=0.3` (fewer hashes → lower natural confidence).
