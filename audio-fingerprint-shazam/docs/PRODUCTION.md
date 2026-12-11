# Production Guide

Operations-facing documentation: performance characteristics, quality/speed
configuration, memory budgets, and expected accuracy under real-world
recording conditions.

## 1. Performance profile (what the pipeline costs)

Timings on one core (Python 3.11, 10 s of 22.05 kHz audio, balanced preset):

| Stage                        | Before optimization | After optimization |
|------------------------------|--------------------:|-------------------:|
| STFT (incl. framing/window)  |             0.169 s |            ~0.13 s |
| Peak finding (constellation) |             0.376 s |            0.113 s |
| Hashing (fan-out)            |             ~0.01 s |            ~0.01 s |
| **Total**                    |           **0.552 s** |        **0.267 s** |

The profile (cProfile, cumulative) showed peak finding was 68% of the
pipeline — the sliding-window max/min filters. Two fixes:

1. **scipy.ndimage maximum/minimum filters** replaced the NumPy
   sliding-window implementation (C-optimized separable reduce) → 3.3×
   faster peak finding, bit-identical peaks.
2. **float32 STFT input** halves FFT memory bandwidth; peak picking is
   scale-invariant so accuracy is unaffected (the determinism and
   sine-peak test suites confirm identical behavior).

Matching is already vectorized (sorted `Δt` histogram + `searchsorted`
window sums) and dominated by database lookups, not CPU.

## 2. Parallel indexing for large libraries

```python
from afshazam.pipelines.index_pipeline import index_directory
index_directory("music/", repo, recursive=True, workers=4)
```

Design: workers fingerprint files in **processes** (the DSP is CPU-bound
and releases no GIL), while the parent process performs all DB writes
**serially** — safe for SQLite, which does not tolerate concurrent writers.
Each worker returns `(path, sha256, hash tuples, duration)` and the parent
handles dedup + insertion, so results are identical to sequential indexing.

* Use `workers ≈ CPU cores` for large libraries (hundreds of files).
* For small libraries keep the default (`workers=None`, sequential) —
  process spawn/IPC overhead dominates below ~10 files.
* On Windows, workers must be importable module-level functions
  (they are: `_fingerprint_for_index`).

## 3. LSH bucketing (optional, very large catalogs)

The exact inverted index (`hash → (track, offset)` rows) is O(1) and
always correct; it only becomes a bottleneck when the table exceeds the
database page cache (roughly tens of millions of rows). For that regime
`afshazam.matching.lsh` provides an in-memory bucket layer:

```python
from afshazam.matching.lsh import BucketedHashIndex, estimate_bucket_shards

index = BucketedHashIndex(n_buckets=estimate_bucket_shards(total_rows), probes=0)
buckets = index.build(rows)              # (hash, track_id, offset) rows
hits = index.lookup(buckets, query_hashes)
```

* Fingerprints are exact 56-bit integers, so bucketing is lossless for
  the rows loaded — recall loss comes only from `probes=0` skipping
  neighbor buckets (set `probes=1` to widen).
* 25 000 rows/bucket is the default target; each bucket fits in cache.
* Build once at startup, refresh after bulk indexing.

## 4. API hardening

### Authentication
Set `API_KEYS=key1,key2` (env or `.env`). Clients send
`Authorization: Bearer <key>` or `X-API-Key: <key>`; `/health`, `/docs`,
`/openapi.json` stay public. Missing/wrong key → `401` with
`WWW-Authenticate: Bearer`. **Empty (default) disables auth** — always set
keys in production.

### Rate limiting
`RATE_LIMIT_PER_MINUTE=60` → sliding-window limiter per API key (per IP
when auth is off). Exceeding it returns `429` with `Retry-After`. The
window is in-process — for multi-worker uvicorn deployments put a shared
limiter (Redis, nginx `limit_req`) in front.

### Request IDs
Every response carries `X-Request-ID` (echoing the client's if provided).
The id is bound to a `contextvars` token, so **every log line emitted
while serving that request includes `"request_id"`** — one grep joins a
user report to the full log trail.

### Middleware order
Starlette runs the last-added middleware first; the app adds
`RequestID → RateLimit → APIKey → CORS`, producing the runtime chain
`CORS → APIKey → RateLimit → RequestID` so the limiter sees per-key
budgets and IDs exist on both requests and 401/429 responses.

## 5. Quality / speed presets

Set `QUALITY_PRESET` (env) to trade fingerprint fidelity for CPU/memory:

| Preset     | sample rate | n_fft | hop | Hz/bin | Δt resolution | Relative cost | Use case |
|------------|------------:|------:|----:|-------:|--------------:|--------------:|----------|
| `fast`     | 8 kHz       | 1024  | 512 | 7.8 Hz | 64 ms         | ~0.15×        | Mobile/edge, clean studio audio |
| `balanced` | 22.05 kHz   | 4096  | 512 | 5.4 Hz | 23 ms         | 1× (default)  | General server deployment |
| `accurate` | 44.1 kHz    | 8192  | 256 | 5.4 Hz | 5.8 ms        | ~7×           | Noisy venues, phone mics, max recall |

Notes:

* Explicit env vars (`N_FFT=…`) always win over the preset.
* Presets change the fingerprint space: **re-index your library** after
  switching; a query fingerprinted with one preset cannot match a DB
  fingerprinted with another.
* `fast` keeps 5.4–7.8 Hz/bin which is enough for musical pitch content;
  its main loss is time precision (64 ms hop), which mainly hurts
  offset reporting, not identification.

## 6. Memory considerations for long songs

Per-minute fingerprint footprint (balanced preset): ~2 900 frames × 2 049
bins. Keep these facts in mind:

* **The dB spectrogram of a 5-minute song is ~24 MB (float64)** — it is
  held transiently inside `fingerprint_samples` and dropped after peaks
  are extracted; it is *not* retained in the DB or in the index pipeline.
  Peak + hash data for the same song is only ~1–2 MB.
* Memory peaks at `spectrogram()`: input frames view + float32 STFT +
  complex128 spectrum + magnitude + dB copy ≈ 6× one-minute slices in
  flight. For hour-long inputs, chunk:
  `load in blocks → fingerprint each block → concatenate hashes` (hash
  generation is purely local between neighboring peaks, so chunking with
  ≥ `target_zone_size` (200 frames ≈ 4.6 s) of overlap loses nothing).
* **The matcher loads only query-sized data.** Recognition memory is
  independent of catalog size because lookups fetch only matching rows.
* Parallel indexing holds one spectrogram per worker at a time (~5 MB
  each with balanced preset) — budget `workers × 50 MB` RAM headroom.

## 7. Expected accuracy vs. recording quality

The matcher needs **≥ ~7 aligned hash votes** (default
`match_min_aligned_hashes`) agreeing on the same `Δt` offset, out of
roughly 120–350 hashes per second of query audio. Confidence is
`aligned_hashes / query_hashes`.

Measured on the synthetic test library (clean sine-based songs):

| Condition                                   | Result |
|---------------------------------------------|--------|
| Clean 1.5 s excerpt, gain 0.5×              | match, high confidence |
| + white noise at 5% of signal amplitude     | match |
| + white noise at 8–10%, gain 1.5×           | match (tolerance ±1 frame) |
| Coarse 12-level quantization (codec stress) | match |
| Pure noise, any amplitude                   | no match (no false positives) |

Rules of thumb for real recordings:

* **SNR ≥ 15 dB** (quiet room, phone mic near speaker): 3–5 s queries
  match reliably.
* **SNR 5–15 dB** (music over conversation, car): use 5–10 s queries and
  the `accurate` preset; expect confidences in the 0.2–0.4 band.
* **SNR < 5 dB** (loud venue echo, heavy distortion): fingerprints
  survive only partially — matches become intermittent below ~1 000 Hz
  content; raise `match_max_candidates` and lower
  `match_min_confidence` consciously (false-match risk grows).
* **Duration**: below ~1.5 s there may be too few *aligned* votes even
  when many hashes match; 5 s is the sweet spot, 10 s for hostile audio.
* **Sample rate / codec**: 128 kbps MP3 / AAC is nearly transparent to
  the fingerprint (peak positions survive); 8 kbps telephony codecs are
  not — use the `fast` preset to match 8 kHz-bandwidth queries.

Tuning levers, in order of impact: query duration → `quality_preset` →
`match_delta_tolerance` (raise to ±2 for noisy sources) →
`match_min_confidence` (0.2–0.35 balances recall vs. false matches) →
`fan_value` (more pairs = more noise resilience, bigger DB).
