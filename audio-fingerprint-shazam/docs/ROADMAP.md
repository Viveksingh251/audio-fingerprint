st # Roadmap — Future Improvements

Robustness fixes implemented in this pass are in the codebase; the items
below are the documented, prioritized next steps, ordered by expected
impact vs. effort.

## 1. Landmark-based fingerprints (near-term, high impact)

**Idea.** The current constellation pairs *every* peak with up to
`fan_value` neighbors, so hash volume scales as `peaks × fan_value`.
The landmark approach (Bellette & Symes; Google's audfingerprint work)
instead selects a few *distinctive* anchor peaks (highest contrast, wide
neighborhood, stable across renders) and pairs each only with its nearest
target — fewer, far more discriminative hashes.

* **DB size:** ~3–5× smaller for the same recall.
* **Query speed:** fewer lookups per query (the biggest matching cost).
* **Noise:** higher-contrast anchors survive better.
* **How to add:** a `peak_quality` scorer in `peaks.py` + a `mode="landmark"`
  in `generate_hashes`. Backward-compatible: store a fingerprint *version*
  column so old and new libraries coexist.

## 2. Neural audio embeddings as a complementary path (mid-term)

**Idea.** A small CNN (e.g. a distilled PANNs / NEAT-style network) maps
each ~1 s mel-spectrogram patch to a 64–256-d embedding. Fingerprint
matching stays the *primary* path (exact, explainable, tiny index);
embeddings handle its blind spots:

* **Pitch-shifted / time-stretched covers** — the current hash pipeline
  breaks at ±1 semitone; embeddings tolerate ~±10%.
* **Ranking ambiguity** — when hash voting returns two close candidates,
  embedding distance breaks the tie.
* **Near-duplicate detection** (remixes, reuploads).

* **How to add:** a `afshazam/embedding/` package (onnxruntime dependency,
  not torch), embeddings stored in a parallel table with a small
  vector-similarity scan (a brute-force cosine over 100k tracks is fine —
  256 floats × 100k = 100 MB).
* **Cost:** model ~5 MB quantized, ~20 ms/patch CPU.

## 3. Mobile-friendly quantized models (mid-term)

**Idea.** Two complementary deliverables:

* **Quantized DSP** — the STFT/peaks path already runs in float32; a
  fixed-point variant (int16 samples → int32 accumulators) saves ~50%
  RAM on constrained devices. The constellation output must remain
  bit-identical, verified against the determinism suite.
* **On-device model** — export the embedding model (item 2) to int8 via
  ONNX quantization (~2 MB), run the *whole* query path on-device and
  ship only the embedding (not audio) to the server for the final
  lookup — a privacy win and an offline-first UX.

* **What the repo already does right:** `QUALITY_PRESET=fast` (8 kHz /
  1024-pt FFT) is the right fingerprint space for such clients; see
  PARAMETERS.md for the DB-side pairing.

## 4. Scaling the hash database to millions of songs (long-term)

Order of attack, per PRODUCTION.md §3 and measured bottlenecks:

1. **PostgreSQL + partitioning** — partition the fingerprint table by
   `hash % 64` (or by track-id ranges); each partition stays in cache.
   Already supported by SQLAlchemy; add an Alembic migration set.
2. **LSH bucketing (implemented, optional)** — in-memory bucket layer for
   read-heavy serving; refresh after bulk indexing.
3. **Sharded read replicas** — the matcher is read-only at query time;
   N replicas × partitioning covers millions of songs at <50 ms p99.
4. **Compression** — pack `(hash, track_id, offset)` into a single
   BIGINT and delta-encode sorted offsets per hash group: ~4× smaller
   rows, more hashes per cache page.
5. **Two-tier matching** — a coarse pass on a 1/16 subsample of hashes
   (higher fan-out, fewer anchors) to pick ~100 candidate tracks, then an
   exact pass restricted to those tracks' partitions. ~10× query cost
   reduction at a small, tunable recall cost.

## 5. Smaller, already-scoped improvements

* **Landmark mode for the API** — `POST /index/song?strategy=landmark`.
* **Confidence calibration** — fit a logistic map from raw vote counts to
  a probability using the demo known-answers set (currently a ratio).
* **Fingerprint versioning** — a `fp_version` column on tracks so
  migrations across DSP presets become possible (today: re-index).
* **Streaming recognition** — sliding-window recognition over a
  WebSocket (`POST /recognize/stream`): fingerprint 2 s windows with 0.5 s
  hop for real-time identification.
* **ID3/metadata reading** — `mutagen` for title/artist/album on index
  (currently filename-derived titles).
* **CLI `--json` output** for `recognize`/`stats` for scripting.
