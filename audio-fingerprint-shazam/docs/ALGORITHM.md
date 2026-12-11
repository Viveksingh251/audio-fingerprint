# How the Algorithm Works

This is a walk-through of the full recognition pipeline in plain language,
following the order the code executes it. For exact parameter values see
[PARAMETERS.md](PARAMETERS.md); for performance numbers see
[PRODUCTION.md](PRODUCTION.md).

The core idea (Wang 2003, the Shazam algorithm): a song's *spectral peaks*
form a sparse "constellation" that survives noise, EQ, and lossy
compression far better than raw waveforms or full spectrograms. Pairs of
neighboring peaks — encoded as a single integer per pair — are distinctive
enough to identify one song among millions, and they encode *relative*
time, so a snippet cut from anywhere in the track produces the same
fingerprints as the full song.

## 0. Pipeline overview

```
audio samples ──▶ STFT ──▶ dB spectrogram ──▶ peak picking ──▶ combinatorial hashes
                                                                    │
        query path: hashes ──▶ lookup in DB ──▶ Δt voting ──▶ ranked match
        index path: hashes ──▶ bulk insert into (hash → track, offset) table
```

## 1. Loading and preprocessing (`audio/`)

Everything is decoded to **mono float32 in [-1, 1]** at the configured
sample rate (22 050 Hz by default — band-limited fingerprints don't need
more, and it halves all downstream work vs. 44.1 kHz).

Three quiet but important steps:

* **Downmix** stereo to mono by averaging channels.
* **High-pass filter** (~80 Hz) to remove DC offset and rumble — a constant
  bias would smear low-frequency peaks.
* **Normalize** peak amplitude to 0.95 so quiet recordings and loud ones
  produce identical fingerprints. (Fingerprints use *relative* peak
  positions, so absolute gain never mattered — normalization mainly keeps
  the dB spectrogram's dynamic range stable.)

## 2. Spectrogram (`signal/stft.py`, `signal/spectrogram.py`)

The signal is cut into overlapping frames (4096 samples, 512-sample hop
≈ 88% overlap → 43 fps time resolution) and each frame is windowed with a
**Hamming** window before a 4096-point real FFT.

Why Hamming: its first side-lobe sits ~43 dB below the main lobe, so a
strong tone doesn't spray fake energy across neighboring bins — the peak
constellation stays clean.

The magnitude is converted to a **dB scale relative to the frame peak**.
Human loudness perception is logarithmic, and more importantly: a peak's
*position* is what fingerprints, and dB scaling makes quiet songs'
constellations match loud ones.

## 3. Peak picking (`fingerprint/peaks.py`)

The constellation map is built in two filters:

1. **Local maxima.** A cell survives only if it's the maximum within a
   `(2r+1) × (2r+1)` neighborhood (r = 10 frames × 10 bins by default,
   applied separably with scipy's C-optimized filters). Flat plateaus are
   excluded — a broad energy band is not a "landmark".
2. **Threshold.** Peaks below −20 dB relative to the recording's own peak
   are dropped (noise floor rejection). Optionally the threshold can be
   *adaptive* (`local_mean`/`local_median` modes): each cell is compared
   to the statistics of its own neighborhood, so quiet passages contribute
   as many peaks as loud ones — important when a query was recorded with
   automatic gain control.

Density caps (`top_n_per_frame`, `top_n_per_band` with 6 frequency bands)
keep the constellation uniform: without them, a loud bass drop generates
hundreds of peaks and a quiet vocal bridge generates none, biasing
matching toward the loud sections.

The result is a scatter of a few hundred peaks per second of audio —
roughly 2–5% of all spectrogram cells.

## 4. Combinatorial hashing (`fingerprint/hashing.py`)

Each peak (the *anchor*, `(f1, t1)`) is paired with up to `fan_value = 5`
later peaks (the *targets*, `(f2, t2)`) inside a target zone
`Δt = t2 − t1 ∈ [1, 200]` frames (≈ 23 ms to 4.6 s). Each pair is packed
into a single **56-bit integer**:

```
hash = (f1 << 36) | (Δt << 20) | f2
         f1: 20 bits        Δt: 16 bits      f2: 20 bits
```

The three properties that make this the fingerprint:

* **Specificity.** One peak is meaningless (every song has energy near
  440 Hz); a *pair* with its time delay is a chord-and-rhythm event that
  thousands of songs don't share. 56 bits ⇒ collision probability across
  a billion pairs is negligible.
* **Time-translation invariance.** Because only `Δt` is encoded, not
  `t1`, a hash generated at 2:34 in the song is identical to the same
  musical event cut into a 5-second snippet. This is what allows
  matching *and* locating the snippet inside the track.
* **Redundancy.** Each anchor fans out to 5 targets, so even if noise
  destroys half the peaks, surviving pairs still vote coherently.

At indexing time, duplicates `(hash, t1)` are dropped. Storage: one row
per `(hash, track_id, t_offset)` in an inverted index, ~1–2 MB per song.

## 5. Indexing vs. querying

Both paths call the same three stages above; they differ in what happens
to the hashes:

* **Indexing** (`pipelines/index_pipeline.py`): `mode="index"` —
  deduplicated hashes with `song_id` attached, bulk-inserted. The file's
  SHA-256 is stored so re-indexing the same file is a no-op.
* **Querying** (`pipelines/recognize_pipeline.py`): `mode="query"` — raw
  hashes with no song id, handed straight to the matcher.

## 6. Matching by time-coherent voting (`matching/matcher.py`)

This is the heart of recognition. For each query hash found in the
database, each hit `(track_id, t_db)` contributes a **vote** at

```
Δt = t_db − t_query
```

If the query really is a snippet of the track, *all* of its hash hits
share the same Δt (the constant offset between snippet and source). Random
coincidence hits spread uniformly over Δt. So instead of scoring tracks by
hit *count* (which favors popular-sounding hashes), we look for a **spike
in the Δt histogram** — time-coherent evidence.

Implementation notes:

* All `(track_id, Δt)` votes are expanded vectorized, lexsorted, and
  run-length-encoded into a Δt histogram — no Python loops over hits.
* A sliding-window sum over ±`tolerance` frames lets near-miss Δt values
  (off-by-one from a dropped peak) still count for the right bin. This is
  what makes the system survive moderate noise.
* Each track's score is its *strongest* Δt bin; ties break deterministically
  by smallest Δt.
* **Confidence** = `aligned_votes / total_query_hashes`, capped at 1. A
  match is accepted above `match_min_confidence` (0.35 default) and needs
  at least `match_min_aligned_hashes` votes.

The top candidates are hydrated with track metadata and returned ranked,
with per-stage timings (lookup/vote/total) for observability.

## 7. Why this design survives the real world

| Distortion | What survives | Why |
|---|---|---|
| Additive noise | Most peak positions | Peaks are maxima; noise rarely displaces them by a whole neighborhood |
| Lossy codecs (MP3/AAC) | Peak positions | High-frequency quantization changes amplitudes more than peak locations |
| Gain / volume changes | Everything | dB scale + relative hashing are gain-invariant by construction |
| Time stretch (small) | Δt binning ± tolerance | `match_delta_tolerance` absorbs jitter |
| EQ / filtering | Peaks outside the cut band | 6-band density cap keeps the rest represented |
| Clipping | Peak positions of unclipped content | Normalization + dB relative scaling |

## 8. Deliberate limits

* **No pitch-shift invariance** — a ±1-semitone sped-up recording changes
  every bin; matching fails. (Wang's original system has the same limit.)
* **No time-stretch invariance** beyond ±2 frames — DJ edits drift out of
  tolerance over long queries.
* **Single-mic mono assumptions** — heavy room reverb smears peaks; the
  density caps help but can't fully compensate.
* **Synthetic/clean-trained thresholds** — the default `−20 dB` floor and
  0.35 confidence gate were validated on synthetic and clean audio; tune
  them per deployment (see PARAMETERS.md §Tuning).
