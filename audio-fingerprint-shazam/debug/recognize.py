"""Interactive recognition debugger.

Usage::

    python -m debug.recognize <query.wav> [--show-plots] [--dump-dir DIR] [--verbose]

Runs every pipeline stage explicitly (load → spectrogram → peaks → hashes →
match), prints per-stage statistics and timings, optionally renders figures
and persists every intermediate array to disk for inspection.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Windows consoles default to cp1252; force UTF-8 for the box-drawing output.
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except AttributeError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m debug.recognize",
        description="Run the recognition pipeline stage-by-stage with full visibility.",
    )
    parser.add_argument("query", help="Path to the query audio file")
    parser.add_argument("--show-plots", action="store_true",
                        help="Render waveform/spectrogram/peaks and Δt histogram windows")
    parser.add_argument("--dump-dir", default="debug_dumps",
                        help="Directory for intermediate artifacts (default: debug_dumps/)")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="DEBUG-level logging for every pipeline stage")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    # Local imports so --help stays instant and logging is configured first.
    from afshazam.audio.loader import load_audio
    from afshazam.config import get_settings
    from afshazam.database.repository import FingerprintRepository
    from afshazam.fingerprint.fingerprinter import fingerprint_samples
    from afshazam.matching.matcher import Matcher
    from afshazam.signal.spectrogram import spectrogram

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from tests.utils import debug_helpers as dbg

    settings = get_settings()
    query = Path(args.query)
    if not query.is_file():
        print(f"error: query file not found: {query}", file=sys.stderr)
        return 2

    print("-- stage 1: load " + "=" * 44)
    t0 = time.perf_counter()
    audio = load_audio(query, settings.sample_rate)
    print(f"  samples={audio.samples.size}  rate={audio.sample_rate}  "
          f"duration={audio.duration_seconds:.2f}s  "
          f"({(time.perf_counter() - t0) * 1000:.0f} ms)")

    print("-- stage 2: spectrogram " + "=" * 36)
    t0 = time.perf_counter()
    s_db, _freqs = spectrogram(audio.samples, settings.sample_rate)
    print(f"  shape={s_db.shape} (freq x frames)  range=[{s_db.min():.1f}, {s_db.max():.1f}] dB  "
          f"({(time.perf_counter() - t0) * 1000:.0f} ms)")

    print("-- stage 3: peaks " + "=" * 41)
    t0 = time.perf_counter()
    result = fingerprint_samples(audio.samples, settings.sample_rate)
    peaks = result.peaks
    print(f"  {len(peaks)} peaks  density={len(peaks) / max(s_db.shape[1], 1):.2f}/frame  "
          f"({(time.perf_counter() - t0) * 1000:.0f} ms)")
    if not peaks:
        print("  !! NO PEAKS FOUND — audio likely too quiet or threshold_db too high. "
              "Try lowering settings.peak_threshold_db.")
        dbg.dump_pipeline_state(args.dump_dir, name=query.stem, samples=audio.samples,
                                sample_rate=audio.sample_rate, s_db=s_db, peaks=peaks)
        return 1

    print("-- stage 4: hashes " + "=" * 40)
    print(f"  {len(result.hashes)} hashes "
          f"(fan={settings.fan_value}, Δt in [{settings.min_hash_time_delta}, "
          f"{settings.max_hash_time_delta}])")

    print("-- stage 5: match " + "=" * 41)
    matcher = Matcher(FingerprintRepository())
    out = matcher.match(result.hashes, result.duration_seconds, top_k=args.top_k)
    print(f"  query_hashes={out.query_hashes}  matched_hashes={out.matched_hashes}  "
          f"timings={out.timings}")
    if not out.matches:
        print("  !! NO CANDIDATES — hashes exist but none are in the database. "
              "Is the song indexed? Are settings identical to indexing time?")
        dbg.dump_pipeline_state(args.dump_dir, name=query.stem, samples=audio.samples,
                                sample_rate=audio.sample_rate, s_db=s_db,
                                peaks=peaks, hashes=result.hashes)
        return 1
    for i, m in enumerate(out.matches, 1):
        print(f"  #{i} {m.title!r}  confidence={m.confidence:.3f}  "
              f"votes={m.aligned_hashes}  offset={m.offset_seconds:.2f}s")
    verdict = "MATCH" if out.is_match else "BELOW THRESHOLD"
    print(f"\nresult: {verdict} (threshold={matcher.min_confidence:.2f})")

    dump = dbg.dump_pipeline_state(args.dump_dir, name=query.stem, samples=audio.samples,
                                   sample_rate=audio.sample_rate, s_db=s_db,
                                   peaks=peaks, hashes=result.hashes,
                                   extra={"matches": [
                                       {"title": m.title, "confidence": m.confidence,
                                        "offset": m.offset_seconds}
                                       for m in out.matches]})
    print(f"intermediates saved to: {dump}")

    if args.show_plots:
        dbg.plot_waveform_spectrogram_peaks(
            audio.samples, audio.sample_rate, peaks, title=f"query: {query.name}",
            show=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
