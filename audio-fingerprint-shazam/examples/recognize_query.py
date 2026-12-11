"""Recognize a query snippet against the indexed fingerprint database.

Run:
    python examples/recognize_query.py data/queries/query_song_a.wav

Prints the ranked matches with confidence, alignment offset and timings.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afshazam.config import get_settings
from afshazam.logging_setup import configure_logging
from afshazam.pipelines.recognize_pipeline import recognize_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", type=Path, help="Audio snippet to identify")
    args = parser.parse_args()

    configure_logging()
    settings = get_settings()
    output = recognize_file(args.query)

    print(f"\nQuery: {args.query.name} "
          f"({output.duration_seconds:.1f}s, {output.query_hashes:,} hashes)")
    if not output.matches:
        print("No candidates at all — is anything indexed? Try: make index-sample")
        return
    if not output.is_match:
        best = output.matches[0]
        print(f"No confident match (threshold {settings.match_min_confidence:.0%}). "
              f"Closest: {best.title} at {best.confidence:.0%}.")
        return

    best = output.matches[0]
    artist = f" — {best.artist}" if best.artist else ""
    print(f"Match: {best.title}{artist}")
    print(f"  confidence {best.confidence:.0%}   "
          f"aligned hashes {best.aligned_hashes}   "
          f"starts at {best.offset_seconds:.1f}s into the track")
    if len(output.matches) > 1:
        print("  runners-up:")
        for m in output.matches[1:]:
            print(f"    {m.title} ({m.confidence:.0%})")
    print(f"  timings: lookup {output.timings.lookup_ms:.0f} ms, "
          f"vote {output.timings.vote_ms:.0f} ms, "
          f"total {output.timings.total_ms:.0f} ms")


if __name__ == "__main__":
    main()
