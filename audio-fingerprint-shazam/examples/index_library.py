"""Index a folder of songs into the fingerprint database.

Run:
    python examples/index_library.py data/index [--workers N] [--recursive]

Prints a per-file result table and finishes with database statistics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afshazam.database.repository import FingerprintRepository
from afshazam.logging_setup import configure_logging
from afshazam.pipelines.index_pipeline import index_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder of audio files to index")
    parser.add_argument("--recursive", action="store_true", help="Include subfolders")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel fingerprinting processes (default: sequential)")
    args = parser.parse_args()

    configure_logging()
    repo = FingerprintRepository()
    before = repo.count_tracks()

    results = index_directory(args.folder, repo, recursive=args.recursive,
                              workers=args.workers)

    print(f"\nIndexed {args.folder}:")
    for r in results:
        status = r.error if not r.ok else ("skipped (duplicate)" if r.deduplicated else "ok")
        print(f"  {r.path.name:<30} track {r.track_id:>4}  {r.n_hashes:>7,} hashes  {status}")

    added = sum(1 for r in results if r.ok and not r.deduplicated)
    print(f"\n{added} new track(s), {before} -> {repo.count_tracks()} total.")
    print("Try: python examples/recognize_query.py data/queries/query_song_a.wav")


if __name__ == "__main__":
    main()
