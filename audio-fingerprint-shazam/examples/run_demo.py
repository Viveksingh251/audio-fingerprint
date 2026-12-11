"""Run the full demo verification: index the library, check every query
against the known answers, and print a pass/fail table.

Exits non-zero on any failure, so it doubles as a CI smoke check.

Run:
    python examples/run_demo.py            # regenerates data if missing
    python examples/run_demo.py --strict   # fail on low-confidence matches too
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afshazam.config import get_settings
from afshazam.database.repository import FingerprintRepository
from afshazam.logging_setup import configure_logging
from afshazam.pipelines.recognize_pipeline import recognize_file

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "demo" / "known_answers.json"


def ensure_data() -> None:
    """Regenerate library + queries + manifest if absent."""
    if MANIFEST.exists():
        return
    print("Demo data missing — generating…\n")
    subprocess.run(
        [sys.executable, str(ROOT / "examples" / "make_demo_package.py")],
        check=True, cwd=ROOT,
    )


def index_library() -> FingerprintRepository:
    """(Re)index the demo library into a fresh in-repo database."""
    repo = FingerprintRepository()
    from afshazam.pipelines.index_pipeline import index_directory

    results = index_directory(ROOT / "data" / "demo" / "library", repo)
    ok = all(r.ok for r in results)
    if not ok:
        failed = [r.path.name for r in results if not r.ok]
        raise SystemExit(f"Indexing failed for: {failed}")
    print(f"indexed {len(results)} songs "
          f"({sum(r.n_hashes for r in results):,} hashes)\n")
    return repo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true",
                        help="Also require confidence >= 0.4 on expected matches")
    args = parser.parse_args()

    configure_logging()
    ensure_data()
    repo = index_library()
    settings = get_settings()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    passed = failed = 0
    print(f"{'query':<38}{'expected':<20}{'got':<22}{'conf':>6}  verdict")
    print("-" * 100)

    for entry in manifest["queries"]:
        query_path = ROOT / "data" / "demo" / entry["file"]
        output = recognize_file(query_path, __import__(
            "afshazam.matching", fromlist=["Matcher"]).Matcher(repo))
        expected = entry["expected_song"]
        got = output.best.title if output.best else None
        conf = output.best.confidence if output.best else 0.0

        if expected is None:
            ok = not output.is_match
            verdict = "PASS (no match, as expected)" if ok else \
                f"FAIL (false match: {got})"
        else:
            ok = output.is_match and got == expected
            if ok and args.strict and conf < 0.4:
                ok = False
                verdict = f"FAIL (match but confidence {conf:.0%} < 40%)"
            else:
                verdict = f"PASS ({conf:.0%})" if ok else \
                    f"FAIL (expected {expected}, got {got or 'nothing'})"
        # Offset sanity for clean queries: within ±0.5 s of truth.
        if ok and expected is not None and entry["noise_amplitude"] == 0:
            offset_err = abs((output.best.offset_seconds or 0) - entry["source_offset_seconds"])
            if offset_err > 0.5:
                ok = False
                verdict = f"FAIL (offset {output.best.offset_seconds:.1f}s, expected ~{entry['source_offset_seconds']}s)"
        if expected is not None and not output.is_match and ok:
            pass  # is_match already required above

        passed += ok
        failed += not ok
        print(f"{entry['file'].split('/')[-1]:<38}{expected!s:<20}"
              f"{got!s:<22}{conf:>6.0%}  {verdict}")

    print("-" * 100)
    print(f"{passed}/{passed + failed} checks passed"
          + (f"  (threshold {settings.match_min_confidence:.0%})" if failed == 0 else ""))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
