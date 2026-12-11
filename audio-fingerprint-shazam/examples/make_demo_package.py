"""Generate the complete demo package: library, queries, and known answers.

Creates under ``data/demo/``:

* ``library/`` — three synthetic copyright-safe songs (6 s each).
* ``queries/`` — 5–15 s excerpts (clean + noisy + gain-shifted + unknown).
* ``known_answers.json`` — machine-readable ground truth used by
  ``run_demo.py`` and the regression test suite.

Everything is deterministic: identical seeds → identical audio, so the
known answers stay valid across machines.

Run:
    python examples/make_demo_package.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from demo_songs import render_catalog

from afshazam.audio.synth import write_wav
from afshazam.config import get_settings

# Known-answers schedule: query file → expected song title
# (or None = must NOT match), plus where the excerpt starts in the source.
# Both the generator (below) and tests/test_demo_regression.py consume this.
QUERY_SCHEDULE: list[dict] = [
    {"file": "queries/q_crystal_waltz_clean.wav", "expected_song": "crystal_waltz",
     "source_offset_seconds": 1.0, "duration_seconds": 4.0,
     "noise_amplitude": 0.0, "gain": 1.0, "note": "clean 4s excerpt @1.0s"},
    {"file": "queries/q_midnight_drive_clean.wav", "expected_song": "midnight_drive",
     "source_offset_seconds": 2.0, "duration_seconds": 4.0,
     "noise_amplitude": 0.0, "gain": 1.0, "note": "clean 4s excerpt @2.0s"},
    {"file": "queries/q_sunset_boulevard_clean.wav", "expected_song": "sunset_boulevard",
     "source_offset_seconds": 0.5, "duration_seconds": 4.0,
     "noise_amplitude": 0.0, "gain": 1.0, "note": "clean 4s excerpt @0.5s"},
    {"file": "queries/q_midnight_drive_noisy.wav", "expected_song": "midnight_drive",
     "source_offset_seconds": 1.0, "duration_seconds": 6.0,
     "noise_amplitude": 0.04, "gain": 0.7, "note": "40% gain + noise @0.04"},
    {"file": "queries/q_crystal_waltz_noisy.wav", "expected_song": "crystal_waltz",
     "source_offset_seconds": 0.0, "duration_seconds": 5.0,
     "noise_amplitude": 0.03, "gain": 1.0, "note": "noise @0.03"},
    {"file": "queries/q_sunset_boulevard_quiet.wav", "expected_song": "sunset_boulevard",
     "source_offset_seconds": 1.5, "duration_seconds": 4.0,
     "noise_amplitude": 0.0, "gain": 0.25, "note": "gain 0.25, no noise"},
    {"file": "queries/q_unknown_noise.wav", "expected_song": None,
     "source_offset_seconds": None, "duration_seconds": 3.0,
     "noise_amplitude": 0.0, "gain": 1.0, "note": "pure noise, no match"},
]

# Populated by build_queries() at generation time (kept for the manifest).
QUERIES: list[dict] = []


def _excerpt(samples: np.ndarray, rate: int, start_s: float, dur_s: float) -> np.ndarray:
    start = int(start_s * rate)
    return samples[start: start + int(dur_s * rate)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20240601,
                        help="Noise seed (deterministic across machines)")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    settings = get_settings()
    rate = settings.sample_rate

    base = Path("data/demo")
    library_dir = base / "library"
    query_dir = base / "queries"
    library_dir.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)

    catalog = render_catalog(rate)
    for name, samples in catalog.items():
        write_wav(samples, rate, library_dir / f"{name}.wav")
        print(f"library: {name}.wav ({samples.size / rate:.1f}s)")

    for spec in QUERY_SCHEDULE:
        song = spec["expected_song"]
        if song is None:
            samples = (0.3 * rng.standard_normal(
                int(spec["duration_seconds"] * rate))).astype(np.float32)
        else:
            samples = _excerpt(catalog[song], rate,
                               spec["source_offset_seconds"], spec["duration_seconds"])
            if spec["noise_amplitude"]:
                samples = (spec["gain"] * samples
                           + spec["noise_amplitude"] * rng.standard_normal(samples.size)
                           ).astype(np.float32)
            samples = np.clip(samples, -1.0, 1.0).astype(np.float32)
        filename = Path(spec["file"]).name
        write_wav(samples, rate, query_dir / filename)
        QUERIES.append(spec)
        print(f"query: {filename} ({spec['note']})")

    manifest = {
        "description": "Known answers for the afshazam demo package.",
        "settings_note": "Valid for the default 'balanced' quality preset; "
                         "re-generate after changing DSP settings.",
        "seed": args.seed,
        "library": [f"library/{n}.wav" for n in catalog],
        "queries": QUERIES,
    }
    manifest_path = base / "known_answers.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nwrote {manifest_path} ({len(QUERIES)} known answers)")
    print("Next: python examples/run_demo.py")


if __name__ == "__main__":
    main()
