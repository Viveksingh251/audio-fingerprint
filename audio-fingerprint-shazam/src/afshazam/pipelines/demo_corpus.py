"""Demo corpus: instant-load synthetic "songs" for presentations.

Each demo track is a short (≈20 s) algorithmically-composed melody with a
distinct key, tempo, and chord progression — 100 % copyright-safe because it
is synthesized on the fly, yet each is as distinctive to the fingerprint
algorithm as a real recording (stable spectral peaks at melody frequencies).

``build_demo_corpus(dir)`` writes WAV files; ``POST /demo/load`` indexes them
and reports readiness so the frontend one-click demo always has material.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TypedDict

import numpy as np

from ..audio.synth import write_wav
from ..config import get_settings


class DemoSongSpec(TypedDict):
    root: float
    bpm: int
    prog: list[int]

# name → (key root Hz, tempo BPM, chord progression semitone offsets)
# Distinct registers + progressions give every track a unique spectral crown.
DEMO_SONGS: list[tuple[str, str, DemoSongSpec]] = [
    ("Neon Skyline", "Synthwave Fox", {"root": 220.0, "bpm": 100, "prog": [0, 3, 7, 5]}),
    ("Midnight Transit", "The Lo-Fi Collective", {"root": 196.0, "bpm": 84, "prog": [0, 5, 3, 7]}),
    ("Paper Planets", "Aurora Fields", {"root": 261.63, "bpm": 120, "prog": [0, 4, 7, 9]}),
    ("Glass Harbor", "Marina Drift", {"root": 174.61, "bpm": 92, "prog": [0, 7, 5, 3]}),
    ("Static Bloom", "Velvet Circuit", {"root": 293.66, "bpm": 132, "prog": [0, 2, 4, 7]}),
    ("Copper Sunrise", "Prairie Signal", {"root": 233.08, "bpm": 76, "prog": [0, 5, 9, 7]}),
]

BARS = 16          # 4/4 bars → ~20 s at the tempos above
CHORD_STEPS = 4    # one chord per bar-quarter


def _melody(samples_spec: DemoSongSpec, rate: int) -> np.ndarray:
    """Compose a chord-melody loop: bass root + arpeggiated triad + hat ticks."""
    root = samples_spec["root"]
    bpm = samples_spec["bpm"]
    prog = samples_spec["prog"]
    beat = 60.0 / bpm
    total = int(BARS * 4 * beat * rate)
    out = np.zeros(total, dtype=np.float32)
    semitone = 2.0 ** (1.0 / 12.0)

    def freq(root_hz: float, steps: int) -> float:
        return root_hz * (semitone ** steps)

    pos = 0
    for bar in range(BARS):
        chord_root = prog[bar % len(prog)]
        # bass: one note per bar
        dur = int(4 * beat * rate)
        t = np.arange(dur) / rate
        env = np.minimum(1.0, np.minimum(t / 0.02, (dur / rate - t) / 0.05 + 0.0001))
        bass = 0.35 * np.sin(2 * np.pi * freq(root / 2, chord_root) * t) * env
        out[pos : pos + dur] += bass.astype(np.float32)
        # arpeggio: 8th-notes cycling the triad
        step_dur = int(beat * rate / 2)
        triad = [0, chord_root + 4, chord_root + 7, chord_root + 12]
        for k in range(8):
            n = triad[k % 4]
            tt = np.arange(step_dur) / rate
            e = np.exp(-tt * 6.0)
            f = freq(root, n)
            arp = 0.22 * (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * f * 2 * tt)) * e
            s = pos + k * step_dur
            out[s : s + step_dur] += arp.astype(np.float32)
        pos += dur

    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak * 0.9).astype(np.float32)


def build_demo_corpus(directory: str | Path) -> list[Path]:
    """Write all demo songs as WAVs into ``directory``; returns file paths."""
    settings = get_settings()
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for title, artist, spec in DEMO_SONGS:
        safe = title.lower().replace(" ", "-")
        path = d / f"demo-{safe}.wav"
        if not path.exists():  # reuse across calls (idempotent demo loads)
            write_wav(_melody(spec, settings.sample_rate), settings.sample_rate, path)
        paths.append(path)
    _ = artist, shutil  # artist kept for API metadata symmetry
    return paths


__all__ = ["DEMO_SONGS", "build_demo_corpus"]
