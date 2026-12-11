"""Generate a small synthetic song library plus query snippets.

Creates ``data/index/`` (three distinct "songs" — time-varying chord
progressions, like tiny melodies) and ``data/queries/`` (a clean excerpt
of one song, and a noisy variant to demonstrate robustness).

Run:
    python examples/make_sample_library.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afshazam.audio.synth import write_wav
from afshazam.config import get_settings


def _song(notes: list[tuple[float, float, list[float]]], rate: int) -> np.ndarray:
    """Render a chord-progression 'song' (time-varying sine chords)."""
    duration = notes[-1][1]
    n = int(duration * rate)
    signal = np.zeros(n)
    for start, end, freqs in notes:
        seg = np.zeros(int((end - start) * rate))
        t = np.arange(seg.size) / rate
        for f in freqs:
            # Three partials per note → richer spectra → denser constellation.
            for mult, amp in ((1.0, 1.0), (2.0, 0.5), (3.0, 0.25)):
                seg += amp * np.sin(2 * np.pi * f * mult * t)
        # Gentle tremolo gives the constellation time-variation to hash.
        seg *= (1.0 + 0.3 * np.sin(2 * np.pi * 5.0 * t))
        fade = min(int(0.01 * rate), seg.size // 4)
        if fade:
            env = np.ones(seg.size)
            env[:fade] = np.linspace(0, 1, fade)
            env[-fade:] = np.linspace(1, 0, fade)
            seg *= env
        signal[int(start * rate): int(start * rate) + seg.size] += seg
    return (0.9 * signal / max(np.max(np.abs(signal)), 1e-9)).astype(np.float32)


SONGS: dict[str, list[tuple[float, float, list[float]]]] = {
    "song_a": [
        (0.0, 1.0, [261.6, 523.3]), (1.0, 2.0, [293.7, 587.3]),
        (2.0, 3.0, [329.6, 659.3]), (3.0, 4.0, [392.0, 784.0]),
        (4.0, 5.0, [440.0, 880.0]), (5.0, 6.0, [392.0, 784.0]),
    ],
    "song_b": [
        (0.0, 1.0, [440.0, 880.0]), (1.0, 2.0, [493.9, 987.8]),
        (2.0, 3.0, [554.4, 1108.7]), (3.0, 4.0, [659.3, 1318.5]),
        (4.0, 5.0, [740.0, 1480.0]), (5.0, 6.0, [880.0, 1760.0]),
    ],
    "song_c": [
        (0.0, 1.0, [220.0, 440.0]), (1.0, 2.0, [246.9, 493.9]),
        (2.0, 3.0, [277.2, 554.4]), (3.0, 4.0, [329.6, 659.3]),
        (4.0, 5.0, [293.7, 587.3]), (5.0, 6.0, [220.0, 440.0]),
    ],
}


def main() -> None:
    settings = get_settings()
    rate = settings.sample_rate

    index_dir = Path("data/index")
    query_dir = Path("data/queries")
    index_dir.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)

    samples: dict[str, np.ndarray] = {}
    for name, notes in SONGS.items():
        samples[name] = _song(notes, rate)
        write_wav(samples[name], rate, index_dir / f"{name}.wav")
        print(f"wrote {index_dir / (name + '.wav')}")

    # Query 1: clean 2 s excerpt from the middle of song_a.
    start = int(2.0 * rate)
    snippet = samples["song_a"][start: start + int(2.0 * rate)]
    write_wav(snippet, rate, query_dir / "query_song_a.wav")
    print(f"wrote {query_dir / 'query_song_a.wav'} (clean, from song_a @2.0s)")

    # Query 2: same excerpt with white noise — should still match song_a.
    rng = np.random.default_rng(42)
    noisy = (0.85 * snippet + 0.03 * rng.standard_normal(snippet.size)).astype(np.float32)
    write_wav(noisy, rate, query_dir / "query_song_a_noisy.wav")
    print(f"wrote {query_dir / 'query_song_a_noisy.wav'} (noisy, from song_a @2.0s)")

    # Query 3: unknown audio — must NOT match anything.
    noise = (0.3 * rng.standard_normal(int(2.0 * rate))).astype(np.float32)
    write_wav(noise, rate, query_dir / "query_unknown.wav")
    print(f"wrote {query_dir / 'query_unknown.wav'} (pure noise, expects no match)")

    print("\nNext: python examples/index_library.py data/index")


if __name__ == "__main__":
    main()
