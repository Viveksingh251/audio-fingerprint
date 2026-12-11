"""Song definitions and synthesis shared by the demo package.

All songs are purely synthetic (sine partials + envelopes), so the demo
package ships no audio assets and is 100% copyright-safe. Each song has
distinct pitch content, tempo, and timbre so their fingerprints never
collide.

Every song is rendered deterministically from its note schedule — the
same code and settings always produce byte-identical WAVs.
"""

from __future__ import annotations

import numpy as np

Song = list[tuple[float, float, list[float]]]  # (start_s, end_s, freqs)


def render_song(notes: Song, sample_rate: int, *,
                partials: tuple[tuple[float, float], ...] = ((1.0, 1.0), (2.0, 0.5), (3.0, 0.25)),
                tremolo_hz: float = 5.0, tremolo_depth: float = 0.3,
                vibrato_hz: float | None = None, vibrato_cents: float = 12.0,
                decay: float = 0.0) -> np.ndarray:
    """Render a chord-progression song with optional timbre/timing flourishes.

    Args:
        notes: ``(start_s, end_s, freqs)`` schedule; song length = last end.
        sample_rate: Output rate.
        partials: Harmonic template ``(frequency_multiple, amplitude)`` pairs.
        tremolo_hz / tremolo_depth: Amplitude modulation for time texture.
        vibrato_hz / vibrato_cents: Optional pitch modulation.
        decay: Optional exponential note decay (0 = sustain).
    """
    duration = notes[-1][1]
    n = int(duration * sample_rate)
    signal = np.zeros(n)
    for start, end, freqs in notes:
        seg = np.zeros(int((end - start) * sample_rate))
        t = np.arange(seg.size) / sample_rate
        for f in freqs:
            freq = f
            if vibrato_hz:
                freq = f * 2 ** (vibrato_cents / 1200 * np.sin(2 * np.pi * vibrato_hz * t))
            env = np.ones(seg.size)
            if decay > 0:
                env *= np.exp(-decay * t)
            for mult, amp in partials:
                seg += amp * env * np.sin(2 * np.pi * freq * mult * t)
        seg *= 1.0 + tremolo_depth * np.sin(2 * np.pi * tremolo_hz * t)
        fade = min(int(0.01 * sample_rate), seg.size // 4)
        if fade:
            env2 = np.ones(seg.size)
            env2[:fade] = np.linspace(0, 1, fade)
            env2[-fade:] = np.linspace(1, 0, fade)
            seg *= env2
        signal[int(start * sample_rate): int(start * sample_rate) + seg.size] += seg
    return (0.9 * signal / max(np.max(np.abs(signal)), 1e-9)).astype(np.float32)


# ── The demo catalog ───────────────────────────────────────────────
# 6 seconds each; distinct keys, note rhythms, timbres, and modulation.
SONGS: dict[str, Song] = {
    "crystal_waltz": [                                     # 3/4 feel, C-major, bell-like
        (0.0, 0.75, [261.6, 523.3]), (0.75, 1.5, [392.0, 784.0]),
        (1.5, 2.25, [329.6, 659.3]), (2.25, 3.0, [392.0, 784.0]),
        (3.0, 3.75, [349.2, 698.5]), (3.75, 4.5, [523.3, 1046.5]),
        (4.5, 5.25, [392.0, 784.0]), (5.25, 6.0, [261.6, 523.3, 784.0]),
    ],
    "midnight_drive": [                                    # straight 8ths, A-minor, dark saw-ish
        (0.0, 0.5, [220.0, 440.0]), (0.5, 1.0, [246.9, 493.9]),
        (1.0, 1.5, [220.0, 440.0]), (1.5, 2.0, [329.6, 659.3]),
        (2.0, 2.5, [293.7, 587.3]), (2.5, 3.0, [329.6, 659.3]),
        (3.0, 3.5, [220.0, 440.0]), (3.5, 4.0, [277.2, 554.4]),
        (4.0, 4.5, [329.6, 659.3]), (4.5, 5.0, [293.7, 587.3]),
        (5.0, 5.5, [246.9, 493.9]), (5.5, 6.0, [220.0, 440.0, 659.3]),
    ],
    "sunset_boulevard": [                                  # half-time, F-lydian, plucked decay
        (0.0, 1.0, [349.2, 698.5]), (1.0, 2.0, [440.0, 880.0]),
        (2.0, 3.0, [392.0, 784.0]), (3.0, 4.0, [523.3, 1046.5]),
        (4.0, 5.0, [466.2, 932.3]), (5.0, 6.0, [349.2, 698.5, 1046.5]),
    ],
}

# Timbre per song so spectra differ even where pitches overlap.
SONG_TIMBRES: dict[str, dict] = {
    "crystal_waltz": {
        "partials": ((1.0, 1.0), (2.0, 0.4), (4.0, 0.2)),
        "tremolo_hz": 6.0, "tremolo_depth": 0.25,
        "vibrato_hz": 5.5, "vibrato_cents": 8.0,
    },
    "midnight_drive": {
        "partials": ((1.0, 1.0), (2.0, 0.7), (3.0, 0.4), (5.0, 0.15)),
        "tremolo_hz": 8.0, "tremolo_depth": 0.35, "decay": 0.6,
    },
    "sunset_boulevard": {
        "partials": ((1.0, 1.0), (3.0, 0.5), (5.0, 0.2)),
        "tremolo_hz": 3.0, "tremolo_depth": 0.4, "decay": 1.2,
    },
}


def render_catalog(sample_rate: int) -> dict[str, np.ndarray]:
    """Render every demo song at ``sample_rate`` (deterministic)."""
    return {name: render_song(notes, sample_rate, **SONG_TIMBRES.get(name, {}))
            for name, notes in SONGS.items()}
