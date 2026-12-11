"""Regenerate the checked-in fixture WAV files in tests/fixtures/audio.

Run from the project root::

    python tests/fixtures/generate_fixtures.py

Deterministic (seeded) — re-running produces identical files.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # project root → `tests` package importable


def main() -> int:
    from tests.utils import audio_generator as agen

    rate = agen.TEST_RATE
    out = HERE / "audio"
    expected = HERE / "expected"
    out.mkdir(exist_ok=True)
    expected.mkdir(exist_ok=True)

    # ── Fixture songs ────────────────────────────────────────────────
    fixtures = {
        "sine_440_2s.wav": agen.sine_wave(440.0, 2.0, rate),
        "sine_1000_2s.wav": agen.sine_wave(1000.0, 2.0, rate),
        "tone_mix_3s.wav": agen.sine_mix([220.0, 440.0, 880.0], 3.0, rate),
        "chirp_2s.wav": agen.chirp(100.0, 4000.0, 2.0, rate),
        "song_structured_6s.wav": agen.structured_song(6.0, rate),
        "song_noisy_6s.wav": agen.add_white_noise(
            agen.structured_song(6.0, rate), snr_db=10.0, seed=1),
        "white_noise_2s.wav": agen.white_noise(2.0, rate, seed=0),
        "pink_noise_2s.wav": agen.pink_noise(2.0, rate, seed=0),
        "silence_1s.wav": agen.silence(1.0, rate),
        "near_silence_1s.wav": agen.near_silence(1.0, rate),
        "very_short_0p5s.wav": agen.sine_wave(440.0, 0.5, rate),
        "very_short_1s.wav": agen.sine_wave(440.0, 1.0, rate),
        "very_short_3s.wav": agen.sine_wave(440.0, 3.0, rate),
    }
    for name, samples in fixtures.items():
        path = agen.write_wav(samples, rate, out / name)
        print(f"wrote {path}")

    # ── Query snippets (cut from the structured song at known offsets) ──
    song = fixtures["song_structured_6s.wav"]
    for start_s, name in ((0.0, "query_song_start_2s.wav"),
                          (2.0, "query_song_mid_2s.wav")):
        snippet = song[int(start_s * rate):int((start_s + 2.0) * rate)]
        path = agen.write_wav(snippet, rate, out / name)
        print(f"wrote {path}")

    # ── Expected-reference metadata (not fingerprints — they drift with
    #    settings; the JSON records the *inputs* so failures are diffable) ──
    (expected / "fixtures_manifest.json").write_text(
        "\n".join(f"{name}: {len(s)} samples @ {rate} Hz"
                  for name, s in fixtures.items()) + "\n")
    print("wrote expected/fixtures_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
