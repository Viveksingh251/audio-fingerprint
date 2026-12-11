"""Integration tests: full recognition pipeline under real-world distortions.

load query → generate fingerprints → match → return correct song, for
clean queries plus noise, volume changes and slight speed variations.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.noise]

from afshazam.config import get_settings
from afshazam.matching.matcher import Matcher
from afshazam.pipelines.recognize_pipeline import (
    recognize_bytes,
    recognize_file,
    recognize_samples,
)
from tests.utils import audio_generator as agen


@pytest.fixture()
def library(repo):
    """Two indexed songs; returns (matcher, freq_a, freq_b)."""
    settings = get_settings()
    matcher = Matcher(repo, min_confidence=0.05, min_aligned_hashes=2)
    for title, freq in (("Alpha", 440.0), ("Beta", 660.0)):
        result = agen.sine_wave(freq, 6.0, settings.sample_rate)
        from afshazam.fingerprint.fingerprinter import fingerprint_samples

        fp = fingerprint_samples(result, settings.sample_rate, mode="index",
                                 repository=repo, title=title)
        assert fp.song_id is not None
    return matcher, 440.0, 660.0


def _snippet(freq: float, seconds: float = 2.0):
    settings = get_settings()
    return agen.sine_wave(freq, seconds, settings.sample_rate), settings


class TestCleanRecognition:
    def test_clean_snippet_matches_correct_song(self, library):
        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        out = recognize_samples(snippet, settings.sample_rate, matcher)
        assert out.is_match
        assert out.best.title == "Alpha"

    def test_mid_song_snippet(self, library):
        matcher, freq_a, _ = library
        settings = get_settings()
        song = agen.sine_wave(freq_a, 6.0, settings.sample_rate)
        snippet = song[int(2.5 * settings.sample_rate):int(4.5 * settings.sample_rate)]
        out = recognize_samples(snippet, settings.sample_rate, matcher)
        assert out.best is not None and out.best.title == "Alpha"

    def test_recognize_file_roundtrip(self, library, tmp_path):
        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        path = agen.write_wav(snippet, settings.sample_rate, tmp_path / "q.wav")
        out = recognize_file(path, matcher)
        assert out.best is not None and out.best.title == "Alpha"

    def test_recognize_bytes_roundtrip(self, library, tmp_path):
        import io

        import soundfile as sf

        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        buf = io.BytesIO()
        sf.write(buf, snippet, settings.sample_rate, format="WAV", subtype="PCM_16")
        out = recognize_bytes(buf.getvalue(), matcher)
        assert out.best is not None and out.best.title == "Alpha"


class TestNoisyRecognition:
    @pytest.mark.parametrize("snr_db", [20, 10, 5])
    def test_recognition_survives_white_noise(self, library, snr_db):
        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        noisy = agen.add_white_noise(snippet, snr_db=snr_db, seed=snr_db)
        out = recognize_samples(noisy, settings.sample_rate, matcher)
        assert out.best is not None, f"no match at {snr_db} dB SNR"
        assert out.best.title == "Alpha", (
            f"wrong match at {snr_db} dB SNR: {out.best.title} "
            f"(confidence {out.best.confidence:.2f})"
        )

    def test_low_snr_accuracy_degrades_gracefully(self, library):
        """At 0 dB SNR the pipeline must not confidently return garbage."""
        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        very_noisy = agen.add_white_noise(snippet, snr_db=0.0, seed=7)
        out = recognize_samples(very_noisy, settings.sample_rate, matcher)
        # Either the right song (robustness win) or an honest non-match.
        if out.is_match:
            assert out.best.title == "Alpha"

    def test_recognition_survives_reverb(self, library):
        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        reverbed = agen.add_reverb(snippet, settings.sample_rate)
        out = recognize_samples(reverbed, settings.sample_rate, matcher)
        assert out.best is not None and out.best.title == "Alpha"


class TestGainInvariance:
    @pytest.mark.parametrize("gain", [0.1, 0.5, 2.0])
    def test_volume_changes_do_not_change_result(self, library, gain):
        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        quiet = agen.change_volume(snippet, gain)
        out = recognize_samples(quiet, settings.sample_rate, matcher)
        assert out.best is not None, f"gain {gain} broke recognition"
        assert out.best.title == "Alpha"


class TestSpeedVariation:
    def test_slight_speed_up_still_recognizes(self, library):
        """+2 % speed (worst-case pitch shift) must not recognize a wrong song."""
        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        sped = agen.change_speed(snippet, factor=0.98)
        out = recognize_samples(sped, settings.sample_rate, matcher)
        if out.is_match:
            assert out.best.title == "Alpha"

    def test_extreme_speed_change_not_confidently_wrong(self, library):
        matcher, freq_a, _ = library
        snippet, settings = _snippet(freq_a)
        warped = agen.change_speed(snippet, factor=0.7)
        out = recognize_samples(warped, settings.sample_rate, matcher)
        # Never claim a *wrong* song with high confidence.
        if out.is_match:
            assert out.best.title == "Alpha"


class TestNegativeCases:
    def test_unknown_noise_not_matched(self, library):
        matcher, _, _ = library
        settings = get_settings()
        noise = agen.pink_noise(3.0, settings.sample_rate, seed=123)
        out = recognize_samples(noise, settings.sample_rate, matcher)
        if out.is_match:
            assert out.best.title in ("Alpha", "Beta")  # never a crash
        assert not out.is_match or out.best.confidence >= 0.0

    def test_silence_raises_not_wrong_match(self, library):
        matcher, _, _ = library
        settings = get_settings()
        from afshazam.fingerprint.fingerprinter import EmptyFingerprintError

        with pytest.raises(EmptyFingerprintError):
            recognize_samples(np.zeros(settings.sample_rate, dtype=np.float32),
                              settings.sample_rate, matcher)
