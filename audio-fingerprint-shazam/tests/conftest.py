"""Shared pytest fixtures.

All DB-touching tests run against an isolated temp SQLite file so they
never touch the developer's real database. Set the env vars *before*
afshazam modules are imported (hence the session-level autouse fixture).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Point settings at a throwaway SQLite database before any import of the package.
_TMP_DB = tempfile.mkdtemp(prefix="afshazam-tests-")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_TMP_DB}/test.db")
os.environ.setdefault("REDIS_ENABLED", "false")
# Match the default target zone to the default delta range (see config validation).
os.environ.setdefault("TARGET_ZONE_SIZE", "200")

from afshazam.audio.loader import resample
from afshazam.config import get_settings
from afshazam.database.repository import FingerprintRepository
from afshazam.database.session import create_all, dispose


@pytest.fixture(scope="session", autouse=True)
def _configure_settings():
    """Fresh settings cache for the whole test session."""
    get_settings.cache_clear()
    yield
    dispose()


@pytest.fixture()
def repo():
    """A repository with a clean database per test."""
    dispose()
    create_all()
    repository = FingerprintRepository()
    repository.wipe()
    return repository


@pytest.fixture()
def sine_440() -> np.ndarray:
    """2 seconds of 440 Hz sine at 16 kHz — a deterministic synthetic signal."""
    settings = get_settings()
    t = np.arange(int(2.0 * settings.sample_rate), dtype=np.float64)
    return (0.5 * np.sin(2 * np.pi * 440.0 * t / settings.sample_rate)).astype(np.float32)


@pytest.fixture()
def song_and_snippet(sine_440):
    """A 'song' (the sine) and a snippet cut from its middle."""
    settings = get_settings()
    snippet = sine_440[int(0.5 * settings.sample_rate): int(1.5 * settings.sample_rate)]
    return sine_440, snippet


@pytest.fixture()
def wav_files(tmp_path: Path, sine_440):
    """Write the synthetic signal as two WAV files (index/recognize fixtures)."""
    import soundfile as sf

    settings = get_settings()
    files = []
    for i, name in enumerate(("song_a.wav", "song_b.wav")):
        freq = 440.0 if i == 0 else 550.0
        t = np.arange(int(2.0 * settings.sample_rate), dtype=np.float64)
        data = (0.5 * np.sin(2 * np.pi * freq * t / settings.sample_rate)).astype(np.float32)
        path = tmp_path / name
        sf.write(str(path), data, settings.sample_rate)
        files.append(path)
    return files


# ── Suite-wide fixtures for the structured test tree ───────────────

import sys

# Make ``tests.utils`` importable regardless of how pytest was invoked
# (``pytest tests/unit/...`` still resolves ``tests.utils.audio_generator``).
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from tests.utils import audio_generator as agen


@pytest.fixture()
def structured_song():
    """A deterministic 6 s multi-section mini-'song' at the pipeline rate."""
    return agen.structured_song(duration=6.0, sample_rate=get_settings().sample_rate)


@pytest.fixture()
def noisy_song(structured_song):
    """The structured song mixed with white noise at 10 dB SNR."""
    return agen.add_white_noise(structured_song, snr_db=10.0, seed=1)


@pytest.fixture()
def indexed_song(repo, structured_song):
    """A repository with the structured song indexed; returns (track_id, samples)."""
    from afshazam.fingerprint.fingerprinter import fingerprint_samples

    rate = get_settings().sample_rate
    result = fingerprint_samples(
        structured_song, rate, mode="index",
        song_id=None, repository=repo, title="Structured Song",
    )
    track_id = result.song_id
    assert track_id is not None, "index mode must create a track"
    return track_id, structured_song


@pytest.fixture()
def matcher(repo):
    """A Matcher bound to the clean per-test repository."""
    from afshazam.matching.matcher import Matcher

    return Matcher(repo)


@pytest.fixture()
def wav_factory(tmp_path: Path):
    """Factory: ``wav_factory('name.wav', samples)`` writes a 16-bit WAV."""
    import soundfile as sf

    def _write(name: str, samples: np.ndarray, sample_rate: int | None = None):
        rate = sample_rate or get_settings().sample_rate
        path = tmp_path / name
        sf.write(str(path), samples, rate, subtype="PCM_16")
        return path

    return _write


@pytest.fixture()
def fixture_audio() -> Path:
    """Directory of checked-in fixture WAV files (tests/fixtures/audio)."""
    return _TESTS_DIR / "fixtures" / "audio"


@pytest.fixture(autouse=True)
def _debug_dump_on_failure(request, tmp_path: Path):
    """On test failure, copy the debug dump directory into tmp_path notes."""
    yield
    if request.node.rep_call.failed if hasattr(request.node, "rep_call") else False:
        dump_dir = Path("tests/.debug_dumps")
        if dump_dir.exists():
            (tmp_path / "debug_dumps").mkdir(parents=True, exist_ok=True)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """Expose ``request.node.rep_call.failed`` to fixtures (dump-on-failure)."""
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"rep_{rep.when}", rep)


def pytest_configure(config):
    """Register the custom debug-dump location as a pytest cache dir note."""
    config.addinivalue_line(
        "markers", "debug: tests that persist intermediate debug artifacts"
    )


__all__ = ["resample"]
