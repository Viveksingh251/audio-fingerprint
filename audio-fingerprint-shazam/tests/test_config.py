"""Tests for the pydantic-settings configuration system."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from afshazam.config import Settings, get_settings


def test_defaults_are_valid() -> None:
    settings = Settings()
    assert settings.sample_rate in (22050, 44100) or settings.sample_rate > 0
    assert settings.window == "hamming"
    assert settings.win_length <= settings.n_fft
    assert settings.hop_length <= settings.win_length
    assert settings.fan_value >= 1
    assert 0.0 <= settings.match_min_confidence <= 1.0


def test_default_sample_rate_is_fast(monkeypatch) -> None:
    monkeypatch.delenv("SAMPLE_RATE", raising=False)
    assert Settings().sample_rate == 22050


def test_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("SAMPLE_RATE", "44100")
    monkeypatch.setenv("N_FFT", "2048")
    monkeypatch.setenv("WIN_LENGTH", "2048")
    monkeypatch.setenv("HOP_LENGTH", "512")
    monkeypatch.setenv("WINDOW", "hann")
    monkeypatch.setenv("FAN_VALUE", "10")
    monkeypatch.setenv("MATCH_MIN_CONFIDENCE", "0.5")
    monkeypatch.setenv("SONG_LIBRARY_DIR", "data/library")
    settings = Settings()
    assert settings.sample_rate == 44100
    assert settings.n_fft == 2048
    assert settings.window == "hann"
    assert settings.fan_value == 10
    assert settings.match_min_confidence == 0.5
    assert str(settings.song_library_dir) == str(Path("data/library"))


def test_invalid_window_rejected(monkeypatch) -> None:
    monkeypatch.setenv("WINDOW", "kaiser")
    with pytest.raises(ValidationError, match="window"):
        Settings()


def test_win_length_may_not_exceed_n_fft(monkeypatch) -> None:
    monkeypatch.setenv("N_FFT", "2048")
    monkeypatch.setenv("WIN_LENGTH", "4096")
    with pytest.raises(ValidationError, match="win_length"):
        Settings()


def test_hop_may_not_exceed_window(monkeypatch) -> None:
    monkeypatch.setenv("WIN_LENGTH", "2048")
    monkeypatch.setenv("HOP_LENGTH", "4096")
    with pytest.raises(ValidationError, match="hop_length"):
        Settings()


def test_delta_range_must_be_ordered(monkeypatch) -> None:
    monkeypatch.setenv("MIN_HASH_TIME_DELTA", "50")
    monkeypatch.setenv("MAX_HASH_TIME_DELTA", "10")
    with pytest.raises(ValidationError, match="min_hash_time_delta"):
        Settings()


def test_target_zone_must_cover_delta_range(monkeypatch) -> None:
    monkeypatch.setenv("MAX_HASH_TIME_DELTA", "200")
    monkeypatch.setenv("TARGET_ZONE_SIZE", "50")
    with pytest.raises(ValidationError, match="target_zone_size"):
        Settings()


def test_invalid_app_env_rejected(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "staging")
    with pytest.raises(ValidationError, match="app_env"):
        Settings()


def test_derived_sqlite_url_from_path(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("FINGERPRINT_DB_PATH", "data/custom.db")
    settings = Settings()
    assert Path(settings.effective_database_url.removeprefix("sqlite:///")) == Path("data/custom.db")


def test_derived_database_url_precedence(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://u:p@localhost/db")
    assert Settings().effective_database_url.startswith("postgresql")


def test_legacy_postgres_scheme_upgraded(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@localhost/db")
    assert Settings().effective_database_url.startswith("postgresql+psycopg2://")


def test_dsp_resolution_properties(monkeypatch) -> None:
    monkeypatch.setenv("SAMPLE_RATE", "22050")
    monkeypatch.setenv("HOP_LENGTH", "512")
    monkeypatch.setenv("N_FFT", "4096")
    monkeypatch.setenv("WIN_LENGTH", "4096")
    settings = Settings()
    assert settings.frames_per_second == pytest.approx(43.066, abs=0.01)
    assert settings.hz_per_bin == pytest.approx(5.383, abs=0.01)
    assert settings.overlap_percent == pytest.approx(87.5)


def test_get_settings_cached(monkeypatch) -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second
    get_settings.cache_clear()
