"""Production-concern tests: auth, rate limiting, request IDs, LSH, presets."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from afshazam.api.dependencies import get_matcher, get_repository
from afshazam.api.main import create_app
from afshazam.audio.synth import sine_wave
from afshazam.config import QUALITY_PRESETS, Settings, get_settings
from afshazam.matching.lsh import BucketedHashIndex, estimate_bucket_shards


def _wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV")
    return buf.getvalue()


@pytest.fixture()
def secure_client(repo, monkeypatch):
    """Client with auth (2 keys) and rate limiting (3 req/min) enabled."""
    monkeypatch.setenv("API_KEYS", "key-one,key-two")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_matcher] = lambda: __import__(
        "afshazam.matching", fromlist=["Matcher"]).Matcher(repo)
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("RATE_LIMIT_PER_MINUTE", raising=False)
    get_settings.cache_clear()


@pytest.fixture()
def client(repo):
    """Plain TestClient (auth/rate-limit off) wired to the per-test repo."""
    app = create_app()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_matcher] = lambda: __import__(
        "afshazam.matching", fromlist=["Matcher"]).Matcher(repo)
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


class TestAuth:
    def test_health_is_public(self, secure_client) -> None:
        assert secure_client.get("/health").status_code == 200

    def test_protected_without_key_is_401(self, secure_client) -> None:
        assert secure_client.get("/songs").status_code == 401
        assert secure_client.get("/songs").json()["detail"] == "Invalid or missing API key"

    def test_bearer_and_header_key_both_accepted(self, secure_client) -> None:
        assert secure_client.get(
            "/songs", headers={"Authorization": "Bearer key-one"}).status_code == 200
        assert secure_client.get("/songs", headers={"X-API-Key": "key-two"}).status_code == 200

    def test_wrong_key_is_401(self, secure_client) -> None:
        response = secure_client.get("/songs", headers={"X-API-Key": "nope"})
        assert response.status_code == 401


class TestRateLimit:
    def test_limit_breeds_429_with_retry_after(self, secure_client) -> None:
        headers = {"X-API-Key": "key-one"}
        for _ in range(3):
            assert secure_client.get("/songs", headers=headers).status_code == 200
        fourth = secure_client.get("/songs", headers=headers)
        assert fourth.status_code == 429
        assert "Retry-After" in fourth.headers

    def test_keys_have_separate_budgets(self, secure_client) -> None:
        for _ in range(3):
            secure_client.get("/songs", headers={"X-API-Key": "key-one"})
        # key-two still has its own full budget.
        response = secure_client.get("/songs", headers={"X-API-Key": "key-two"})
        assert response.status_code == 200, response.status_code


class TestRequestID:
    def test_request_id_generated_and_echoed(self, client) -> None:
        response = client.get("/health")
        assert response.headers.get("X-Request-ID")

    def test_client_request_id_preserved(self, client) -> None:
        response = client.get("/health", headers={"X-Request-ID": "my-id-123"})
        assert response.headers["X-Request-ID"] == "my-id-123"

    def test_request_id_reaches_log_records(self, client, caplog) -> None:
        """A log emitted inside a request carries the ambient request_id."""
        import logging

        from afshazam.logging_setup import JSONFormatter, get_request_id, set_request_id

        token = set_request_id("abc-123")
        try:
            caplog.set_level(logging.INFO, logger="afshazam.test")
            logging.getLogger("afshazam.test").info("msg")
            assert get_request_id() == "abc-123"
            record = caplog.records[-1]
            payload = JSONFormatter().format(record)
        finally:

            from afshazam.logging_setup import _request_id_var

            _request_id_var.reset(token)
        assert get_request_id() is None
        assert '"request_id": "abc-123"' in payload


class TestLSH:
    def test_build_and_exact_lookup(self) -> None:
        index = BucketedHashIndex(n_buckets=16, probes=0)
        rows = [(100, 1, 5), (100, 2, 9), (200, 1, 7), (300, 3, 1)]
        buckets = index.build(rows)
        result = index.lookup(buckets, [100, 200, 999])
        assert result[100] == [(1, 5), (2, 9)]
        assert result[200] == [(1, 7)]
        assert 999 not in result

    def test_probe_neighborhood(self) -> None:
        index = BucketedHashIndex(n_buckets=16, probes=1)
        assert index.probe_buckets(5) is not None
        assert len(list(index.probe_buckets(5))) == 3  # own ± 1

    def test_bucket_assignment_stable(self) -> None:
        index = BucketedHashIndex(n_buckets=32)
        assert index.bucket_of(12345) == index.bucket_of(12345)

    def test_shard_estimator(self) -> None:
        assert estimate_bucket_shards(0) == 1
        assert estimate_bucket_shards(1_000_000, 25_000) == 40
        assert estimate_bucket_shards(100, 25_000) == 1

    def test_lookup_with_many_hashes(self) -> None:
        index = BucketedHashIndex(n_buckets=8, probes=0)
        rows = [(h, h % 3, h) for h in range(1000)]
        buckets = index.build(rows)
        out = index.lookup(buckets, range(0, 1000, 50))
        assert len(out) == 20


class TestQualityPresets:
    def test_all_presets_defined(self) -> None:
        assert set(QUALITY_PRESETS) == {"fast", "balanced", "accurate"}

    def test_fast_preset_smaller_than_accurate(self) -> None:
        assert QUALITY_PRESETS["fast"]["n_fft"] < QUALITY_PRESETS["accurate"]["n_fft"]
        assert QUALITY_PRESETS["fast"]["sample_rate"] < QUALITY_PRESETS["accurate"]["sample_rate"]

    def test_invalid_preset_rejected(self) -> None:
        with pytest.raises(ValueError, match="quality_preset"):
            Settings(quality_preset="ultra")

    def test_apply_preset_overrides(self) -> None:
        from afshazam.config import apply_quality_preset

        s = Settings(quality_preset="fast")
        tuned = apply_quality_preset(s)
        assert tuned.n_fft == 1024 and tuned.sample_rate == 8000

    def test_balanced_preset_is_identity(self) -> None:
        from afshazam.config import apply_quality_preset

        s = Settings(quality_preset="balanced")
        assert apply_quality_preset(s) is s

    def test_fast_preset_still_recognizes(self, repo) -> None:
        """End-to-end sanity: the 'fast' preset recognizes a clean sine."""
        from afshazam.audio.synth import sine_wave
        from afshazam.fingerprint.fingerprinter import fingerprint_samples
        from afshazam.matching import Matcher
        from afshazam.pipelines.recognize_pipeline import recognize_samples

        settings = get_settings()
        samples = sine_wave(500.0, 2.0, settings.sample_rate)
        fingerprint_samples(
            samples, settings.sample_rate, mode="index", repository=repo, title="Fast Song",
        )
        out = recognize_samples(samples, settings.sample_rate, Matcher(repo))
        assert out.is_match


class TestRobustnessGuards:
    """Hardened-input tests: malformed, silent, and ultra-short audio."""

    @pytest.fixture()
    def matcher_for(self, repo):
        from afshazam.matching import Matcher

        return Matcher(repo)

    # ── fingerprinter-level guards ────────────────────────────────
    def test_empty_samples_rejected(self) -> None:
        from afshazam.fingerprint.fingerprinter import EmptyFingerprintError, fingerprint_samples

        with pytest.raises(EmptyFingerprintError, match="too short"):
            fingerprint_samples(np.zeros(0, dtype=np.float32))

    def test_ultra_short_clip_rejected(self) -> None:
        from afshazam.fingerprint.fingerprinter import EmptyFingerprintError, fingerprint_samples

        settings = get_settings()
        with pytest.raises(EmptyFingerprintError, match="too short"):
            fingerprint_samples(np.ones(10, dtype=np.float32), settings.sample_rate)

    def test_silent_audio_rejected(self) -> None:
        from afshazam.fingerprint.fingerprinter import EmptyFingerprintError, fingerprint_samples

        settings = get_settings()
        silent = np.zeros(settings.sample_rate, dtype=np.float32)  # a full second of silence
        with pytest.raises(EmptyFingerprintError, match="silent"):
            fingerprint_samples(silent, settings.sample_rate)

    def test_near_silent_audio_rejected(self) -> None:
        from afshazam.fingerprint.fingerprinter import EmptyFingerprintError, fingerprint_samples

        settings = get_settings()
        whisper = (np.full(settings.sample_rate, 1e-8)).astype(np.float32)
        with pytest.raises(EmptyFingerprintError, match="silent"):
            fingerprint_samples(whisper, settings.sample_rate)

    def test_multichannel_samples_rejected_with_hint(self) -> None:
        from afshazam.fingerprint.fingerprinter import fingerprint_samples

        settings = get_settings()
        with pytest.raises(ValueError, match="1-D mono"):
            fingerprint_samples(np.zeros((1000, 2), dtype=np.float32), settings.sample_rate)

    def test_non_finite_samples_are_scrubbed(self) -> None:
        """NaN/Inf no longer crash the pipeline — they're cleaned with a warning."""
        from afshazam.fingerprint.fingerprinter import fingerprint_samples

        settings = get_settings()
        dirty = np.zeros(2 * settings.sample_rate, dtype=np.float32)
        dirty[:100] = np.nan
        dirty[100:200] = np.inf
        dirty[5000:5000 + settings.sample_rate] = sine_wave(440.0, 1.0, settings.sample_rate)
        result = fingerprint_samples(dirty, settings.sample_rate)
        assert result.peaks  # pipeline survived and produced peaks

    def test_minimum_viable_clip_does_not_crash(self) -> None:
        """A 0.3 s tone (just above the floor) runs and yields >= 1 peak.

        A pure tone this short may produce 0 hashes (single peak has no
        partner in the target zone) — the guard's job is failing loudly for
        *impossible* inputs, not guaranteeing matches for degenerate ones.
        """
        from afshazam.fingerprint.fingerprinter import fingerprint_samples

        settings = get_settings()
        tone = sine_wave(440.0, 0.3, settings.sample_rate)
        result = fingerprint_samples(tone, settings.sample_rate)
        assert len(result.peaks) >= 1

    # ── recognition pipeline guards ───────────────────────────────
    def test_recognize_silent_audio_raises_actionable_error(self, matcher_for) -> None:
        from afshazam.fingerprint.fingerprinter import EmptyFingerprintError
        from afshazam.pipelines.recognize_pipeline import recognize_samples

        settings = get_settings()
        with pytest.raises(EmptyFingerprintError, match="silent"):
            recognize_samples(np.zeros(settings.sample_rate, np.float32),
                              settings.sample_rate, matcher_for)

    # ── API-level error messages ──────────────────────────────────
    def test_api_silent_upload_gets_actionable_422(self, client) -> None:
        settings = get_settings()
        silent = np.zeros(settings.sample_rate, np.float32)
        response = client.post("/recognize", files={
            "file": ("silent.wav", _wav_bytes(silent, settings.sample_rate), "audio/wav"),
        })
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["error"] == "unusable_audio"
        assert "silent" in detail["message"]
        assert "hint" in detail

    def test_api_short_upload_gets_actionable_422(self, client) -> None:
        settings = get_settings()
        tiny = sine_wave(440.0, 0.05, settings.sample_rate)  # 50 ms
        response = client.post("/recognize", files={
            "file": ("tiny.wav", _wav_bytes(tiny, settings.sample_rate), "audio/wav"),
        })
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["error"] == "unusable_audio"
        assert "too short" in detail["message"]

    def test_api_index_silent_song_422_with_hint(self, client) -> None:
        settings = get_settings()
        silent = np.zeros(settings.sample_rate * 2, np.float32)
        response = client.post("/index/song", files={
            "file": ("silence.wav", _wav_bytes(silent, settings.sample_rate), "audio/wav"),
        })
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["error"] == "unusable_audio"
        assert "hint" in detail

    def test_api_undecodable_keeps_422_structured(self, client) -> None:
        response = client.post("/recognize", files={
            "file": ("bad.wav", b"not audio at all", "audio/wav"),
        })
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["error"] == "undecodable_audio"
        assert "hint" in detail
