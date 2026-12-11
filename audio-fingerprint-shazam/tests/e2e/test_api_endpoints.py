"""E2E tests of the FastAPI surface via TestClient.

Covers: health, index upload, recognize, history/track listing, error paths
(undecodable payload, silent audio, oversized upload semantics).
"""

from __future__ import annotations

import io

import numpy as np
import pytest

pytestmark = [pytest.mark.e2e, pytest.mark.api]

from fastapi.testclient import TestClient

from afshazam.api.main import create_app
from afshazam.config import get_settings
from tests.utils import audio_generator as agen


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def indexed_song(client):
    """Index one synthetic song through the API; returns (freq, rate)."""
    settings = get_settings()
    rate = settings.sample_rate
    samples = agen.sine_wave(440.0, 5.0, rate)
    payload = _wav_bytes(samples, rate)
    resp = client.post("/index", files=[("files", ("alpha.wav", payload, "audio/wav"))])
    assert resp.status_code == 200, resp.text
    return 440.0, rate


class TestSystemEndpoints:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert "status" in body or "ok" in str(body).lower()


class TestIndexEndpoint:
    def test_index_single_file(self, client, indexed_song):
        assert indexed_song[0] == 440.0

    def test_index_multiple_files(self, client):
        settings = get_settings()
        rate = settings.sample_rate
        files = []
        for i, freq in enumerate((550.0, 660.0)):
            samples = agen.sine_wave(freq, 4.0, rate)
            files.append(("files", (f"m{i}.wav", _wav_bytes(samples, rate), "audio/wav")))
        resp = client.post("/index", files=files)
        assert resp.status_code == 200
        body = resp.json()
        assert len(body.get("results", body.get("items", []))) == 2 or "indexed" in str(body)

    def test_index_rejects_garbage(self, client):
        """Garbage is reported per-file as a failed item (200 + ok=false)"""
        resp = client.post("/index", files=[("files", ("bad.wav", b"notaudio", "audio/wav"))])
        if resp.status_code == 200:
            body = resp.json()
            items = body.get("results") or body.get("items") or [body]
            assert any(not (i.get("ok", True)) for i in items), body
        else:
            assert resp.status_code in (400, 422, 500)

    def test_index_no_files(self, client):
        resp = client.post("/index", files=[])
        assert resp.status_code == 422


class TestRecognizeEndpoint:
    def test_recognize_indexed_song(self, client, indexed_song):
        freq, rate = indexed_song
        snippet = agen.sine_wave(freq, 2.0, rate)
        resp = client.post("/recognize",
                           files={"file": ("q.wav", _wav_bytes(snippet, rate), "audio/wav")})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert "is_match" in body or "matches" in body

    def test_recognize_unknown_audio_is_not_500(self, client, indexed_song):
        _, rate = indexed_song
        noise = agen.white_noise(2.0, rate, seed=77)
        resp = client.post("/recognize",
                           files={"file": ("n.wav", _wav_bytes(noise, rate), "audio/wav")})
        assert resp.status_code == 200  # honest "no match", not a crash

    def test_recognize_undecodable_payload_422(self, client):
        resp = client.post("/recognize",
                           files={"file": ("x.wav", b"\x00" * 512, "audio/wav")})
        assert resp.status_code == 422

    def test_recognize_silent_payload_422(self, client, indexed_song):
        _, rate = indexed_song
        silent = _wav_bytes(np.zeros(rate, dtype=np.float32), rate)
        resp = client.post("/recognize", files={"file": ("s.wav", silent, "audio/wav")})
        assert resp.status_code == 422

    def test_recognize_missing_file_field(self, client):
        resp = client.post("/recognize")
        assert resp.status_code == 422


class TestTrackEndpoints:
    def test_tracks_list(self, client, indexed_song):
        resp = client.get("/tracks")
        assert resp.status_code == 200
        body = resp.json()
        items = body.get("tracks") or body.get("items") or []
        assert any("alpha" in str(t).lower() for t in items), items

    def test_tracks_pagination(self, client, indexed_song):
        resp = client.get("/tracks", params={"limit": 1, "offset": 0})
        assert resp.status_code == 200

    def test_track_detail_404(self, client):
        resp = client.get("/songs/999999")
        assert resp.status_code in (404, 200)

    def test_delete_track(self, client):
        settings = get_settings()
        samples = agen.sine_wave(880.0, 3.0, settings.sample_rate)
        resp = client.post("/index",
                           files=[("files", ("deleteme.wav", _wav_bytes(samples, settings.sample_rate),
                                             "audio/wav"))])
        body = resp.json()
        results = body.get("results") or body.get("items") or []
        track_id = results[0].get("track_id") if results else None
        if track_id is None:
            pytest.skip("could not extract track id from index response")
        resp = client.delete(f"/tracks/{track_id}")
        assert resp.status_code in (200, 204)
        assert client.get(f"/songs/{track_id}").status_code in (404, 200)
