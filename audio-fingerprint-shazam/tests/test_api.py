"""API tests using FastAPI's TestClient (httpx)."""

from __future__ import annotations

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from afshazam.api.dependencies import get_matcher, get_repository
from afshazam.api.main import create_app
from afshazam.config import get_settings
from afshazam.database.repository import FingerprintRepository
from afshazam.matching.matcher import Matcher
from afshazam.pipelines.index_pipeline import index_samples


@pytest.fixture()
def client(repo: FingerprintRepository):
    """TestClient with repository/matcher bound to the per-test repository."""
    app = create_app()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_matcher] = lambda: Matcher(repo)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def query_wav_bytes(sine_440) -> bytes:
    import io

    settings = get_settings()
    buf = io.BytesIO()
    sf.write(buf, sine_440, settings.sample_rate, format="WAV")
    return buf.getvalue()


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "sqlite"
    assert body["database_ok"] is True
    assert body["cache_ok"] is None  # cache disabled
    assert body["app_env"] == "test" or body["app_env"] in {"dev", "test", "prod"}
    assert body["config"]["window"] == "hamming"
    assert body["version"] == "0.1.0"
    # Key DSP config surfaced for observability.
    for key in ("sample_rate", "n_fft", "hop_length", "fan_value", "match_min_confidence"):
        assert key in body["config"]


def test_health_reports_degraded_on_db_failure(client, monkeypatch) -> None:

    class BrokenRepo:
        def count_tracks(self):
            raise RuntimeError("db down")

    monkeypatch.setitem(client.app.dependency_overrides, get_repository, lambda: BrokenRepo())
    response = client.get("/health")
    assert response.status_code == 200  # probes never 500
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database_ok"] is False


def test_index_and_recognize(client, query_wav_bytes, sine_440) -> None:
    # Index the reference via the samples path into the same repo the app uses.
    repo = get_repository()
    index_samples(sine_440, get_settings().sample_rate, "Indexed Song", repo)

    # Recognize via the API.
    response = client.post(
        "/recognize",
        files={"file": ("query.wav", query_wav_bytes, "audio/wav")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["is_match"] is True
    assert body["matches"][0]["title"] == "Indexed Song"


def test_recognize_unindexed_returns_no_match(client, query_wav_bytes) -> None:
    response = client.post(
        "/recognize",
        files={"file": ("query.wav", query_wav_bytes, "audio/wav")},
    )
    assert response.status_code == 200
    assert response.json()["is_match"] is False


def test_recognize_rejects_bad_audio(client) -> None:
    response = client.post(
        "/recognize",
        files={"file": ("bad.wav", b"not audio at all", "audio/wav")},
    )
    assert response.status_code == 422


def test_index_endpoint(client, wav_files) -> None:
    files = [("files", (p.name, p.read_bytes(), "audio/wav")) for p in wav_files]
    response = client.post("/index", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["indexed"] + body["failed"] == 2
    assert all(r["ok"] for r in body["results"])


def test_index_rejects_unsupported_format(client) -> None:
    response = client.post(
        "/index", files=[("files", ("song.txt", b"hello", "text/plain"))]
    )
    assert response.status_code == 200
    body = response.json()
    assert body["failed"] == 1


def test_tracks_listing_and_delete(client, sine_440) -> None:
    repo = get_repository()
    track_id = index_samples(sine_440, get_settings().sample_rate, "To Delete", repo).track_id

    listing = client.get("/tracks").json()
    assert any(t["title"] == "To Delete" for t in listing["tracks"])

    assert client.delete(f"/tracks/{track_id}").status_code == 204
    assert client.delete(f"/tracks/{track_id}").status_code == 404


def test_songs_listing_and_detail(client, wav_files) -> None:
    p = wav_files[0]
    created = client.post(
        "/index/song", files={"file": (p.name, p.read_bytes(), "audio/wav")}
    ).json()
    assert created["indexed"] == 1
    track_id = created["results"][0]["track_id"]

    listing = client.get("/songs").json()
    assert listing["count"] >= 1
    assert any(t["id"] == track_id for t in listing["tracks"])

    detail = client.get(f"/songs/{track_id}").json()
    assert detail["id"] == track_id
    assert detail["n_hashes"] > 0
    assert client.get("/songs/999999").status_code == 404


def test_index_song_requires_exactly_one_source(client) -> None:
    response = client.post("/index/song")
    assert response.status_code == 400


def test_index_song_background_mode(client, wav_files) -> None:
    wav = wav_files[0]
    response = client.post(
        "/index/song",
        data={"async_mode": "true"},
        files={"file": (wav.name, wav.read_bytes(), "audio/wav")},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["job_id"]


def test_index_song_server_path(client, wav_files, monkeypatch, tmp_path) -> None:
    src = tmp_path / wav_files[0].name
    src.write_bytes(wav_files[0].read_bytes())
    response = client.post("/index/song", data={"path": str(src)})
    assert response.status_code == 202
    assert response.json()["indexed"] == 1
    missing = client.post("/index/song", data={"path": "no/such/file.wav"})
    assert missing.status_code == 404


def test_cors_headers(client) -> None:
    response = client.get("/health", headers={"Origin": "http://example.com"})
    assert response.headers.get("access-control-allow-origin") == "*"
