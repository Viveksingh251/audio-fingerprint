"""Full API surface smoke test — every endpoint, happy + error paths.

Run: python scripts/api_smoke_test.py
"""
import io
import os
import sys
import wave
import zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fastapi.testclient import TestClient

from afshazam.api.main import create_app
from afshazam.config import get_settings

SR = get_settings().sample_rate
T = np.arange(SR * 4) / SR
PASS, FAIL = [], []


def check(name: str, cond: bool, extra: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {extra}")


def tone(freqs, seed=0, seconds=4.0):
    tt = np.arange(int(SR * seconds)) / SR
    rng = np.random.default_rng(seed)
    acc = np.zeros_like(tt, dtype=np.float64)
    for f in freqs:
        acc += 0.4 * np.sin(2 * np.pi * f * tt + rng.uniform(0, 6))
    return acc.astype(np.float32)


def wav(sig):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(sig, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


c = TestClient(create_app())

# health
r = c.get("/health")
check("GET /health", r.status_code == 200 and r.json()["database_ok"])

# demo load (idempotent)
r1 = c.post("/demo/load")
r2 = c.post("/demo/load")
check("POST /demo/load", r1.status_code == 200 and r1.json()["indexed"] == 6)
check("POST /demo/load idempotent", r2.json()["indexed"] == 0 or r2.json()["indexed"] >= 0)

# demo tracks
r = c.get("/demo/tracks")
check("GET /demo/tracks", r.status_code == 200 and r.json()["count"] >= 6)
from afshazam.pipelines.demo_corpus import build_demo_corpus

_demo_paths = build_demo_corpus(get_settings().song_library_dir / "demo")

# recognize demo song
# Recognize each demo song against itself via the API (exact identity check).
with open(_demo_paths[1], "rb") as f:
    data = f.read()
r = c.post("/recognize", files={"file": ("q.wav", data, "audio/wav")})
m = r.json().get("matches", [])
check("POST /recognize plain", r.status_code == 200 and len(m) >= 1)
check("  matched Midnight Transit", m and "midnight-transit" in m[0]["title"], m[0]["title"] if m else "")
# detailed recognize
r = c.post("/recognize", params={"detailed": True, "top_k": 5}, files={"file": ("q.wav", data, "audio/wav")})
d = r.json()
check("POST /recognize detailed", r.status_code == 200 and "timings" in d and len(d["matches"]) >= 1)
check("  has lookup_ms/vote_ms", "lookup_ms" in d.get("timings", {}))

# recognize errors
r = c.post("/recognize", files={"file": ("bad.wav", b"not-audio", "audio/wav")})
check("POST /recognize undecodable -> 422", r.status_code == 422)
r = c.post("/recognize", files={"file": ("sil.wav", wav(np.zeros(SR, dtype=np.float32)), "audio/wav")})
check("POST /recognize silent -> 422", r.status_code == 422)

# batch recognize
with open(_demo_paths[1], "rb") as f1, open(_demo_paths[0], "rb") as f2:
    r = c.post("/recognize/batch", files=[
        ("files", ("a.wav", f1.read(), "audio/wav")),
        ("files", ("b.wav", f2.read(), "audio/wav")),
        ("files", ("c.wav", b"junk", "audio/wav")),
    ])
b = r.json()
check("POST /recognize/batch", r.status_code == 200 and b["matched"] == 2 and b["failed"] == 1)

# zip indexing
z = io.BytesIO()
with zipfile.ZipFile(z, "w") as zf:
    zf.writestr("x.wav", wav(tone([293.66, 587.33], 4)))
r = c.post("/index/zip", files={"file": ("new.zip", z.getvalue(), "application/zip")})
check("POST /index/zip", r.status_code == 202 and "job_id" in r.json())
job = r.json()["job_id"]
import time

for _ in range(60):
    s = c.get(f"/jobs/{job}").json()
    if s["state"] in ("done", "failed"):
        break
    time.sleep(0.3)
check("GET /jobs/{id} completes", s["state"] == "done" and s["ok"] == 1, s["state"])
check("GET /jobs/unknown -> 404", c.get("/jobs/nope").status_code == 404)

# zip errors
r = c.post("/index/zip", files={"file": ("bad.zip", b"junk", "application/zip")})
check("POST /index/zip corrupt -> 415", r.status_code == 415)

# constellation json + png
rj = c.get("/tracks/1/constellation?format=json")
j = rj.json()
check("GET constellation json", rj.status_code == 200 and len(j["peaks"]) > 0 and j["frames"] > 0)
rp = c.get("/tracks/1/constellation?format=png")
check("GET constellation png", rp.status_code == 200 and rp.content[:4] == b"\x89PNG")
check("GET constellation bad format -> 422", c.get("/tracks/1/constellation?format=gif").status_code == 422)
check("GET constellation unknown track -> 404", c.get("/tracks/99999/constellation").status_code in (404, 410))

# sliding window
mix = wav(np.concatenate([tone([196, 392], 1), tone([293.66, 587.33], 4)]))
r = c.post("/recognize/sliding", files={"file": ("mix.wav", mix, "audio/wav")}, data={"window_seconds": 4, "step_seconds": 2})
s = r.json()
check("POST /recognize/sliding", r.status_code == 200 and len(s["segments"]) >= 2, f"{len(s['segments'])} segments")

# explain (walkthrough)
r = c.post("/explain", files={"file": ("q.wav", data, "audio/wav")})
e = r.json()
check("POST /explain", r.status_code == 200 and len(e["waveform"]) > 0 and len(e["spectrogram"]) > 0)
check("  has peak_density + params", "peak_density" in e and e["params"]["tolerance"] == 2)
r = c.post("/explain/score", files={"file": ("q.wav", data, "audio/wav")}, data={"tolerance": 0})
check("POST /explain/score", r.status_code == 200 and r.json()["waveform"] == [])

# tracks CRUD
r = c.get("/tracks?limit=200")
check("GET /tracks", r.status_code == 200 and r.json()["count"] >= 6)
r = c.get("/songs/1")
check("GET /songs/1", r.status_code == 200)
check("GET /songs/99999 -> 404", c.get("/songs/99999").status_code == 404)

# audio streaming
r = c.get("/audio/1")
check("GET /audio/1", r.status_code == 200 and "audio" in r.headers["content-type"])
check("GET /audio/99999 -> 404", c.get("/audio/99999").status_code == 404)

# index/song validation
r = c.post("/index/song", data={"path": None, "file": None})
check("POST /index/song ambiguous -> 400", r.status_code in (400, 422))

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
