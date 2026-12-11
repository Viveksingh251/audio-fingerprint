"""Smoke-test the running API: upload a demo query and check the match."""
import json
import urllib.request
import uuid

path = "data/demo/queries/q_crystal_waltz_clean.wav"
boundary = uuid.uuid4().hex
with open(path, "rb") as f:
    payload = f.read()

part = (
    "--" + boundary + "\r\n"
    'Content-Disposition: form-data; name="file"; filename="q.wav"\r\n'
    "Content-Type: audio/wav\r\n\r\n"
).encode() + payload + ("\r\n--" + boundary + "--\r\n").encode()

req = urllib.request.Request(
    "http://127.0.0.1:8000/recognize",
    data=part,
    headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
    method="POST",
)
resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
print(json.dumps(resp, indent=2)[:800])
