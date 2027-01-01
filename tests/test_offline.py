"""Offline mode with a stand-in Mac. Run: .venv/Scripts/python tests/test_offline.py"""
import io
import json
import sys
import tempfile
import time
import wave
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fastapi.testclient import TestClient  # noqa: E402
from dubber import offline, pipeline, server  # noqa: E402

tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
pipeline.ROOT, pipeline.SETTINGS = Path(tmp.name), Path(tmp.name) / "settings.json"
pipeline.key = lambda n: json.loads(pipeline.SETTINGS.read_text()).get(n) if pipeline.SETTINGS.exists() else None
B = "http://127.0.0.1:8770"
c = TestClient(server.app, base_url=B, headers={"origin": B})
asked, spoken, answers = [], [], []


def gemma(url, json=None, timeout=None):
    if url.endswith("/api/generate"):
        asked.append("unload")
        return httpx.Response(200, json={})
    scene = __import__("json").loads(json["messages"][1]["content"])
    asked.append(scene)
    lines = [{"id": l["id"], "meaning": "m", "translation": f"पंक्ति {l['id']}", "delivery": "sad"} for l in scene["translate"]]
    if len(asked) == 1:
        lines.pop()  # a line is missing: it must ask again
    if len(asked) == 2:
        lines[0]["translation"] = "यह 형님 है"  # untranslated words: it must ask again
    return httpx.Response(200, json={"message": {"content": __import__("json").dumps({"lines": lines})}})


def say(self, text, voice, lang, delivery):
    spoken.append((self.engine, text, voice, lang, delivery))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
        w.writeframes((np.sin(np.arange(24000) / 20) * 9000).astype("<i2").tobytes())
    return out.getvalue()


offline.httpx = SimpleNamespace(post=gemma, HTTPError=httpx.HTTPError)
offline.ollama = lambda host: nullcontext("http://mac")
offline.Speaker.say = say


def wait(pid):
    while (p := c.get(f"/api/projects/{pid}").json())["status"] in ("queued", "running"):
        time.sleep(0.3)
    return p


# an address can't smuggle in SSH options or commands
for bad in ("-oProxyCommand=calc@x", "me@-x", "me@host;ls", "me@host ls", "host"):
    assert c.post("/api/settings", json={"OFFLINE_HOST": bad}).status_code == 422, bad
assert c.post("/api/settings", json={"OFFLINE_HOST": "me@192.168.1.20"}).json()["offline_host"] == "me@192.168.1.20"
for engine, n in (("libra", 8), ("maya2", 20)):
    vs = c.get(f"/api/voices?engine={engine}").json()
    assert len(vs) == n and all(c.get(v["preview"]).status_code == 200 for v in vs)
assert c.get("/voices/..%2f..%2fsettings.json").status_code == 404

pid = c.put("/api/projects?name=a.mp4", content=(HERE / "sample.mp4").read_bytes()).json()["id"]
req = {"model": "en-ru-uk", "source_lang": "en", "target_lang": "hi", "translator": "gemma", "engine": "libra"}
assert c.post(f"/api/projects/{pid}/analyze", json=req).status_code == 200
p = wait(pid)
assert p["status"] == "ready", p["error"]
assert len([a for a in asked if a != "unload"]) == 3 and asked[-1] == "unload"
assert sorted(x["gender"] for x in p["characters"]) == ["female", "male"], p["characters"]
assert {x["gender"]: x["voice"] for x in p["characters"]} == {"female": "nina", "male": "omar"}
assert all("형" not in l["translation"] and "seconds" not in l for l in p["lines"])

c.post(f"/api/projects/{pid}/dub", json={})
p = wait(pid)
assert p["status"] == "done", p["error"]
assert len(spoken) == len(p["lines"]) and all(s[0] == "libra" and s[3:] == ("hi", "sad") for s in spoken)
c.post(f"/api/projects/{pid}/dub", json={})
assert wait(pid)["status"] == "done" and len(spoken) == len(p["lines"])  # nothing changed: nothing is spoken again
p = c.post(f"/api/projects/{pid}/engine", json={"engine": "maya2"}).json()
assert p["engine"] == "maya2" and all(x["voice"] in [v["id"] for v in offline.voices("maya2")] for x in p["characters"])
c.post(f"/api/projects/{pid}/dub", json={})
assert wait(pid)["status"] == "done" and spoken[-1][0] == "maya2"

assert offline.style("nervous, psyching self up") == "frightened" and offline.style("neutral") == ""
long = [{"id": i, "character": "c0", "seconds": 2, "text": str(i)} for i in range(60)]
asked[:] = [0, 0]
offline.translate(long, [{"id": "c0", "name": "Man 1"}], "English", "Hindi", "hi", "", "")
assert [len(a["translate"]) for a in asked[2:-1]] == [24, 24, 12] and all(l["translation"] for l in long)
print("ALL PASSED")
