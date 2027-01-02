"""End-to-end check with stand-in services. Run: .venv/Scripts/python tests/test_app.py"""
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles may not be able to print Hindi
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fake_services as fake  # noqa: E402

tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
fake.install(Path(tmp.name))
from fastapi.testclient import TestClient  # noqa: E402
from dubber import media, server, speech, tts  # noqa: E402

B = "http://127.0.0.1:8770"
c = TestClient(server.app, base_url=B, headers={"origin": B})


def wait(pid):
    while (p := c.get(f"/api/projects/{pid}").json())["status"] in ("queued", "running"):
        time.sleep(0.3)
    return p


def posts(part):
    return [x for x in fake.LOG if part in x[0] and x[2]]


# requests from other sites or host names are refused
assert c.post("/api/settings", json={}, headers={"origin": "http://evil.example"}).status_code == 403
assert c.get("/api/options", headers={"host": "evil.example"}).status_code == 400
assert "fake-" not in c.get("/api/options").text
# files that aren't video are refused and leave nothing behind
assert c.put("/api/projects?name=a.mp4", content=b"nonsense").status_code == 400
assert not list(Path(tmp.name).iterdir())
assert c.get("/api/projects/0123456789ab").status_code == 404

p = c.put("/api/projects?name=My clip.mp4", content=(HERE / "sample.mp4").read_bytes()).json()
pid = p["id"]
# the library: a picture and the state of each video
r = c.get(f"/api/projects/{pid}/thumb")
assert r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
assert c.get("/api/projects/0123456789ab/thumb").status_code == 404
entry = c.get("/api/projects").json()[0]
assert entry["duration"] > 1 and not entry["scripted"] and not entry["dubbed"]
req = {"model": "en-ru-uk", "source_lang": "en", "target_lang": "hi", "speakers": 0, "notes": "Mary is a child"}
assert c.post(f"/api/projects/{pid}/analyze", json=req | {"source_lang": "xx"}).status_code == 400
fake.FAIL["claude_bad_once"] = True  # a line is missing from the first answer: it must ask again
assert c.post(f"/api/projects/{pid}/analyze", json=req).status_code == 200
assert c.post(f"/api/projects/{pid}/analyze", json=req).status_code == 409
p = wait(pid)
assert p["status"] == "ready", p["error"]
assert len(posts("/v1/messages")) == 2
body = posts("/v1/messages")[0][2]
assert body["model"] == "claude-opus-5-6" and body["output_config"]["format"]["type"] == "json_schema"
assert sum(b["type"] == "image" for b in body["messages"][0]["content"]) == len(p["lines"]) == 10
assert {x["name"]: x["voice"] for x in p["characters"]} == {"Father": "hemant", "Mary": "kalpana"}

# no credits: a clear message, and the script survives
fake.FAIL["tts_status"] = 402
c.post(f"/api/projects/{pid}/dub", json={})
p = wait(pid)
assert p["status"] == "error" and "credits" in p["error"] and len(p["lines"]) == 10
fake.FAIL["tts_status"] = 0
fake.LOG.clear()
c.post(f"/api/projects/{pid}/dub", json={})
p = wait(pid)
assert p["status"] == "done", p["error"]
sent = posts("text-to-speech")
assert len(sent) == 10 and sent[0][2]["model_id"] == "eleven_v4" and sent[0][2]["language_code"] == "hi"
assert any(s[2]["text"].startswith("[whispers, frightened] ") for s in sent)
out = Path(tmp.name) / pid / p["output"]
a, b = media.probe(HERE / "sample.mp4"), media.probe(out)
assert abs(a["duration"] - b["duration"]) < 0.15, (a, b)
assert p["lines"][7]["fit"]["tempo"] > 1.1, p["lines"][7]["fit"]  # the long line was sped up

# editing one line pays for one line
fake.LOG.clear()
e = {"characters": [{k: x[k] for k in ("id", "name", "voice")} for x in p["characters"]],
     "lines": [{k: x[k] for k in ("id", "character", "delivery", "translation")} for x in p["lines"]]}
e["lines"][0]["translation"] = "नमस्ते, मैरी।"
assert c.post(f"/api/projects/{pid}/script", json=e).status_code == 200
c.post(f"/api/projects/{pid}/dub", json={"keep_sounds": False})
p = wait(pid)
assert p["status"] == "done" and len(posts("text-to-speech")) == 1

# the original English is gone and Hindi is there, at the right times
x16 = media.read_audio(out, 16000, 1)[0]
hindi = speech.transcribe(x16, "hi-mr-ur", "hi")
print("TinyASR hears in the dub:", " ".join(w[3] for w in hindi))
assert sum(any("\u0900" <= ch <= "\u097f" for ch in w[3]) for w in hindi) > 0.7 * len(hindi) > 20
assert c.get(f"/api/projects/{pid}/output", headers={"range": "bytes=0-9"}).status_code == 206
print("fits:", [l["fit"] for l in p["lines"]])

# line building and casting
W = [[0, .4, False, "Hi"], [.5, .9, False, "there."], [1, 1.3, False, "No,"], [1.4, 1.6, False, "you"], [1.7, 2, False, "go."]]
T = [[0, .95, 0], [.95, 1.35, 1], [1.35, 1.65, 0], [1.65, 2.1, 1]]
assert [(l["text"], l["voice_group"]) for l in speech.to_lines(W, T)] == [("Hi there.", 0), ("No, you go.", 1)]
assert speech.to_lines(W, [])[0]["voice_group"] is None
assert tts.script_text("हाँ", "neutral") == "हाँ" and tts.script_text("हाँ", "a]b[") == "[a b] हाँ"
print("ALL PASSED")
