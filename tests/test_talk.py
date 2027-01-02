"""Talk with a stand-in Mac. Run: .venv/Scripts/python tests/test_talk.py"""
import json
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient  # noqa: E402
from dubber import live, offline, pipeline, server, talk  # noqa: E402

tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
talk.ROOT = Path(tmp.name) / "talks"
offline.ollama = lambda host: nullcontext("http://127.0.0.1:9")
pipeline.key = lambda n: "me@mac"
pipeline.list_projects = lambda: []
asked, spoken, models = [], [], []


def chat(self, messages, format=None, **o):
    asked.append(messages)
    if format:
        yield json.dumps({"facts": ["The user's name is Asha.", "Card 4111 1111 1111 1111"]})
    elif o["num_predict"] > 1:
        models.append(self.llm)
        last = messages[-1]["content"]
        if "story" in last:
            for i in range(40):
                yield f"[dramatic] Part {i} of the story. " if not i else f"Part {i} of the story. "
                time.sleep(0.01)
        else:
            yield from ("[wa", "rm] He", "llo there! <lau", "gh> ", "[sad] How are", " you <dance>?")


def stream(self, text, voice, lang, fast=False, style="", seed=0):
    spoken.append((text, voice, lang, style))
    for _ in range(4):
        yield (np.sin(np.arange(6000) / 20) * 9000).astype("<i2").tobytes(), 24000  # 1 s a sentence


talk.Talk._chat = chat
offline.Speaker.stream = stream
B = "http://127.0.0.1:8770"
c = TestClient(server.app, base_url=B, headers={"origin": B})
W = "ws://127.0.0.1:8770/api/talk"
START = {"character": "mira", "model": "en-ru-uk", "source": "en", "target": "en"}


def until(ws, *kinds):
    seen = []
    while True:
        m = ws.receive()
        if m["type"] == "websocket.close":
            return seen
        d = {"type": "sound"} if m.get("bytes") else json.loads(m["text"])
        assert d["type"] != "error", d
        seen.append(d)
        if d["type"] in kinds:
            return seen


assert c.get("/talk").status_code == c.get("/voice.js").status_code == 200
assert [x["name"] for x in c.get("/api/characters").json()] == [p[1] for p in talk.PRESETS]
mine = c.post("/api/characters", json={"name": "Zed", "voice": "omar", "persona": "A pirate."}).json()
assert c.post("/api/characters", json={"name": "Zed", "voice": "nobody", "persona": "x"}).status_code == 422
assert c.post(f"/api/characters/{mine['id']}", json={"name": "Zoe", "voice": "nina", "persona": "A pilot."}).json()["name"] == "Zoe"
assert c.delete(f"/api/characters/{mine['id']}").status_code == 200 and c.delete(f"/api/characters/{mine['id']}").status_code == 404
assert c.get("/api/characters/..%2f..%2fsettings").status_code in (404, 405)

with c.websocket_connect(W) as ws:
    ws.send_json(START)
    until(ws, "ready")
    assert c.post("/api/characters/mira/memory", json={"facts": []}).status_code == 409
    ws.send_json({"say": "Hi, I am Asha."})
    seen = until(ws, "delay")
    while len(spoken) < 3:  # the first is the warm-up
        time.sleep(0.05)
    assert spoken[1:] == [("Hello there!", "nina", "en", "warm"), ("<laugh> How are you ?", "nina", "en", "sad")], spoken
    time.sleep(2.2)
    # interrupted: only what was heard is remembered
    ws.send_json({"say": "Tell me a story."})
    until(ws, "delay")
    time.sleep(1.5)
    ws.send_json({"say": "Stop."})
    assert any(d["type"] == "hush" for d in until(ws, "hush"))
    time.sleep(2.5)
    ws.send_text("stop")
    seen = until(ws)
    assert any(d["type"] == "memory" for d in seen)
m = talk.load("mira")
assert m["messages"][1]["content"] == "Hello there! How are you?"
assert m["messages"][1]["acted"] == "[warm] Hello there! [sad] <laugh> How are you ?"
roles = [x["role"] for x in m["messages"]]
assert roles == ["user", "assistant"] * 3, m["messages"]
told = m["messages"][3]["content"]
assert told.startswith("Part 0 of the story.") and told.count("Part") <= 3, told
assert m["facts"] == ["The user's name is Asha."] and m["noted"] == 6

# the next conversation knows it
asked.clear()
with c.websocket_connect(W) as ws:
    ws.send_json(START | {"aloud": False, "llm": "someone/other:4b"})
    until(ws, "ready")
    ws.send_json({"say": "Who am I?"})
    until(ws, "answer")
    time.sleep(0.5)
    ws.send_text("stop")
    until(ws)
assert "name is Asha" in asked[1][0]["content"] and asked[1][-1]["content"].startswith("Who am I?\n\n(Answer in English.") and len(asked[1]) == 8
assert models[0] == offline.GEMMA and models[-1] == "someone/other:4b"
assert not live.busy.locked()

# the microphone hearing the character is not the user
t = talk.Talk(talk.load("mira"), "en-ru-uk", "en", "English", "en", "English", True, "", lambda m: None)
t.playing, t.told = time.monotonic() + 5, "Hello there! How are you?"
assert not t._hearing("how are you") and t.turn == 0 and t._hearing("wait a moment") and t.turn == 1
assert c.post("/api/characters/mira/memory", json={"facts": [], "keep_messages": False}).json()["messages"] == []
print("ALL PASSED")
