"""Live translation with a stand-in Mac and the real TinyASR. Run: .venv/Scripts/python tests/test_live.py"""
import json
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402
from dubber import live, offline, pipeline, server  # noqa: E402

# ---- cutting speech into pieces
W = lambda *ws: [[a, b, False, t] for a, b, t in ws]
E = lambda at, commit=(), partial=None, eou=None: {"at": at, "commit": list(commit), "partial": partial, "eou": eou}
texts = lambda c, *es: [t for e in es for t, _ in c.feed(e)]
hello = W((0.1, 0.5, "Good"), (0.5, 0.9, "morning."))

assert texts(live.Cutter(False), E(1, partial=hello), E(1.2, eou=0.9), E(1.5, hello, [])) == ["Good morning."]
c = live.Cutter(True)
assert texts(c, E(1, partial=hello), E(1.2, eou=0.9)) == ["Good morning."]
# the same words come again with slightly later times: they must not be said twice
assert texts(c, E(1.5, W((0.12, 0.5, "Good"), (0.6, 1.3, "morning.")), [])) == []
assert texts(c, E(1.6, W((0.6, 1.35, "mornings.")), [])) == []
assert texts(c, E(2.5, partial=W((1.7, 2.0, "Bye."))), E(2.6, eou=0.8)) == ["Bye."]
# no end-of-sentence detector: a pause ends the piece, but not while words still arrive
c = live.Cutter(True)
assert texts(c, E(1.0, partial=hello), E(1.3)) == [] and texts(c, E(1.7)) == ["Good morning."]
# a long clause is spoken before the sentence is over
long = W((0, .3, "When"), (.3, .6, "you"), (.6, .9, "get"), (.9, 1.3, "home,"), (1.4, 1.8, "please"), (1.8, 2.2, "call"))
c = live.Cutter(True)
assert texts(c, E(2.1, partial=long[:5]), E(2.3, partial=long)) == ["When you get home,"] and live.text_of(c.open) == "please call"
assert texts(live.Cutter(False), E(2.1, partial=long[:5]), E(2.3, partial=long)) == []

# ---- the whole way, in real time
offline.ollama = lambda host: nullcontext("http://mac")
live.Live._translate = lambda self, text, keep=lambda: True: f"<{text}>"
spoken = []


def stream(self, text, voice, lang, fast=False, style="", seed=0):
    spoken.append(text)
    yield (np.sin(np.arange(4800) / 20) * 9000).astype("<i2").tobytes(), 24000


offline.Speaker.stream = stream
pipeline.key = lambda n: "me@mac"
pipeline.list_projects = lambda: []
B = "http://127.0.0.1:8770"
c = TestClient(server.app, base_url=B, headers={"origin": B})
START = {"model": "en-ru-uk", "source": "en", "target": "hi", "voice": "nina"}
for page in ("/", "/live"):
    assert all(s in c.get(page).text for s in ('href="/live"', 'href="/"', "/style.css"))
assert c.get("/style.css").headers["content-type"].startswith("text/css")
try:
    with c.websocket_connect("ws://127.0.0.1:8770/api/live", headers={"origin": "http://evil.example"}) as ws:
        ws.receive_json()
    raise SystemExit("another site could open the microphone connection")
except WebSocketDisconnect as e:
    assert e.code == 1008
for bad in ({"voice": "x"}, {"model": "../x"}, {"target": "xx"}):
    with c.websocket_connect("ws://127.0.0.1:8770/api/live") as ws:
        ws.send_json(START | bad)
        assert ws.receive_json()["type"] == "error", bad

wav = HERE.parent.parent / "examples/audio/tts_en.wav"
pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                     capture_output=True, check=True).stdout
for fast in (True, False):
    spoken.clear()
    with c.websocket_connect("ws://127.0.0.1:8770/api/live") as ws:
        ws.send_json(START | {"fast": fast})
        assert ws.receive_json() == {"type": "ready"}
        with c.websocket_connect("ws://127.0.0.1:8770/api/live") as second:
            second.send_json(START)
            assert "another tab" in second.receive_json()["text"]
        t0 = time.time()
        for i in range(0, len(pcm), 6400):
            ws.send_bytes(pcm[i:i + 6400])
            time.sleep(max(0, t0 + i / 64000 - time.time()))
        ws.send_text("stop")
        sound, said = 0, {}
        while True:
            m = ws.receive()
            if m["type"] == "websocket.close":
                break
            if m.get("bytes"):
                sound += 1
            else:
                d = json.loads(m["text"])
                assert d["type"] != "error", d
                if d["type"] == "translated":
                    said[d["id"]] = d["text"]
    words = "".join(x for x in " ".join(said.values()).lower() if x.isalpha() or x == " ").split()
    assert words.count("library") == words.count("fox") == words.count("train") == 1, said
    assert sound == len(said) >= 3 and spoken[1:] == list(said.values()), (sound, said, spoken)
    assert not live.busy.locked()
print("ALL PASSED")
