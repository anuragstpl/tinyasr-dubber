"""Speaks lines on an Apple silicon Mac. The app sends this file over and runs it: one JSON request per line, one JSON answer per line."""
import base64
import io
import json
import os
import sys
import wave

os.environ["HF_HUB_OFFLINE"] = "1"  # the models are already on the Mac; nothing is looked up online
answers, sys.stdout = sys.stdout, sys.stderr  # libraries print progress, which must not mix with the answers

import numpy as np  # noqa: E402
from mlx_audio.tts.utils import load  # noqa: E402

engine = sys.argv[1]
model = load({"libra": "Ekam/Libra-TTS", "maya2": "maya-research/maya2-native"}[engine])


def reply(d: dict) -> None:
    answers.write(json.dumps(d) + "\n")
    answers.flush()


reply({"ready": True})
for request in sys.stdin:
    try:
        q = json.loads(request)
        extra = {"seed": q.get("seed", 0)} | ({"style": q["style"]} if q["style"] else {}) if engine == "libra" else {}
        if q.get("stream"):  # live translation: send the sound in pieces while it is being made
            for p in model.generate(text=q["text"], voice=q["voice"], lang_code=q["lang"], stream=True,
                                    streaming_interval=0.25, **(extra | ({"style": q["style"] or "calm", "pace": "fast"} if q.get("fast") else {}))):
                piece = np.clip(np.array(p.audio, dtype=np.float32).reshape(-1), -1, 1)
                reply({"pcm": base64.b64encode((piece * 32767).astype("<i2").tobytes()).decode(), "rate": p.sample_rate})
            reply({"end": True})
            continue
        parts = list(model.generate(text=q["text"], voice=q["voice"], lang_code=q["lang"], **extra))
        audio = np.concatenate([np.array(p.audio, dtype=np.float32).reshape(-1) for p in parts])
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(parts[0].sample_rate)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        reply({"wav": base64.b64encode(out.getvalue()).decode()})
    except Exception as e:
        reply({"error": f"{type(e).__name__}: {e}"})
