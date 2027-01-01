"""Runs the app on port 8771 against local stand-ins for Claude and ElevenLabs: no keys, no cost.
Hindi speech comes from Windows' own voices, so there is no emotion in it. Windows only.

    python tests/fake_services.py <folder for its projects>
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
HI = ["सुप्रभात, मैरी।", "क्या तुम्हें रसोई में वह पुराना नक्शा मिला?", "हाँ, मिल गया।", "लेकिन किसी ने आख़िरी पन्ना फाड़ दिया है!",
      "यह तो बहुत बुरी ख़बर है।", "हमें सूरज डूबने से पहले निकलना होगा।", "रुको, चुप रहो!",
      "मुझे दरवाज़े के बाहर किसी के खड़े होने की आवाज़ आ रही है, और मुझे लगता है कि वह बहुत देर से वहीं खड़ा है।", "चिंता मत करो।",
      "बस पड़ोसी और उसका छोटा कुत्ता है।"]
LOG: list = []
FAIL = {"claude_bad_once": False, "tts_status": 0}


def sapi(voice: str, text: str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        wav, txt = Path(d, "a.wav"), Path(d, "a.txt")
        txt.write_text(text, encoding="utf-8")
        ps = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
              f"$s.SelectVoice('{voice}'); $s.SetOutputToWaveFile('{wav}');"
              f"$s.Speak([IO.File]::ReadAllText('{txt}')); $s.Dispose()")
        subprocess.run(["pwsh", "-NoProfile", "-Command", ps], check=True, capture_output=True)
        return subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-f", "mp3", "-"], check=True, capture_output=True).stdout


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body: bytes, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        LOG.append((self.path, self.headers.get("xi-api-key"), None))
        page2 = "next_page_token=p2" in self.path
        v = [("kalpana", "Kalpana", "female", "young"), ("other", "Spare", "male", "old")] if not page2 else \
            [("hemant", "Hemant", "male", "middle_aged")]
        self.send(json.dumps({"voices": [{"voice_id": a, "name": b, "labels": {"gender": c, "age": d}, "preview_url": None,
                                          "verified_languages": [{"language": "hi", "model_id": "eleven_v4"}]} for a, b, c, d in v],
                              "has_more": not page2, "next_page_token": None if page2 else "p2"}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        LOG.append((self.path, self.headers.get("xi-api-key") or self.headers.get("x-api-key"), body))
        if "/v1/text-to-speech/" in self.path:
            if FAIL["tts_status"]:
                return self.send(json.dumps({"detail": {"code": "insufficient_credits", "message": "no credits"}}).encode(),
                                 status=FAIL["tts_status"])
            voice = self.path.split("/")[3].split("?")[0]
            name = {"kalpana": "Microsoft Kalpana"}.get(voice, "Microsoft Hemant")
            return self.send(sapi(name, body["text"].split("] ")[-1]), "audio/mpeg")
        text = body["messages"][0]["content"][-1]["text"]
        lines = json.loads(text.split("<transcript>\n")[1].split("\n</transcript>")[0])
        out = {"characters": [
            {"id": "c0", "name": "Father", "gender": "male", "age": "middle_aged", "description": "Calm and steady."},
            {"id": "c1", "name": "Mary", "gender": "female", "age": "young", "description": "Nervous and quick."}],
            "lines": [{"id": l["id"], "character_id": f"c{l['voice_group']}",
                       "delivery": "whispers, frightened" if l["id"] in (6, 7) else "neutral",
                       "translation": HI[l["id"] % len(HI)]} for l in lines]}
        if FAIL["claude_bad_once"]:
            FAIL["claude_bad_once"] = False
            out["lines"].pop()
        ev = [("message_start", {"message": {"id": "msg_x", "type": "message", "role": "assistant", "model": body["model"],
                                             "content": [], "stop_reason": None, "stop_sequence": None,
                                             "usage": {"input_tokens": 1, "output_tokens": 1}}}),
              ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
              ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": json.dumps(out, ensure_ascii=False)}}),
              ("content_block_stop", {"index": 0}),
              ("message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 9}}),
              ("message_stop", {})]
        self.send("".join(f"event: {n}\ndata: {json.dumps({'type': n} | d)}\n\n" for n, d in ev).encode(), "text/event-stream")


def install(projects: Path) -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    os.environ |= {"ANTHROPIC_BASE_URL": base, "ANTHROPIC_API_KEY": "fake-a", "ELEVENLABS_API_KEY": "fake-e"}
    from dubber import pipeline, tts
    tts.API = base
    pipeline.ROOT = projects


if __name__ == "__main__":
    install(Path(sys.argv[1]))
    import uvicorn
    print("Test copy: http://127.0.0.1:8771", flush=True)
    uvicorn.run("dubber.server:app", host="127.0.0.1", port=8771, log_level="warning")
