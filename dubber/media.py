"""ffmpeg helpers. Audio in memory is float32, shape (channels, samples)."""
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

RATE = 44100


class MediaError(Exception):
    pass


def run(args: list[str], stdin: bytes | None = None) -> bytes:
    kw = {"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}
    p = subprocess.run(args, capture_output=True, **kw)
    if p.returncode:
        raise MediaError(f"{Path(args[0]).name}: {p.stderr.decode(errors='replace').strip()[-600:]}")
    return p.stdout


def ffmpeg(*args: str, stdin: bytes | None = None) -> bytes:
    return run(["ffmpeg", "-v", "error", "-y", *args], stdin)


def probe(path: Path) -> dict:
    d = json.loads(run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]))
    streams = d.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if not video or not audio:
        raise MediaError("The file needs both a video track and an audio track.")
    return {"duration": float(d["format"]["duration"]), "vcodec": video["codec_name"],
            "width": video["width"], "height": video["height"]}


def read_audio(path: Path, rate: int = RATE, channels: int = 2, filters: str = "") -> np.ndarray:
    # first_pts=0 keeps audio aligned with the picture when the audio track starts late
    af = "aresample=async=1:first_pts=0" + (f",{filters}" if filters else "")
    raw = ffmpeg("-i", str(path), "-vn", "-map", "0:a:0", "-af", af, "-ac", str(channels), "-ar", str(rate),
                 "-f", "f32le", "-")
    return np.frombuffer(raw, np.float32).reshape(-1, channels).T.copy()


def write_wav(path: Path, x: np.ndarray, rate: int = RATE) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[0])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.T.tobytes())


def stretch(x: np.ndarray, tempo: float) -> np.ndarray:
    """Change speed without changing pitch. tempo > 1 is faster."""
    ch = x.shape[0]
    raw = ffmpeg("-f", "f32le", "-ar", str(RATE), "-ac", str(ch), "-i", "-", "-af", f"rubberband=tempo={tempo:.4f}",
                 "-f", "f32le", "-", stdin=x.T.astype("<f4").tobytes())
    return np.frombuffer(raw, np.float32).reshape(-1, ch).T.copy()


def trim_silence(x: np.ndarray, floor: float = 0.01, pad: float = 0.03) -> np.ndarray:
    loud = np.flatnonzero(np.abs(x).max(axis=0) > floor)
    if not len(loud):
        return x
    p = int(pad * RATE)
    return x[:, max(0, loud[0] - p): loud[-1] + p]


def frame_jpeg(video: Path, t: float) -> bytes:
    return ffmpeg("-ss", f"{max(0, t):.3f}", "-i", str(video), "-frames:v", "1", "-vf",
                  "scale='min(640,iw)':-2", "-q:v", "5", "-f", "image2pipe", "-c:v", "mjpeg", "-")


def mux(video: Path, audio: Path, out: Path, vcodec: str, lang: str) -> None:
    copy = vcodec in ("h264", "hevc", "av1")
    v = ["-c:v", "copy"] if copy else ["-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p"]
    tmp = out.with_name("tmp_" + out.name)
    ffmpeg("-i", str(video), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", *v,
           "-c:a", "aac", "-b:a", "192k", "-metadata:s:a:0", f"language={lang}", "-movflags", "+faststart", str(tmp))
    tmp.replace(out)
