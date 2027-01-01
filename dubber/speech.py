"""On-device speech analysis: source separation, voice grouping and TinyASR transcription."""
import gzip
import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from .media import RATE

APP = Path(__file__).resolve().parent.parent
REPO = APP.parent
MODELS = APP / "models"
EXE = APP / "asr/target/release" / ("tinyasr-words.exe" if os.name == "nt" else "tinyasr-words")
ASR_MODELS = json.loads((APP / "dubber/asr_models.json").read_text(encoding="utf8"))
THREADS = min(4, os.cpu_count() or 1)


class SpeechError(Exception):
    pass


@lru_cache(1)
def _separator():
    import sherpa_onnx as so
    cfg = so.OfflineSourceSeparationConfig(model=so.OfflineSourceSeparationModelConfig(
        spleeter=so.OfflineSourceSeparationSpleeterModelConfig(
            vocals=str(MODELS / "spleeter/vocals.fp16.onnx"),
            accompaniment=str(MODELS / "spleeter/accompaniment.fp16.onnx")),
        num_threads=THREADS))
    if not cfg.validate():
        raise SpeechError("The source separation model files are missing from dubber/models/spleeter.")
    return so.OfflineSourceSeparation(cfg)


def separate(x: np.ndarray, progress=lambda f: None) -> tuple[np.ndarray, np.ndarray]:
    """Split into (speech, background). Runs in one-minute windows with a second of context to bound memory."""
    sep, n = _separator(), x.shape[1]
    vocals, rest = np.zeros_like(x), np.zeros_like(x)
    step, ctx = 60 * RATE, RATE
    for s in range(0, n, step):
        e = min(n, s + step)
        a, b = max(0, s - ctx), min(n, e + ctx)
        out = sep.process(sample_rate=RATE, samples=np.ascontiguousarray(x[:, a:b]))
        for dst, stem in zip((vocals, rest), out.stems):
            d = np.asarray(stem.data, np.float32)
            d = np.pad(d, ((0, 0), (0, max(0, b - a - d.shape[1]))))
            dst[:, s:e] = d[:, s - a: e - a]
        progress(e / n)
    return vocals, rest


def diarize(x16: np.ndarray, speakers: int = 0) -> list[list]:
    """Who speaks when: [start, end, voice]. speakers = 0 estimates the number of voices."""
    import sherpa_onnx as so
    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(MODELS / "seg/model.onnx")),
            num_threads=THREADS),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(MODELS / "speaker_embedding.onnx"), num_threads=THREADS),
        clustering=so.FastClusteringConfig(num_clusters=speakers or -1, threshold=0.5),
        min_duration_on=0.2, min_duration_off=0.3)
    if not cfg.validate():
        raise SpeechError("The voice grouping model files are missing from dubber/models.")
    sd = so.OfflineSpeakerDiarization(cfg)
    assert sd.sample_rate == 16000
    return [[round(r.start, 3), round(r.end, 3), int(r.speaker)] for r in sd.process(x16).sort_by_start_time()]


def _unpack(name: str) -> str:
    out = MODELS / "asr" / name
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(name + ".part")
        with gzip.open(REPO / "models" / (name + ".gz")) as i, open(tmp, "wb") as o:
            shutil.copyfileobj(i, o)
        tmp.replace(out)
    return str(out)


def transcribe(x16: np.ndarray, model: str, lang: str) -> list[list]:
    """TinyASR words: [start, end, join, text]."""
    if not any(m["model"] == model and lang in m["langs"] for m in ASR_MODELS):
        raise SpeechError(f"TinyASR has no language {lang!r} in model {model!r}.")
    if not EXE.exists():
        raise SpeechError("The TinyASR helper is not built. Run: cargo build --release  (in dubber/asr)")
    p = subprocess.run([str(EXE), _unpack(model + ".tzf"), _unpack("silero_vad.onnx"), lang, str(THREADS)],
                       input=x16.astype("<f4").tobytes(), capture_output=True)
    if p.returncode:
        raise SpeechError("TinyASR: " + p.stderr.decode(errors="replace").strip()[-400:])
    return json.loads(p.stdout)


END = re.compile(r"[.?!。？！।۔…]+[\"'”’»)]*$")


def _voice(word, turns) -> int | None:
    """The voice that overlaps the word most, else the nearest within half a second."""
    s, e = word[0], max(word[1], word[0] + 0.02)
    best, score = None, 0.0
    for a, b, v in turns:
        o = min(e, b) - max(s, a)
        if o > score:
            best, score = v, o
    if best is None:
        near = min(turns, key=lambda t: max(t[0] - e, s - t[1]), default=None)
        if near and max(near[0] - e, s - near[1]) < 0.5:
            best = near[2]
    return best


def to_lines(words: list[list], turns: list[list], gap: float = 0.8, longest: float = 12.0) -> list[dict]:
    """Group words into lines: a new line at a sentence end, a pause, a change of voice, or when it gets too long."""
    words = [w for w in words if w[3].strip()]
    voices = [_voice(w, turns) for w in words]
    # a single word in another voice inside one voice's sentence is a grouping slip, not a turn
    for i in range(1, len(words) - 1):
        if voices[i] != voices[i - 1] == voices[i + 1] and not END.search(words[i - 1][3]):
            voices[i] = voices[i - 1]
    groups: list[list[int]] = []
    for i, w in enumerate(words):
        if groups:
            p = groups[-1][-1]
            if not (END.search(words[p][3]) or w[0] - words[p][1] > gap or voices[i] != voices[p]
                    or w[1] - words[groups[-1][0]][0] > longest):
                groups[-1].append(i)
                continue
        groups.append([i])
    lines = []
    for n, g in enumerate(groups):
        text = ""
        for i in g:
            text += ("" if words[i][2] or not text else " ") + words[i][3].strip()
        lines.append({"id": n, "start": words[g[0]][0], "end": max(words[g[-1]][1], words[g[0]][0] + 0.2),
                      "voice_group": voices[g[0]], "text": text})
    return lines
