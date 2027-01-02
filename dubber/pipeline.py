"""A project is one folder: the source video, cached analysis, project.json (the editable script) and the dubbed video."""
import hashlib
import json
import os
import re
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import director, media, offline, speech, tts
from .media import RATE

ROOT = speech.APP / "projects"
SETTINGS = speech.APP / "settings.json"
TARGETS = {"hi": "Hindi", "en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian",
           "pt": "Portuguese", "ru": "Russian", "ar": "Arabic", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
           "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam", "pa": "Punjabi", "ur": "Urdu",
           "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "id": "Indonesian", "tr": "Turkish", "vi": "Vietnamese"}
MAX_FRAMES = 40
MAX_TEMPO = 1.3

_lock = threading.RLock()
_jobs = ThreadPoolExecutor(1)  # one video at a time: each step already uses several cores
_running: set[str] = set()


def key(name: str) -> str | None:
    """An environment variable wins over settings.json."""
    saved = json.loads(SETTINGS.read_text(encoding="utf8")) if SETTINGS.exists() else {}
    return os.environ.get(name) or saved.get(name)


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
    tmp.replace(path)


def folder(pid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", pid) or not (ROOT / pid / "project.json").exists():
        raise KeyError(pid)
    return ROOT / pid


def load(pid: str) -> dict:
    with _lock:
        p = json.loads((folder(pid) / "project.json").read_text(encoding="utf8"))
    if p["status"] in ("queued", "running") and pid not in _running:
        p["status"], p["error"] = "error", "The app was closed while this was running. Start the step again."
    return p


def update(pid: str, **fields) -> dict:
    with _lock:
        p = load(pid) | fields
        write_json(folder(pid) / "project.json", p)
        return p


def list_projects() -> list[dict]:
    ids = [d.name for d in ROOT.glob("*") if (d / "project.json").exists()] if ROOT.exists() else []
    ps = [load(i) for i in ids]
    return sorted(({k: p[k] for k in ("id", "name", "created", "status")} | {
        "duration": p["info"]["duration"], "source_lang": p.get("source_lang"), "target_lang": p.get("target_lang"),
        "scripted": bool(p["lines"]), "dubbed": bool(p["output"])} for p in ps), key=lambda p: -p["created"])


def thumbnail(pid: str) -> Path:
    """A still from early in the video, made once."""
    f = folder(pid) / "thumb.jpg"
    if not f.exists():
        p = load(pid)
        tmp = f.with_name(f"thumb-{secrets.token_hex(4)}.tmp")
        tmp.write_bytes(media.frame_jpeg(f.parent / p["source"], min(3, p["info"]["duration"] / 4)))
        tmp.replace(f)
    return f


def new_folder() -> tuple[str, Path]:
    pid = secrets.token_hex(6)
    d = ROOT / pid
    d.mkdir(parents=True)
    return pid, d


def create(pid: str, source: Path, name: str, created: float) -> dict:
    info = media.probe(source)
    p = {"id": pid, "name": name, "created": created, "source": source.name, "info": info, "status": "new", "step": "",
         "progress": 0, "error": None, "characters": [], "lines": [], "output": None}
    write_json(ROOT / pid / "project.json", p)
    return p


def start(pid: str, job, **params) -> dict:
    with _lock:
        folder(pid)
        if pid in _running:
            raise RuntimeError("This project is already being processed.")
        _running.add(pid)
        p = update(pid, status="queued", step="Waiting", progress=0, error=None)

    def work():
        try:
            update(pid, status="running")
            job(pid, **params)
        except (media.MediaError, speech.SpeechError, director.DirectorError, tts.TTSError) as e:
            update(pid, status="error", error=str(e))
        except Exception as e:
            import traceback
            traceback.print_exc()
            update(pid, status="error", error=f"Unexpected problem: {type(e).__name__}: {e}")
        finally:
            _running.discard(pid)
    _jobs.submit(work)
    return p


def available(engine: str) -> list[dict]:
    """The voices to choose from; none without an ElevenLabs key."""
    if engine != "elevenlabs":
        return offline.voices(engine)
    return tts.voices(key("ELEVENLABS_API_KEY")) if key("ELEVENLABS_API_KEY") else []


def recast(pid: str, engine: str) -> dict:
    """Switch the project to another voice service and choose new voices."""
    p = load(pid)
    chosen = tts.cast(p["characters"], available(engine), p.get("target_lang", ""))
    with _lock:
        p = load(pid)
        for c in p["characters"]:
            c["voice"] = chosen.get(c["id"], "")
        return update(pid, engine=engine, characters=p["characters"])


def analyze(pid: str, model: str, source_lang: str, target_lang: str, speakers: int, notes: str,
            translator: str = "claude", engine: str = "elevenlabs") -> None:
    d = folder(pid)
    p = update(pid, step="Reading the audio", model=model, source_lang=source_lang, target_lang=target_lang,
               speakers=speakers, notes=notes, translator=translator, engine=engine)
    src = d / p["source"]
    vocals_f, rest_f = d / "vocals.wav", d / "background.wav"
    if not rest_f.exists():  # written last
        x = media.read_audio(src)
        if not x.shape[1]:
            raise media.MediaError("The audio track is empty.")
        update(pid, step="Separating speech from music and effects", progress=5)
        vocals, rest = speech.separate(x, lambda f: update(pid, progress=5 + int(30 * f)))
        media.write_wav(vocals_f, vocals)
        media.write_wav(rest_f, rest)

    words_f = d / f"words_{model}_{source_lang}.json"
    if not words_f.exists():
        update(pid, step="Transcribing with TinyASR", progress=36)
        write_json(words_f, speech.transcribe(media.read_audio(src, 16000, 1)[0], model, source_lang))
    words = json.loads(words_f.read_text(encoding="utf8"))
    if not words:
        raise speech.SpeechError("TinyASR found no speech. Check the video's language.")

    turns_f = d / f"turns_{speakers}.json"
    if not turns_f.exists():
        update(pid, step="Grouping voices", progress=50)
        write_json(turns_f, speech.diarize(media.read_audio(vocals_f, 16000, 1)[0], speakers))
    lines = speech.to_lines(words, json.loads(turns_f.read_text(encoding="utf8")))

    if translator == "gemma":
        lines, characters = offline.cast_by_voice(lines, media.read_audio(vocals_f, 16000, 1)[0])
        for l, e in zip(lines, slots(lines, p["info"]["duration"])):
            l["seconds"] = round(e - l["start"], 1)
        update(pid, step="Gemma is translating on your Mac", progress=65)
        source_name = next((n for c, n in TARGETS.items() if c == source_lang), source_lang)
        offline.translate(lines, characters, source_name, TARGETS[target_lang], target_lang, notes, key("OFFLINE_HOST") or "",
                          lambda f: update(pid, progress=65 + int(28 * f)))
        for l in lines:
            del l["seconds"]
    else:
        lines, characters = _claude(pid, p, src, lines, source_lang, target_lang, notes)
    update(pid, step="Choosing voices", progress=95, characters=[c | {"voice": ""} for c in characters], lines=lines, output=None)
    recast(pid, engine)
    update(pid, status="ready", step="", progress=100)


def _claude(pid: str, p: dict, src: Path, lines: list[dict], source_lang: str, target_lang: str, notes: str) -> tuple[list, list]:
    update(pid, step="Claude is identifying characters and translating", progress=65)
    picks = sorted({round(i) for i in np.linspace(0, len(lines) - 1, min(MAX_FRAMES, len(lines)))})
    frames = {i: media.frame_jpeg(src, (lines[i]["start"] + lines[i]["end"]) / 2) for i in picks}
    ends = slots(lines, p["info"]["duration"])
    ask = [{"id": l["id"], "start": l["start"], "seconds": round(e - l["start"], 1),
            "voice_group": l["voice_group"], "text": l["text"]} for l, e in zip(lines, ends)]
    script = director.direct(ask, {i: j for i, j in frames.items() if j}, source_lang, TARGETS[target_lang], notes,
                             key("ANTHROPIC_API_KEY"))

    told = {l.id: l for l in script.lines}
    for l in lines:
        t = told[l["id"]]
        l |= {"character": t.character_id, "delivery": t.delivery, "translation": t.translation}
    used = {l["character"] for l in lines}
    return lines, [c.model_dump() for c in script.characters if c.id in used]


def slots(lines: list[dict], duration: float) -> list[float]:
    """When each dubbed line has to be over: it may run on into a pause, up to 1.5 s, but not into the next line."""
    out = []
    for i, l in enumerate(lines):
        later = [m["start"] for m in lines[i + 1:] if m["start"] > l["start"]]
        nxt = min(later, default=duration) - 0.08
        out.append(l["end"] if nxt < l["end"] else min(nxt, l["end"] + 1.5))
    return out


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0


def dub(pid: str, keep_sounds: bool) -> None:
    d = folder(pid)
    p = update(pid, step="Creating voices", progress=2)
    lines = sorted((l for l in p["lines"] if l["translation"].strip()), key=lambda l: l["start"])
    voice = {c["id"]: c["voice"] for c in p["characters"]}
    missing = [c["name"] for c in p["characters"] if not c["voice"] and any(l["character"] == c["id"] for l in lines)]
    if missing:
        raise tts.TTSError("Choose a voice for: " + ", ".join(missing))
    if not lines:
        raise tts.TTSError("There are no lines to speak.")
    engine, lang = p.get("engine", "elevenlabs"), p["target_lang"]
    if engine != "elevenlabs" and lang not in offline.ENGINES[engine]["langs"]:
        raise tts.TTSError(f"{offline.ENGINES[engine]['name']} doesn't speak {TARGETS[lang]}. Choose other voices.")
    speaker = offline.Speaker(engine, key("OFFLINE_HOST") or "") if engine != "elevenlabs" else None
    clips = d / "clips"
    clips.mkdir(exist_ok=True)
    k, done = key("ELEVENLABS_API_KEY"), 0

    def clip(l: dict) -> Path:
        nonlocal done
        v = voice[l["character"]]
        text = tts.script_text(l["translation"], l["delivery"])
        h = hashlib.sha256(json.dumps([engine if speaker else tts.MODEL, lang, v, text]).encode()).hexdigest()[:20]
        f = clips / f"{h}.{'wav' if speaker else 'mp3'}"  # unchanged lines are reused, so editing one line pays for one line
        if not f.exists():
            audio = speaker.say(l["translation"].strip(), v, lang, l["delivery"]) if speaker else tts.speak(text, v, lang, k)
            tmp = f.with_name(f"{h}.{l['id']}.part")
            tmp.write_bytes(audio)
            try:  # a broken clip must not be reused on the next run
                ok = media.read_audio(tmp).shape[1] > 0.05 * RATE
            except media.MediaError:
                ok = False
            if not ok:
                tmp.unlink()
                raise tts.TTSError(f"{offline.ENGINES[engine]['name'] if speaker else 'ElevenLabs'} returned no usable audio for: {l['translation'][:60]}")
            tmp.replace(f)
        with _lock:
            done += 1
            update(pid, progress=2 + int(70 * done / len(lines)))
        return f

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(clip, l) for l in lines]
        try:
            files = [j.result() for j in jobs]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
        finally:
            if speaker:
                speaker.close()

    update(pid, step="Fitting and mixing", progress=75)
    vocals, rest = media.read_audio(d / "vocals.wav"), media.read_audio(d / "background.wav")
    n = rest.shape[1]
    speech_track, mute = np.zeros_like(rest), np.zeros(n, np.float32)
    level = np.median([r for l in lines if (r := _rms(vocals[:, int(l["start"] * RATE): int(l["end"] * RATE)])) > 0] or [0.08])
    fit = {}
    for l, f, end in zip(lines, files, slots(lines, p["info"]["duration"])):
        x = media.trim_silence(media.read_audio(f))
        room = max(0.3, end - l["start"])
        need = x.shape[1] / RATE / room
        if need > 1.02:
            x = media.stretch(x, min(need, MAX_TEMPO))
        over = max(0.0, x.shape[1] / RATE - room)
        fit[l["id"]] = {"tempo": round(min(max(need, 1), MAX_TEMPO), 2), "over": round(over, 1), "clip": f.name}
        # follow the original's loudness, so a whisper stays quieter than a shout
        was = _rms(vocals[:, int(l["start"] * RATE): int(l["end"] * RATE)]) or level
        x = x * (float(np.clip(was, level / 2.5, level * 2)) / max(_rms(x), 1e-4))
        a = int(l["start"] * RATE)
        x = x[:, : max(0, n - a)]
        speech_track[:, a: a + x.shape[1]] += x
        mute[max(0, a - int(0.1 * RATE)): max(a + x.shape[1], int((l["end"] + 0.15) * RATE))] = 1
    mix = rest + speech_track
    if keep_sounds:  # laughs, gasps and songs between the lines; 30 ms fades
        w = int(0.03 * RATE)
        c = np.cumsum(np.pad(mute, (w, w)), dtype=np.float64)
        smooth = ((c[2 * w:] - c[: -2 * w]) / (2 * w)).astype(np.float32)[:n]
        mix += vocals[:, :n] * np.clip(1 - 2 * smooth, 0, 1)
    peak = float(np.abs(mix).max())
    if peak > 0.97:
        mix *= 0.97 / peak
    media.write_wav(d / "mix.wav", mix)
    update(pid, step="Writing the video", progress=90)
    out = f"dubbed_{p['target_lang']}.mp4"
    media.mux(d / p["source"], d / "mix.wav", d / out, p["info"]["vcodec"], p["target_lang"])
    with _lock:
        now = load(pid)
        for l in now["lines"]:
            l["fit"] = fit.get(l["id"])
        update(pid, status="done", step="", progress=100, output=out, lines=now["lines"])
