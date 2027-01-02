"""Local web server. Run: python -m dubber  (from the dubber folder)"""
import asyncio
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import live, media, offline, pipeline, speech, talk, tts

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
# only this computer's own pages may use the app: it can spend the user's API credits
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
LIBRA_VOICES = [v["id"] for v in offline.voices("libra")]
KEYS = ("ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY")


@app.middleware("http")
async def same_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin != f"http://{request.headers.get('host')}":
        return JSONResponse({"detail": "Cross-site request refused."}, 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.exception_handler(KeyError)
async def not_found(_, e):
    return JSONResponse({"detail": "Not found."}, 404)


@app.exception_handler(tts.TTSError)
async def tts_error(_, e):
    return JSONResponse({"detail": str(e)}, 502)


@app.get("/")
def page():
    return FileResponse(speech.APP / "static/index.html")


@app.get("/live")
def live_page():
    return FileResponse(speech.APP / "static/live.html")


@app.get("/talk")
def talk_page():
    return FileResponse(speech.APP / "static/talk.html")


@app.get("/style.css")
def style():
    return FileResponse(speech.APP / "static/style.css")


@app.get("/voice.js")
def voice_script():
    return FileResponse(speech.APP / "static/voice.js", media_type="text/javascript")


@app.get("/api/options")
def options():
    return {"asr": speech.ASR_MODELS, "targets": pipeline.TARGETS, "keys": {k: bool(pipeline.key(k)) for k in KEYS},
            "from_env": [k for k in KEYS if os.environ.get(k)], "offline_host": pipeline.key("OFFLINE_HOST") or "",
            "offline": {k: {"name": e["name"], "langs": e["langs"]} for k, e in offline.ENGINES.items()}}


class Settings(BaseModel):
    ANTHROPIC_API_KEY: str = ""
    ELEVENLABS_API_KEY: str = ""
    OFFLINE_HOST: str = Field("", pattern=rf"^\s*({offline.HOST})?\s*$")


@app.post("/api/settings")
def save_settings(s: Settings):
    saved = json.loads(pipeline.SETTINGS.read_text(encoding="utf8")) if pipeline.SETTINGS.exists() else {}
    pipeline.write_json(pipeline.SETTINGS, saved | {k: v.strip() for k, v in s.model_dump().items() if v.strip()})
    return options()


Engine = Literal["elevenlabs", "libra", "maya2"]


@app.get("/api/voices")
def voices(engine: Engine = "elevenlabs"):
    return pipeline.available(engine)


@app.get("/voices/{name}")
def voice_sample(name: str):
    f = speech.APP / "static/voices" / name
    if not re.fullmatch(r"[a-z0-9]+_[A-Za-z]+\.mp3", name) or not f.exists():
        raise HTTPException(404, "No such sample.")
    return FileResponse(f)


@app.post("/api/offline/check")
def check_offline():
    try:
        return {"message": offline.check(pipeline.key("OFFLINE_HOST") or "")}
    except offline.DirectorError as e:
        raise HTTPException(502, str(e))


class LiveStart(BaseModel):
    model: str
    source: str
    target: str
    voice: str
    fast: bool = True
    aloud: bool = True


async def _first(ws: WebSocket, kind):
    """The first message of a voice connection, or None when it was refused."""
    if ws.headers.get("origin") != f"http://{ws.headers.get('host')}":  # the check above does not cover web sockets
        return await ws.close(1008)
    await ws.accept()
    try:
        return kind.model_validate_json(await ws.receive_text())
    except (ValidationError, KeyError):
        return await _refuse(ws, "It could not start. Reload the page.")
    except WebSocketDisconnect:
        return None


async def _refuse(ws: WebSocket, why: str):
    await ws.send_json({"type": "error", "text": why})
    await ws.close()


def _languages(model: str, source: str, target: str) -> bool:
    return target in offline.ENGINES["libra"]["langs"] and any(m["model"] == model and source in m["langs"] for m in speech.ASR_MODELS)


async def _converse(ws: WebSocket, make):
    """Runs make(send), a live.Live. The page sends the microphone as 16 kHz mono f32le, {"say": text}, or "stop"."""
    if any(p["status"] in ("queued", "running") for p in pipeline.list_projects()):
        return await _refuse(ws, "A video is being dubbed. Start again when it has finished.")
    if not live.busy.acquire(blocking=False):
        return await _refuse(ws, "Live translation or Talk is already running in another tab.")
    job = None
    try:
        loop, out = asyncio.get_running_loop(), asyncio.Queue()
        send = lambda m: loop.call_soon_threadsafe(out.put_nowait, m)
        t = make(send)

        def work():
            try:
                t.run(lambda: send({"type": "ready"}))
            except live.PROBLEMS as e:
                send({"type": "error", "text": str(e)})
            finally:
                send(None)

        async def hear():
            try:
                while (m := await ws.receive())["type"] != "websocket.disconnect":
                    if m.get("bytes"):
                        await run_in_threadpool(t.hear, m["bytes"])
                    elif m.get("text") == "stop":
                        t.finish()
                    elif isinstance(t, talk.Talk) and (said := json.loads(m["text"]).get("say", "").strip()[:2000]):
                        await run_in_threadpool(t.typed, said)
            finally:
                t.close()

        job, ears = loop.run_in_executor(None, work), asyncio.create_task(hear())
        try:
            while (m := await out.get()) is not None:
                await (ws.send_bytes(m) if isinstance(m, bytes) else ws.send_json(m))
            await ws.close()
        except (WebSocketDisconnect, RuntimeError):
            pass  # the page was closed
        finally:
            t.close()
            ears.cancel()
    finally:
        if job:
            await asyncio.shield(job)
        live.busy.release()


@app.websocket("/api/live")
async def live_translation(ws: WebSocket):
    if not (s := await _first(ws, LiveStart)):
        return
    if not _languages(s.model, s.source, s.target) or s.voice not in LIBRA_VOICES:
        return await _refuse(ws, "Unknown language or voice.")
    await _converse(ws, lambda send: live.Live(
        s.model, s.source, pipeline.TARGETS.get(s.source, s.source), s.target, pipeline.TARGETS[s.target], s.voice, s.fast, s.aloud,
        pipeline.key("OFFLINE_HOST") or "", send))


@app.get("/api/models")
def models():
    try:
        return talk.models(pipeline.key("OFFLINE_HOST") or "")
    except live.PROBLEMS as e:
        raise HTTPException(502, str(e))


class TalkStart(BaseModel):
    character: str
    model: str
    source: str
    target: str
    aloud: bool = True
    llm: str = Field(offline.GEMMA, pattern=r"^[A-Za-z0-9._/-]{1,100}:[A-Za-z0-9._-]{1,60}$")
    detailed: bool = True


@app.websocket("/api/talk")
async def talking(ws: WebSocket):
    if not (s := await _first(ws, TalkStart)):
        return
    try:
        c = talk.load(s.character)
    except KeyError:
        return await _refuse(ws, "This character no longer exists. Reload the page.")
    if not _languages(s.model, s.source, s.target):
        return await _refuse(ws, "Unknown language.")
    await _converse(ws, lambda send: talk.Talk(
        c, s.model, s.source, pipeline.TARGETS.get(s.source, s.source), s.target, pipeline.TARGETS[s.target], s.aloud,
        pipeline.key("OFFLINE_HOST") or "", send, s.llm, s.detailed))


class Character(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    voice: str
    persona: str = Field(min_length=1, max_length=2000)

    @field_validator("voice")
    @classmethod
    def known(cls, v):
        if v not in LIBRA_VOICES:
            raise ValueError("unknown voice")
        return v


def _idle():
    """A conversation keeps its character in memory, so nothing may change it meanwhile."""
    if live.busy.locked():
        raise HTTPException(409, "Stop the conversation first.")


@app.get("/api/characters")
def characters():
    return talk.characters()


@app.post("/api/characters")
def new_character(c: Character):
    return talk.create(**c.model_dump())


@app.post("/api/characters/{cid}")
def edit_character(cid: str, c: Character):
    _idle()
    return talk.save(talk.load(cid) | c.model_dump())


@app.delete("/api/characters/{cid}")
def delete_character(cid: str):
    _idle()
    talk.delete(cid)
    return {}


class Memory(BaseModel):
    facts: list[str] = Field(max_length=talk.FACTS)
    keep_messages: bool = True


@app.post("/api/characters/{cid}/memory")
def edit_memory(cid: str, m: Memory):
    _idle()
    c = talk.load(cid)
    c["facts"] = [" ".join(f.split())[:200] for f in m.facts if f.strip()]
    if not m.keep_messages:
        c["messages"], c["noted"] = [], 0
    return talk.save(c)


@app.get("/api/projects")
def projects():
    return pipeline.list_projects()


@app.put("/api/projects")
async def upload(request: Request, name: str):
    """The video is the raw request body, written straight to disk."""
    ext = Path(name).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", ext):
        raise HTTPException(400, "The file needs a video extension such as .mp4.")
    pid, d = pipeline.new_folder()
    try:
        with open(d / f"source{ext}", "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        return await run_in_threadpool(pipeline.create, pid, d / f"source{ext}", Path(name).name, time.time())
    except BaseException as e:
        shutil.rmtree(d, ignore_errors=True)
        if isinstance(e, media.MediaError):
            raise HTTPException(400, f"This video can't be used. {e}")
        raise


@app.get("/api/projects/{pid}")
def project(pid: str):
    return pipeline.load(pid)


class Analyze(BaseModel):
    model: str
    source_lang: str
    target_lang: str
    speakers: int = Field(0, ge=0, le=20)
    notes: str = Field("", max_length=4000)
    translator: Literal["claude", "gemma"] = "claude"
    engine: Engine = "elevenlabs"


def _start(pid, job, **params):
    try:
        return pipeline.start(pid, job, **params)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.post("/api/projects/{pid}/analyze")
def analyze(pid: str, a: Analyze):
    if a.target_lang not in pipeline.TARGETS or not any(
            m["model"] == a.model and a.source_lang in m["langs"] for m in speech.ASR_MODELS):
        raise HTTPException(400, "Unknown language.")
    return _start(pid, pipeline.analyze, **a.model_dump())


class Voices(BaseModel):
    engine: Engine


@app.post("/api/projects/{pid}/engine")
def engine(pid: str, v: Voices):
    if pipeline.load(pid)["status"] in ("queued", "running"):
        raise HTTPException(409, "Wait for the current step to finish.")
    return pipeline.recast(pid, v.engine)


class CharacterEdit(BaseModel):
    id: str
    name: str = Field(max_length=100)
    voice: str = Field("", pattern=r"^[A-Za-z0-9]*$")


class LineEdit(BaseModel):
    id: int
    character: str
    delivery: str = Field(max_length=100)
    translation: str = Field(max_length=3000)


class Edit(BaseModel):
    characters: list[CharacterEdit]
    lines: list[LineEdit]


@app.post("/api/projects/{pid}/script")
def edit(pid: str, e: Edit):
    with pipeline._lock:
        p = pipeline.load(pid)
        if p["status"] in ("queued", "running"):
            raise HTTPException(409, "Wait for the current step to finish.")
        chars = {c["id"]: c for c in p["characters"]}
        lines = {l["id"]: l for l in p["lines"]}
        if any(c.id not in chars for c in e.characters) or any(l.id not in lines or l.character not in chars for l in e.lines):
            raise HTTPException(400, "The script has changed. Reload the page.")
        for c in e.characters:
            chars[c.id] |= c.model_dump()
        for l in e.lines:
            lines[l.id] |= l.model_dump()
        return pipeline.update(pid, characters=p["characters"], lines=p["lines"])


class Dub(BaseModel):
    keep_sounds: bool = True


@app.post("/api/projects/{pid}/dub")
def dub(pid: str, o: Dub):
    return _start(pid, pipeline.dub, keep_sounds=o.keep_sounds)


@app.get("/api/projects/{pid}/thumb")
def thumb(pid: str):
    try:
        return FileResponse(pipeline.thumbnail(pid))
    except media.MediaError:
        raise HTTPException(404, "No picture.")


@app.get("/api/projects/{pid}/{which}")
def video(pid: str, which: str, download: bool = False):
    p, d = pipeline.load(pid), pipeline.folder(pid)
    name = {"source": p["source"], "output": p["output"]}.get(which)
    if not name:
        raise HTTPException(404, "Not available yet.")
    nice = f"{Path(p['name']).stem}_{p['target_lang']}.mp4" if which == "output" else p["name"]
    return FileResponse(d / name, filename=nice, content_disposition_type="attachment" if download else "inline")


@app.get("/api/projects/{pid}/clips/{clip}")
def clip(pid: str, clip: str):
    f = pipeline.folder(pid) / "clips" / clip
    if not re.fullmatch(r"[0-9a-f]{20}\.(mp3|wav)", clip) or not f.exists():
        raise HTTPException(404, "No such clip.")
    return FileResponse(f)
