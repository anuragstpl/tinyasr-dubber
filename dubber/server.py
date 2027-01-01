"""Local web server. Run: python -m dubber  (from the dubber folder)"""
import os
import re
import shutil
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import media, pipeline, speech, tts

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
# only this computer's own pages may use the app: it can spend the user's API credits
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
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
    return JSONResponse({"detail": "Project not found."}, 404)


@app.exception_handler(tts.TTSError)
async def tts_error(_, e):
    return JSONResponse({"detail": str(e)}, 502)


@app.get("/")
def page():
    return FileResponse(speech.APP / "static/index.html")


@app.get("/api/options")
def options():
    return {"asr": speech.ASR_MODELS, "targets": pipeline.TARGETS, "keys": {k: bool(pipeline.key(k)) for k in KEYS},
            "from_env": [k for k in KEYS if os.environ.get(k)]}


class Settings(BaseModel):
    ANTHROPIC_API_KEY: str = ""
    ELEVENLABS_API_KEY: str = ""


@app.post("/api/settings")
def save_settings(s: Settings):
    import json
    saved = json.loads(pipeline.SETTINGS.read_text(encoding="utf8")) if pipeline.SETTINGS.exists() else {}
    pipeline.write_json(pipeline.SETTINGS, saved | {k: v.strip() for k, v in s.model_dump().items() if v.strip()})
    return options()


@app.get("/api/voices")
def voices():
    return tts.voices(pipeline.key("ELEVENLABS_API_KEY"))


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
    if not re.fullmatch(r"[0-9a-f]{20}\.mp3", clip) or not f.exists():
        raise HTTPException(404, "No such clip.")
    return FileResponse(f)
