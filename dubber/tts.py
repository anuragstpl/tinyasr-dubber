"""ElevenLabs: voice list, casting and speech."""
import time

import httpx

API = "https://api.elevenlabs.io"
MODEL = "eleven_v4"


class TTSError(Exception):
    pass


def _check(r: httpx.Response) -> None:
    if r.status_code < 400:
        return
    try:
        d = r.json().get("detail")
    except ValueError:
        d = None
    code = d.get("code", "") if isinstance(d, dict) else ""
    msg = d.get("message", "") if isinstance(d, dict) else str(d or r.text[:300])
    hint = {401: "The ElevenLabs API key was rejected or lacks a permission. Check it under Settings.",
            402: "ElevenLabs needs more credits or a higher plan for this.",
            403: "Your ElevenLabs plan can't use this voice or feature. Pick another voice.",
            429: "ElevenLabs is rate limiting. Wait a little and try again."}.get(r.status_code, "ElevenLabs error.")
    raise TTSError(f"{hint} ({r.status_code} {code}: {msg})")


def _request(method: str, path: str, key: str | None, **kw) -> httpx.Response:
    if not key:
        raise TTSError("No ElevenLabs API key found. Add one under Settings.")
    for attempt in range(5):
        try:
            r = httpx.request(method, API + path, headers={"xi-api-key": key}, timeout=180, **kw)
        except httpx.ConnectError:
            raise TTSError("Could not reach ElevenLabs. Check the internet connection.")
        except httpx.HTTPError as e:
            # not resent: the speech may already have been generated and billed
            raise TTSError(f"The connection to ElevenLabs failed ({type(e).__name__}). Try again.")
        if r.status_code == 429 and "daily" not in r.text and attempt < 4:
            time.sleep(2 ** attempt)
            continue
        _check(r)
        return r


def voices(key: str | None) -> list[dict]:
    out, token = [], None
    while True:
        params = {"page_size": 100, "include_total_count": "false"} | ({"next_page_token": token} if token else {})
        d = _request("GET", "/v2/voices", key, params=params).json()
        for v in d["voices"]:
            lab = v.get("labels") or {}
            out.append({"id": v["voice_id"], "name": v.get("name") or v["voice_id"], "gender": lab.get("gender", ""),
                        "age": lab.get("age", ""), "accent": lab.get("accent", ""), "preview": v.get("preview_url"),
                        "langs": [x["language"] for x in v.get("verified_languages") or []]})
        token = d.get("next_page_token")
        if not d.get("has_more") or not token:
            return out


def cast(characters: list[dict], available: list[dict], lang: str) -> dict[str, str]:
    """A different voice per character while they last, by gender, then age, then language."""
    used: set[str] = set()
    out = {}
    for c in characters:
        age = {"child": "young"}.get(c["age"], c["age"])

        def score(v):
            return ((v["gender"] == c["gender"]) * 8 + (v["id"] not in used) * 4
                    + (v["age"].replace("-", "_").replace(" ", "_") == age) * 2 + (lang in v["langs"]))
        if available:
            best = max(available, key=score)
            used.add(best["id"])
            out[c["id"]] = best["id"]
    return out


def script_text(text: str, delivery: str) -> str:
    tag = " ".join(delivery.replace("[", " ").replace("]", " ").split())
    return text.strip() if tag.lower() in ("", "neutral") else f"[{tag}] {text.strip()}"


def speak(text: str, voice: str, lang: str, key: str | None) -> bytes:
    """MP3 bytes."""
    return _request("POST", f"/v1/text-to-speech/{voice}", key, params={"output_format": "mp3_44100_128"},
                    json={"text": text, "model_id": MODEL, "language_code": lang}).content
