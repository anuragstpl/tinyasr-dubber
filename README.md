# TinyASR Dubber

Dubs a short video into another language, with a different voice and emotion for each character. It runs as a local web page and uses
[TinyASR](https://github.com/dkaraush/tinyasr) for transcription, Claude for characters and translation, and ElevenLabs for speech.

| Step | Where it runs |
|---|---|
| Separate speech from music and effects (Spleeter), group voices, transcribe (TinyASR) | your computer |
| Identify characters, delivery and translation (`claude-opus-5-6`) | Anthropic: transcript and up to 40 frames |
| Speech (`eleven_v4`) | ElevenLabs: translated lines |
| Fit to timing, mix, write the video (ffmpeg) | your computer |

You can review and change the characters, voices, emotions and translations before creating the dub. Lip movements are not changed.

**Status:** early version. It has been tested on Windows with stand-ins for Claude and ElevenLabs, not yet with the real services.

## Set up

Needs Git, [Rust](https://rustup.rs), [uv](https://docs.astral.sh/uv/), and ffmpeg (with rubberband) on PATH.

This repository goes in a folder named `dubber` inside a TinyASR checkout, because it uses TinyASR's source and models:

    git clone https://github.com/dkaraush/tinyasr
    cd tinyasr
    git checkout c2e03f26442ab2e4b9e14c3919a85eede2f86d84
    git clone https://github.com/anuragstpl/tinyasr-dubber dubber
    cd dubber
    uv venv --python 3.12 .venv
    uv pip install -r requirements.txt
    cargo build --release --manifest-path asr/Cargo.toml

Then download three models from [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and put them in `models/`:

| Download | Save as |
|---|---|
| [Spleeter](https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/sherpa-onnx-spleeter-2stems-fp16.tar.bz2): `vocals.fp16.onnx`, `accompaniment.fp16.onnx` | `models/spleeter/` (same file names) |
| [pyannote segmentation 3.0](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2): `model.onnx` | `models/seg/model.onnx` |
| [CAM++ speaker embedding](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx) | `models/speaker_embedding.onnx` |

## Run

    .venv\Scripts\python -m dubber      # Windows
    .venv/bin/python -m dubber          # Linux, macOS

Open http://127.0.0.1:8770, add the Anthropic and ElevenLabs keys under **API keys**, and choose a video. Both services charge for use, so
start with a short clip.

Keys are saved unencrypted in `settings.json`, which Git ignores. The environment variables `ANTHROPIC_API_KEY` and `ELEVENLABS_API_KEY`
win over it. Each video has a folder in `projects/`; delete the folder to remove it.

## Test

Without keys or cost (Windows with PowerShell 7 and the Hindi voices):

    .venv\Scripts\python tests\test_app.py

## Credits

`dubber/asr_models.json` is generated from the model list in TinyASR (Apache 2.0). The models keep their own licenses.
