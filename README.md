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

**Offline mode** replaces Claude with Gemma 4 and ElevenLabs with Libra-TTS or Maya2, all free and running on an Apple silicon Mac.
You can also mix them, for example Claude for the translation and Libra for the voices.

**Status:** early version, run on Windows with an M4 Mac mini for offline mode.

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

Open http://127.0.0.1:8770, add the Anthropic and ElevenLabs keys under **Settings**, and choose a video. Both services charge for use, so
start with a short clip. For offline mode you need no keys, only the Mac below.

Keys are saved unencrypted in `settings.json`, which Git ignores. The environment variables `ANTHROPIC_API_KEY` and `ELEVENLABS_API_KEY`
win over it. Each video has a folder in `projects/`; delete the folder to remove it.

## Offline mode

On an Apple silicon Mac with 16 GB of memory or more (about 18 GB of downloads), with [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com) installed:

    ollama pull gemma4:e4b
    mkdir -p ~/dubber-voices && cd ~/dubber-voices
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python "mlx-audio[tts] @ git+https://github.com/Blaizzy/mlx-audio@d843eec455e89d62e08f2df05f50e54c6cf63408"
    .venv/bin/python -c "from mlx_audio.tts.utils import load; load('Ekam/Libra-TTS'); load('maya-research/maya2-native')"

If the app runs on another computer, turn on **Remote Login** on the Mac and set up an SSH key, so that `ssh name@mac-address` works
without a password. Then enter `name@mac-address` under **Settings** and press **Check the Mac**. If the app runs on the Mac itself,
leave the address empty.

- The characters come from the voices: one per speaker, man or woman by pitch. Claude also uses the pictures and the dialogue.
- Gemma makes more translation mistakes than Claude. Read every line before you publish.
- Libra has 8 voices and 12 speaking styles. Maya2 has 20 Indian voices, is slower, and ignores the emotion.

## Live translation

Open **Live translation** in the menu, choose the languages, press **Start** and speak. TinyASR listens on this computer; Gemma translates
and Libra speaks on the Mac, so it needs the offline mode set up above. Nothing is recorded or saved. Use headphones.

Gemma translates while you are still speaking, and Libra's sound is played as it is made. In tests with clear speech, English and Korean to
Hindi, the Hindi voice started about 0.8 to 1.8 s after the speaker stopped. Without pauses it falls further behind, because the translation
takes as long to say as the original.

- **Fast** speaks phrase by phrase and can cut a sentence in two. **Accurate** waits until TinyASR is sure that the sentence is over.
- Free memory on the Mac matters: with 16 GB, close other large apps.

## Talk

Open **Talk** in the menu, choose a character and press **Start**, then speak or type. The character answers aloud, stays in its role and
remembers you the next time. Talk over it to interrupt. Its voice changes
feeling from sentence to sentence, and can laugh, sigh or gasp. **Answers** chooses detailed or short ones. You can write your own characters, and see or erase what each one remembers. All of
it is kept unencrypted in `talks/` on this computer.

**Model** lists the language models that Ollama has on the Mac. Gemma 4 has its maker's safety limits. An uncensored one can be added with
`ollama pull huihui_ai/gemma-4-abliterated:E4b-qat` (6.3 GB). It hardly ever refuses, so its answers can be offensive, wrong or unsafe to act on.

## Test

Without keys or cost (Windows with PowerShell 7 and the Hindi voices):

    .venv\Scripts\python tests\test_app.py
    .venv\Scripts\python tests\test_offline.py      # offline mode, on any system
    .venv\Scripts\python tests\test_live.py         # live translation, on any system
    .venv\Scripts\python tests\test_talk.py         # Talk, on any system

## Credits

`dubber/asr_models.json` is generated from the model list in TinyASR (Apache 2.0). The voice samples in
`static/voices` were made with Libra-TTS and Maya2 (both Apache 2.0). The models keep their own licenses.

## License

Copyright 2027 anuragstpl. Licensed under the [Apache License 2.0](LICENSE).
