//! tinyasr-words <model.tzf> <silero_vad.onnx> <lang> <threads>
//! stdin: raw 16 kHz mono f32le. stdout: JSON array of [start, end, join, "text"], one per word.
use std::io::Read;
use tinyasr::{DEFAULT_BEAM, Models, Transcription};

fn quote(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [model, vad, lang, threads] = &a[..] else { return Err("expected 4 arguments".into()) };
    let mut raw = Vec::new();
    std::io::stdin().read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let pcm: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut models = Models::load_file(model, vad)?;
    models.set_threads(threads.parse().map_err(|_| "bad thread count")?);
    let mut t = Transcription::new(&models, lang, DEFAULT_BEAM)?;
    t.push(&pcm);
    t.finish();
    let words: Vec<String> =
        t.flatten().map(|w| format!("[{:.3},{:.3},{},{}]", w.start, w.end, w.join, quote(&w.text))).collect();
    println!("[{}]", words.join(","));
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
