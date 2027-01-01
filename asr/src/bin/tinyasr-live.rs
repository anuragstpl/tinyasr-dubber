//! tinyasr-live <model.tzf> <silero_vad.onnx> <lang> <threads>
//! stdin: raw 16 kHz mono f32le as it is recorded. stdout, whenever something changes and every 0.1 s, one JSON line:
//! {"at": seconds heard, "commit": [words], "partial": [words] or null, "eou": probability the speaker has finished or null}
//! A word is [start, end, join, "text"]. Prints "ready" once the model is loaded.
use std::io::{Read, Write};
use std::time::Instant;
use tinyasr::{Event, Models, Options, Session, Word};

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

fn words<'a>(w: impl Iterator<Item = &'a Word>) -> String {
    let w: Vec<String> = w.map(|w| format!("[{:.3},{:.3},{},{}]", w.start, w.end, w.join, quote(&w.text))).collect();
    format!("[{}]", w.join(","))
}

fn show(events: Vec<Event>, at: f64) {
    let (mut commit, mut partial, mut eou) = (Vec::new(), None, None);
    for e in events {
        match e {
            Event::Commit(w) => commit.extend(w),
            Event::Partial { open, tail } => partial = Some(words(open.iter().chain(&tail))),
            Event::Eou { p, .. } => eou = Some(p),
            Event::Replace(_) => {}
        }
    }
    let null = || "null".to_string();
    println!("{{\"at\":{at:.3},\"commit\":{},\"partial\":{},\"eou\":{}}}", words(commit.iter()),
        partial.unwrap_or_else(null), eou.map_or_else(null, |p| format!("{p:.3}")));
    let _ = std::io::stdout().flush();
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [model, vad, lang, threads] = &a[..] else { return Err("expected 4 arguments".into()) };
    let mut models = Models::load_file(model, vad)?;
    models.set_threads(threads.parse().map_err(|_| "bad thread count")?);
    let t0 = Instant::now();
    let clock: Box<dyn Fn() -> f64> = Box::new(move || t0.elapsed().as_secs_f64());
    let mut s = Session::new(&models, lang, Options { clock: Some(clock), ..Default::default() })?;
    println!("\"ready\"");
    let _ = std::io::stdout().flush();
    let (mut raw, mut buf, mut heard, mut shown) = (Vec::new(), vec![0u8; 6400], 0usize, 0.0);
    loop {
        let n = std::io::stdin().read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
        let whole = raw.len() / 4 * 4;
        let pcm: Vec<f32> = raw[..whole].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        raw.drain(..whole);
        heard += pcm.len();
        let (events, at) = (s.push(&pcm), heard as f64 / 16000.0);
        if !events.is_empty() || at - shown >= 0.1 {
            show(events, at);
            shown = at;
        }
    }
    show(s.finish(), heard as f64 / 16000.0);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
