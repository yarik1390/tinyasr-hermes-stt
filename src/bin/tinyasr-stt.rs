// STT command-provider bridge for Hermes Agent: audio file in (any container ffmpeg
// reads), plain-text transcript out. Language: an explicit supported code or "auto" via
// tinylid (78-language spoken LID bundled with tinyasr).
//
// Usage:
//   tinyasr-stt --input <file> --output <file> [--lang auto|uk|en|...]
//
// Model paths come from env vars (no hardcoded machine paths):
//   TINYASR_MODEL  - the .tzf recognizer when no --model-for CODE=PATH is given
//   TINYASR_VAD    - silero_vad.onnx (uncompressed)
//   TINYASR_LID    - tinylid.bin (uncompressed), needed only for --lang auto
use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Stdio};

const MAX_AUDIO_SECONDS: usize = 600;
const SAMPLE_RATE: usize = 16_000;
const USAGE: &str = "usage: tinyasr-stt --input <file> --output <file> [--lang auto|code] [--model-for CODE=PATH]...";

fn env_path(name: &str) -> Result<String, String> {
    std::env::var(name).map_err(|_| format!("env var {name} is not set (see README: model download)"))
}

fn decode_16k_f32(input: &str, bounded_audio: bool) -> Result<Vec<f32>, String> {
    let mut ffmpeg = Command::new("ffmpeg");
    ffmpeg.args(["-nostdin", "-v", "error"]);
    if bounded_audio {
        ffmpeg.args([
            "-protocol_whitelist", "file,pipe", "-format_whitelist",
            "wav,ogg,mp3,flac,aac,amr,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,caf",
        ]);
    }
    ffmpeg.args(["-i", input, "-map", "a:0"]);
    if bounded_audio {
        // Decode just beyond the limit to distinguish an oversized input from one at the limit.
        ffmpeg.arg("-t").arg((MAX_AUDIO_SECONDS + 1).to_string());
    }
    let out = ffmpeg
        .args(["-f", "f32le", "-ar", "16000", "-ac", "1", "pipe:1"])
        .stderr(Stdio::inherit())
        .stdout(Stdio::piped())
        .output()
        .map_err(|e| format!("ffmpeg spawn failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffmpeg exited with {}", out.status));
    }
    if bounded_audio && out.stdout.len() > MAX_AUDIO_SECONDS * SAMPLE_RATE * 4 {
        return Err(format!("audio is longer than {MAX_AUDIO_SECONDS} seconds"));
    }
    let pcm: Vec<f32> = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if pcm.is_empty() {
        return Err("ffmpeg produced no audio".into());
    }
    Ok(pcm)
}

fn main() {
    let mut input = String::new();
    let mut output = String::new();
    let mut lang = "auto".to_string();
    let mut bounded_audio = false;
    let mut model_paths = BTreeMap::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--version" => {
                println!("tinyasr-stt {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--input" => input = args.next().unwrap_or_default(),
            "--output" => output = args.next().unwrap_or_default(),
            "--lang" => lang = args.next().unwrap_or_else(|| "auto".into()).to_lowercase(),
            "--model-for" => {
                let entry = args.next().unwrap_or_default();
                let Some((code, path)) = entry.split_once('=').filter(|(code, path)| !code.is_empty() && !path.is_empty()) else {
                    eprintln!("--model-for expects CODE=PATH");
                    std::process::exit(2);
                };
                let code = code.to_lowercase();
                model_paths.insert(model_language(&code).to_owned(), path.to_owned());
            }
            "--bounded-audio" => bounded_audio = true,
            other => {
                eprintln!("unknown arg: {other}");
                eprintln!("{USAGE}");
                std::process::exit(2);
            }
        }
    }
    if input.is_empty() || output.is_empty() {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }

    // Inference uses large stack buffers. Windows executables can reserve a much smaller main stack.
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || transcribe(&input, &output, &lang, bounded_audio, &model_paths))
        .expect("start transcription worker")
        .join()
        .expect("transcription worker");
}

fn reject_russian(lang: &str) {
    let base = lang.split(['-', '_']).next().unwrap_or(lang);
    if matches!(base, "ru" | "rus") {
        unsupported_language(lang);
    }
}

fn unsupported_language(lang: &str) -> ! {
    eprintln!("unsupported language: {lang}");
    std::process::exit(3);
}

fn model_language(lang: &str) -> &str {
    // TinyLID identifies spoken Mandarin as zh, without deciding its output script.
    match lang {
        "zh" | "cmn" => "zh-hans",
        _ => lang,
    }
}

fn transcribe(
    input: &str,
    output: &str,
    lang: &str,
    bounded_audio: bool,
    model_paths: &BTreeMap<String, String>,
) {
    reject_russian(lang);
    let vad = env_path("TINYASR_VAD").unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) });

    let pcm = match decode_16k_f32(input, bounded_audio) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("decode error: {e}");
            std::process::exit(1);
        }
    };

    let use_lang = if lang == "auto" {
        let lid_path = env_path("TINYASR_LID").unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) });
        match detect_lang(Path::new(&lid_path), Path::new(&vad), &pcm) {
            Ok((l, p)) => {
                eprintln!("lang: {l} (tinylid, p={p:.2})");
                l.to_lowercase()
            }
            Err(e) => {
                eprintln!("language detection failed: {e}");
                std::process::exit(1);
            }
        }
    } else {
        eprintln!("lang: {lang} (explicit)");
        lang.to_owned()
    };
    let use_lang = model_language(&use_lang);
    reject_russian(use_lang);

    let model = if model_paths.is_empty() {
        env_path("TINYASR_MODEL").unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) })
    } else {
        model_paths.get(use_lang).unwrap_or_else(|| unsupported_language(use_lang)).clone()
    };
    let mut m = tinyasr::Models::load_file(&model, &vad).expect("load tinyasr models");
    m.set_threads(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8));
    let Some(model_lang) = m.langs().into_iter().find(|code| code.eq_ignore_ascii_case(use_lang)) else {
        unsupported_language(use_lang);
    };

    let t = std::time::Instant::now();
    let mut tr = tinyasr::Transcription::new(&m, model_lang, 0).expect("transcription");
    let chunk = m.chunk_ms() as usize * 16;
    for piece in pcm.chunks(chunk) {
        tr.push(piece);
    }
    tr.finish();
    let mut text = String::new();
    for words in &mut tr {
        for w in &words {
            if !w.join && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&w.text);
        }
        text.push(' ');
    }
    let text = text.trim().to_string();
    eprintln!("decoded {:.2}s audio in {:?}", pcm.len() as f64 / SAMPLE_RATE as f64, t.elapsed());
    if output == "-" {
        println!("{text}");
    } else {
        std::fs::write(output, &text).expect("write transcript");
    }
}

fn detect_lang(lid_path: &Path, vad_path: &Path, pcm: &[f32]) -> Result<(String, f32), String> {
    let mut m = tinyasr::lid::Model::from_file(lid_path).map_err(|e| e.to_string())?;
    let vad = std::fs::read(vad_path).map_err(|e| e.to_string())?;
    m.set_vad(&vad).map_err(|e| e.to_string())?;
    // Restricting candidates would fold excluded languages such as Russian into nearby ones.
    m.detect(pcm, &[]).ok_or_else(|| "no speech detected".to_string())
}
