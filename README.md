# tinyasr-hermes-stt

TinyASR runs speech-to-text locally on the Hermes Agent host, including for Telegram Ogg/Opus voice notes. It supports Ukrainian, English, Polish, Czech, Slovak, French, German, Spanish, Italian, Portuguese, and Mandarin Chinese.

## Install in Hermes Agent

Requires Hermes Agent **1.1.2 or newer** and **FFmpeg** on the host running Hermes. For a remote gateway, run setup on the gateway host with the intended Hermes profile.

1. Run `hermes plugins install yarik1390/tinyasr-hermes-stt/plugin --enable` to install directly from GitHub. For local development, copy the contents of `plugin/` into `$HERMES_HOME/plugins/tinyasr-stt/` and run `hermes plugins enable tinyasr-stt`.
2. Download the matching `tinyasr-stt` executable. On Linux, make the downloaded file executable with `chmod +x`. On macOS, you can build it from the tagged source. [GitHub Releases](https://github.com/yarik1390/tinyasr-hermes-stt/releases)
3. Run `hermes tinyasr setup /path/to/tinyasr-stt --activate`. You can omit `--activate` and choose **TinyASR (local)** later in Voice settings or `hermes tools`.

The Hermes Marketplace submission is tracked upstream. [Hermes PR #179704](https://github.com/NousResearch/hermes-agent/pull/179704)

Setup downloads about 165 MiB of model files on a fresh install, verifies their SHA-256 checksums, and copies the executable to the active profile's plugin data directory. Run setup with the v0.3.0 executable when upgrading. An existing v0.2.0 installation reuses its model files and downloads about 36 MiB for Mandarin. Each release executable is built by the repository's public workflow. You can verify provenance with `gh attestation verify <downloaded-executable> --repo yarik1390/tinyasr-hermes-stt`.

TinyASR defaults to automatic language detection and chooses one language per file. If TinyLID identifies a file as an unsupported language, the engine rejects it. For short Ukrainian messages, pass `--language uk` during setup. You can also change the setting in your profile later.

When TinyLID detects Mandarin, the transcript uses Simplified Chinese. Use `--language zh-Hans` to select Simplified Chinese explicitly or `--language zh-Hant` for Traditional Chinese. Both scripts use the same model file.

```yaml
stt:
  provider: tinyasr-stt
  tinyasr-stt:
    language: uk
```

The provider transcribes completed recordings up to ten minutes. It runs the supplied TinyASR executable and FFmpeg locally using the audio file Hermes passes in. Its network access is limited to the explicit download of pinned model data from Hugging Face during setup. Audio and transcripts are processed on the serving host.

## Standalone bridge

The `tinyasr-stt` executable also works as a command-based speech-to-text provider for Hermes Agent. It takes any audio file FFmpeg can decode, including Telegram Ogg/Opus voice notes, and writes the transcript to a text file. You can set the language explicitly or let TinyASR detect it.

### About TinyASR

TinyASR combines a Rust library with INT4 speech recognition models. Each language pack is about 30–38 MiB. The bridge uses the 31.9 MiB `en-ru-uk` pack for Ukrainian and English because upstream distributes Ukrainian weights in that shared pack. Russian is disabled in the bridge and provider. The separate TinyLID model identifies the spoken language before the bridge loads the matching pack. [TinyASR](https://github.com/dkaraush/tinyasr)

### Build from source

You need a current stable Rust toolchain, Python 3, Git, and FFmpeg on your PATH.

```bash
git clone https://github.com/yarik1390/tinyasr-hermes-stt.git
cd tinyasr-hermes-stt
python scripts/fetch_engine_source.py
cargo build --release --locked
```

The fetch script downloads the TinyASR library from a pinned upstream commit. Use `hermes tinyasr setup` for reproducible plugin setup. [Upstream source](https://github.com/dkaraush/tinyasr)

### Model files

For standalone transcription in Ukrainian and English, download and decompress the following three files. [TelegramMessenger/TinyASR models](https://huggingface.co/TelegramMessenger/TinyASR)

```bash
mkdir models && cd models
curl -L -o en-ru-uk.tzf.gz  https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz
curl -L -o silero_vad.onnx.gz https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz
curl -L -o tinylid.bin.gz   https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tinylid.bin.gz
gunzip -k *.gz
```

The library reads the decompressed `.tzf`, `.onnx`, and `.bin` files.

### Test a voice note

```bash
export TINYASR_MODEL=models/en-ru-uk.tzf
export TINYASR_VAD=models/silero_vad.onnx
export TINYASR_LID=models/tinylid.bin
./target/release/tinyasr-stt --input voice_note.ogg --output - --lang auto
```

`--lang auto` runs TinyLID and prints the detected language and confidence to standard error. Use `--lang uk` to select Ukrainian explicitly. For multiple packs, pass `--model-for CODE=PATH` once for each available language. For example, point `--model-for pl=models/pl-cs-sk.tzf` to the Polish model.

### Configure the command provider in Hermes Agent

Add this configuration to `~/.hermes/config.yaml`.

```yaml
stt:
  provider: tinyasr
  providers:
    tinyasr:
      type: command
      command: /absolute/path/to/tinyasr-stt --input {input_path} --output {output_path} --lang auto
      timeout: 60
```

Hermes substitutes and shell-quotes the `{input_path}` and `{output_path}` placeholders. Set the bridge's environment variables in `~/.hermes/.env`.

```
TINYASR_MODEL=/path/to/en-ru-uk.tzf
TINYASR_VAD=/path/to/silero_vad.onnx
TINYASR_LID=/path/to/tinylid.bin
```

The command provider inherits the Hermes process environment. If your launcher leaves `.env` variables unset, export them in a wrapper script.

On Windows, `cmd.exe` accepts forward slashes in executable paths such as `C:/path/to/tinyasr-stt.exe`.

## Historical benchmark against Whisper base

This benchmark predates v0.2.0. It used 10 recordings from the FLEURS development split, with six Russian and four English clips totaling 186 words. Reference transcripts came from `dev.tsv`. Both models ran on a Ryzen 5 8400F with eight CPU threads. Whisper ran through faster-whisper 1.2.1 with int8 quantization, a beam size of 5, and VAD filtering.

| | tinyasr (en-ru-uk, INT4) | faster-whisper base (int8) |
|---|---|---|
| WER across all 10 files | 17.7% | 24.7% |
| WER across six Russian files | 14.0% | 29.0% |
| Real-time factor for file transcription | 0.005–0.008 | 0.04–0.12 |
| Model size on disk | 32 MiB | 142 MiB |

TinyASR sometimes misrecognized names and uncommon words. It transcribed “Aristarkh” as “Ristarkh” and “Otseloty” as “Atselloty.” Whisper performed better on some English clips.

### Reproduce the benchmark

Check out `v0.1.0` to reproduce this historical benchmark.

```bash
python scripts/fetch_fleurs_head.py ru_ru audio/ru 8   # First 8 MiB of the archive, about 6–8 clips
python scripts/fetch_fleurs_head.py en_us audio/en 6
# Convert to raw f32 with ffmpeg -i file.wav -f f32le -ar 16000 -ac 1 out.f32
cargo build --release
# Run bench as described in src/bin/bench.rs and save HYP lines to bench_tinyasr.json.
pip install faster-whisper  # For the baseline
python scripts/bench_whisper.py base audio_dir bench_whisper.json
python scripts/wer_calc.py bench_tinyasr.json bench_whisper.json audio/ru/ru_dev.tsv audio/en/en_dev.tsv audio/uk/uk_dev.tsv
```

## License

The bridge and plugin are GPL-3.0-or-later. The pinned TinyASR library and models are Apache-2.0. Silero VAD is MIT. See the [TinyASR licensing and attribution notes](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84#license).
