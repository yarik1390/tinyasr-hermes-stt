# tinyasr-hermes-stt

TinyASR runs speech-to-text locally on the Hermes Agent host. This release supports Ukrainian, English, and Russian audio files and voice notes, including Telegram Ogg/Opus.

## Install in Hermes Agent

Requires Hermes Agent **1.1.2 or newer** and **FFmpeg** on the host running Hermes. For a remote gateway, run setup on the gateway host with the intended Hermes profile.

1. Run `hermes plugins install yarik1390/tinyasr-hermes-stt/plugin --enable` to install directly from GitHub. Once the Marketplace entry is approved, you can also install **TinyASR (local)** from the catalog. For local development, copy the contents of `plugin/` into `$HERMES_HOME/plugins/tinyasr-stt/` and run `hermes plugins enable tinyasr-stt`.
2. Download the matching `tinyasr-stt` executable from [GitHub Releases](https://github.com/yarik1390/tinyasr-hermes-stt/releases). Version 0.1.0 provides Linux x64/ARM64 and Windows x64 builds. On Linux, make the downloaded file executable with `chmod +x`. On macOS, build the executable from the tagged source using the instructions below.
3. Run `hermes tinyasr setup /path/to/tinyasr-stt --activate`. You can omit `--activate` and choose **TinyASR (local)** later in Voice settings or `hermes tools`.

Setup downloads about 38 MiB of model files, verifies their SHA-256 checksums, and copies the executable to the active profile's plugin data directory. Each release executable is built by the repository's public workflow. You can verify provenance with `gh attestation verify <downloaded-executable> --repo yarik1390/tinyasr-hermes-stt`.

TinyASR defaults to automatic language detection and chooses one language per file. For short Ukrainian messages, pass `--language uk` during setup. You can also change the setting in your profile later.

```yaml
stt:
  provider: tinyasr-stt
  tinyasr-stt:
    language: uk
```

The provider transcribes completed recordings up to ten minutes. It runs the supplied TinyASR executable and FFmpeg locally using the audio file Hermes passes in. Its network access is limited to the explicit download of pinned model data from Hugging Face during setup. Audio and transcripts are processed on the serving host.

## Standalone bridge

TelegramMessenger/TinyASR как STT-провайдер для Hermes Agent: один бинарник-мост, автоматическое определение языка, любой аудиоформат через ffmpeg.

## Что это

[tinyasr](https://github.com/dkaraush/tinyasr): распознавание речи от Telegram: Rust-библиотека и INT4-модели по 30-38 МиБ на языковой пакет, 75 языков. Пакет `en-ru-uk` весит 31.9 МиБ и покрывает русский, английский и украинский. Определение языка делает tinylid, отдельная моделька на 4 МиБ, слышит 78 языков и выбирает из списка языков пакета.

Мост `tinyasr-stt` это обёртка под командный STT-провайдер Hermes Agent: на вход любой аудиофайл, который читает ffmpeg (голосовые Telegram приходят в opus/ogg), на выходе текстовый файл с расшифровкой. Язык задаётся флагом или определяется автоматически.

## Сборка

Нужны актуальный стабильный Rust, Python 3, Git и ffmpeg в PATH.

```bash
git clone https://github.com/yarik1390/tinyasr-hermes-stt.git
cd tinyasr-hermes-stt
python scripts/fetch_engine_source.py
cargo build --release --locked
```

Скрипт загружает исходный код библиотеки из закреплённого коммита [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr). Для воспроизводимой настройки плагина используйте её команду `tinyasr setup`.

## Модели

Скачайте и распакуйте три файла из [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR):

```bash
mkdir models && cd models
curl -L -o en-ru-uk.tzf.gz  https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz
curl -L -o silero_vad.onnx.gz https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz
curl -L -o tinylid.bin.gz   https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tinylid.bin.gz
gunzip -k *.gz
```

Библиотека читает только распакованные файлы: `.tzf`, `.onnx`, `.bin`.

## Проверка

```bash
export TINYASR_MODEL=models/en-ru-uk.tzf
export TINYASR_VAD=models/silero_vad.onnx
export TINYASR_LID=models/tinylid.bin
./target/release/tinyasr-stt --input voice_note.ogg --output - --lang auto
```

`--lang auto` прогоняет tinylid и печатает выбранный язык с уверенностью в stderr. Можно задать язык явно: `--lang ru`.

## Подключение как command-провайдера к Hermes Agent

В `~/.hermes/config.yaml`:

```yaml
stt:
  provider: tinyasr
  providers:
    tinyasr:
      type: command
      command: /полный/путь/tinyasr-stt --input {input_path} --output {output_path} --lang auto
      timeout: 60
```

Плейсхолдеры `{input_path}` и `{output_path}` Hermes подставляет сам и кавычует под shell. Переменные окружения для моста задаются в `~/.hermes/.env`:

```
TINYASR_MODEL=/путь/к/en-ru-uk.tzf
TINYASR_VAD=/путь/к/silero_vad.onnx
TINYASR_LID=/путь/к/tinylid.bin
```

(Командный провайдер передаёт окружение процесса Hermes; если ваш запуск не читает `.env` в переменные, допишите экспорт в скрипт-обёртку.)

Windows-путь в команде: `C:/путь/tinyasr-stt.exe --input {input_path} ...` (косые слеши, cmd.exe это переваривает).

## Замер: tinyasr против Whisper base

10 записей из FLEURS dev (6 русских, 4 английских, 186 слов), эталоны из `dev.tsv`. Одна машина, Ryzen 5 8400F, CPU 8 потоков, whisper через faster-whisper 1.2.1 (int8, beam 5, vad_filter).

| | tinyasr (en-ru-uk, INT4) | faster-whisper base (int8) |
|---|---|---|
| WER по 10 файлам | 17.7% | 24.7% |
| WER на 6 русских файлах | 14.0% | 29.0% |
| RTF (файловый режим) | 0.005-0.008 | 0.04-0.12 |
| Размер моделей на диске | 32 МиБ | 142 МиБ |

Слабое место tinyasr это имена и редкие слова: «Аристарх» превращается в «Ристарх», «Оцелоты» в «Ацеллоты». Whisper выигрывает на части английских файлов.

Как повторить:

```bash
python scripts/fetch_fleurs_head.py ru_ru audio/ru 8   # первые 8 МиБ тарбола, 6-8 записей
python scripts/fetch_fleurs_head.py en_us audio/en 6
# конвертация в raw f32: ffmpeg -i file.wav -f f32le -ar 16000 -ac 1 out.f32
cargo build --release
# прогон bench по файлам (см. usage в src/bin/bench.rs), сохранить HYP-строки в bench_tinyasr.json
pip install faster-whisper  # для бейзлайна
python scripts/bench_whisper.py base audio_dir bench_whisper.json
python scripts/wer_calc.py bench_tinyasr.json bench_whisper.json audio/ru/ru_dev.tsv audio/en/en_dev.tsv audio/uk/uk_dev.tsv
```

## Лицензия

The bridge and plugin are GPL-3.0-or-later. The pinned TinyASR library and models are Apache-2.0. Silero VAD is MIT. See the [TinyASR licensing and attribution notes](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84#license).

## Marketplace submission

Publish the plugin in a public GitHub repository and tag `v0.1.0` to build the release engines. Fill in the repository, maintainer and 40-character commit pin in `catalog/tinyasr-stt.yaml.in`. Submit it as `plugin-catalog/tinyasr-stt.yaml` in `NousResearch/hermes-agent`. The Marketplace listing is generated from that entry after a maintainer merges it. [Hermes catalog guide](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/developer-guide/plugins/catalog-submission.md)

```sh
hermes plugins manifest plugin --check
hermes plugins validate plugin --require-sdk --install-deps
```
