"""TinyASR speech-to-text provider for Hermes Agent."""

import os
import shutil
import subprocess
from pathlib import Path

from hermes_sdk import CliArgument, CliResult, Plugin
from hermes_sdk.providers import TranscriptionProvider

from .models import MODEL_FILES, MODEL_ID, download_models, engine_path, install_engine, model_directory


plugin = Plugin()
ENGINE_VERSION = "tinyasr-stt 0.1.0"


def engine_env():
    return {key: os.environ[key] for key in ("PATH", "SystemRoot", "LANG") if key in os.environ}


class TinyASRProvider(TranscriptionProvider):
    name = "tinyasr-stt"
    display_name = "TinyASR (local)"

    def __init__(self, services):
        self.services = services

    def is_available(self):
        try:
            data_dir = self.services.data_dir
            return bool(
                shutil.which("ffmpeg")
                and engine_path(data_dir).is_file()
                and all((model_directory(data_dir) / name).is_file() for name in MODEL_FILES)
            )
        except (OSError, RuntimeError):
            return False

    def get_setup_schema(self):
        return {"name": self.display_name, "badge": "local", "tag": "en / uk / ru", "env_vars": []}

    def list_models(self):
        return [{"id": MODEL_ID, "display": "TinyASR (English, Ukrainian, Russian)"}]

    def transcribe(self, file_path, *, model=None, language=None, **extra):
        def result(text="", error=None):
            reply = {"success": error is None, "transcript": text, "provider": self.name}
            if error is not None:
                reply["error"] = error
            return reply

        if model and model != MODEL_ID:
            return result(error=f"TinyASR supports model {MODEL_ID} in this release.")
        lang = (language or "auto").lower().replace("_", "-").split("-", 1)[0]
        if lang not in {"auto", "en", "uk", "ru"}:
            return result(error="TinyASR supports language en, uk, ru, or auto.")

        try:
            path = Path(file_path).resolve()
            if refusal := self.services.policy.check_read(path):
                return result(error=refusal)
            if not self.is_available():
                return result(error="TinyASR needs FFmpeg and setup. See `hermes tinyasr setup --help`.")
            data_dir = self.services.data_dir
            models = model_directory(data_dir)
            env = engine_env()
            env.update(
                TINYASR_MODEL=str(models / "en-ru-uk.tzf"),
                TINYASR_VAD=str(models / "silero_vad.onnx"),
                TINYASR_LID=str(models / "tinylid.bin"),
            )
            run = subprocess.run(
                [str(engine_path(data_dir)), "--bounded-audio", "--input", str(path), "--output", "-", "--lang", lang],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            return result(error="TinyASR timed out after 120 seconds.")
        except (OSError, ValueError, RuntimeError):
            return result(error="Could not run TinyASR. Check the engine, audio file, and FFmpeg installation.")

        if run.returncode:
            return result(error="TinyASR could not transcribe this audio file. Run the bridge directly for diagnostics.")
        return result(run.stdout.strip())


plugin.speech(TinyASRProvider)


@plugin.cli_command(
    "tinyasr setup",
    description="Install the local TinyASR engine and download models for this profile.",
    arguments=(
        CliArgument("engine", help="Path to a trusted tinyasr-stt executable built for this host."),
        CliArgument("--language", choices=("auto", "uk", "en", "ru"), help="Language for TinyASR (initial default: auto)."),
        CliArgument("--activate", flag=True, help="Select TinyASR as this profile's speech-to-text provider."),
    ),
)
def setup(ctx, args):
    if not shutil.which("ffmpeg"):
        return CliResult("Install FFmpeg and make it available on this host's PATH before setup.", 1)
    try:
        source = Path(args["engine"]).expanduser().resolve(strict=True)
        if not source.is_file():
            return CliResult("The engine path must point to a tinyasr-stt executable.", 1)
        if refusal := ctx.services.policy.check_read(source):
            return CliResult(refusal, 1)
        version = subprocess.run(
            [str(source), "--version"],
            env=engine_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if version.returncode or version.stdout.strip() != ENGINE_VERSION:
            return CliResult(f"Expected the {ENGINE_VERSION} engine for this plugin release.", 1)
        data_dir = ctx.services.data_dir
        download_models(model_directory(data_dir))
        install_engine(source, engine_path(data_dir))

        def set_language(config):
            if args["language"] is None:
                config.setdefault("language", "auto")
            else:
                config["language"] = args["language"]

        ctx.services.backends.update_config(
            TinyASRProvider.name, set_language, family="transcription", select=args["activate"],
        )
        if args["activate"]:
            return CliResult("TinyASR is installed and selected for this profile.")
    except (OSError, ValueError, RuntimeError, EOFError, subprocess.TimeoutExpired) as exc:
        return CliResult(f"TinyASR setup could not finish: {exc}", 1)
    return CliResult("TinyASR is installed. Select TinyASR (local) in Voice settings or run setup with --activate.")
