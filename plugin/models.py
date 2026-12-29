"""Install pinned model data and a user-supplied native helper."""

import gzip
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


MODEL_ID = "en-ru-uk"
MODEL_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
MODEL_FILES = {
    "en-ru-uk.tzf": (33400935, "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53"),
    "silero_vad.onnx": (1936861, "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13"),
    "tinylid.bin": (3877996, "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876"),
}


def engine_path(data_dir: Path) -> Path:
    return data_dir / ("tinyasr-stt.exe" if os.name == "nt" else "tinyasr-stt")


def model_directory(data_dir: Path) -> Path:
    return data_dir / f"models-{MODEL_REVISION[:8]}"


def download_models(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename, (size, checksum) in MODEL_FILES.items():
        destination = directory / filename
        if destination.is_file():
            continue
        archive_name = f"{filename}.gz"
        url = f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{MODEL_REVISION}/models/{archive_name}"
        with TemporaryDirectory(dir=directory) as temp:
            archive = Path(temp) / archive_name
            unpacked = Path(temp) / filename
            digest = hashlib.sha256()
            remaining = size
            with urlopen(url, timeout=30) as response, archive.open("wb") as stream:
                while chunk := response.read(min(1024 * 1024, remaining + 1)):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError(f"Model download is larger than expected: {filename}")
                    digest.update(chunk)
                    stream.write(chunk)
            if remaining or digest.hexdigest() != checksum:
                raise ValueError(f"Model download did not match the pinned checksum: {filename}")
            with gzip.open(archive, "rb") as source, unpacked.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            unpacked.replace(destination)


def install_engine(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        shutil.copyfile(source, staged)
        if os.name != "nt":
            staged.chmod(0o700)
        staged.replace(destination)
