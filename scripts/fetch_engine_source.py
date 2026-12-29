"""Fetch only the pinned TinyASR library sources needed for a native build."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


SOURCE = "https://github.com/dkaraush/tinyasr.git"
REVISION = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
FILES = ("Cargo.toml", "LICENSE", "README.md", "src", "include")


def main():
    vendor = Path(__file__).resolve().parents[1] / "vendor"
    destination = vendor / "tinyasr"
    vendor.mkdir(exist_ok=True)
    marker = destination / "UPSTREAM-REVISION"
    if marker.is_file() and marker.read_text(encoding="ascii").strip() == REVISION:
        return
    if destination.exists():
        raise SystemExit(f"Move {destination} aside before fetching TinyASR {REVISION}.")
    with TemporaryDirectory(dir=vendor) as temp:
        source = Path(temp) / "source"
        subprocess.run(["git", "init", "--quiet", str(source)], check=True)

        def git(*args):
            subprocess.run(["git", "-C", str(source), *args], check=True)

        git("remote", "add", "origin", SOURCE)
        git("config", "remote.origin.promisor", "true")
        git("config", "remote.origin.partialclonefilter", "blob:none")
        git("sparse-checkout", "set", "--no-cone", "/Cargo.toml", "/LICENSE", "/README.md", "/src/", "/include/")
        git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", REVISION)
        git("checkout", "--quiet", "--detach", REVISION)
        staged = Path(temp) / "tinyasr"
        staged.mkdir()
        for name in FILES:
            if (source / name).is_dir():
                shutil.copytree(source / name, staged / name)
            else:
                shutil.copyfile(source / name, staged / name)
        (staged / marker.name).write_text(f"{REVISION}\n", encoding="ascii")
        staged.rename(destination)
    print(f"Fetched TinyASR source at {REVISION}.")


if __name__ == "__main__":
    main()
