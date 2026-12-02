"""Verify the frozen PA-MSP inference assets, and optionally install a private copy."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


TOOLS = Path(__file__).resolve().parent
DEFAULT_ASSETS = TOOLS.parent / "model" / "pa_msp_deployment" / "assets"
MANIFEST = TOOLS / "private_assets.sha256.json"


def verify(directory, manifest):
    if not directory.is_dir():
        raise ValueError("Asset directory does not exist: {}".format(directory))
    for name, expected in manifest.items():
        path = directory / name
        if not path.is_file():
            raise ValueError("Missing required file: {}".format(name))
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != expected:
            raise ValueError("SHA-256 mismatch: {}".format(name))


def install(source, destination, manifest):
    # Existing assets are read-only here; even an incomplete installation is preserved.
    if destination.exists():
        verify(destination, manifest)
        print("Existing destination verified; all required files already match.")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(destination.parent), prefix=".pa-assets-") as temp:
        staged = Path(temp) / "assets"
        staged.mkdir(mode=0o700)
        for name in manifest:
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source / name), str(target))
        verify(staged, manifest)
        try:
            os.rename(str(staged), str(destination))
        except OSError:
            if not destination.exists():
                raise
            verify(destination, manifest)
    print("Private assets installed and verified at {}".format(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_ASSETS,
                        help="Original deployment assets/ directory; defaults to installed assets.")
    parser.add_argument("--install", action="store_true",
                        help="Install the verified allowlisted files into the private destination.")
    parser.add_argument("--destination", type=Path,
                        help="Private destination (default: model/pa_msp_deployment/assets).")
    args = parser.parse_args()
    if args.destination is not None and not args.install:
        parser.error("--destination requires --install")
    try:
        with MANIFEST.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        source = args.source.expanduser().resolve()
        verify(source, manifest)
        print("Verified {} required inference files (SHA-256).".format(len(manifest)))
        if args.install:
            destination = (args.destination or DEFAULT_ASSETS).expanduser().resolve()
            install(source, destination, manifest)
    except (OSError, ValueError) as error:
        print("Asset verification failed: {}".format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
