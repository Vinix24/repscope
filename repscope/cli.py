"""Command-line entry point."""

import argparse
import subprocess
from pathlib import Path

from . import __version__, analyse, exercises
from .api import output_path
from .models import download_model


def main(argv=None):
    parser = argparse.ArgumentParser(prog="repscope")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("exercises", help="List exercise identifiers")
    get = commands.add_parser("download-model", help="Explicitly fetch and verify the full model")
    get.add_argument("--model", type=Path, help="Destination .task file")
    get.add_argument("--sha256", help="Override the pinned SHA-256 (or REPSCOPE_MODEL_SHA256)")
    run = commands.add_parser("analyse", help="Analyse one local video")
    run.add_argument("video", type=Path)
    run.add_argument("--exercise", required=True)
    run.add_argument("--height-cm", type=float)
    run.add_argument("--out", type=Path)
    run.add_argument("--lang", choices=("nl", "en"), default="nl")
    run.add_argument("--model", type=Path)
    run.add_argument("--no-video", action="store_true")
    run.add_argument("--side", choices=("left", "right"), help="Anatomical side of the working limb")
    run.add_argument("--ffmpeg", help="Path to ffmpeg")
    run.add_argument("--ffprobe", help="Path to ffprobe")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "exercises":
            print("\n".join(exercises()))
        elif command == "download-model":
            print(download_model(args["model"], args["sha256"]))
        else:
            video = args.pop("video")
            analyse(video, **args)
            print(output_path(video, args["out"]) / "analyse.json")
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    return 0
