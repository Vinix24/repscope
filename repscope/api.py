"""Local analysis pipeline. No download is triggered by analysis."""

from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from . import media, plate, pose, report
from .catalog import recipe
from .models import model_path, sha256


def output_path(video, out):
    return Path(out).expanduser() if out is not None else Path(f"{Path(video).stem}-repscope")


def analyse(pad, *, exercise, height_cm=None, out=None, lang="nl", model=None,
            no_video=False, ffmpeg=None, ffprobe=None, side=None):
    """Analyse a local recording and return the exact JSON-compatible result."""
    config = recipe(exercise)
    if lang not in ("nl", "en") or side not in (None, "left", "right"):
        raise ValueError("Choose nl or en and an optional left or right side")
    if height_cm is not None and (not isfinite(height_cm) or height_cm <= 0):
        raise ValueError("Height must be finite and positive")
    source = Path(pad).expanduser().resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in (".mov", ".mp4", ".m4v"):
        raise ValueError("Expected a local .mov, .mp4 or .m4v video")
    task = model_path(model)
    if not task.is_file():
        raise FileNotFoundError("Missing model. Specify --model or run download-model explicitly")
    directory = output_path(source, out)
    targets = ("analyse.json", "summary.md", "frames.json.gz", "analyse.mp4")
    if any((directory / name).exists() for name in targets):
        raise FileExistsError("Choose an output directory without previous analysis files")
    digest = sha256(task)
    video = media.probe(source, ffprobe)
    with media.decode(source, video, ffmpeg) as images:
        detections = list(pose.candidates(images, video.times, task.resolve()))
    people = max(map(len, detections), default=0)
    frames = pose.track(video.times, detections)
    del detections
    bar = None
    if config.get("barbell"):
        with media.decode(source, video, ffmpeg) as images:
            bar = plate.follow(images, frames)
    result = report.build(video, frames, config, task.stem, digest, people, height_cm, side, bar)
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        report.write(stage, result, config, frames, lang)
        if not no_video:
            from .overlay import render

            render(source, stage / "analyse.mp4", video, frames, result, config, lang, ffmpeg)
        for file in stage.iterdir():
            file.replace(directory / file.name)
    return result
