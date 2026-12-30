"""Local MOV/MP4 decoding, presentation timestamps and H.264 output."""

import json
import math
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


def binary(name, override=None):
    if override is not None:
        return str(override)
    return shutil.which(name) or f"/opt/homebrew/bin/{name}"


def rotation(stream):
    """Return the clockwise correction. Display matrices report CCW angles."""
    angle = float(stream.get("tags", {}).get("rotate", 0))
    for item in stream.get("side_data_list", []):
        if "rotation" in item:
            angle = -float(item["rotation"])
            break
    quarter = round(angle / 90)
    if abs(angle - 90 * quarter) > 0.1:
        raise ValueError("Only quarter-turn camera rotation is supported")
    return quarter * 90 % 360


@dataclass(frozen=True)
class Video:
    times: list[float]
    duration: float
    rate: Fraction
    width: int
    height: int
    rotation: int

    def info(self):
        return {"fps": float(self.rate), "frames": len(self.times),
                "duration_s": round(self.duration, 6), "width": self.width,
                "height": self.height, "rotation": self.rotation}


def parse_probe(data):
    if not data.get("streams") or not data.get("frames"):
        raise ValueError("No decodable video frames")
    stream = data["streams"][0]
    frames = data["frames"]
    timestamps = []
    for frame in frames:
        stamp = frame.get("best_effort_timestamp_time", frame.get("pts_time"))
        if stamp in (None, "N/A") or not math.isfinite(float(stamp)):
            raise ValueError("Missing video presentation timestamp")
        timestamps.append(float(stamp))
    times = [t - timestamps[0] for t in timestamps]
    if any(t2 <= t1 for t1, t2 in zip(times, times[1:])):
        raise ValueError("Non-increasing video presentation timestamps")
    rate = None
    for key in ("avg_frame_rate", "r_frame_rate"):
        if stream.get(key) not in (None, "N/A", "0/0", "0"):
            rate = Fraction(stream[key])
            if rate > 0:
                break
    if not rate or rate <= 0:
        if len(times) < 2:
            raise ValueError("Unknown source frame rate")
        rate = Fraction((len(times) - 1) / times[-1]).limit_denominator(100000)
    duration = frames[-1].get("duration_time", frames[-1].get("pkt_duration_time"))
    tail = float(duration) if duration not in ("N/A", None) else 0
    turn = rotation(stream)
    w, h = int(stream["width"]), int(stream["height"])
    if turn in (90, 270):
        w, h = h, w
    return Video(times, times[-1] + (tail if tail > 0 else 1 / float(rate)), rate, w, h, turn)


def _input(path):
    # Force the local container demuxer. Playlists and network protocols are
    # inappropriate for a file supplied to an offline analysis.
    return ["-protocol_whitelist", "file", "-f", "mov", "-i", str(Path(path).resolve(strict=True))]


def probe(path, ffprobe=None):
    entries = ("stream=width,height,avg_frame_rate,r_frame_rate:stream_tags=rotate:"
               "stream_side_data=rotation:frame=best_effort_timestamp_time,pts_time,"
               "duration_time,pkt_duration_time")
    args = [binary("ffprobe", ffprobe), "-v", "error", "-select_streams", "v:0",
            "-show_entries", entries, "-show_streams", "-show_frames", "-of", "json",
            *_input(path)]
    result = subprocess.run(args, stdout=subprocess.PIPE, check=True)
    return parse_probe(json.loads(result.stdout))


@contextmanager
def _pipe(args, mode):
    process = subprocess.Popen(args, **{mode: subprocess.PIPE})
    try:
        with getattr(process, mode) as stream:
            yield stream
        if process.wait():
            raise RuntimeError(f"{Path(args[0]).name} exited with code {process.returncode}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@contextmanager
def decode(path, video, ffmpeg=None):
    import numpy as np

    filters = {0: "null", 90: "transpose=clock", 180: "hflip,vflip", 270: "transpose=cclock"}
    args = [binary("ffmpeg", ffmpeg), "-nostdin", "-v", "error", "-xerror", "-noautorotate",
            *_input(path), "-map", "0:v:0", "-an", "-sn", "-vf", filters[video.rotation],
            "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    def read(stream):
        size = video.width * video.height * 3
        for _ in video.times:
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("Decoded video shorter than the presentation timeline")
            yield np.frombuffer(data, np.uint8).reshape(video.height, video.width, 3)
        if stream.read(1):
            raise ValueError("Decoded video longer than the presentation timeline")

    with _pipe(args, "stdout") as stream:
        yield read(stream)


@contextmanager
def encoder(path, width, height, rate, ffmpeg=None):
    args = [binary("ffmpeg", ffmpeg), "-nostdin", "-v", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-framerate", str(rate), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(Path(path).resolve())]
    with _pipe(args, "stdin") as stream:
        yield stream
