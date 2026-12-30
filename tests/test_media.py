"""No personal recordings. Only the optional integration case invokes FFmpeg."""

import hashlib
import io
import json
import shutil
import subprocess
import urllib.request
from fractions import Fraction

import pytest

from repscope import analyse, media, models, pose
from repscope.cli import main
from .test_contract import conforms


@pytest.mark.parametrize("tag,matrix,expected", [
    ("90", None, 90), ("-90", None, 270), ("180", -90, 90),
    ("90", 90, 270), ("0", -180, 180), ("0", 0, 0),
])
def test_probe_rotation_and_pts(tag, matrix, expected):
    stream = {"width": 1920, "height": 1080, "tags": {"rotate": tag},
              "avg_frame_rate": "30000/1001"}
    if matrix is not None:
        stream["side_data_list"] = [{"side_data_type": "Display Matrix", "rotation": matrix}]
    data = {"streams": [stream], "frames": [
        {"best_effort_timestamp_time": "12.000"},
        {"pts_time": "12.030"},
        {"pts_time": "12.082", "duration_time": "0.024"},
    ]}
    video = media.parse_probe(json.loads(json.dumps(data)))
    assert video.rotation == expected
    assert (video.width, video.height) == ((1080, 1920) if expected % 180 else (1920, 1080))
    assert video.rate == Fraction(30000, 1001)
    assert video.times == pytest.approx([0, 0.03, 0.082])
    assert video.duration == pytest.approx(0.106)
    del data["frames"][1]["pts_time"]
    with pytest.raises(ValueError):
        media.parse_probe(data)


def test_cli_name(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "repscope" in capsys.readouterr().out


def test_cli_exercises(capsys):
    assert main(["exercises"]) == 0
    assert {"dumbbell_curl", "squat", "lunge", "leg_press"} <= set(capsys.readouterr().out.split())


def test_download_requires_pin_and_disposes_mismatches(monkeypatch, tmp_path):
    payload = b"model fixture"
    calls = []

    def fixture(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fixture)
    monkeypatch.delenv("REPSCOPE_MODEL_SHA256", raising=False)
    target = tmp_path / "full.task"
    with pytest.raises(ValueError):
        models.download_model(target, "not a digest")
    assert calls == []
    for pin in (None, "0"*64):
        with pytest.raises(ValueError):
            models.download_model(target, pin)
    assert not list(tmp_path.iterdir())
    digest = hashlib.sha256(payload).hexdigest()
    assert models.download_model(target, digest) == target
    assert target.read_bytes() == payload
    assert calls == [models.MODEL_URL] * 3


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="Needs local FFmpeg and ffprobe")
def test_generated_clip(tmp_path, monkeypatch):
    source = tmp_path / "bars.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=25:duration=0.32",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
    model = tmp_path / "stub.task"
    model.touch()
    monkeypatch.setattr(pose, "candidates", lambda images, *_: ([] for _ in images))
    out = tmp_path / "out"
    result = analyse(source, exercise="squat", model=model, out=out)
    assert conforms(result)
    assert result["reps"] == []
    assert result["quality"]["tracked_ratio"] == 0
    movie = out / "analyse.mp4"
    encoded = media.probe(movie)
    assert len(encoded.times) == result["video"]["frames"] == 8
    assert encoded.rate == Fraction(25)
    assert encoded.width > encoded.height
    codec = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(movie)])
    assert codec.strip() == b"h264"
