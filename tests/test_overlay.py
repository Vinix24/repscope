from fractions import Fraction

import pytest
from PIL import Image

from repscope.catalog import recipe
from repscope.media import Video
from repscope.overlay import HEIGHT, PANEL, panel, skeleton
from .test_analysis import example


@pytest.mark.parametrize("name,front,lang", [
    ("curl", False, "en"), ("squat", True, "nl"), ("squat", False, "en"),
])
def test_synthetic_overlay(name, front, lang):
    result, frames = example(name, front=front)
    assert result["exercise"]["signal_space"] == ("world" if front else "image")
    index = next(i for i, f in enumerate(frames) if f.rep == 1)
    video = Video([f.t for f in frames], frames[-1].t, Fraction(30), 960, 960, 0)
    image = Image.new("RGB", (HEIGHT, HEIGHT))
    skeleton(image, frames[index], video, result["exercise"]["side"])
    assert image.getbbox() is not None
    right = panel(frames, index, result, recipe(name), lang)
    assert right.size == (PANEL, HEIGHT)
