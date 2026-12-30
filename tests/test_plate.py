"""A drawn barbell plate with a known path, in front of an athlete who gets hidden."""

from fractions import Fraction
from math import acos, cos, degrees, radians

import cv2
import numpy as np
import pytest

from repscope import plate, report
from repscope.catalog import recipe
from repscope.media import Video
from repscope.pose import track

from .synthetic import athlete, sequence
from .test_contract import conforms

W = H = 960


def lift(knee=72, **kwargs):
    """Knee angles for a bar that moves with the requested timing.

    A bar barely drops while the knees start to bend, so the timing of the knee
    and of the bar differ. Here the bar is what gets measured.
    """
    times, height = sequence(start=1, peak=0, **kwargs)
    low = cos(radians((180 - knee) / 2))
    return times, [180 - 2 * degrees(acos(low + h * (0.999 - low))) for h in height]

RADIUS = 78


def scene(angle, shake=0, radius=RADIUS, head=False):
    """One frame: clutter, the bar height that belongs to a knee angle, and a plate."""
    image = np.full((H, W, 3), 60, np.uint8)
    for x in range(0, W, 60):
        for y in range(-60, H + 60, 60):
            cv2.rectangle(image, (x + y % 37, y + shake), (x + 25, y + 18 + shake), (85 + y % 90, 85, 85), -1)
    cv2.circle(image, (820, 700 + shake), 70, (190, 40, 40), -1)            # a plate on the floor
    pose = athlete(angle)
    y = round((pose[11].y + pose[12].y) / 2) + shake
    if radius:
        cv2.circle(image, (410, y), radius, (70, 120, 170), -1)
        cv2.circle(image, (410, y), radius, (225, 235, 245), 3)
        cv2.circle(image, (410, y), 9, (230, 230, 230), -1)
    if head:
        cv2.circle(image, (415, y - 60), 32, (200, 160, 130), -1)
    return image


def measured(angles, times, hidden=(), jump=(), shake=False, **kwargs):
    drift = [round(10 * np.sin(i / 25)) if shake else 0 for i in range(len(times))]
    people = []
    for t, angle, dy in zip(times, angles, drift):
        actor = athlete(angle)
        for p in actor:
            p.y += dy
        if any(a <= t < b for a, b in jump):
            for i in (25, 26, 27, 28):                    # the model jumps to the background
                actor[i].y -= 160
        people.append([] if any(a <= t < b for a, b in hidden) else [actor])
    video = Video(times, times[-1] + 1 / 30, Fraction(30), W, H, 0)
    frames = track(times, people)
    bar = plate.follow((scene(a, dy, **kwargs) for a, dy in zip(angles, drift)), frames)
    return report.build(video, frames, recipe("squat"), "synthetic", "a" * 64, 1, bar=bar), frames, bar[0]


def test_the_plate_times_reps_while_the_pose_is_lost():
    times, angles = lift(count=2, outward=2, pause=0.5, back=1.2, rest=1)
    lost = [(2.4, 3.9), (7.2, 8.6)]
    result, _, plates = measured(angles, times, hidden=lost, shake=True)
    assert result["exercise"]["timing"] == "plate"
    assert sum(p is not None for p in plates) >= 0.95 * len(plates)
    assert len(result["reps"]) == 2
    for rep in result["reps"]:
        assert rep["phases_s"]["lower"] == pytest.approx(2, abs=0.2)
        assert rep["phases_s"]["lift"] == pytest.approx(1.2, abs=0.25)
        assert rep["rom"]["min_deg"] is None                # nobody saw the knee at the bottom
        rules = {c["id"]: c for c in rep["checks"]}
        assert rules["depth"]["status"] == "not_measured"
        assert rules["lower_tempo"]["status"] == "ok"
    assert conforms(result)
    without = report.build(Video(times, times[-1] + 1 / 30, Fraction(30), W, H, 0),
                           track(times, [[] if any(a <= t < b for a, b in lost) else [athlete(k)]
                                         for t, k in zip(times, angles)]),
                           recipe("squat"), "synthetic", "a" * 64, 1)
    assert without["reps"] == [] and without["exercise"]["timing"] == "pose"


def test_a_visible_knee_still_gives_depth_but_a_covered_shoulder_no_trunk():
    times, angles = lift(outward=2, pause=0.6, back=1.2)
    result, frames, _ = measured(angles, times)
    rep, = result["reps"]
    rules = {c["id"]: c for c in rep["checks"]}
    assert rep["rom"]["min_deg"] == pytest.approx(72, abs=3)
    assert rules["depth"]["status"] == "ok"
    assert rules["trunk"]["reason"] == "covered_by_plate"
    assert all(f.angles["left_trunk_angle"] is None for f in frames if f.plate)
    pixels = max(f.points[11].y for f in frames) - min(f.points[11].y for f in frames)
    assert rep["bar"]["travel_cm"] == pytest.approx(pixels * plate.PLATE_CM / 2 / RADIUS, rel=0.08)
    assert rep["bar"]["lift_m_s"] == pytest.approx(rep["bar"]["travel_cm"] / 100 / 1.2, rel=0.2)


def test_a_joint_that_jumps_away_does_not_set_the_depth():
    times, angles = lift(outward=2, pause=0.6, back=1.2)
    result, _, _ = measured(angles, times, jump=[(2.6, 3.9)])
    rep, = result["reps"]
    assert rep["rom"]["min_deg"] is None
    assert rep["phases_s"]["lower"] == pytest.approx(2, abs=0.25)


def test_a_head_is_not_a_plate():
    times, angles = lift(outward=2, pause=0.6, back=1.2)
    result, _, plates = measured(angles, times, radius=0, head=True)
    assert sum(p is not None for p in plates) < plate.MIN_FOUND * len(plates)
    assert result["exercise"]["timing"] == "pose" and result["bar"] is None
    assert result["reps"][0]["phases_s"]["lower"] == pytest.approx(2, abs=0.15)


def test_a_clip_that_starts_during_the_first_rep():
    times, angles = lift(knee=45, count=2, outward=2, pause=0.5, back=1.2, rest=1)
    n = 50                                                 # a third into the first descent
    result, _, _ = measured(angles[n:], [t - times[n] for t in times[n:]])
    first, second = result["reps"]
    assert first["cut"] == "lower" and "cut" not in second
    tempo = {c["id"]: c for c in first["checks"]}["lower_tempo"]
    assert (tempo["status"], tempo["reason"]) == ("not_measured", "cut_off")
    assert result["summary"]["phases_median_s"]["lower"] == second["phases_s"]["lower"]


def test_a_blue_plate_in_front_of_a_wall_that_is_just_as_bright():
    times, angles = lift(outward=2, pause=0.6, back=1.2)
    frames = track(times, [[athlete(a)] for a in angles])

    def images():
        for angle in angles:
            image = np.full((H, W, 3), (128, 118, 104), np.uint8)
            pose = athlete(angle)
            cv2.circle(image, (410, round((pose[11].y + pose[12].y) / 2)), RADIUS, (70, 126, 170), -1)
            yield image

    plates, _ = plate.follow(images(), frames)
    assert sum(p is not None for p in plates) >= 0.95 * len(plates)
    assert max(abs(p[2] / RADIUS - 1) for p in plates if p) < 0.12


def test_a_sharper_clip_gives_the_same_plate():
    times, angles = lift(outward=2, pause=0.6, back=1.2)
    small = track(times, [[athlete(a)] for a in angles])
    large = track(times, [[athlete(a)] for a in angles])
    for frame in large:
        for p in frame.points:
            p.x, p.y = 2 * p.x, 2 * p.y
    a, _ = plate.follow((scene(k) for k in angles), small)
    b, _ = plate.follow((cv2.resize(scene(k), None, fx=2, fy=2) for k in angles), large)
    pairs = [(p, q) for p, q in zip(a, b) if p and q]
    assert len(pairs) >= 0.95 * len(times)
    assert max(abs(2 * v - w) for p, q in pairs for v, w in zip(p, q)) < 0.15 * 2 * RADIUS
