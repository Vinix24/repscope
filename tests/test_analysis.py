from fractions import Fraction

import pytest

from repscope import report
from repscope.catalog import recipe
from repscope.geometry import Frame, OneEuro, angle, camera, scale
from repscope.media import Video
from repscope.pose import track

from .synthetic import athlete, sequence


def example(name="squat", front=False, missing=None, second=False, **kwargs):
    times, angles = sequence(**kwargs)
    people = []
    for i, value in enumerate(angles):
        if value is None:
            people.append([])
            continue
        actor = athlete(elbow=value) if name == "curl" else athlete(value, front=front)
        if missing is not None:
            for index in missing:
                actor[index].visibility = 0.1
        row = [actor]
        if second:
            row.append(athlete(size=0.5, x=100))
            if i % 2:
                row.reverse()
        people.append(row)
    video = Video(times, times[-1], Fraction(30), 960, 960, 0)
    frames = track(times, people)
    result = report.build(video, frames, recipe(name), "synthetic", "a" * 64, max(map(len, people)))
    return result, frames


def checks(result):
    return {c["id"]: c for c in result["reps"][0]["checks"]}


def test_tracking_and_scale():
    result, frames = example(second=True)
    assert result["quality"]["people_max"] == 2
    assert "multiple_people" in result["quality"]["warnings"]
    assert all(f.points[23].x > 300 for f in frames)
    assert result["exercise"]["side"] == "left"
    assert result["scale"] is None
    assert scale(frames, 175)["cm_per_px"] > 0
    assert scale([Frame(0)], 175) is None
    assert all(len(f.angles) == 12 for f in frames)
    assert len(result["reps"]) == 1
    assert result["reps"][0]["phases_s"] == pytest.approx(
        {"lower": 3, "bottom": 1, "lift": 1, "top": 1}, abs=0.15)


def test_missing_subject_does_not_transfer_to_bystander():
    a, b = athlete(), athlete(x=40, size=0.5)
    frames = track([0, 0.1, 0.2], [[a, b], [b], [b, a]])
    assert frames[0].points == frames[2].points == a
    assert not frames[1].points


def test_visibility_and_view_fail_closed():
    result, frames = example(missing=(31, 32))
    rules = checks(result)
    assert rules["depth"]["status"] == "ok"
    assert rules["knees_in"]["reason"] == "requires_front"
    ears_hidden, _ = example("curl", missing=(7, 8), peak=40, outward=1, pause=0.5, back=2.5)
    hidden = checks(ears_hidden)["shoulder_low"]
    assert hidden["reason"] == "landmarks_unreliable"
    for rule in (rules["knees_in"], hidden):
        assert rule["value"] is rule["at_s"] is None
        assert rule["status"] == "not_measured"
    assert result["summary"]["good"]
    assert frames[0].angles["left_ankle_angle"] is None
    front, _ = example(front=True)
    assert checks(front)["knees_in"]["status"] == "ok"
    assert checks(front)["depth"]["reason"] == "requires_side"


def test_incomplete_evidence():
    result, frames = example(dropouts=[(2.2, 2.3)])
    assert 0 < result["quality"]["tracked_ratio"] < 1
    assert all(c["status"] == "not_measured" for c in checks(result).values())
    assert result["summary"]["good"] == result["summary"]["improve"] == []
    sample = report.frame_data(next(f for f in frames if not f.points))
    assert len(sample["points"]) == 33 and sample["points"][0]["x"] is None
    assert sample["phase"] is None
    lost, _ = example(missing=(25, 26))
    assert lost["reps"] == []


def test_curl_and_rules_of_thumb():
    result, _ = example("curl", peak=40, outward=1, pause=0.5, back=2.5)
    assert result["reps"][0]["order"][0] == "lift"
    rules = checks(result)
    assert rules["elbow_drift"]["value"] == pytest.approx(0)
    assert rules["shoulder_low"]["value"] == pytest.approx(100)
    assert all(c["status"] == "ok" for c in rules.values())
    result, _ = example(peak=96, outward=1)
    assert checks(result)["depth"]["status"] == "close"
    assert checks(result)["lower_tempo"]["status"] == "outside"
    assert result["summary"]["improve"]


def test_straight_start_does_not_hide_incomplete_curl_return():
    times, angles = sequence(peak=40, outward=1, pause=0.5, back=2.5)
    frames = [Frame(t, athlete(elbow=min(value, 135) if t > 2.5 else value))
              for t, value in zip(times, angles)]
    video = Video(times, times[-1], Fraction(30), 960, 960, 0)
    result = report.build(video, frames, recipe("curl"), "synthetic", "b"*64, 1)
    extension = checks(result)["extension"]
    assert extension["value"] == pytest.approx(135, abs=2)
    assert extension["status"] == "outside"
    assert extension["at_s"] > 2.5


@pytest.mark.parametrize("name", ["leg_press", "hack_squat"])
def test_machines(name):
    result, _ = example(name)
    assert result["reps"][0]["checks"] == []
    assert "machine" in result["quality"]["warnings"]
    interrupted, _ = example(name, dropouts=[(2, 2.1)])
    assert interrupted["reps"] == []


def test_geometry_and_filter():
    assert angle((1, 0), (0, 0), (0, 3)) == pytest.approx(90)
    assert angle((0, 0), (0, 0), (0, 1)) is None
    assert camera(Frame(0)) == "unknown"
    f = OneEuro()
    assert f.update(3, 0.1) == 3
    assert 3 < f.update(4, 0.1) < 4
    assert f.update(9, 0.8) == 9


def test_anatomical_side_and_uncertain_view():
    points = athlete()
    points[11].visibility = 0.1
    assert camera(Frame(0, points)) == "unknown"
    points[23].z, points[24].z = 65, -65
    assert camera(Frame(0, points)) == "side"
    result, _ = example(missing=(25,))
    assert result["exercise"]["side"] == "right"
    assert checks(result)["depth"]["status"] == "ok"


@pytest.mark.parametrize("working,label", [(0, "left"), (1, "right")])
def test_a_one_arm_raise_follows_the_arm_that_moves(working, label):
    from math import cos, radians, sin

    times, angles = sequence(start=12, peak=92, outward=1, pause=0.4, back=2.2)
    people = []
    for value in angles:
        actor = athlete(front=True)
        for side in (0, 1):
            raised = radians(value if side == working else 14)
            shoulder, sign = actor[11 + side], 1 - 2 * side
            for index, reach in ((13, 100), (15, 200)):
                actor[index + side].x = shoulder.x + sign * reach * sin(raised)
                actor[index + side].y = shoulder.y + reach * cos(raised)
        for i in (11, 13, 15, 23):                         # the resting arm is seen better
            actor[i + working].visibility = 0.8
        people.append([actor])
    video = Video(times, times[-1], Fraction(30), 960, 960, 0)
    result = report.build(video, track(times, people), recipe("lateral_raise"), "synthetic", "c" * 64, 1)
    assert result["exercise"]["view"] == "front" and result["exercise"]["side"] == label
    rep, = result["reps"]
    assert rep["phases_s"]["lift"] == pytest.approx(1, abs=0.15)
    assert rep["phases_s"]["lower"] == pytest.approx(2.2, abs=0.15)
    assert rep["rom"]["max_deg"] > 85


def test_a_cable_that_pulls_the_arm_across_the_body_is_one_rep():
    from math import cos, radians, sin

    times, angles = sequence(start=-45, peak=105, outward=1, pause=0.3, back=1.8, rest=0.5, count=3)
    people = []
    for value in angles:
        actor = athlete(front=True)
        for index, reach in ((13, 100), (15, 200)):
            actor[index].x = actor[11].x + reach * sin(radians(value))
            actor[index].y = actor[11].y + reach * cos(radians(value))
        for i in (0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):    # lean away from the cable
            actor[i].x -= 70
        people.append([actor])
    video = Video(times, times[-1], Fraction(30), 960, 960, 0)
    result = report.build(video, track(times, people), recipe("lateral_raise"), "synthetic", "d" * 64, 1)
    assert len(result["reps"]) == 3
    for rep in result["reps"]:
        assert rep["phases_s"]["lower"] == pytest.approx(1.8, abs=0.2)
        assert rep["rom"]["min_deg"] < -30 and rep["rom"]["max_deg"] > 80
        assert {c["id"]: c["reason"] for c in rep["checks"]}["shoulder_low"] == "leaning"
