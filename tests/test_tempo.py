import pytest

from repscope.catalog import exercises, recipe
from repscope.tempo import detect
from .synthetic import sequence


def cycles(name="squat", **kwargs):
    times, values = sequence(**kwargs)
    return detect(times, values, recipe(name), times[-1])


@pytest.mark.parametrize("eased", [True, False])
@pytest.mark.parametrize("fps,varying", [(24, False), (30, True), (60, False)])
def test_squat_timing(eased, fps, varying):
    rep, = cycles(eased=eased, fps=fps, varying=varying)
    assert rep.order == ("lower", "bottom", "lift", "top")
    assert rep.durations() == pytest.approx(
        {"lower": 3, "bottom": 1, "lift": 1, "top": 1}, abs=0.15)


def test_lift_first_and_consecutive_reps():
    reps = cycles("curl", count=3, peak=40, outward=1, pause=0.4, back=2.5, rest=0.7)
    assert len(reps) == 3
    for rep in reps:
        assert rep.order == ("lift", "top", "lower", "bottom")
        assert rep.durations() == pytest.approx(
            {"lift": 1, "top": 0.4, "lower": 2.5, "bottom": 0.7}, abs=0.15)
    assert reps[0].bounds[-1] == reps[1].bounds[0]


def test_noise_and_gaps():
    assert not cycles(peak=170, jitter=2)
    assert len(cycles(jitter=2, count=3, dropouts=[(2.2, 2.3)])) == 3
    remaining = cycles(count=2, dropouts=[(2, 4.5)])
    assert len(remaining) == 1
    assert remaining[0].bounds[0] == pytest.approx(7, abs=0.15)


def test_incomplete_rep_and_unordered_timestamps():
    times, angles = sequence()
    assert not detect(times[:140], angles[:140], recipe("squat"), times[139])
    with pytest.raises(ValueError):
        detect([0, 0], [175, 170], recipe("squat"), 1)


@pytest.mark.parametrize("name", exercises())
def test_all_recipes(name):
    config = recipe(name)
    assert name == config["id"]
    if config["motion"]["direction"] > 0:
        reps = cycles(name, start=15, peak=165)
    else:
        reps = cycles(name)
    assert len(reps) == 1
    assert config["order"][0] == ("lift" if name in {
        "dumbbell_curl", "lateral_raise", "dumbbell_shoulder_press",
        "one_arm_dumbbell_row", "pull_up", "chest_press"} else "lower")
    for rule in config["checks"]:
        assert rule["source"] and rule["kind"] == "rule_of_thumb"
        assert rule["margin_source"] and rule["unit"] and rule["metric"]
        assert len(rule["limit"]) == 2
