"""Contract checks work offline even without the optional jsonschema extra."""

import gzip
import json
import re
from contextlib import nullcontext
from pathlib import Path

import pytest

import repscope
from repscope import media, plate, pose, report
from repscope.catalog import recipe
from .synthetic import athlete, sequence
from .test_analysis import example

SCHEMA = json.loads((Path(__file__).parents[1] / "schema" / "analyse-1.json").read_text())
TYPES = {"string": (str,), "number": (int, float), "integer": (int,), "array": (list,),
         "null": (type(None),), "object": (dict,)}


def conforms(value, rule=SCHEMA):
    """Cover the vocabulary used here. The optional draft validator runs separately."""
    if "$ref" in rule:
        return conforms(value, SCHEMA["$defs"][rule["$ref"].split("/")[-1]])
    if "anyOf" in rule and not any(conforms(value, branch) for branch in rule["anyOf"]):
        return False
    if "if" in rule:
        branch = "then" if conforms(value, rule["if"]) else "else"
        if not conforms(value, rule[branch]):
            return False
    if "type" in rule:
        kinds = rule["type"] if isinstance(rule["type"], list) else [rule["type"]]
        if not any(type(value) in TYPES[k] for k in kinds):
            return False
    if value != rule.get("const", value) or value not in rule.get("enum", [value]):
        return False
    if isinstance(value, dict):
        return (set(rule.get("required", [])) <= value.keys()
                and len(value) <= rule.get("maxProperties", len(value))
                and all(conforms(value[k], v) for k, v in rule.get("properties", {}).items() if k in value))
    if isinstance(value, list):
        return len(value) >= rule.get("minItems", 0) and all(conforms(v, rule.get("items", {})) for v in value)
    if isinstance(value, str):
        return len(value) >= rule.get("minLength", 0) and bool(re.search(rule.get("pattern", ""), value))
    if type(value) in (float, int):
        return (rule.get("minimum", value) <= value <= rule.get("maximum", value)
                and value > rule.get("exclusiveMinimum", float("-inf")))
    return True


def test_reports_and_language(tmp_path):
    result, frames = example(count=2, outward=1.2)
    assert result["schema"] == SCHEMA["$id"] == "repscope/analyse/1"
    assert result["tool"]["name"] == "repscope"
    assert conforms(result)
    assert conforms(example(missing=(25, 26))[0])
    config = recipe("squat")
    report.write(tmp_path, result, config, frames, "nl")
    assert result == json.loads((tmp_path / "analyse.json").read_text())
    with gzip.open(tmp_path / "frames.json.gz", "rt") as file:
        data = json.load(file)
    assert len(data) == result["video"]["frames"]
    assert all(len(f["points"]) == 33 for f in data)
    assert {f["phase"] for f in data if f["rep"] == 2} == set(config["order"])
    nl = (tmp_path / "summary.md").read_text()
    en = report.markdown(result, config, "en")
    assert "Wat goed gaat" in nl and "Vuistregel" in nl
    assert "What went well" in en and "Rule of thumb" in en
    for group in ("good", "improve"):
        for item in result["summary"][group]:
            for n, t in zip(item["reps"], item["at_s"], strict=True):
                assert f"#{n} ({t:.1f} s)" in nl and f"#{n} ({t:.1f} s)" in en
    result["reps"][0]["checks"][0]["status"] = "not_measured"
    assert not conforms(result)


def test_draft_2020_12():
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    validator.check_schema(SCHEMA)
    for result, _ in (example(), example(front=True), example(missing=(25, 26))):
        validator(SCHEMA).validate(result)


def test_api_is_offline_and_returns_exact_report(tmp_path, monkeypatch):
    from fractions import Fraction
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("network access"))
    times, angles = sequence()
    video = media.Video(times, times[-1], Fraction(30), 960, 960, 0)
    monkeypatch.setattr(media, "probe", lambda *a: video)
    monkeypatch.setattr(media, "decode", lambda *a: nullcontext([]))
    monkeypatch.setattr(pose, "candidates", lambda *a: ([athlete(value)] for value in angles))
    monkeypatch.setattr(plate, "follow", lambda images, frames: ([None] * len(frames), [0.0] * len(frames)))
    source = tmp_path / "clip.MOV"
    model = tmp_path / "fixture.task"
    source.touch()
    model.write_bytes(b"fixture")
    out = tmp_path / "analysis"
    result = repscope.analyse(source, exercise="squat", model=model, no_video=True,
                               out=out, height_cm=175, lang="en")
    assert result == json.loads((out / "analyse.json").read_text())
    assert result["scale"]["height_cm"] == 175
    assert conforms(result)
    assert not (out / "analyse.mp4").exists()
    with pytest.raises(FileNotFoundError):
        repscope.analyse(source, exercise="squat", model=tmp_path / "missing.task")
