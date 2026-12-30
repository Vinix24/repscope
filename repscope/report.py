"""Contract assembly and deterministic output from the same measurements."""

import gzip
import json
from statistics import median

from .checks import repetitions
from .geometry import measure, scale
from .language import tip, tr
from .plate import PLATE_CM, clock, hide_covered

VERSION = "0.1.0"


def summary(reps):
    medians = {}
    if reps:
        for key in reps[0]["order"]:
            whole = [r["phases_s"][key] for r in reps if r.get("cut") != key]
            medians[key] = round(median(whole or [r["phases_s"][key] for r in reps]), 1)
    groups = {"good": {}, "improve": {}}
    for rep in reps:
        for check in rep["checks"]:
            if check["status"] == "not_measured":
                continue
            category = "good" if check["status"] == "ok" else "improve"
            item = groups[category].setdefault(check["id"], {
                "check": check["id"], "reps": [], "at_s": [], "values": [],
                "aim": check["limit"], "unit": check["unit"],
            })
            item["reps"].append(rep["n"])
            item["at_s"].append(check["at_s"])
            item["values"].append(check["value"])
            item["value"] = round(median(item["values"]), 3)
    return {"reps": len(reps), "phases_median_s": medians,
            **{name: list(entries.values()) for name, entries in groups.items()}}


def build(video, frames, config, model, digest, people_max, height_cm=None, side=None, bar=None):
    plates, camera = bar or ([], [])
    by_bar = clock(frames, plates, camera, config["motion"]["direction"])
    view, side = measure(frames, config, side)
    if by_bar:
        hide_covered(frames)
    calibration = scale(frames, height_cm)
    reps = repetitions(frames, config, view, side, video.duration)
    tracked = sum(bool(f.points) for f in frames)
    warnings = []
    if people_max > 1:
        warnings.append("multiple_people")
    if tracked < len(frames):
        warnings.append("tracking_lost")
    if view == "unknown":
        warnings.append("uncertain_view")
    elif view not in config["views"]:
        warnings.append("unsupported_view")
    elif not any(f.signal is not None for f in frames):
        warnings.append("signal_missing")
    if height_cm is not None:
        warnings.append("scale_approximate" if calibration else "scale_unavailable")
    if config.get("machine"):
        warnings.append("machine")
    if not reps:
        warnings.append("no_reps")
    return {
        "schema": "repscope/analyse/1",
        "tool": {"name": "repscope", "version": VERSION, "model": model, "model_sha256": digest},
        "video": video.info(),
        "exercise": {"id": config["id"], "view": view, "side": side, "view_detected": view,
                     "signal_space": "world" if view == "front" and config["id"] == "squat" else "image",
                     "timing": "plate" if by_bar else "pose"},
        "scale": calibration,
        "bar": {"plate_cm": PLATE_CM, "found_ratio": round(sum(p is not None for p in plates) / len(frames), 5)}
               if by_bar else None,
        "quality": {"tracked_ratio": round(tracked / len(frames), 5), "people_max": people_max,
                    "warnings": warnings},
        "reps": reps, "summary": summary(reps),
    }


def markdown(report, config, lang):
    def label(key):
        return tr(key, lang)

    output = [f"# {config['name'][lang]}", "", label("limits"), ""]
    for warning in report["quality"]["warnings"]:
        output.append("- " + label(warning))
    output.extend(["", f"## {label('reps')} ({len(report['reps'])})", ""])
    for rep in report["reps"]:
        rom = rep["rom"]
        times = " · ".join(f"{label(p)} {rep['phases_s'][p]:.1f} s" for p in rep["order"])
        span = "–".join("?" if rom[k] is None else f"{rom[k]:.1f}°" for k in ("min_deg", "max_deg"))
        if "bar" in rep:
            times += f" · {label('bar')} {rep['bar']['travel_cm']} cm, {rep['bar']['lift_m_s']:.2f} m/s"
        output.append(f"- **#{rep['n']}** ({rep['start_s']:.1f}–{rep['end_s']:.1f} s) · {times}"
                      f" · {label(rom['signal'])} {span}")
    for group, statuses in (("good", ("ok",)), ("improve", ("close", "outside")),
                            ("not_measured", ("not_measured",))):
        output.extend(["", "## " + label(group), ""])
        lines = []
        for rep in report["reps"]:
            for c in rep["checks"]:
                if c["status"] not in statuses:
                    continue
                t = c["at_s"]
                if t is None:
                    when = f"{rep['start_s']:.1f}–{rep['end_s']:.1f} s"
                    evidence = ""
                else:
                    when = f"{t:.1f} s"
                    unit = label(c["unit"])
                    evidence = (f" · {c['value']} {unit} · {label('aim')} {c['limit']} {unit}"
                                f" · {label(c['status'])}")
                advice = "" if group == "good" else " · " + tip(c, lang)
                lines.append(f"- **{label(c['id'])}** · #{rep['n']} ({when}){evidence}{advice}")
        output.extend(lines or [label("empty")])
    return "\n".join(output) + "\n"


def frame_data(frame):
    points = [{"x": round(p.x, 3), "y": round(p.y, 3), "visibility": round(p.visibility, 4)}
              for p in frame.points]
    return {
        "time_s": round(frame.t, 6), "view": frame.view,
        "points": points or [{"x": None, "y": None, "visibility": 0.0} for _ in range(33)],
        "angles": {k: round(v, 2) if v is not None else None for k, v in frame.angles.items()},
        "signal_deg": round(frame.signal, 2) if frame.signal is not None else None,
        "rep": frame.rep, "phase": frame.phase,
        **({"plate": [round(v, 1) for v in frame.plate], "bar_cm": round(frame.bar_cm, 1)}
           if frame.plate and frame.bar_cm is not None else {}),
    }


def write(directory, report, config, frames, lang):
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (directory / "analyse.json").write_text(text + "\n", encoding="utf-8")
    (directory / "summary.md").write_text(markdown(report, config, lang), encoding="utf-8")
    with gzip.open(directory / "frames.json.gz", "wt", encoding="utf-8") as file:
        file.write("[")
        for i, frame in enumerate(frames):
            if i:
                file.write(",")
            json.dump(frame_data(frame), file, separators=(",", ":"), allow_nan=False)
        file.write("]\n")
