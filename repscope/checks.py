"""Measure rule inputs and retain timestamps, provenance and missing evidence."""

from bisect import bisect_left
from math import dist
from statistics import median

from .geometry import SIDES, joint, lean, sideways
from .plate import covers
from .tempo import detect

# How far from the lowest point of the bar a joint may still speak for the bottom.
BOTTOM_S = 0.25


def _sample(metric, frame, d, first):
    p, base = frame.points, first.points
    if metric in ("signal_min", "signal_max", "extension_at_bottom"):
        return frame.signal
    if metric == "trunk_at_min":
        value = lean(frame, d)
        return abs(value) if value is not None else None
    if metric == "knee_at_min":
        return joint(frame, (23+d, 25+d, 27+d))
    if metric == "trunk_span":
        return lean(frame, d)
    if metric == "body_bend":
        value = joint(frame, (11+d, 23+d, 27+d))
        return 180 - value if value is not None else None
    if metric == "knee_spacing" and frame.visible(25, 26, 27, 28):
        stance = abs(p[27].x - p[28].x)
        if stance > 2:
            return abs(p[25].x - p[26].x) / stance
    if metric == "elbow_offset" and frame.visible(11+d, 13+d) and first.visible(11+d, 13+d):
        length = dist(base[13+d].xy, base[11+d].xy)
        if length > 2:
            relative = (p[13+d].x - p[11+d].x, p[13+d].y - p[11+d].y)
            initial = (base[13+d].x - base[11+d].x, base[13+d].y - base[11+d].y)
            return 100 * dist(relative, initial) / length
    if metric == "ear_gap" and frame.visible(7+d, 11+d) and first.visible(7+d, 11+d):
        initial = base[11+d].y - base[7+d].y
        if initial > 2:
            return 100 * (p[11+d].y - p[7+d].y) / initial
    return None


def _measure(metric, frames, cycle, offset):
    if metric == "lower_s":
        i = cycle.order.index("lower")
        a, b = cycle.bounds[i:i+2]
        return cycle.durations()["lower"], (a + b) / 2
    if frames[0].clock is not None:
        # Timed by the bar: joints only count where they are really in view.
        frames = bottom(frames)
        if len(frames) < 3:
            return None, None
        middle = sorted(frames, key=lambda f: f.signal)[len(frames) // 2]
        if metric == "signal_min":
            return middle.signal, middle.t
        frames = [middle]
    selected = frames
    if metric in ("trunk_at_min", "knee_at_min"):
        selected = [min(frames, key=lambda f: f.signal)]
    elif metric == "extension_at_bottom":
        # A straight starting arm must not mask a short return.
        selected = [f for f in frames if f.phase in ("lower", "bottom")]
    elif metric == "knee_spacing":
        selected = [f for f in frames if f.phase in ("lower", "bottom")]
    readings = []
    for frame in selected:
        value = _sample(metric, frame, offset, frames[0])
        if value is None:
            return None, None
        readings.append((value, frame.t))
    if not readings:
        return None, None
    if metric == "trunk_span":
        lo, hi = min(readings), max(readings)
        return hi[0] - lo[0], max(lo[1], hi[1])
    if metric in ("signal_min", "ear_gap", "knee_spacing"):
        return min(readings)
    return max(readings, key=lambda pair: pair[0])


def bottom(frames):
    """Frames around the lowest bar position with a trustworthy working joint."""
    lowest = min(frames, key=lambda f: f.clock)
    return [f for f in frames if abs(f.t - lowest.t) <= BOTTOM_S and f.signal is not None]


def limit_text(bounds):
    low, high = bounds
    if low is None:
        return f"<= {high}"
    if high is None:
        return f">= {low}"
    return f"{low:.1f}-{high:.1f}"


def evaluate(rule, frames, cycle, view, side):
    low, high = rule["limit"]
    result = {k: rule[k] for k in ("id", "metric", "unit", "source", "kind", "margin", "margin_source")}
    result.update(value=None, at_s=None, status="not_measured", reason=None, limit=limit_text(rule["limit"]))
    if rule["view"] not in ("any", view):
        result["reason"] = "requires_" + rule["view"]
        return result
    timed_by_bar = bool(frames) and frames[0].clock is not None
    if not frames or side not in SIDES or (not timed_by_bar and any(f.signal is None for f in frames)):
        result["reason"] = "signal_missing"
        return result
    if timed_by_bar and rule["metric"].startswith("trunk") and any(
            covers(f.plate, f.points[11 + SIDES.index(side)]) for f in bottom(frames)):
        result["reason"] = "covered_by_plate"
        return result
    if rule["metric"] == "ear_gap" and view == "front":
        # Leaning away from a cable moves the head and the shoulder by itself.
        tilt = [x for x in map(sideways, frames) if x is not None]
        if tilt and median(tilt) > 10:
            result["reason"] = "leaning"
            return result
    value, t = _measure(rule["metric"], frames, cycle, SIDES.index(side))
    if value is None:
        result["reason"] = "landmarks_unreliable"
        return result
    value = round(value, 3 if rule["unit"] == "ratio" else 1)
    deviation = max(0, low - value if low is not None else 0,
                    value - high if high is not None else 0)
    status = "ok" if not deviation else ("close" if deviation <= rule["margin"] + 1e-8 else "outside")
    result.update(value=value, at_s=round(t, 1), status=status)
    return result


def repetitions(frames, config, view, side, end_s):
    times = [f.t for f in frames]
    by_bar = any(f.clock is not None for f in frames)
    cycles = detect(times, [f.clock if by_bar else f.signal for f in frames], config, end_s)
    reps = []
    for cycle in cycles:
        start, _, _, finish, end = cycle.bounds
        block = frames[bisect_left(times, start):bisect_left(times, end)]
        active = [f for f in block if f.t <= finish]
        # Include the observed endpoint nearest the fitted return time.
        if active and len(active) < len(block):
            after = block[len(active)]
            if after.t - finish < finish - active[-1].t:
                active.append(after)
        if config.get("machine") and any(f.signal is None for f in block):
            continue
        valid = [f for f in active if f.signal is not None]
        if len(valid) < 3 and not by_bar:
            continue
        n = len(reps) + 1
        for f in block:
            if by_bar or f.signal is not None:
                f.rep, f.phase = n, cycle.phase(f.t)
        angles = [f.signal for f in valid]
        low = high = None
        if by_bar:
            deep = sorted(f.signal for f in bottom(active))
            low = deep[len(deep) // 2] if len(deep) >= 3 else None
            high = max(angles, default=None)
        else:
            low, high = min(angles), max(angles)
        checks = [evaluate(r, active, cycle, view, side) for r in config["checks"]]
        # The clip opens while the bar is already moving: the first phase is only a part.
        cut = by_bar and start - times[0] < 0.15 and block[0].clock < 0.96 * 180
        for check in checks if cut else []:
            if check["metric"] == cycle.order[0] + "_s":
                check.update(value=None, at_s=None, status="not_measured", reason="cut_off")
        reps.append({
            "n": n, "start_s": round(start, 1), "end_s": round(end, 1),
            "order": list(cycle.order), "phases_s": cycle.durations(),
            "rom": {"signal": config["signal"], "min_deg": None if low is None else round(low, 1),
                    "max_deg": None if high is None else round(high, 1)},
            "checks": checks,
        })
        if cut:
            reps[-1]["cut"] = cycle.order[0]
        if by_bar:
            i = cycle.order.index("lift")
            seconds = cycle.bounds[i + 1] - cycle.bounds[i]
            travel = max(f.bar_cm for f in active) - min(f.bar_cm for f in active)
            reps[-1]["bar"] = {"travel_cm": round(travel), "lift_m_s": round(travel / 100 / seconds, 2)}
    return reps
