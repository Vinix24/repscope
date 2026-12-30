"""Offline hysteresis and phase timing adapted from formcoach (see NOTICE)."""

from dataclasses import dataclass
from math import acos, pi
from statistics import median

MAX_GAP_S = 0.20


@dataclass(frozen=True)
class Cycle:
    order: tuple[str, ...]
    bounds: tuple[float, ...]

    def durations(self) -> dict[str, float]:
        return {key: round(self.bounds[i + 1] - self.bounds[i], 1)
                for i, key in enumerate(self.order)}

    def phase(self, t: float) -> str:
        for key, end in zip(self.order, self.bounds[1:]):
            if t < end:
                return key
        return self.order[-1]


def _cycles(values, gate, excursion):
    """Signed angles increase on the first action, irrespective of phase names."""
    state = "unarmed"
    low = peak = back = 0
    for i, x in enumerate(values):
        if state == "unarmed":
            if x <= gate:
                low, state = i, "ready"
        elif state == "ready":
            if x < values[low]:
                low = i
            elif x - values[low] >= excursion:
                peak, state = i, "out"
        elif state == "out":
            if x > values[peak]:
                peak = i
            elif values[peak] - x >= 8:
                state = "return"
        if state == "return":
            if x > values[peak]:
                peak, state = i, "out"
            elif x <= gate and values[peak] - x >= 0.65 * (values[peak] - values[low]):
                back, state = i, "rest"
        elif state == "rest":
            if x < values[back]:
                back = i
            elif x - values[back] >= excursion:
                yield low, peak, back
                low, peak, state = back, i, "out"
    if state == "rest":
        yield low, peak, back


def _edges(times, values, start, end):
    """Fit linear or half-cosine ramps to backdate confirmed transitions."""
    a, b = values[start], values[end]

    def share(i):
        return (values[i] - a) / (b - a)

    half = start + 1
    while half < end and share(half) < 0.5:
        half += 1
    crossings = []
    for fraction in (0.06, 0.20, 0.80, 0.94):
        # Search from the middle of the ramp outwards. Sway while standing or
        # holding must not start the movement early or end it late.
        i = half
        if fraction < 0.5:
            while i > start + 1 and share(i - 1) >= fraction:
                i -= 1
        else:
            while i < end and share(i) < fraction:
                i += 1
        weight = (a + fraction * (b - a) - values[i - 1]) / (values[i] - values[i - 1])
        crossings.append(times[i - 1] + weight * (times[i] - times[i - 1]))
    first, inner, outer, last = crossings
    span = last - first
    eased = outer - inner < 0.63 * span
    fraction = acos(1 - 2 * 0.06) / pi if eased else 0.06
    pad = span * fraction / (1 - 2 * fraction)
    return max(times[start], first - pad), min(times[end], last + pad)


def _segment(samples, config, end_s):
    if len(samples) < 4:
        return []
    motion = config["motion"]
    sign = motion["direction"]
    times, angles = zip(*samples)
    values = [sign * (median(angles[i - 1:i + 2]) if 0 < i < len(angles) - 1 else a)
              for i, a in enumerate(angles)]
    turns = []
    for start, peak, end in _cycles(values, sign * motion["rest_deg"], motion["min_rom_deg"]):
        a, b = _edges(times, values, start, peak)
        c, d = _edges(times, values, peak, end)
        if d - a < 0.55 or min(b - a, d - c) < 0.12:
            continue
        if c - b < 0.09:
            b = c = (b + c) / 2
        turns.append((a, b, c, d))
    return [Cycle(tuple(config["order"]), (*turn, turns[i + 1][0] if i + 1 < len(turns) else end_s))
            for i, turn in enumerate(turns)]


def detect(times: list[float], angles: list[float | None], config: dict, end_s: float) -> list[Cycle]:
    """Freeze across brief loss. Longer gaps require a fresh starting posture."""
    result = []
    segment = []
    previous = -1.0
    for t, angle in zip(times, angles, strict=True):
        if t <= previous or t > end_s:
            raise ValueError("Frame times must be increasing and within the clip")
        previous = t
        if angle is None:
            continue
        if segment and t - segment[-1][0] > MAX_GAP_S + 1e-8:
            result.extend(_segment(segment, config, segment[-1][0]))
            segment = []
        segment.append((t, angle))
    if segment:
        stop = end_s if angles[-1] is not None else segment[-1][0]
        result.extend(_segment(segment, config, stop))
    return result
