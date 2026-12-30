"""Image-space geometry in upright square pixels and landmark visibility."""

from dataclasses import dataclass, field
from math import acos, atan2, degrees, dist, pi
from statistics import median

VISIBILITY = 0.6
SIDES = ("left", "right")
JOINTS = {
    "knee_angle": (23, 25, 27), "hip_angle": (11, 23, 25),
    "ankle_angle": (25, 27, 31), "elbow_angle": (11, 13, 15),
    "shoulder_angle": (23, 11, 13),
}


@dataclass(slots=True)
class Point:
    x: float
    y: float
    visibility: float
    z: float = 0.0
    world: tuple[float, float, float] | None = None

    @property
    def xy(self):
        return self.x, self.y


@dataclass(slots=True)
class Frame:
    t: float
    points: list[Point] = field(default_factory=list)
    angles: dict = field(default_factory=dict)
    view: str = "unknown"
    signal: float | None = None
    clock: float | None = None
    bar_cm: float | None = None
    plate: tuple[float, float, float] | None = None
    rep: int | None = None
    phase: str | None = None

    def visible(self, *indices):
        return bool(self.points) and all(self.points[i].visibility >= VISIBILITY for i in indices)


class OneEuro:
    """Adapted from formcoach math/oneEuro.ts (MIT, see NOTICE)."""

    def __init__(self, beta=0.02):
        self.value = None
        self.speed = 0.0
        self.beta = beta

    def update(self, x, dt):
        def alpha(cutoff):
            r = 2 * pi * cutoff * dt
            return r / (1 + r)

        if self.value is None or dt > 0.20:
            self.value, self.speed = x, 0.0
        elif dt > 0:
            self.speed += alpha(1) * ((x - self.value) / dt - self.speed)
            self.value += alpha(1.5 + self.beta * abs(self.speed)) * (x - self.value)
        return self.value


def angle(a, b, c):
    ab, bc = dist(a, b), dist(b, c)
    if min(ab, bc) < 1e-6:
        return None
    cosine = (ab**2 + bc**2 - dist(a, c)**2) / (2 * ab * bc)
    return degrees(acos(max(-1, min(1, cosine))))


def joint(frame, indices, world=False):
    if not frame.visible(*indices):
        return None
    coords = [frame.points[i].world if world else frame.points[i].xy for i in indices]
    return None if None in coords else angle(*coords)


def across(frame, offset):
    """True when the elbow is in front of the body, past the line from shoulder to hip.

    A cable pulls the arm there at the bottom of a raise. Without a direction,
    that stretch would look like a second, smaller raise.
    """
    s, e, h = (frame.points[i + offset] for i in (11, 13, 23))
    turn = (h.x - s.x) * (e.y - s.y) - (h.y - s.y) * (e.x - s.x)
    return turn > 0 if offset == 0 else turn < 0


def sideways(frame):
    """Tilt of the trunk from vertical in a front view, in degrees, or None."""
    if not frame.visible(11, 12, 23, 24):
        return None
    p = frame.points
    x = (p[11].x + p[12].x - p[23].x - p[24].x) / 2
    y = (p[23].y + p[24].y - p[11].y - p[12].y) / 2
    return abs(degrees(atan2(x, y)))


def lean(frame, offset):
    if frame.visible(11 + offset, 23 + offset):
        s, h = frame.points[11 + offset], frame.points[23 + offset]
        if dist(s.xy, h.xy) > 1:
            return degrees(atan2(s.x - h.x, h.y - s.y))
    return None


def camera(frame):
    # Shoulder spread relative to torso length (formcoach view.ts).
    p = frame.points
    lengths = [dist(p[i].xy, p[i + 12].xy) for i in (11, 12) if frame.visible(i, i + 12)]
    if not lengths or max(lengths) < 2:
        return "unknown"
    if not frame.visible(11, 12):
        # A far shoulder may be occluded in profile. Only a narrow pair
        # of visible hips and a clear depth difference support this fallback.
        if (frame.visible(23, 24) and dist(p[23].xy, p[24].xy) < 0.18 * max(lengths)
                and abs(p[23].z - p[24].z) > 0.2 * max(lengths)):
            return "side"
        return "unknown"
    ratio = dist(p[11].xy, p[12].xy) / max(lengths)
    if ratio <= 0.25:
        return "side"
    if ratio >= 0.5 and p[11].x > p[12].x:
        return "front"
    return "unknown"


def _turned_away(frames, view):
    """Frames inside a second that mostly shows the other view.

    A plate or an arm can hide a shoulder for a moment, which makes the view of
    that single frame unreliable while the working joints stay clear.
    """
    turned, start, end = [], 0, 0
    for frame in frames:
        while frames[start].t < frame.t - 0.5:
            start += 1
        while end < len(frames) and frames[end].t <= frame.t + 0.5:
            end += 1
        seen = [f.view for f in frames[start:end] if f.view != "unknown"]
        turned.append(sum(s != view for s in seen) > len(seen) / 2)
    return turned


def _plausible(frames, indices):
    """Drop frames in which a limb of the working joint suddenly changes length.

    In profile the limbs move in the image plane. A thigh that shrinks to half
    its length means the model lost the joint behind a plate or a machine.
    """
    a, b, c = indices
    lengths = [(dist(f.points[a].xy, f.points[b].xy), dist(f.points[b].xy, f.points[c].xy))
               if f.visible(a, b, c) else None for f in frames]
    known = [x for x in lengths if x]
    if not known:
        return [False] * len(frames)
    usual = [median(x[k] for x in known) for k in (0, 1)]
    return [bool(x) and all(0.6 * u <= v <= 1.6 * u for v, u in zip(x, usual)) for x in lengths]


def measure(frames: list[Frame], config: dict, side=None):
    """Choose one anatomical side for the clip and keep it through occlusions."""
    filters = [(OneEuro(), OneEuro()) for _ in range(33)]
    last = [-1.0] * 33
    for frame in frames:
        for i, p in enumerate(frame.points):
            if frame.visible(i):
                dt = frame.t - last[i]
                p.x = filters[i][0].update(p.x, dt)
                p.y = filters[i][1].update(p.y, dt)
                last[i] = frame.t
        frame.view = camera(frame)
        for offset, label in enumerate(SIDES):
            for name, ids in JOINTS.items():
                value = joint(frame, tuple(i + offset for i in ids))
                frame.angles[f"{label}_{name}"] = value
            value = lean(frame, offset)
            frame.angles[f"{label}_trunk_angle"] = None if value is None else abs(value)

    counts = {v: sum(f.view == v for f in frames) for v in ("side", "front")}
    view = max(counts, key=counts.get)
    if counts[view] <= sum(bool(f.points) for f in frames) / 2:
        view = "unknown"
    name = config["signal"]

    def quality(label):
        offset = SIDES.index(label)
        ids = [i + offset for i in JOINTS[name]]
        valid = [f for f in frames if f.visible(*ids)]
        if not valid:
            return 0
        score = sum(min(f.points[i].visibility for i in ids) for f in valid)
        if view == "side":
            score *= 1.15 if median(f.points[11 + offset].z - f.points[12 - offset].z
                                   for f in valid) < 0 else 1
        if config["id"] in ("one_arm_dumbbell_row", "lateral_raise", "dumbbell_curl"):
            # These are often done one arm at a time. Follow the arm that moves.
            angles = sorted(f.angles[f"{label}_{name}"] for f in valid
                            if f.angles[f"{label}_{name}"] is not None)
            if angles:
                k = len(angles) // 20
                score *= max(1, angles[-1 - k] - angles[k])
        return score

    side = side or max(SIDES, key=quality)
    if not quality(side):
        return view, "unknown"
    offset = SIDES.index(side)
    # A front projection flattens the squat. Use the model's 3D angle for
    # timing and ROM there, and reserve the depth check for a side view.
    spatial = view == "front" and config["id"] == "squat"
    smooth = OneEuro()
    previous = -1
    limbs = (_plausible(frames, [i + offset for i in JOINTS[name]]) if view == "side"
             else [True] * len(frames))
    for frame, turned, sound in zip(frames, _turned_away(frames, view), limbs):
        if turned or not sound or view not in config["views"]:
            continue
        if spatial:
            value = joint(frame, tuple(i + offset for i in JOINTS[name]), world=True)
            if value is not None:
                frame.signal = smooth.update(value, frame.t - previous)
                previous = frame.t
        else:
            frame.signal = frame.angles[f"{side}_{name}"]
            if config.get("signed") and frame.signal is not None and across(frame, offset):
                frame.signal = -frame.signal
    return view, side


def scale(frames, height_cm):
    """Estimate crown-to-foot height only from visible upright frames."""
    if height_cm is None:
        return None
    samples = []
    for frame in frames:
        for d in (0, 1):
            eye, mouth = 2 + 3*d, 9 + d
            if not frame.visible(eye, mouth, 11+d, 23+d, 25+d, 27+d, 29+d, 31+d):
                continue
            p = frame.points
            knee = joint(frame, (23+d, 25+d, 27+d), world=frame.view == "front")
            trunk = lean(frame, d)
            if knee is None or knee < 160 or trunk is None or abs(trunk) > 15:
                continue
            # The pose model has no crown. Extrapolate from facial landmarks.
            face = p[mouth].y - p[eye].y
            crown = p[eye].y - 1.6 * face
            feet = max(p[29+d].y, p[31+d].y)
            if face > 1 and 0 <= crown < p[11+d].y < p[23+d].y < p[25+d].y < feet:
                samples.append(feet - crown)
    if not samples:
        return None
    return {"height_cm": float(height_cm), "cm_per_px": height_cm / median(samples)}
