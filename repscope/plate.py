"""Follow the near plate of a barbell, which stays visible when it hides the athlete.

In a profile of a loaded squat the plate covers the shoulder and, at the
bottom, part of the trunk. Pose points then turn into guesses. The plate itself
is a large, rigid circle, so its height is the better clock. A full-size plate
is 45 cm across, which also gives a scale at the depth where the bar moves.
"""

from math import dist
from statistics import median

from .geometry import VISIBILITY

PLATE_CM = 45.0
# Plate radius over ankle-to-shoulder distance. A head is about half the lower
# limit, and the near plate looks larger because it is closer to the camera.
RADIUS = (0.13, 0.27)
MIN_FOUND = 0.8
MAX_GAP_S = 0.35
# Edges and blur are judged at one size, so a sharper clip gives the same answer.
WORKING_SIZE = 848


def _upright(frame):
    """Shoulder centre and ankle-to-shoulder size of a standing athlete, or None."""
    p = frame.points
    if not p or not any(p[i].visibility >= VISIBILITY for i in (27, 28)):
        return None
    x, y = (p[11].x + p[12].x) / 2, (p[11].y + p[12].y) / 2
    feet = max(p[i].y for i in (27, 28) if p[i].visibility >= VISIBILITY)
    hips = (p[23].y + p[24].y) / 2
    size = feet - y
    return (x, y, size) if size > 40 and 0.35 * size < feet - hips else None


def _support(lab, circle):
    """Share of the rim with one plate colour inside and another outside, and how strongly.

    Works in colour, because a blue plate and a grey ceiling can be equally
    bright. A circle drawn through a busy background has many colours inside.
    The body may cover a part of the rim.
    """
    import numpy as np

    x, y, r = circle
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    h, w = lab.shape[:2]

    def ring(radius):
        px, py = x + radius * np.cos(angles), y + radius * np.sin(angles)
        inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        return lab[np.clip(py, 0, h - 1).astype(int), np.clip(px, 0, w - 1).astype(int)], inside

    (inner, a), (outer, b) = ring(0.93 * r), ring(1.07 * r)
    if not a.any():
        return 0.0, 0.0
    colour = np.median(inner[a], axis=0)
    same = a & (np.linalg.norm(inner - colour, axis=1) < 22)
    change = np.linalg.norm(outer - colour, axis=1) * (same & b)
    return float((change > 18).mean()), float(np.minimum(change, 50).mean())


def _refine(lab, circle):
    """Move and size the circle in small steps while its rim gets clearer."""
    best, score = circle, _support(lab, circle)[1]
    for step in (0.06, 0.03, 0.015):
        better = True
        while better:
            better = False
            x, y, r = best
            for c in ((x + step * r, y, r), (x - step * r, y, r), (x, y + step * r, r), (x, y - step * r, r),
                      (x, y, r * (1 + step)), (x, y, r * (1 - step))):
                value = _support(lab, c)[1]
                if value > score + 0.05 and abs(c[2] / circle[2] - 1) <= 0.08:
                    best, score, better = c, value, True
    return best


def _circles(lab, box, low, high):
    """Circles of a plausible size in a part of the frame, the clearest rim first."""
    import cv2

    h, w = lab.shape[:2]
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(box[2])), min(h, int(box[3]))
    if x1 - x0 < 2 * low or y1 - y0 < 2 * low:
        return []
    circles = []
    for channel in range(3):
        part = lab[y0:y1, x0:x1, channel]
        part = cv2.normalize(part, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
        found = cv2.HoughCircles(part, cv2.HOUGH_GRADIENT, 1.2, max(8, low / 2),
                                 param1=110, param2=22, minRadius=int(low), maxRadius=int(high) + 1)
        if found is not None:
            circles += [(float(x) + x0, float(y) + y0, float(r)) for x, y, r in found[0][:6]]
    ranked = sorted(((_support(lab, c), c) for c in circles), reverse=True)
    return [c for (share, _), c in ranked if share >= 0.4]


def _moved(before, now):
    """Vertical shift of the background between two frames of a handheld clip."""
    import cv2

    corners = cv2.goodFeaturesToTrack(before, 250, 0.01, 12)
    if corners is None or len(corners) < 20:
        return 0.0
    found, status, _ = cv2.calcOpticalFlowPyrLK(before, now, corners, None)
    shifts = [float(b[0][1] - a[0][1]) for a, b, ok in zip(corners, found, status) if ok[0]]
    return median(shifts) if len(shifts) >= 20 else 0.0


def follow(rgb_frames, frames):
    """Per frame the plate as (x, y, radius) in pixels, or None, and the camera shift."""
    import cv2

    result, camera, last, missed, before = [], [], None, 0, None
    for rgb, frame in zip(rgb_frames, frames, strict=True):
        shrink = min(1.0, WORKING_SIZE / max(rgb.shape[:2]))
        if shrink < 1:
            rgb = cv2.resize(rgb, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        smooth = cv2.medianBlur(rgb, 5)
        gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
        lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype("float32")
        camera.append(camera[-1] + _moved(before, gray) / shrink if camera else 0.0)
        before = gray
        body = None if last else _upright(frame)
        if last is None and body is None:
            result.append(None)
            continue
        if last is None:
            x, y, size = (v * shrink for v in body)
            low, high = (k * size for k in RADIUS)
            near = [c for c in _circles(lab, (x - 0.5 * size, y - 0.55 * size, x + 0.5 * size, y + 0.45 * size),
                                        low, high) if dist(c[:2], (x, y)) < 0.4 * size and c[1] < y + 0.15 * size]
        else:
            x, y, r = last
            reach = r * min(1.0, 0.35 + 0.1 * missed)
            near = [c for c in _circles(lab, (x - r - reach, y - r - reach, x + r + reach, y + r + reach),
                                        0.88 * r, 1.12 * r) if dist(c[:2], (x, y)) <= reach]
        plate = _refine(lab, near[0]) if near else None
        missed = 0 if plate else missed + 1
        last = plate or (last if missed <= 15 else None)
        result.append(plate and tuple(v / shrink for v in plate))
    return result, camera


def _smooth(values, half, pick):
    out = []
    for i in range(len(values)):
        window = [v for v in values[max(0, i - half):i + half + 1] if v is not None]
        out.append(pick(window) if window else None)
    return out


def _bridge(times, values):
    """Straight lines over short gaps, such as motion blur. None if one is too long."""
    known = [i for i, v in enumerate(values) if v is not None]
    if not known or times[known[0]] - times[0] > MAX_GAP_S or times[-1] - times[known[-1]] > MAX_GAP_S:
        return None
    out = list(values)
    out[:known[0]] = [values[known[0]]] * known[0]
    out[known[-1] + 1:] = [values[known[-1]]] * (len(values) - known[-1] - 1)
    for a, b in zip(known, known[1:]):
        if times[b] - times[a] > MAX_GAP_S:
            return None
        for i in range(a + 1, b):
            out[i] = values[a] + (values[b] - values[a]) * (times[i] - times[a]) / (times[b] - times[a])
    return out


def _scale(times, radii, half):
    """Plate radius as a slow curve. It only changes when the camera moves closer.

    The radius of a single frame is off by a few percent. Used directly, that
    would move the whole bar up and down by centimetres.
    """
    import numpy as np

    steady = _smooth(radii, half, median)
    known = [(t, r) for t, r in zip(times, steady) if r is not None]
    t, r = zip(*known)
    return [float(v) for v in np.polyval(np.polyfit(t, r, 2), times)]


def heights(frames, plates, camera):
    """Bar height above the feet in cm per frame, or None when the plate is unreliable.

    The background takes out the movement of a handheld phone from frame to
    frame. The feet, which stand still, correct what that adds up to over time.
    """
    if not frames or sum(p is not None for p in plates) < MIN_FOUND * len(frames):
        return None
    rate = (len(frames) - 1) / max(1e-6, frames[-1].t - frames[0].t)
    feet = []
    for f in frames:
        seen = [f.points[i].y for i in (27, 28, 29, 30) if f.points and f.points[i].visibility >= VISIBILITY]
        feet.append(max(seen) - camera[len(feet)] if seen else None)
    feet = _smooth(feet, round(2 * rate), median)
    radius = _scale([f.t for f in frames], [p and p[2] for p in plates], round(rate))
    centre = _bridge([f.t for f in frames], [p and p[1] - c for p, c in zip(plates, camera)])
    if centre is None:
        return None
    centre = _smooth(_smooth(centre, 2, median), 2, lambda w: sum(w) / len(w))
    if None in feet or min(radius) <= 0:
        return None
    return [(f - y) * PLATE_CM / 2 / r for f, y, r in zip(feet, centre, radius)]


def clock(frames, plates, camera, direction):
    """Attach the bar to the frames. True if it is reliable enough to time the reps.

    The height is scaled like a joint angle: 180 is standing, so the same
    hysteresis applies. Anything above it, such as racking the bar, is ignored.
    """
    values = heights(frames, plates, camera) if direction < 0 else None
    if values is None:
        return False
    standing = sorted(values)[int(0.8 * (len(values) - 1))]
    if standing <= 0 or max(values) - min(values) < 0.2 * standing:
        return False
    size = median(p[2] for p in plates if p) * 2
    half = round(1.5 * (len(frames) - 1) / max(1e-6, frames[-1].t - frames[0].t))
    ankles = {i: _smooth([f.points[i].xy if f.points and f.points[i].visibility >= VISIBILITY else None
                          for f in frames], half, lambda w: (median(x for x, _ in w), median(y for _, y in w)))
              for i in (27, 28)}
    for n, (frame, plate, value) in enumerate(zip(frames, plates, values)):
        frame.plate = plate
        frame.bar_cm = value
        frame.clock = 180 * min(1.0, value / standing)
        # The feet carry the load and stay put. An ankle that jumps is a wrong guess.
        for i in (27, 28):
            if frame.points and ankles[i][n] and dist(frame.points[i].xy, ankles[i][n]) > 0.17 * size:
                frame.points[i].visibility = 0.0
    return True


def covers(plate, point):
    """A pose point behind the plate is an estimate, whatever its visibility says."""
    return plate is not None and dist(plate[:2], point.xy) <= 1.05 * plate[2]


def hide_covered(frames):
    """Leave out the guesses behind the plate, so nothing shows an angle nobody saw."""
    for frame in frames:
        for d, side in enumerate(("left", "right")):
            if frame.points and covers(frame.plate, frame.points[11 + d]):
                for name in ("trunk", "shoulder", "hip", "elbow"):
                    frame.angles[f"{side}_{name}_angle"] = None
                frame.points[11 + d].visibility = 0.0
