"""Python adaptation of formcoach tests/helpers/squatSequence.ts (see NOTICE)."""

from math import cos, pi, radians, sin
from random import Random

from repscope.geometry import Point


def sequence(*, start=175, peak=72, outward=3, pause=1, back=1, rest=1, fps=30,
             count=1, jitter=0, dropouts=(), eased=True, varying=False):
    keys = [(0.0, start), (1.0, start)]
    for _ in range(count):
        for duration, target in ((outward, peak), (pause, peak), (back, start), (rest, start)):
            keys.append((keys[-1][0] + duration, target))
    random = Random(7)
    times, angles = [], []
    for i in range(round(keys[-1][0] * fps) + 1):
        t = i / fps
        if varying and i % 4 == 2:
            continue
        for (t1, a), (t2, b) in zip(keys, keys[1:]):
            if t <= t2 + 1e-10:
                u = (t - t1) / (t2 - t1) if t2 > t1 else 1
                position = (1 - cos(pi*u))/2 if eased else u
                x = a + position * (b - a) + random.uniform(-jitter, jitter)
                times.append(t)
                angles.append(None if any(lo <= t < hi for lo, hi in dropouts) else x)
                break
    return times, angles


def athlete(knee=175, elbow=170, x=400, size=1, front=False):
    """Two linked leg segments and a forearm rotated about a fixed elbow."""
    points = [Point(0, 0, 0) for _ in range(33)]
    a = radians((180 - knee) / 2)
    b = radians(180 - elbow)
    rise = 150 * cos(a)
    shift = 150 * sin(a)
    hip = 770 - 2*rise
    shoulder = hip - 210
    for side in (0, 1):
        dx = (1 - 2*side) * (75 if front else 6)

        def place(index, lateral, y, depth=0):
            points[index + side] = Point(x + size * (dx + lateral), size*y, 0.99,
                                         -dx, (dx+lateral, y, depth))

        place(7, 0, shoulder-55)
        place(9, 20, shoulder-35)
        place(11, 0, shoulder)
        place(13, 0, shoulder+100)
        place(15, 100*sin(b), shoulder+100+100*cos(b))
        place(23, 0, hip)
        place(25, 0 if front else shift, 770-rise, shift if front else 0)
        place(27, 0, 770)
        place(29, -15, 795)
        place(31, 80, 795)
        points[2 + 3*side] = Point(x + size * (dx+20), size * (shoulder-65), 0.98)
    points[0] = Point(x+25*size, size * (shoulder-50), 0.98)
    return points
