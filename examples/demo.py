"""Render the README media from drawn athletes with a known tempo.

The figure is synthetic. Tracking, rep detection, checks, skeleton and panel
are the real repscope code, so the numbers on screen are measured, not typed.

    python examples/demo.py docs/media
"""

import argparse
import subprocess
import sys
from fractions import Fraction
from math import asin, cos, degrees, pi, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repscope import overlay, plate, report  # noqa: E402
from repscope.catalog import recipe  # noqa: E402
from repscope.geometry import Point  # noqa: E402
from repscope.media import Video, binary  # noqa: E402
from repscope.pose import track  # noqa: E402

W, H, FPS = 760, 1080, 30
GROUND = 965
SHIN, THIGH, TRUNK, ARM, FOREARM = 200, 205, 240, 118, 108
SKIN, SKIN_FAR = "#c9977b", "#8d6a58"
TOP, TOP_FAR = "#e8edf2", "#aab6c2"
LEGS, LEGS_FAR = "#3d5170", "#2a3a52"
SHOE, IRON = "#f3f6fc", "#93a3b7"
PLATE = 103                                          # radius of a 45 cm plate at this size, in pixels


def ramp(keys):
    """Angles at FPS through (seconds, angle) steps, with a cosine ease."""
    angles, value = [], keys[0][1]
    for seconds, target in keys:
        n = round(seconds * FPS)
        angles += [value + (target - value) * (1 - cos(pi * (i + 1) / n)) / 2 for i in range(n)]
        value = target
    return angles


def go(origin, length, tilt):
    """Walk from a point. Zero is straight up, positive leans towards the toes."""
    a = radians(tilt)
    return origin[0] + length * sin(a), origin[1] - length * cos(a)


def profile(knee=178.0, elbow=None, over=None):
    """Joints of an athlete seen from their right side. `over` keeps the shoulders above that x."""
    bend = 180 - knee
    ankle = (350, GROUND - 38)
    knees = go(ankle, SHIN, 0.34 * bend)
    hip = go(knees, THIGH, -0.66 * bend)
    lean = 0.43 * bend if over is None else degrees(asin((over - hip[0]) / TRUNK))
    shoulder = go(hip, TRUNK, lean)
    if elbow is None:                                # hands clasped at the chin
        joint = go(shoulder, ARM, 150)
        wrist = go(joint, FOREARM, 22)
    else:
        joint = go(shoulder, ARM, 177)
        wrist = go(joint, FOREARM, 177 - (180 - elbow))
    head = go(shoulder, 88, 0.55 * lean)
    return {"ankle": ankle, "knee": knees, "hip": hip, "shoulder": shoulder, "elbow": joint,
            "wrist": wrist, "head": head, "heel": (ankle[0] - 24, GROUND - 14),
            "toe": (ankle[0] + 82, GROUND - 12)}


def front(raised):
    """Joints of both sides of an athlete facing the camera, arms raised sideways."""
    sides = []
    for s in (1, -1):                                # their left is on our right
        shoulder = (W / 2 + s * 78, GROUND - 38 - SHIN - THIGH - TRUNK)
        sides.append({"ankle": (W / 2 + s * 56, GROUND - 38), "knee": (W / 2 + s * 52, GROUND - 38 - SHIN),
                      "hip": (W / 2 + s * 44, GROUND - 38 - SHIN - THIGH), "shoulder": shoulder,
                      "elbow": go(shoulder, ARM, s * (180 - raised)),
                      "wrist": go(shoulder, ARM + FOREARM, s * (180 - raised + 3)),
                      "head": (W / 2, shoulder[1] - 92), "heel": (W / 2 + s * 56, GROUND - 14),
                      "toe": (W / 2 + s * 70, GROUND - 8)})
    return sides


INDEX = {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27, "heel": 29, "toe": 31}


def landmarks(left, right, depth):
    """The 33 MediaPipe points that belong to these joints."""
    points = [Point(0, 0, 0) for _ in range(33)]
    for side, joints, z in ((0, left, depth), (1, right, -depth)):
        for name, i in INDEX.items():
            points[i + side] = Point(*joints[name], 0.99, z, (joints[name][0], joints[name][1], z))
        x, y = joints["head"]
        away = 0 if depth else (1 - 2 * side) * 34
        face = 40 if depth else (1 - 2 * side) * 16
        points[7 + side] = Point(x + away - (4 if depth else 0), y + 4, 0.99, z)
        points[2 + 3 * side] = Point(x + face, y - 10, 0.99, z)
        points[9 + side] = Point(x + face * 0.9, y + 26, 0.99, z)
    points[0] = Point(left["head"][0] + (50 if depth else 0), left["head"][1] + 6, 0.99)
    return points


def limb(draw, a, b, w1, w2, colour):
    """A tapered limb with round ends, in a canvas drawn at twice the size."""
    steps = 26
    for i in range(steps + 1):
        u = i / steps
        x, y, r = 2 * (a[0] + u * (b[0] - a[0])), 2 * (a[1] + u * (b[1] - a[1])), w1 + u * (w2 - w1)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)


def dumbbell(draw, at, end_on):
    x, y = 2 * at[0], 2 * at[1]
    if end_on:
        draw.ellipse((x - 62, y - 62, x + 62, y + 62), fill="#64748a")
        draw.ellipse((x - 46, y - 46, x + 46, y + 46), fill=IRON)
        draw.ellipse((x - 14, y - 14, x + 14, y + 14), fill="#2c3848")
        return
    draw.rounded_rectangle((x - 74, y - 11, x + 74, y + 11), 8, fill=IRON)
    for s in (-1, 1):
        cx = x + s * 62
        draw.rounded_rectangle((cx - 24, y - 46, cx + 24, y + 46), 12, fill="#64748a")


def barbell(draw, at):
    x, y, r = 2 * at[0], 2 * at[1], 2 * PLATE
    for size, colour in ((r, "#a63f36"), (0.86 * r, "#c14f44"), (0.34 * r, "#7d2f29"), (0.13 * r, "#dfe6ee")):
        draw.ellipse((x - size, y - size, x + size, y + size), fill=colour)


def studio():
    image = Image.new("RGB", (W, H), "#131c28")
    glow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(glow).ellipse((40, 170, W - 40, GROUND + 60), fill=88)
    image.paste("#38506e", mask=glow.filter(ImageFilter.GaussianBlur(110)))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, GROUND, W, H), fill="#0e151f")
    draw.line((0, GROUND, W, GROUND), fill="#3b4e66", width=3)
    draw.text((26, H - 42), "synthetic athlete", font=overlay.font(20), fill="#8295ab")
    return image


def draw_leg(d, j, colour):
    limb(d, j["hip"], j["knee"], 66, 46, colour)
    limb(d, j["knee"], j["ankle"], 45, 26, colour)
    limb(d, j["heel"], j["toe"], 27, 17, SHOE)


def draw_arm(d, j, colour, sleeve):
    limb(d, j["shoulder"], j["elbow"], 37, 28, colour)
    limb(d, j["elbow"], j["wrist"], 28, 19, colour)
    half = tuple((a + b) / 2 for a, b in zip(j["shoulder"], j["elbow"]))
    limb(d, j["shoulder"], half, 42, 38, sleeve)


def draw_head(d, j, side):
    x, y = 2 * j["head"][0], 2 * j["head"][1]
    neck = tuple((a + 2 * b) / 3 for a, b in zip(j["head"], j["shoulder"]))
    if side:
        limb(d, j["head"], neck, 36, 36, SKIN)
    else:
        limb(d, j["head"], (j["head"][0], j["shoulder"][1]), 34, 34, SKIN)
    d.ellipse((x - 72, y - 88, x + 78, y + 88), fill=SKIN)
    d.pieslice((x - 80, y - 98, x + 80, y + 62), 176 if side else 180, 352 if side else 360, fill="#2b2320")


def athlete(background, left, right, side, weights):
    layer = Image.new("RGBA", (2 * W, 2 * H))
    d = ImageDraw.Draw(layer)
    if side:
        draw_arm(d, left, SKIN_FAR, TOP_FAR)
        draw_leg(d, left, LEGS_FAR)
        draw_head(d, right, True)
        limb(d, right["shoulder"], right["hip"], 72, 62, TOP)
        draw_leg(d, right, LEGS)
        if weights == "dumbbell":
            dumbbell(d, right["wrist"], True)
        draw_arm(d, right, SKIN, TOP)
        if weights == "barbell":
            barbell(d, right["bar"])
    else:
        for j in (left, right):
            draw_leg(d, j, LEGS)
        draw_head(d, right, False)
        for u in (0, 0.25, 0.5, 0.75, 1):             # five overlapping strokes make one torso
            a, b = ((right[k][0] + u * (left[k][0] - right[k][0]) * w + (1 - w) * (W / 2 - right[k][0]),
                     right[k][1] + y) for k, w, y in (("shoulder", 0.82, 12), ("hip", 1, 0)))
            limb(d, a, b, 66, 60, TOP)
        for j in (left, right):
            draw_arm(d, j, SKIN, TOP)
            if weights:
                dumbbell(d, j["wrist"], False)
    image = background.copy()
    layer = layer.resize((W, H), Image.Resampling.LANCZOS)
    image.paste(layer, mask=layer)
    return image


def shifted(joints):
    """The far side of a profile, a little ahead and higher."""
    return {k: (x + 13, y - 7) for k, (x, y) in joints.items()}


def clip(exercise, keys, pose, weights=None):
    """Measure one drawn set and return a function that renders any frame of it."""
    angles = ramp(keys)
    poses = [pose(a) for a in angles]
    side = exercise != "lateral_raise"
    video = Video([i / FPS for i in range(len(angles))], len(angles) / FPS, Fraction(FPS), W, H, 0)
    frames = track(video.times, [[landmarks(left, right, 30 if side else 0)] for left, right in poses])
    config = recipe(exercise)
    background = studio()
    bar = None
    if weights == "barbell":
        bar = plate.follow((np.asarray(athlete(background, *p, side, weights)) for p in poses), frames)
    result = report.build(video, frames, config, "synthetic", "0" * 64, 1, bar=bar)

    def render(i, panel=True):
        image = athlete(background, *poses[i], side, weights)
        overlay.skeleton(image, frames[i], video, result["exercise"]["side"])
        overlay.bar_path(image, frames, i, video)
        if not panel:
            return image
        full = Image.new("RGB", (W + overlay.PANEL, H))
        full.paste(image, (0, 0))
        full.paste(overlay.panel(frames, i, result, config, "en"), (W, 0))
        return full

    return result, render, len(angles)


def squat(knee):
    near = profile(knee)
    return shifted(near), near


def loaded(knee):
    """The same squat with a bar on the back. The plate hides the shoulder and the arm."""
    near = profile(knee, over=378)
    x, y = near["shoulder"]
    near |= {"bar": (x - 14, y + 4), "elbow": (x - 34, y + 74), "wrist": (x + 6, y + 6)}
    return shifted(near), near


def curl(elbow):
    near = profile(elbow=elbow)
    return shifted(near), near


def reps(rest, *steps):
    keys = [(0.7, rest)]
    for turn, first, hold, back, pause in steps:
        keys += [(first, turn), (hold, turn), (back, rest), (pause, rest)]
    return keys


def main(out, ffmpeg=None):
    out.mkdir(parents=True, exist_ok=True)
    # Drops too fast, stops a little high, then gets both right.
    sets = {"squat": clip("squat", reps(176, (71, 1.2, 0.3, 0.9, 0.5), (96, 2.4, 0.4, 1.0, 0.5),
                                        (70, 2.6, 0.5, 1.0, 0.8)), squat),
            "dumbbell_curl": clip("dumbbell_curl", reps(168, (42, 0.9, 0.4, 2.3, 0.6), (44, 0.9, 0.3, 1.1, 0.8)), curl,
                                  "dumbbell"),
            "lateral_raise": clip("lateral_raise", reps(12, (92, 0.9, 0.3, 2.4, 0.6), (90, 0.9, 0.3, 2.2, 0.8)), front,
                                  "dumbbell"),
            "barbell": clip("squat", reps(176, (78, 2.2, 0.3, 1.1, 0.6), (74, 2.4, 0.4, 1.4, 0.8)), loaded,
                            "barbell")}
    for name, (result, _, _) in sets.items():
        print(name, result["exercise"]["view"], [r["phases_s"] for r in result["reps"]],
              [(c["id"], c["status"]) for r in result["reps"] for c in r["checks"]],
              [r["bar"] for r in result["reps"] if "bar" in r])
    result, render, count = sets["squat"]
    size = (960, 2 * round(960 * H / (W + overlay.PANEL) / 2))
    args = [binary("ffmpeg", ffmpeg), "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{size[0]}x{size[1]}", "-framerate", "10", "-i", "pipe:0", "-filter_complex",
            "split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
            "-loop", "0", str(out / "demo.gif")]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for i in range(0, count, FPS // 10):
            process.stdin.write(render(i).resize(size, Image.Resampling.LANCZOS).tobytes())
    if process.returncode:
        raise RuntimeError("ffmpeg could not write the demo")

    def turn(name, rep):
        r = sets[name][0]["reps"][rep]
        return round((r["start_s"] + r["phases_s"][r["order"][0]] + 0.1) * FPS)

    render(turn("squat", 2)).save(out / "report.png", optimize=True)
    sets["barbell"][1](turn("barbell", 1)).save(out / "barbell.png", optimize=True)
    strip = Image.new("RGB", (3 * W + 40, H), "#0d141d")
    for n, (name, rep) in enumerate((("squat", 2), ("dumbbell_curl", 0), ("lateral_raise", 0))):
        strip.paste(sets[name][1](turn(name, rep), panel=False), (n * (W + 20), 0))
    strip.crop((0, 130, strip.width, H)).resize((1400, round(1400 * (H - 130) / strip.width)),
                                              Image.Resampling.LANCZOS).save(out / "exercises.png", optimize=True)
    card = Image.new("RGB", (1280, 640), "#101925")
    shot = render(turn("squat", 2)).resize((round(640 * (W + overlay.PANEL) / H), 640), Image.Resampling.LANCZOS)
    card.paste(shot, (1280 - shot.width, 0))
    draw = ImageDraw.Draw(card)
    draw.text((44, 196), "repscope", font=overlay.font(72), fill=overlay.INK)
    for n, line in enumerate(("Film a set.", "Get the tempo", "of every rep.")):
        draw.text((47, 306 + 44 * n), line, font=overlay.font(33), fill=overlay.MUTED)
    card.save(out / "social-preview.png", optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--ffmpeg")
    main(**vars(parser.parse_args()))
