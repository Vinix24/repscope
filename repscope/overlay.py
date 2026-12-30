"""Render one frame at a time on a second pass over the source video."""

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .geometry import JOINTS, SIDES
from .language import tip, tr
from .media import decode, encoder

HEIGHT, PANEL = 1080, 660
INK = "#f3f6fc"
MUTED = "#a9bbcf"
BACKGROUND = "#101925"
TILE = "#1c2a3c"
PHASES = {"lift": "#51e1cf", "top": "#af98ff", "lower": "#ffa864", "bottom": "#69adff"}
STATUS = {"ok": "#63e2a8", "close": "#ffb049", "outside": "#ff757c", "not_measured": MUTED}
BONES = [(11, 12), (23, 24)] + [
    (i + d, j + d) for d in (0, 1)
    for i, j in ((7, 11), (11, 13), (13, 15), (11, 23), (23, 25), (25, 27),
                 (27, 29), (29, 31), (27, 31))
]


@lru_cache(maxsize=32)
def font(size):
    for family in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def degrees(value):
    return "--" if value is None else f"{value:.0f}°"


def skeleton(image, frame, video, side):
    if not frame.points:
        return
    draw = ImageDraw.Draw(image)
    xy = [(round(p.x * image.width / video.width), round(p.y * HEIGHT / video.height))
          for p in frame.points]
    for i, j in BONES:
        if frame.visible(i, j):
            draw.line((xy[i], xy[j]), fill="#071729", width=9)
            draw.line((xy[i], xy[j]), fill="#64efe0", width=4)
    indices = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
    for i in indices:
        if not frame.visible(i):
            continue
        x, y = xy[i]
        active = side in SIDES and i % 2 == (1 if side == "left" else 0)
        # Separate the two numeric labels when limbs overlap in profile.
        other = i+1 if i % 2 else i-1
        cx = x
        if not active and side in SIDES and frame.visible(other):
            ox, oy = xy[other]
            if abs(ox-x) < 30 and abs(oy-y) < 30:
                cx = ox-35 if 52 < ox < image.width-85 else ox+35
                draw.line((x, y, cx, y), fill=MUTED, width=2)
        color = INK if active else MUTED
        draw.ellipse((cx-14, y-14, cx+14, y+14), fill="#102031", outline=color, width=2)
        draw.text((cx, y), str(i), font=font(15), fill=color, anchor="mm")
        if active:
            for name, ids in JOINTS.items():
                if ids[1] + SIDES.index(side) == i:
                    value = frame.angles[f"{side}_{name}"]
                    if value is not None:
                        dx = 19 if x < image.width - 85 else -76
                        draw.text((x+dx, y-25), degrees(value), font=font(21), fill=INK,
                                  stroke_width=3, stroke_fill="#071729")


def bar_path(image, frames, i, video):
    """The plate that times the reps, with the last seconds of its path."""
    if frames[i].plate is None:
        return
    draw = ImageDraw.Draw(image)
    k = image.width / video.width
    trail = [f for f in frames[max(0, i - 90):i + 1] if f.plate]
    for a, b in zip(trail, trail[1:]):
        draw.line((a.plate[0] * k, a.plate[1] * k, b.plate[0] * k, b.plate[1] * k),
                  fill=PHASES.get(b.phase, MUTED), width=5)
    x, y, r = (v * k for v in frames[i].plate)
    draw.ellipse((x - r, y - r, x + r, y + r), outline=PHASES.get(frames[i].phase, INK), width=4)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=INK)


def graph(draw, frames, i, label):
    x, y, w, h = 63, 512, 557, 135
    now = frames[i].t
    start = max(0, now - 8)
    top, value, shown, step = 180, (lambda f: f.signal), degrees(frames[i].signal), (0, 90, 180)
    if frames[i].bar_cm is not None:
        top, value, step = 180, (lambda f: f.bar_cm), (0, 60, 120, 180)
        shown = f"{frames[i].bar_cm:.0f} cm"
    draw.text((26, 470), f"{label}   /   {shown}", font=font(22), fill=INK)
    for angle in step:
        v = y + h * (1 - angle / top)
        draw.text((45, v), str(angle), font=font(14), fill=MUTED, anchor="rm")
        draw.line((x, v, x+w, v), fill="#314359", width=1)

    def xy(f):
        return x + (f.t - start) * w / 8, y + h * (1 - min(top, value(f)) / top)

    for k in range(i, 0, -1):
        a, b = frames[k-1], frames[k]
        if a.t < start:
            break
        if value(a) is not None and value(b) is not None and b.t - a.t <= 0.20:
            draw.line((xy(a), xy(b)), fill=PHASES.get(b.phase, MUTED), width=4)
    cursor = x + w * (now - start) / 8
    draw.line((cursor, y-4, cursor, y+h+4), fill=INK, width=2)
    draw.text((x, y+h+10), f"{start:.1f} s", font=font(16), fill=MUTED)
    draw.text((x+w, y+h+10), f"{start+8:.1f} s", font=font(16), fill=MUTED, anchor="ra")


def panel(frames, i, report, config, lang):
    frame = frames[i]
    reps = report["reps"]
    current = reps[frame.rep - 1] if frame.rep else None
    side = report["exercise"]["side"]
    image = Image.new("RGB", (PANEL, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=20, color=INK):
        draw.text((x, y), value, font=font(size), fill=color)

    text(25, 18, config["name"][lang], 32)
    text(523, 24, f"{frame.t:.1f} s", 24, PHASES["lift"])
    text(26, 70, f"{tr('reps', lang)}  {len(reps)}  (s)", 16, MUTED)
    for col, phase in enumerate(config["order"]):
        text(198 + col*111, 70, tr(phase, lang), 18, PHASES[phase])
    # Six timing cards per page. Retain the current page between reps.
    seen = frame.rep or sum(rep["end_s"] <= frame.t for rep in reps)
    page = max(0, seen-1) // 6
    for pos, rep in enumerate(reps[page*6:page*6+6]):
        x, y = 25 + (pos % 2)*311, 103 + (pos // 2)*48
        edge = PHASES.get(frame.phase, INK) if frame.rep == rep["n"] else TILE
        draw.rounded_rectangle((x, y, x+299, y+40), 9, fill=TILE, outline=edge, width=2)
        text(x+10, y+7, f"#{rep['n']}", 18)
        for col, phase in enumerate(rep["order"]):
            text(x+61+col*58, y+7, f"{rep['phases_s'][phase]:.1f}", 19, PHASES[phase])
    if not reps:
        text(26, 140, tr("no_reps", lang), 20, MUTED)

    text(26, 267, tr(side, lang) + "  /  2D", 23)
    if current:
        text(330, 267, f"#{frame.rep}  /  {tr(frame.phase, lang)}", 23, PHASES[frame.phase])
    for n, key in enumerate([*JOINTS, "trunk_angle"]):
        x, y = 26 + (n % 2)*311, 309 + (n // 2)*45
        text(x, y, tr(key, lang), 20, MUTED)
        text(x+179, y, degrees(frame.angles.get(f"{side}_{key}")), 22)
    label = tr(config["signal"], lang)
    if report["exercise"]["timing"] == "plate":
        label = tr("bar", lang)
    if report["exercise"]["signal_space"] == "world":
        label += " (3D)"
    graph(draw, frames, i, label)
    text(26, 703, tr("checks", lang), 22)
    text(382, 705, tr("aim", lang), 17, MUTED)
    message = tr("no_phase", lang)
    if config.get("machine"):
        message = tr("machine", lang)
    elif not reps:
        warnings = report["quality"]["warnings"]
        message = tr(warnings[0] if warnings else "no_reps", lang)
    elif current:
        for index, c in enumerate(current["checks"]):
            y = 742 + 35*index
            color = STATUS[c["status"]]
            text(26, y, tr(c["id"], lang), 18, color)
            if c["value"] is not None:
                text(246, y, f"{c['value']} {tr(c['unit'], lang)}", 16)
                text(382, y, c["limit"], 16, MUTED)
            text(488, y, tr(c["status"], lang), 16, color)
        measured = [c for c in current["checks"] if c["at_s"] is not None]
        if measured:
            closest = min(measured, key=lambda c: (abs(c["at_s"] - frame.t), c["status"] == "ok"))
            message = tip(closest, lang)
        elif current["checks"]:
            message = tip(current["checks"][0], lang)

    draw.rectangle((0, 965, PANEL, HEIGHT), fill=TILE)
    text(26, 977, tr("tip", lang), 17, PHASES["lift"])
    words = message.split()
    line = ""
    y = 1004
    for word in words:
        if draw.textlength(line + word, font=font(20)) > 606:
            text(26, y, line)
            y += 27
            line = ""
        line += word + " "
    text(26, y, line)
    return image


def render(source, dest, video, frames, report, config, lang, ffmpeg):
    width = max(2, 2 * round(video.width * HEIGHT / video.height / 2))
    image = Image.new("RGB", (width + PANEL, HEIGHT))
    with decode(source, video, ffmpeg) as images, encoder(dest, *image.size, video.rate, ffmpeg) as stream:
        for i, (rgb, frame) in enumerate(zip(images, frames, strict=True)):
            left = Image.fromarray(rgb).resize((width, HEIGHT), Image.Resampling.BILINEAR)
            skeleton(left, frame, video, report["exercise"]["side"])
            bar_path(left, frames, i, video)
            image.paste(left, (0, 0))
            image.paste(panel(frames, i, report, config, lang), (width, 0))
            stream.write(image.tobytes())
