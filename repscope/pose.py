"""MediaPipe Tasks adapter and offline single-person tracking."""

from math import dist, hypot, isfinite
from statistics import median

from .geometry import Frame, Point, VISIBILITY


def candidates(rgb_frames, times, model):
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=4,
        output_segmentation_masks=False,
    )
    previous = -1
    with vision.PoseLandmarker.create_from_options(options) as detector:
        for rgb, t in zip(rgb_frames, times, strict=True):
            ms = round(1000 * t)
            if ms <= previous:
                raise ValueError("Frame timestamps must be distinct at millisecond precision")
            previous = ms
            h, w = rgb.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, ms)
            poses = []
            for index, landmarks in enumerate(result.pose_landmarks):
                world = result.pose_world_landmarks[index] if index < len(result.pose_world_landmarks) else []
                points = []
                for i, p in enumerate(landmarks):
                    v = min(p.visibility or 0, p.presence if p.presence is not None else 1)
                    if not (0 <= p.x <= 1 and 0 <= p.y <= 1 and isfinite(v) and isfinite(p.z)):
                        points.append(Point(0, 0, 0))
                        continue
                    xyz = None
                    if i < len(world):
                        q = world[i]
                        xyz = (q.x, q.y, q.z)
                        if not all(map(isfinite, xyz)):
                            xyz = None
                    points.append(Point(p.x * w, p.y * h, v, p.z * w, xyz))
                if len(points) == 33:
                    poses.append(points)
            yield poses


def _area(pose):
    coords = [p.xy for p in pose if p.visibility >= VISIBILITY]
    if len(coords) < 5:
        return 0
    x, y = zip(*coords)
    return (max(x) - min(x)) * (max(y) - min(y))


def _difference(a, b):
    # Compare corresponding landmarks to avoid chasing changes in box size.
    shared = [i for i in (0, 11, 12, 23, 24, 25, 26, 27, 28)
              if min(a[i].visibility, b[i].visibility) >= VISIBILITY]
    if len(shared) < 3:
        return float("inf")
    x, y = zip(*(a[i].xy for i in shared))
    size = hypot(max(x) - min(x), max(y) - min(y))
    return median(dist(a[i].xy, b[i].xy) for i in shared) / max(1, size)


def _same_body(recent, b, gap):
    """Recognise the athlete after a gap by place and build instead of posture.

    Feet or hips stay close to where they were, and a shin keeps its length
    from a fixed viewpoint. Both survive a change from standing to a deep squat.
    The build comes from many recent frames, because the last one before a loss
    is often a wrong guess itself.
    """
    def seen(pose, *indices):
        return all(pose[i].visibility >= VISIBILITY for i in indices)

    sizes, shins = [], {25: [], 26: []}
    for pose in recent:
        x, y = zip(*(p.xy for p in pose if p.visibility >= VISIBILITY))
        sizes.append(hypot(max(x) - min(x), max(y) - min(y)))
        for i, lengths in shins.items():
            if seen(pose, i, i + 2):
                lengths.append(dist(pose[i].xy, pose[i + 2].xy))
    size = median(sizes)
    moved = [dist(a[i].xy, b[i].xy) for a in recent[-15:] for i in (23, 24, 27, 28) if seen(a, i) and seen(b, i)]
    ratios = [dist(b[i].xy, b[i + 2].xy) / max(1, median(lengths))
              for i, lengths in shins.items() if lengths and seen(b, i, i + 2)]
    return bool(moved and ratios and min(moved) <= size * min(0.35, 0.12 + 0.10 * gap)
                and any(0.7 <= r <= 1.4 for r in ratios))


def track(times, detections):
    frames = [Frame(t) for t in times]
    # Seed with the largest visible person in the first two seconds of
    # detections. Walk both ways so no opening frames are discarded.
    first = next((t for t, poses in zip(times, detections) if any(map(_area, poses))), None)
    if first is None:
        return frames
    _, anchor, pose = max(
        ((_area(p), i, p) for i, people in enumerate(detections)
         if times[i] <= first + 2 for p in people), key=lambda row: row[0])
    frames[anchor].points = pose
    for step in (1, -1):
        previous, recent = pose, [pose]
        last = times[anchor]
        for i in range(anchor + step, len(times) if step == 1 else -1, step):
            choices = sorted(((_difference(previous, p), p) for p in detections[i] if _area(p)),
                             key=lambda item: item[0])
            gap = abs(times[i] - last)
            close = choices and choices[0][0] <= (0.12 if gap > 1 else 0.30)
            if close and len(choices) > 1 and choices[1][0] - choices[0][0] < 0.05:
                continue
            if not close:
                known = [c for c in choices if _same_body(recent, c[1], gap)]
                if len(known) != 1:
                    continue
                choices = known
            previous = frames[i].points = choices[0][1]
            recent = [*recent[-59:], previous]
            last = times[i]
    return frames
