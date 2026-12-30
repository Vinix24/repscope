# repscope

**Film a set. Get the tempo of every rep.**

A rep that drops in 1.2 seconds is hard to feel and easy to measure. repscope reads a phone
video of your set and shows how long you lowered, paused, lifted and rested in every rep, how
deep you went, and which rep to look at again. Everything runs on your own computer.

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](#status)

![A drawn athlete squats three times while repscope draws the skeleton, the knee angle, the time per phase and the checks per rep](docs/media/demo.gif)

<sub>The athlete is drawn, so nobody's gym video ends up in this repo. The skeleton, times and checks come from the same code that reads a real clip. Run [`examples/demo.py`](examples/demo.py) to make it yourself.</sub>

## What you get from one clip

- **Four times per rep.** Lower, bottom, lift and top, in tenths of a second.
- **Range of motion.** The smallest and largest joint angle of each rep.
- **Bar travel and speed.** For a barbell squat, in centimetres and metres per second.
- **Checks with a timestamp.** Depth, trunk lean, elbow drift, swing. Each one says at which second to look.
- **The video with everything drawn in it.** Skeleton, live angles, a rolling graph and a tip.
- **Data you can build on.** One JSON report with a published schema, plus 33 body points for every frame.

There is no score out of 100. You see what was measured, next to the rule of thumb it was held against.

## Quick start

You need Python 3.12 or later and [FFmpeg](https://ffmpeg.org).

```sh
brew install ffmpeg                 # macOS

git clone https://github.com/Vinix24/repscope
cd repscope
python3 -m venv .venv && source .venv/bin/activate
pip install .

repscope download-model             # once, 9.4 MB from Google
repscope analyse squat.mov --exercise squat --lang en --out out/squat
```

Open `out/squat/analyse.mp4`, or read the report in `analyse.json`:

```json
{
  "n": 1,
  "start_s": 0.7,
  "end_s": 3.6,
  "phases_s": { "lower": 1.2, "bottom": 0.3, "lift": 0.9, "top": 0.5 },
  "rom": { "signal": "knee_angle", "min_deg": 71.0, "max_deg": 175.8 },
  "checks": [
    { "id": "lower_tempo", "value": 1.2, "unit": "s", "limit": "2.0-3.0", "status": "outside", "at_s": 1.3 }
  ]
}
```

<sub>Shortened. Status is `ok`, `close` (just outside, within a stated margin), `outside` or `not_measured`.</sub>

An 18-second clip of a barbell squat (464 × 848, 30 fps) took 19 seconds on an Apple M4, annotated video included.

## Barbell squats

![A drawn athlete squats with a barbell. repscope circles the plate and draws its path, and shows the trunk angle as not measured](docs/media/barbell.png)

A loaded bar breaks ordinary pose tracking. The plate hides your shoulder, the model guesses, and reps go
missing. Film a squat from the side and repscope also follows the plate closest to the camera. The bar then
times your reps, and each rep gets two more numbers:

```json
"bar": { "travel_cm": 42, "lift_m_s": 0.33 }
```

- **The scale comes from the plate.** repscope assumes a full-size plate of 45 cm. With smaller plates the centimetres and the speed are wrong.
- **Read them as estimates.** They have not been compared with a bar speed sensor.
- **Trunk lean stays "not measured" while the plate covers your shoulder.** I tried to derive it from the hip and the bar. The result was too far from what I saw in the video, so it's out.

## Exercises

![Drawn athletes doing a squat, a dumbbell curl and a lateral raise with the measured skeleton on top](docs/media/exercises.png)

| Film from | Exercises |
| --- | --- |
| The side | `squat` · `lunge` · `romanian_deadlift` · `dumbbell_curl` · `one_arm_dumbbell_row` · `push_up` · `bench_press` |
| The front | `lateral_raise`, and `squat` if you want to check your knees |
| Side or front | `dumbbell_shoulder_press` · `pull_up` |
| The side, tempo and range only | `leg_press` · `hack_squat` · `chest_press` |

Each exercise is one small file in [`repscope/exercises`](repscope/exercises) with its angle,
phases and limits. Don't agree with a limit? Change the number.

## Film it right

1. Put your phone down at hip height, straight from the side. Don't hold it.
2. Keep your whole body in the frame, head to feet. One person only.
3. Stand still for a second, do your set, stand still again.
4. With a barbell, keep the whole plate in the frame, also when you stand up.

## Why you can check the numbers

- **Time comes from the video.** repscope uses the timestamp of each frame, so a slow computer doesn't change your tempo.
- **It says "not measured".** If a joint is hidden or the camera angle is wrong for a check, you get the reason instead of a guess.
- **Every limit names its source.** Some come from other open projects, some are my own choice. All of them are labelled as rules of thumb.
- **No language model.** The same clip gives the same report.
- **Your video stays with you.** Only `download-model` uses the network, and only when you run it.

## Use it in your own app

```python
from repscope import analyse

report = analyse("squat.mov", exercise="squat", lang="en", out="out/squat")

for rep in report["reps"]:
    print(rep["n"], rep["phases_s"]["lower"], "s down")
```

The report follows a [JSON Schema](schema/analyse-1.json). `frames.json.gz` holds the body points and
angles per frame, so your app can draw the skeleton over the original video. All fields are
described in the [reference](docs/reference.md).

## Status

Alpha. This is what has been tested and what hasn't:

- On drawn athletes with a known tempo, the tests require every phase to be within 0.15 seconds, or 0.25 when the bar is the clock.
- On real footage, I have checked four phone clips: one squat set without weight, two barbell squat sets and one set of cable lateral raises. It counts all 22 reps.
- Those gym clips needed work first. The first version found none of my barbell squats and counted 21 lateral raises instead of 12.
- The other exercises pass their tests but still need real clips. Expect surprises on machines, where the frame hides part of your body.
- Angles are estimates from a flat image. They have not been compared with a motion lab.
- It runs on macOS. Linux and Windows are untested.

repscope measures movement. It doesn't know your injuries, your load or your goals, and it is not medical advice.

## Contributing

Tried it on your own set? [Open an issue](https://github.com/Vinix24/repscope/issues) with the exercise, the camera
angle and what went wrong. Please don't attach videos of yourself. The report without the video is enough.
For code, read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## License

[AGPL-3.0](LICENSE). Use it, change it and share it. If you distribute it, or run a modified version as an
online service, publish your source under the same license. Building a closed app for coaches? There is a
[commercial license](LICENSE-COMMERCIAL.md).

repscope builds on [MediaPipe](https://github.com/google-ai-edge/mediapipe) and on ideas from
[ironm](https://github.com/thetahealth/ironm), [formcoach](https://github.com/dkaminsky100-coder/formcoach) and
[fitness-trainer-pose-estimation](https://github.com/yakupzengin/fitness-trainer-pose-estimation).
See [NOTICE](NOTICE).

Made by [Vincent van Deth](https://vincentvandeth.nl).
