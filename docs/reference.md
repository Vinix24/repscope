# Reference

How to read the files repscope writes, and what the numbers can and cannot say.
For installation and recording tips, see the [README](../README.md).

## Reading the results

- `analyse.json` follows the [`repscope/analyse/1` JSON Schema](../schema/analyse-1.json).
  The four durations are in seconds, rounded independently to tenths.
  A rep starts with the first movement and ends after the final hold.
  The last hold includes visible rest until the next movement or clip end.
  The summary groups checks by result and lists matching rep numbers and
  times in parallel arrays. The group value is the median.
- `frames.json.gz` contains a gzip-compressed JSON array, in presentation
  order. Each object has `time_s` relative to the first image, `points` in
  MediaPipe index order (0–32), `angles`, `view`, `signal_deg`, `rep` and
  `phase`. Coordinates are upright pixels from the top left. Apply the reported
  clockwise rotation once to unrotated video. Dimensions in the report
  already include that correction.
  Each point carries x, y and effective visibility. Ignore points below 0.6.
  A lost track has 33 empty points with null coordinates and zero visibility.
  Angles are bilateral, e.g. `left_knee_angle`. Missing angles are null.
  Rep and phase are null outside measured cycles or on signal loss.
  When a plate was followed, `plate` holds its centre and radius in pixels and
  `bar_cm` its height above the feet.
- `analyse.mp4` is a silent H.264 rendering with numbered joints, a rolling
  eight-second plot, timing cards and colour-coded checks. For variable-rate
  video it uses the original average rate and one output frame per input
  frame. All measurements and overlay labels use the original timestamps.
  Use `--no-video` to skip this second decoding pass.
- `summary.md` lists the evidence for each observation in fixed Dutch
  or English sentences. Unmeasured checks are reported separately.

## Barbell squats

In a side view of a squat, repscope also looks for the plate nearest to the
camera. `exercise.timing` says what timed the reps: `plate` or `pose`.
It uses the plate only when it was found in at least 80% of the frames and no
gap is longer than 0.35 s. `bar.found_ratio` is that share.

- `reps[].bar.travel_cm` is the difference between the highest and lowest bar
  position in the rep. `lift_m_s` is that distance divided by the lift time.
  Both assume a plate of 45 cm (`bar.plate_cm`).
- The background corrects for a phone that moves. The feet set the zero height.
- Joints only count within 0.25 s of the lowest bar position, and only when
  they are visible. Otherwise `rom.min_deg` is null and depth is `not_measured`.
- `reps[].cut` marks a clip that starts during a rep. The named phase is
  incomplete, so its tempo is not judged and it is left out of the median.
- A bar barely drops while the knees start to bend. Lowering times by the bar
  are therefore a little shorter than by the knee.

Reasons you can see here: `covered_by_plate`, `cut_off`, `landmarks_unreliable`
and `signal_missing`.

## Interpretation and limitations

The tracker seeds on the largest visible bounding box in the first two
seconds of detections, then matches body landmarks in both directions.
At most four people can be detected per frame. Check the warning and
skeleton when others are present. Crossings or occlusions can break identity.

The One Euro filter uses elapsed presentation time. Hysteresis confirms a
turnaround and return before estimating phase boundaries from ramp
crossings. A gap over 0.20 s splits the series. Incomplete cycles may be
omitted. A short gap can retain a cycle while invalidating its checks.

In a lateral raise the shoulder angle is negative when the arm crosses in front
of the body, as it does with a cable. Shoulder elevation is not judged when you
lean more than 10° sideways (`leaning`).

Joint angles are image projections. A frontal squat uses the model's 3D
knee estimate for timing and range (`signal_space=world`). Its inward knee
spacing check needs the front view. Depth and trunk lean require a
profile. Perspective, clothing, camera tilt and occlusion
can bias any measurement.

The optional centimetre scale divides supplied height by estimated upright
crown-to-foot pixels. The crown is extrapolated from eye and mouth landmarks.
This approximation requires a level camera and constant subject distance.
Without height or usable standing samples, `scale` is null.

The [YAML recipes](../repscope/exercises) use the JSON subset of YAML 1.2.
Each limit is a rule of thumb with a source and a tolerance. Results are
`ok` inside the target, `close` within the extra tolerance, `outside` beyond
it or `not_measured` with a reason when evidence is insufficient. Individual
anatomy and training goals matter. Knee travel past the toes is
not judged, because it is normal in a deep squat. Machine exercises only receive timing and range when
joints are clear. The tool cannot measure load, force, pain or injury risk.
This is not medical advice.
