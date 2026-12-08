# HSV Detection Fixes (branch `hsv-fixes`)

The HSV (color-based) detector in `python/src/blimp_vision` was reported as not working on the blimp. This branch fixes the problems found in the code. It has **not yet been tested on a blimp**.

## How the HSV pipeline works

```
Stereo camera (1280x480) → camera_node.py → left half (640x480)
    Ball search:  blob_detector.py (purple/green balloons)
    Goal search:  contour_goal_detection.py (orange/yellow goals), YOLO goal model as backup
→ /<Name>/targets (Float64MultiArray, 9 values) → CatchingBlimp (BlimpCore/ros2_ws)
```

`/targets` is `[x, y, depth, track_id, type (0 ball / 1 goal), theta_x, theta_y, box_w, box_h]`, or all `-1` when nothing is detected.

In ball search, the blimp steers with `x`, `y` and the angles. It opens the gate and starts catching based on the **box area** (`BALL_GATE_OPEN_TRIGGER = 2000`, `BALL_CATCH_TRIGGER = 12500` px² in `CatchingBlimp.hpp`), so the reported balloon size directly controls when it catches. Depth isn't used for catching.

## What was wrong

These were confirmed with tests on synthetic frames (`test/test_blob_detector.py`). The original code fails 10 of the 15 tests: 8 bugs, plus 2 new features.

| # | Problem | Effect on the blimp | Status |
|---|---|---|---|
| 1 | **Lock-on shrinks the search area to a 4 px circle.** After ~20 steady frames (~1.5 s), the detector only searched a circle of radius `lock_radius * 2` = 4 px around the last position. | The balloon was reported as ~21 px wide instead of 60 px, so its box area never reached the gate (2000 px²) or catch (12500 px²) triggers. Once the balloon moved more than a few pixels, it was lost entirely. | Fixed. The radius is now `lock_radius` × the balloon's radius. |
| 2 | **Lock-on never released while the balloon was gone.** Kalman predictions kept counting as "same place", so lock-on stayed on. | A balloon appearing somewhere else couldn't be detected until the filter reset. | Fixed. Only real detections count toward lock-on, and tracking resets when the balloon is lost. |
| 3 | **Phantom balloon for ~6.7 s.** After the balloon left the frame, the detector kept reporting Kalman predictions for up to 100 frames. | The blimp chased a balloon that wasn't there. The blimp already has its own short memory (0.5 s detect timeout, 2 s memory). | Fixed. Detections stop after `max_coast_frames` (5 frames, ~0.3 s). |
| 4 | **Optical flow x-velocity had the wrong sign** (`old - new` instead of `new - old`). y was correct. | The Kalman filter's motion estimate pulled sideways predictions the wrong way. | Fixed. |
| 5 | **Tuned brightness limit overwritten permanently.** Once a balloon looked big (radius > 40 px), `purple_uv` and `green_uv` were set to 250 and never restored. | After the first close balloon, the tuned values were gone for the rest of the run, so more background could match. | Fixed. The higher limit is applied per frame without changing the tuned values. |
| 6 | **Mask cleanup inflated balloon size.** Erode 3–4 px then dilate 10–13 px made balloons 10–25% wider. | The gate and catch triggers fired earlier than intended. | Fixed. Uses opening + closing, which removes specks and fills glare holes without changing size. |
| 7 | **Kalman reset only on jumps in both x and y** of more than 10 px. | A jump to a different balloon along one axis was blended in instead of resetting. | Fixed. Resets on a straight-line jump larger than `max(20 px, balloon radius)`. |
| 8 | **Lock-on widened HSV bounds past valid ranges** (e.g. hue above 179). | Mostly harmless, but undefined. | Fixed. Bounds are clipped. |
| 9 | **Missing YOLO goal model crashes the node at startup.** All launch files load `models/goal/goal_v11n_rknn_model`, which isn't in the repo; only `goal_v11s` exists. Both models load at startup even though ball search only uses HSV. | Likely the main reason the node "doesn't run": it crashes before detecting anything. | Fixed in code: a model that fails to load is logged and skipped, and goal search falls back to HSV. **Still to decide:** add `goal_v11n` or point the launch files at `goal_v11s` (see next steps). Not tested on hardware. |
| 10 | **Debug video stream crashes the node if it can't start**, for example when the Rockchip encoder plugin `mpph264enc` is missing. The destination IP was also hard-coded. | Node crashes at startup on a machine without the plugin. | Fixed: a stream failure is logged and detection continues. Added `stream_host` / `stream_port` parameters with the old values as defaults. Not tested on hardware. |
| 11 | **Camera open failure left a half-built node.** The node logged the error but kept going, then crashed later with an unrelated error. | Confusing error messages. | Fixed: it now fails immediately with a clear error. |

Smaller cleanups:
- `blob_detector.py`: removed a leftover `cv.VideoCapture('output.avi')` in the constructor; `isValidArea` no longer overwrites the stored position as a side effect; masks are combined with `bitwise_or` instead of `+`.
- `camera_node.py`: state changes are compared with `!=` instead of `is not`; removed unused imports.

## What was added

- **Confidence score:** HSV detections now report a confidence (how fully the balloon fills its enclosing circle, 0–1) instead of `-1`. It's in the `Detection` message but not yet in `/targets`. It's a starting point for choosing between YOLO and HSV later.
- **`ignore_top_ratio`:** ignore detections in the top part of the frame, for ceiling lights. Off by default (`0.0`), so behavior is unchanged unless set. `contour_ball_detection.py` had a hard-coded version of this, but that file isn't used.
- **New tunable values** on `BlobDetectorClass`: `close_radius`, `close_uv`, `lock_frames`, `max_coast_frames`.

All existing attribute names were kept, so the YAML tuning loader on the `yaml-loader` branch (which sets `blob_detector.purple_uv`, `ignore_top_ratio`, etc.) still works with these changes.

## Testing

Synthetic-frame tests, which need no ROS or camera, only `opencv-python`, `numpy` and `pytest`:

```bash
cd python/src/blimp_vision
PYTHONPATH=. python3 -m pytest test/test_blob_detector.py
```

They cover detection of still, moving and green balloons; correct size before and after lock-on; following a balloon after lock-on; re-finding a balloon in a new place; dropping a lost balloon quickly; the velocity sign; tuned values staying unchanged; glare spots; rejecting non-round shapes; `ignore_top_ratio`; and confidence.

**Not tested:**
- The `camera_node.py` changes (startup handling, streaming), which need ROS 2, the stereo camera and the Rockchip GStreamer plugin.
- Real footage. The default HSV ranges in `blob_detector.py` and `contour_goal_detection.py` haven't been checked against current balloons, goals or lighting.

## Color tuning (December 2026)

The original color ranges didn't match the current game balloons, which are shiny **foil** balloons:
- The old "purple" range (hue 106–133) matched the **blue** foil balloon hanging in the lab, not the purple game balloon.
- On blimp 3's camera, the purple balloon is reddish-purple (hue ~120–179), and the green balloon is yellow-green (hue ~26–70).

**Method:**
1. Recorded 30 s clips of each balloon at different distances and positions, plus a 20 s clip of the empty room, from blimp 3's left camera.
2. Measured balloon colors inside hand-marked balloons in 12 frames per clip.
3. Searched for ranges that cover the balloons but not the background.
4. Ran the detector on every frame.

| Setting | Old | New |
|---|---|---|
| Purple H / S / V | 106–133 / 30–189 / 62–180 | **120–179 / 30–255 / 30–255** |
| Green H / S / V | 39–76 / 78–153 / 58–219 | **26–75 / 70–255 / 60–255** |
| `min_percent_filled` | 60 | **55** |

**Results on the recorded clips:**

| | Old ranges | New ranges |
|---|---|---|
| Purple clip: frames with a detection | 3% | 94% |
| Purple clip: correct in checked frames | 0/12 | 11/12 (size within ~10%) |
| Green clip: frames with a detection | 11% | 66% |
| Green clip: correct in checked frames | 0/12 | 9/12 (size within ~1%) |
| Empty room: frames with a false detection | 6% | 0% |

**Limits:**
- Tuned in one room, under one lighting setup, on one camera. Check again under competition lighting and on other blimps.
- Green is the weak spot. Its yellow end overlaps the plywood board's color, and the balloon's large red lettering hides the green when it faces the camera. Widening green further caused false detections on the plywood.
- The purple balloon's color also wraps around to hue 0–5 (reddish). The detector supports only one range per color, so those pixels are not used. Adding a second range per color would help both purple and, possibly, red-lettered green.

## Live results on blimp 3 (December 2026)

Tuned code running live on blimp 3 (`core-opi-3`), checked with `python/tools/hsv_debug.py` (same detector and camera settings as the node, frames saved and reviewed by eye):

| Test | Detected | Position spread | Width |
|---|---|---|---|
| Empty room | 0% | - | - |
| Green balloon, ~3 m | 86% | x 349-358 | 36-50 px (avg 43) |
| Purple balloon, ~3 m | 98% | x 355-359 | 21-57 px (avg 38) |

Every detection was on the balloon. Through the ROS node (`/Turbo/targets`), purple measured 89% at ~1 m (~76 px) and 71% at ~3 m (~25 px), so the size grows as the balloon gets closer.

An earlier run through the ROS node gave weaker green results and ~23% false detections in an empty room. That run could not be reproduced: recorded clips and the live debug capture were both clean. Possible causes are a different scene or `catching_blimp` running at the same time (it changes the node between ball and goal search). Re-check through the node if it shows up again.

Known weak spots: the green balloon looks pale and grey-green far away, and the metal rail's reflection has almost the same color, so widening the green range brings false detections back.

## Next steps

1. **Flight test on blimp 3** with `catching_blimp` running, to check approach and catching with the live detector. If false detections come back, capture them with `python/tools/hsv_debug.py`.
2. **Decide the goal model with Nathan.** Either add `goal_v11n_rknn_model` to `models/goal/` or change the launch files to `goal_v11s_rknn_model` (bigger and slower). Until then, goal search uses HSV only.
3. **Re-check the tuned ranges** (see "Color tuning") on other blimps and under competition lighting. Record short clips from the blimp camera to re-tune if needed.
4. **Merge or rebase the `yaml-loader` branch** so tuned values load from a YAML file instead of being hard-coded. It should be compatible with this branch.
5. **Check the catch triggers.** Balloon sizes are now accurate rather than inflated, so `BALL_GATE_OPEN_TRIGGER` / `BALL_CATCH_TRIGGER` in BlimpCore may need re-tuning in flight.
6. **Clean up later:**
   - `contour_ball_detection.py` is unused and duplicates the HSV ball code; remove it or merge its top-of-frame filter (now `ignore_top_ratio`).
   - Add confidence to `/targets` or a new topic, for YOLO/HSV arbitration.
