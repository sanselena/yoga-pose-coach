# Yoga Pose Coach

A desktop app that recognises yoga / Pilates poses from a photo, a video or a
webcam and tells you **whether you are doing them correctly**, joint by joint,
using joint angles measured on the detected skeleton.

## EXE IS IN DIST!!!! 

Built as the individual project (#140, *Yoga Pose Classification*) for
**EEE 451 Digital Image Processing**.

## Features

- **Input:** image, video file or live webcam
- **Preprocessing (DIP):** Gaussian denoising, CLAHE contrast enhancement on the
  L channel (LAB), gamma correction, with a toggle to view the preprocessed frame
- **Pose detection:** MediaPipe Pose Landmarker (33 body landmarks)
- **Classification** of 10 poses, shown with their Sanskrit names and meanings
- **Coaching:** form score (0–100 %), green/red joints, measured vs. ideal angle
  table and concrete tips (*"Bend your front (left) knee more – aim for 90°"*)
- **Coach mode:** pick a target pose and the app always judges you against it
- **Temporal smoothing** of angles in video (exponential moving average)
- **Batch evaluation** script with accuracy + confusion matrix
- Standalone Windows **EXE** (no Python needed)

## Supported poses

| Pose | Sanskrit | Camera |
|---|---|---|
| Mountain | Tāḍāsana | front |
| Tree | Vṛkṣāsana | front |
| Warrior II | Vīrabhadrāsana II | front |
| Triangle | Utthita Trikoṇāsana | front |
| Chair | Utkaṭāsana | side |
| Plank | Phalakāsana | side |
| Downward Dog | Adho Mukha Śvānāsana | side |
| Cobra | Bhujaṅgāsana | side |
| Bridge | Setu Bandha Sarvāṅgāsana | side |
| Boat | Nāvāsana | side |

## How it works

```
frame ─► preprocessing ─► MediaPipe landmarks ─► joint angles ─► rule matching ─► pose + form score + tips
         (blur/CLAHE/γ)    (33 points, x,y,vis)   (8 joints +     (per-pose ideal
                                                   torso/leg tilt)  angle ranges)
```

1. **Joint angles.** For three landmarks A–B–C the angle at B is
   `θ = arccos( (BA·BC) / (|BA||BC|) )` (180° = straight joint). Eight joints
   are measured (elbows, shoulders, hips, knees) plus two orientation angles:
   torso tilt from vertical and leg tilt from vertical.
2. **Rule-based template matching.** Every pose is defined in
   [`poses.py`](poses.py) as a list of ideal angle ranges with weights. A rule
   scores 1 inside its range and falls linearly to 0 at 25° outside it. Weights
   are scaled by landmark visibility, so hidden joints count less.
3. **Orientation gate.** The weighted mean is multiplied by the score of the
   orientation rules. Poses with similar joint angles but different body
   orientation (e.g. Triangle standing vs. Boat sitting) are separated this way.
4. **Either side.** One-sided poses (Tree, Warrior II, Triangle) are scored
   with both left/right assignments and the better one is kept.
5. **Two tolerances.** Recognising *which* pose it is uses a forgiving 40°
   fall-off (a sloppy chair is still a chair); the form score and tips use
   the strict 25° fall-off (so that sloppy chair is told what to fix).
6. The best-scoring pose wins; below 65 % the frame is labelled *Unknown*.
   Rules that fail produce the coaching tips.

No training data is required, and every decision is explainable ("left knee
is 132°, ideal is 80–115°").

## Run from source

Requires Python 3.9+ on Windows.

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python app.py
```

The pose model `models/pose_landmarker_full.task` is included
(from [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker), Apache 2.0).

## Build the EXE

```bash
build_exe.bat
```

Produces `dist\YogaPoseCoach.exe` (single file, ~125 MB). Prebuilt EXEs are
attached to the GitHub Releases.

## Batch evaluation

Put photos in one folder per pose (`test_images/tree/`, `test_images/warrior_ii/`,
`test_images/downward_dog/`, …, optional `test_images/other/` for non-yoga photos), then:

```bash
.venv\Scripts\python evaluate.py test_images --out results
```

Prints the prediction, confidence and form score for every image, overall accuracy
and a confusion matrix, and saves annotated images plus `results.csv` to `results/`.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | GUI (CustomTkinter): input, display, results panel |
| `pose_detector.py` | Preprocessing + MediaPipe pose landmark detection |
| `angles.py` | Joint-angle features and temporal smoothing |
| `poses.py` | Pose library: Sanskrit names, ideal angle ranges, tips |
| `classifier.py` | Rule scoring, classification, form evaluation |
| `evaluate.py` | Batch accuracy / confusion-matrix evaluation |
| `build_exe.bat` | PyInstaller build script |
