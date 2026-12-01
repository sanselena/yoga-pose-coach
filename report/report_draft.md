<!-- ===================== COVER PAGE (same layout as the template) ===================== -->

<div align="center">

*[university logo — kept from the template]*

**FACULTY OF ENGINEERING**
**SOFTWARE ENGINEERING DEPARTMENT**
**EEE-451 DIGITAL IMAGE PROCESSING**
2026-2027 Fall semester

**YOGA POSE CLASSIFICATION PROJECT REPORT**

**Serenat VAROL**
**23LYAZ011**

December 5, 2026

Lecturer: Prof. Dr. Mehmet SEZGİN

</div>

---

**CONTENTS** *(generated automatically in Word, same style as the template)*

1. PURPOSE AND SCOPE
2. STUDIES CARRIED OUT
   2.1. System Overview
   2.2. Image Preprocessing
   2.2.1. Gaussian Smoothing
   2.2.2. Histogram Equalization and CLAHE
   2.2.3. Gamma (Power-Law) Transformation
   2.3. Human Pose Estimation with MediaPipe
   2.4. Joint-Angle Features
   2.5. Rule-Based Pose Classification
   2.6. Form Evaluation and Coaching Feedback
   2.7. Temporal Smoothing in Video Mode
   2.8. Graphical User Interface and Standalone Executable
3. RESULTS
4. EVALUATION OF RESULTS
5. AI USAGE
6. REFERENCES
7. APPENDICES
   Appendix-1. GUI Interface
   Appendix-2. Python Code
   Appendix-3. Applied Results

---

# 1. PURPOSE AND SCOPE

In this project, a desktop application was developed in the Python environment that recognizes yoga and Pilates poses from an image, a video file or a webcam, and evaluates whether each pose is performed correctly by measuring the joint angles of the person's body. The application acts as a simple "virtual coach": it names the pose, gives a form score and tells the user which joint to correct.

Within the scope of this application:

- An image, a video file or a live webcam stream will be read and displayed on the screen.
- Image preprocessing operations (Gaussian smoothing, CLAHE contrast enhancement and gamma correction) will be applied to improve pose detection, especially in dark or low-contrast scenes, and the preprocessed image will be viewable in the interface.
- The 33 body landmarks of the person will be detected with the MediaPipe Pose Landmarker and drawn on the image as a skeleton.
- Eight joint angles (both elbows, shoulders, hips and knees) and two body-orientation angles (torso tilt and leg tilt) will be calculated from the landmark coordinates.
- Ten poses (Mountain, Tree, Warrior II, Triangle, Chair, Plank, Downward Dog, Cobra, Bridge and Boat) will be classified with a rule-based angle-matching method, and their Sanskrit names will be shown.
- The form of the pose will be evaluated joint by joint: correct joints will be marked green, incorrect joints red, and written correction tips will be given.
- In video mode, the measured angles will be smoothed over time to reduce jitter.
- The performance of the method will be measured on real photographs, on artificially darkened images and on a test video, and the results will be interpreted.
- The application will be packaged as a standalone Windows executable (EXE) that runs without installing Python or any library.

# 2. STUDIES CARRIED OUT

## 2.1. System Overview

The application processes every image or video frame in the same chain of steps (Figure 1). First, the frame is preprocessed to improve its brightness and contrast. Then a pose-estimation network finds the body landmarks. The landmark coordinates are converted into joint angles, the angles are compared with the reference angle ranges of every pose, and the best-matching pose is selected. Finally, the angles of the selected pose are evaluated one by one to produce the form score and the coaching tips.

![Figure 1](figures/fig_pipeline.png)
**Figure 1.** Processing chain of the application

## 2.2. Image Preprocessing

Pose estimation networks are trained mostly on well-lit images. In a dark room or in a low-contrast video, the network may not find the person at all. For this reason, three classical image enhancement operations covered in the course [1], [11] are applied before detection. Each of them can be switched on and off from the interface, so their effect can be observed directly.

### 2.2.1. Gaussian Smoothing

Gaussian smoothing is a linear spatial filter: every pixel is replaced by a weighted average of its neighbors, where the weights follow a two-dimensional Gaussian function [1]:

$$G(x,y)=\frac{1}{2\pi\sigma^{2}}\,\exp\left(-\frac{x^{2}+y^{2}}{2\sigma^{2}}\right)$$

The filter is applied as a convolution of the image with a 5×5 kernel (σ ≈ 1.1). It reduces sensor noise, which is especially strong in dark images. This matters because the next step (CLAHE) increases the contrast of the image, and without smoothing it would amplify the noise together with the details.

### 2.2.2. Histogram Equalization and CLAHE

The histogram of an image shows how many pixels have each intensity value. A dark image has a histogram crowded into the low intensities. Histogram equalization spreads the intensities over the full range with the transformation [1]:

$$s_k=(L-1)\sum_{j=0}^{k}p_r(r_j)$$

where pᵣ(rⱼ) is the normalized histogram and L = 256 is the number of gray levels. Global equalization uses a single mapping for the whole image, so it can over-enhance some regions and amplify noise in flat areas.

Contrast Limited Adaptive Histogram Equalization (CLAHE) [4], [5] solves these problems by dividing the image into 8×8 tiles and equalizing each tile separately. The histogram of each tile is clipped at a limit (clip limit = 2.0) before equalization, which limits how much the contrast (and the noise) can be amplified. The tile mappings are joined with bilinear interpolation so that no tile borders are visible. To avoid changing the colors, CLAHE is applied only to the lightness channel L of the CIELAB color space, and the image is converted back to BGR afterwards.

### 2.2.3. Gamma (Power-Law) Transformation

The power-law transformation changes the brightness of the image non-linearly [1]. In the application it is implemented as:

$$s=255\left(\frac{r}{255}\right)^{1/\gamma}$$

With γ > 1 the dark intensities are stretched and the image becomes brighter; with γ < 1 the image becomes darker. (In the textbook form s = c·r^γ the exponent is used directly; here 1/γ is used so that the slider in the interface brightens the image when it is moved to the right.) Since the mapping depends only on the pixel value, it is computed once for the 256 possible values and applied with a lookup table, which is very fast. The γ value can be changed between 0.4 and 2.5 in the interface.

## 2.3. Human Pose Estimation with MediaPipe

Human pose estimation is the problem of finding the positions of the body joints in an image. Classical methods tried to do this with hand-designed features; modern methods use convolutional neural networks. Well-known examples are OpenPose [9], which detects the joints of many people at once using part affinity fields, and BlazePose [2], which is designed to run in real time on ordinary computers and phones.

In this project, the MediaPipe Pose Landmarker [3], [6], which is based on BlazePose, is used. It works in two stages:

1. A **detector** finds the region of the image that contains the person.
2. A **landmark model** looks only at that region and predicts 33 body landmarks (Figure 2a). For every landmark it returns the x and y coordinates and a **visibility** value between 0 and 1 that tells how likely it is that the point is visible and not occluded.

In video mode, the region found in the previous frame is used to locate the person in the next frame, so the detector does not have to run on every frame. This makes video processing faster and the landmarks steadier. The "full" model (about 9 MB) is used. Only the body landmarks (shoulders, elbows, wrists, hips, knees, ankles, feet) are used for the angle calculations; the face points are ignored.

![Figure 2](figures/fig_landmarks_angles.png)
**Figure 2.** (a) The 33 body landmarks found by MediaPipe and their index numbers; (b) the joint angles measured from these landmarks (Warrior II pose; the yellow line is the vertical reference for the torso tilt)

## 2.4. Joint-Angle Features

The landmark coordinates themselves cannot be used to recognize a pose, because they change with the person's position, size and distance from the camera. Joint angles, on the other hand, do not depend on these: a bent knee has the same angle whether the person stands near or far, on the left or on the right of the image. Therefore, the poses are described with angles.

For three landmarks A, B and C, the angle at the middle point B is found from the dot product of the vectors BA and BC:

$$\theta=\arccos\left(\frac{\vec{BA}\cdot\vec{BC}}{\|\vec{BA}\|\;\|\vec{BC}\|}\right)$$

An angle of 180° means a fully straight joint, and small angles mean a strongly bent joint. Ten features are calculated for every frame:

| Feature | Points (A – B – C) | Meaning |
|---|---|---|
| Left / right elbow | shoulder – elbow – wrist | straight or bent arm |
| Left / right shoulder | hip – shoulder – elbow | how far the arm is raised from the body |
| Left / right hip | shoulder – hip – knee | angle between torso and thigh |
| Left / right knee | hip – knee – ankle | straight or bent leg |
| Torso tilt | hip centre → shoulder centre, measured from the vertical | 0° = upright, 90° = horizontal, 180° = upside down |
| Leg tilt | hip centre → ankle centre, measured from the downward vertical | 0° = standing, 90° = lying |

**Table 1.** Angle features used for classification

The two orientation features are needed because some poses have almost the same joint angles but a different position in space. For example, in both Triangle and Boat the legs are straight and the hips are strongly bent, but in Triangle the person stands, while in Boat the person sits with the legs raised. Each feature also gets a visibility value, which is the smallest visibility of the three landmarks used to calculate it.

## 2.5. Rule-Based Pose Classification

Each of the ten poses is described as a list of **rules**. A rule gives the ideal range of one feature, a weight that shows how important the rule is, and the correction tips to show when the angle is too small or too large. The ideal ranges were determined from yoga literature [10] and from example photographs. The main rules are summarized in Table 2.

| Pose | Sanskrit name | Camera | Main rules (degrees) |
|---|---|---|---|
| Mountain | Tāḍāsana | front | torso 0–15, knees 165–180, hips 165–180, shoulders 0–30 |
| Tree | Vṛkṣāsana | front | standing knee 165–180, bent knee 20–75, bent hip 100–160, torso 0–15 |
| Warrior II | Vīrabhadrāsana II | front | front knee 80–115, back knee 160–180, shoulders 75–105, elbows 160–180 |
| Triangle | Utthita Trikoṇāsana | front | torso 40–100, knees 160–180, front hip 25–80, shoulders 75–125 |
| Chair | Utkaṭāsana | side | knees 90–140, hips 70–125, torso 10–45, shoulders 80–180 |
| Plank | Phalakāsana | side | torso 65–100, legs 65–100, hips 160–180, elbows 160–180 |
| Downward Dog | Adho Mukha Śvānāsana | side | torso 110–170, hips 45–100, shoulders 145–180, knees 150–180 |
| Cobra | Bhujaṅgāsana | side | torso 10–80, legs 70–100, hips 100–165, shoulders 0–50 |
| Bridge | Setu Bandha Sarvāṅgāsana | side | knees 60–115, hips 150–180, torso 95–155 |
| Boat | Nāvāsana | side | hips 50–100, torso 20–60, legs 100–160, knees 140–180 |

**Table 2.** Pose library: Sanskrit names, recommended camera view and main angle rules

**Rule score.** If the measured angle is inside the ideal range, the rule scores 1. If it is outside, the score decreases linearly with the distance d from the range and reaches 0 at a tolerance T (Figure 3):

$$s=\max\left(0,\;1-\frac{d}{T}\right)$$

**Pose score.** The rule scores are combined in a weighted average. The weight of each rule is multiplied by a visibility factor computed from the visibility v of its joint, so that joints hidden from the camera (for example the far arm in a side view) count less or not at all:

$$v'=\min\left(1,\;\max\left(0,\;\frac{v-0.3}{0.4}\right)\right)$$

The pose score is then:

$$S=\frac{\sum_{i} w_i\,v'_i\,s_i}{\sum_{i} w_i\,v'_i}\cdot C\cdot G$$

Here C is a coverage factor that lowers the score when more than half of the rule weight is hidden, and G is the **orientation gate**: the product of the scores of the torso-tilt and leg-tilt rules. The gate is used because a wrong body orientation must reduce the whole score, not only one term of the average; otherwise a sitting Boat could be confused with a standing Triangle.

**Either side.** Poses such as Tree, Warrior II and Triangle can be performed with the left or the right leg in front. Their rules are written for "side A" and "side B", and both assignments (A = left, B = right and A = right, B = left) are tried; the better one is kept.

**Two tolerances.** Deciding *which* pose is performed uses a forgiving tolerance (T = 40°), because a pose performed imperfectly is still the same pose. Grading *how well* it is performed uses a strict tolerance (T = 25°). In this way an imperfect Chair is still recognized as Chair, but it receives a lower form score and correction tips.

The pose with the highest score is selected. If the highest score is below 0.65, the frame is labelled "Unknown / transition", which happens for example while the user is moving between two poses.

![Figure 3](figures/fig_rule_score.png)
**Figure 3.** Rule score as a function of the measured angle (front knee of Warrior II, ideal range 80°–115°)

## 2.6. Form Evaluation and Coaching Feedback

After the pose is recognized, its rules are evaluated again with the strict tolerance. The result is shown in three ways:

- **Form score:** the pose score S as a percentage, shown on a colored bar (green ≥ 80 %, orange ≥ 60 %, red below).
- **Joint colors:** every joint is drawn green if its rule score is at least 0.8 and red otherwise, and its measured angle is written next to it.
- **Tips:** for each failed rule, the tip for "too small" or "too large" is selected, for example "Bend your front (left) knee more – aim for 90 degrees". The tips are sorted by how much they lower the score, and the three most important ones are shown. Joints that are not visible to the camera never produce a tip.

In addition, the user can select a **target pose** from a menu. In this "coach mode", the selected pose is always evaluated, even if another pose is recognized, so the user can practice one specific pose.

## 2.7. Temporal Smoothing in Video Mode

In a video, the landmark positions change by a few pixels from frame to frame even when the person stands still. This makes the angles, the joint colors and the form score flicker. To prevent this, every angle is filtered with an exponential moving average (EMA):

$$y[n]=\alpha\,x[n]+(1-\alpha)\,y[n-1],\qquad \alpha=0.35$$

This is a first-order recursive (IIR) low-pass filter with the transfer function

$$H(z)=\frac{\alpha}{1-(1-\alpha)\,z^{-1}}$$

Its pole is at z = 0.65, and its −3 dB cut-off frequency is about 2.1 Hz at 30 frames per second, so the jitter (fast changes) is suppressed while the real movements of the body (slow changes) are still followed with a delay of only a few frames. The filter is reset whenever a new video is started or the person is lost.

## 2.8. Graphical User Interface and Standalone Executable

The interface (Appendix-1) was written with the CustomTkinter library. The left panel contains the input buttons, the target-pose menu, the preprocessing options and the display options. The middle area shows the image with the skeleton drawn on it. The right panel shows the recognized pose with its Sanskrit name and meaning, the three best-matching poses, the form score, the tips and a table of measured and ideal angles. Images and videos are read and processed with OpenCV [8]; snapshots of the annotated image can be saved.

For the standalone program, PyInstaller was used to pack the Python interpreter, all libraries and the MediaPipe model into a single EXE file (about 125 MB), which runs on a Windows computer without installing Python or any library. Two problems were solved during packaging: the native MediaPipe library had to be placed at the exact path where MediaPipe looks for it, and the model file is loaded into memory as bytes instead of by its file path, so that the program also works when the Windows user name contains non-English characters (such as Turkish letters).

# 3. RESULTS

The application was first tested with **synthetic angle data**. For each pose, 200 angle sets were generated by adding random errors to the centers of its ideal ranges, and the sets were classified. With errors of up to ±10° all 2000 sets were classified correctly (100 %); with errors of up to ±20°, 93.7 % were classified correctly. This shows that the rules of the different poses do not overlap too much.

Then the application was tested on **18 real photographs** collected from the web (14 photographs of the supported poses and 4 photographs of other poses that the program does not know). The results are shown in Figure 4 and Figure 5. All 14 photographs of the supported poses were classified correctly, with form scores between 78 % and 100 %. Of the 4 unsupported poses, Crow pose and a seated stretch were correctly labelled "Unknown", while Wheel pose (Ūrdhva Dhanurāsana) and Extended Puppy pose were classified as Downward Dog. The overall accuracy is therefore 16 / 18 = 88.9 %.

The form scores also behave as expected. The deep Chair pose with the arms forward received 79 % and the tip "Don't sink too low – thighs at most parallel to the floor", because the knees were at 74°–76° while the ideal range is 90°–140°. The forearm plank received 78 % and the tip "Straighten your right arm", because the rules describe the high plank with straight arms. One of the Triangle photographs actually shows the revolved (twisted) variant of the pose; it was still recognized as Triangle, because the leg and arm angles are almost the same in two dimensions.

![Figure 4](figures/fig_results_grid.png)
**Figure 4.** Results on the real photographs (green title: correct, red title: wrong; joint colors show the form evaluation)

![Figure 5](figures/fig_confusion.png)
**Figure 5.** Confusion matrix on the real photographs

To measure the effect of the **image preprocessing**, the brightness of the 14 pose photographs was reduced to 25 %, 12 % and 6 % of the original and Gaussian noise (σ = 3) was added, simulating a dark room. Each darkened image was processed with four different settings (Table 3).

| Brightness | No preprocessing | CLAHE only | Gamma only (γ = 2.0) | Blur + CLAHE + γ = 1.8 |
|---|---|---|---|---|
| 100 % | 14 / 14 | 14 / 14 | 14 / 14 | 14 / 14 |
| 25 % | 13 / 13 | 13 / 12 | 12 / 12 | **14 / 14** |
| 12 % | 10 / 9 | 10 / 10 | 11 / 11 | **12 / 11** |
| 6 % | 1 / 1 | 3 / 3 | 7 / 6 | **9 / 9** |

**Table 3.** Low-light test: number of photographs in which a person was detected / number classified correctly (out of 14)

At 6 % brightness, the network finds the person in only 1 of the 14 unprocessed images, but in 9 of them when Gaussian smoothing, CLAHE and gamma correction are applied together. Figure 6 shows one of these images together with its histogram. The histogram of the dark image is squeezed into the first 20 gray levels; CLAHE spreads it only a little, because it limits the contrast; gamma correction moves it to the middle of the range; and the combination gives the best result. At 25 % brightness, CLAHE alone and gamma alone even lowered the number of correct classifications slightly (from 13 to 12), because they amplified the added noise together with the image; smoothing the image first prevents this. On normal images (100 %) the preprocessing does not change any result.

![Figure 6](figures/fig_low_light.png)
**Figure 6.** Effect of the preprocessing on an image darkened to 6 % brightness, and the corresponding gray-level histograms

The **video mode** was tested with a video built from the 14 pose photographs, each shown for 2 seconds at 30 frames per second with new random noise in every frame, so that the landmarks move slightly from frame to frame as in a real video. The pose that was recognized in most frames of each 2-second segment was correct for all 14 segments. To test the EMA filter in the worst case, the noise was increased (σ = 20) and the detector was run independently on every frame. As Figure 7 shows, the filter reduced the standard deviation of the front-knee angle from 1.37° to 0.66°, about 52 %, while keeping the average value unchanged.

![Figure 7](figures/fig_ema.png)
**Figure 7.** Front-knee angle of a Warrior II image over 3 seconds of noisy frames, before and after EMA smoothing

The **processing time** of one frame (pose detection, angle calculation and classification) is about 14 ms on the CPU of the development computer (no graphics card is used) for a 678×452 image, which allows more than 60 frames per second; the application therefore works in real time. The core of the angle and rule calculation is shown below:

```python
def joint_angle(a, b, c):
    ba, bc = a - b, c - b
    cos = np.clip(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc)), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))

def _rule_score(value, lo, hi, tol=TOL):
    dist = lo - value if value < lo else value - hi if value > hi else 0.0
    return max(0.0, 1.0 - dist / tol)
```

# 4. EVALUATION OF RESULTS

In this project, an application that recognizes ten yoga and Pilates poses and evaluates how correctly they are performed was developed by combining classical image processing with a modern pose-estimation network. All photographs of the supported poses were classified correctly, the video test was fully correct, and the application runs in real time as a standalone program.

The low-light test showed clearly that image preprocessing is still important when a deep network is used: on very dark images, the combination of Gaussian smoothing, CLAHE and gamma correction increased the number of detected persons from 1 to 9 out of 14. The test also confirmed the theory: CLAHE limits contrast amplification and works locally, gamma correction brightens globally, and noise must be reduced before contrast is increased, otherwise the noise is enhanced together with the image.

The main advantage of the rule-based method is that it needs no training data and every decision can be explained: the program does not only say that the pose is wrong, it says which joint is wrong, by how many degrees and how to correct it. This is exactly what a coach does, and it would be difficult to achieve with a "black-box" classifier. Using two tolerances, one for recognition and one for grading, made the program forgiving in recognizing imperfect poses but strict in grading them.

The method also has limitations:

- **Unknown but similar poses:** the program can only reject an unknown pose if its angles do not fit any rule. Wheel and Extended Puppy pose look very similar to Downward Dog from the side (an inverted V shape with straight arms), and in two dimensions the program cannot see whether the person faces the floor or the ceiling, so both were classified as Downward Dog.
- **Camera view:** the angles are measured in the image plane, so they are only correct when the camera views the body from the intended direction (from the front for standing poses, from the side for floor poses). This direction is shown in the interface for every pose.
- **Small test set:** the ranges were tuned and tested on a small number of photographs, most of which show poses performed by experienced practitioners. A larger test with beginners would give a more reliable estimate of the accuracy.
- **Single person:** only the most prominent person in the image is analyzed.

As future work, the angle ranges could be learned from a large labelled dataset such as Yoga-82 [7] instead of being set by hand, a "none of these" class could be trained to reject unknown poses, the 3D world coordinates that MediaPipe also provides could be used to reduce the dependence on the camera view, and more poses and pose sequences (such as the Sun Salutation) could be added, together with spoken feedback.

# 5. AI USAGE

This project was developed in collaboration with an AI assistant, Claude (model Claude Opus 5.5, developed by Anthropic), used through the Claude Code programming environment. In the spirit of academic honesty, the division of the work is described below.

**Contribution of the AI assistant.** The AI assistant wrote the large majority of the source code of the application: the preprocessing and pose-detection module, the joint-angle calculations, the pose library with its angle ranges and coaching tips, the classifier, the graphical user interface, the batch-evaluation script and the PyInstaller build configuration. It also proposed and designed the main parts of the algorithm described in Section 2: the rule-based angle-matching method, the visibility weighting, the orientation gate that separates poses with similar joint angles, the use of two tolerances for recognition and grading, and the EMA filter for video. During testing, it designed and ran the synthetic robustness test, the low-light preprocessing experiment and the video test, generated the figures of this report, and tuned the angle ranges according to the test results. It found and fixed several problems: errors that only appeared in the packaged EXE (a missing library and a file-path problem with non-English characters), poses that were matched incorrectly (lying and sitting poses matched as Tree, Boat confused with Cobra), coaching tips given for joints the camera could not see, and two test photographs whose labels were wrong. It also wrote the first draft of this report.

**Contribution of the student.** I selected the project topic and defined the requirements and features of the application, such as showing the Sanskrit names of the poses, supporting video input and preparing a standalone program. I collected and labelled the test photographs for every pose, ran the application, reported the problems I observed, and decided how the project was organized and published. I reviewed the results of every test, directed the changes, and reviewed and edited this report. I have studied the code and the methods described here, I am able to explain how every part of the application works, and I take full responsibility for the content of this project.

# 6. REFERENCES

[1] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.

[2] V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang and M. Grundmann, "BlazePose: On-device Real-time Body Pose tracking," arXiv:2006.10204, 2020.

[3] C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines," arXiv:1906.08172, 2019.

[4] K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.

[5] S. M. Pizer et al., "Adaptive histogram equalization and its variations," *Computer Vision, Graphics, and Image Processing*, vol. 39, no. 3, pp. 355–368, 1987.

[6] Google AI Edge, "Pose landmark detection guide (MediaPipe Pose Landmarker)." [Online]. Available: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

[7] M. Verma, S. Kumawat, Y. Nakashima and S. Raman, "Yoga-82: A New Dataset for Fine-grained Classification of Human Poses," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2020.

[8] G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.

[9] Z. Cao, G. Hidalgo, T. Simon, S.-E. Wei and Y. Sheikh, "OpenPose: Realtime Multi-Person 2D Pose Estimation Using Part Affinity Fields," *IEEE Trans. Pattern Analysis and Machine Intelligence*, vol. 43, no. 1, pp. 172–186, 2021.

[10] B. K. S. Iyengar, *Light on Yoga*. New York, NY, USA: Schocken Books, 1979.

[11] M. Sezgin, *EEE 451 Digital Image Processing Lecture Notes*, İstanbul Ticaret University, 2026.

# 7. APPENDICES

## Appendix-1. GUI Interface

![Figure 8](figures/gui_annotated.png)
**Figure 8.** GUI interface

1. **Open image** – selects a photograph (JPG, PNG, BMP, WEBP, AVIF, TIFF, GIF).
2. **Open video** – plays and analyzes a video file frame by frame.
3. **Start webcam** – analyzes the live camera image (mirrored); **Stop** ends the video or webcam.
4. **Save snapshot** – saves the annotated image.
5. **Target pose** – "Auto-detect" recognizes the pose; selecting a pose switches to coach mode.
6. **Preprocessing** – Gaussian denoising and CLAHE contrast enhancement.
7. **Gamma** – gamma correction slider (0.4 – 2.5).
8. **Display** – shows the preprocessed image instead of the original; shows or hides the angle values.
9. Image area with the detected skeleton; green joints are correct, red joints need correction.
10. Recognized pose and the three best-matching poses with their scores.
11. Sanskrit name, its meaning and the recommended camera view.
12. Form score bar.
13. Coaching tips.
14. Table of measured angles, ideal ranges and OK / X results.

## Appendix-2. Python Code

[[CODE]]

## Appendix-3. Applied Results

![Figure 9](figures/gui_coach.png)
**Figure 9.** Coach mode: the Chair photograph evaluated against the selected target pose Warrior II

![Figure 10](figures/gui_dark_off.png)
**Figure 10.** Boat photograph darkened to 6 % brightness, without preprocessing: no person is detected

![Figure 11](figures/gui_dark_on.png)
**Figure 11.** The same image with Gaussian denoising, CLAHE and γ = 1.8 (preprocessed view shown): the pose is recognized as Boat with an 85 % form score
