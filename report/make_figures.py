"""Generates every figure and number used in the project report.

Run from the project root:   .venv\\Scripts\\python report\\make_figures.py
Output: report/figures/*.png and report/figures/numbers.txt
"""
import glob
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from pose_detector import PoseDetector, preprocess, resize_max, LM, SKELETON
from angles import compute_features, FeatureSmoother, JOINTS
from classifier import classify, evaluate_pose, TOL, CLASSIFY_TOL, UNKNOWN
from poses import POSES, POSE_NAMES
from evaluate import folder_to_pose
from app import draw_overlay, imread_unicode, IMAGE_EXT

OUT = os.path.join("report", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "savefig.dpi": 200, "savefig.bbox": "tight"})
numbers = []
detector = PoseDetector()


def note(line):
    print(line)
    numbers.append(line)


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def labelled_files():
    out = []
    for f in sorted(glob.glob(os.path.join("test_images", "*", "*"))):
        if f.lower().endswith(IMAGE_EXT):
            truth = folder_to_pose(os.path.basename(os.path.dirname(f)))
            if truth is not None:
                out.append((f, truth))
    return out


FILES = labelled_files()
POSE_FILES = [(f, t) for f, t in FILES if t != UNKNOWN]
EXAMPLE = os.path.join("test_images", "warrior_ii", "images.jpg")


# ------------------------------------------------------------ 1. pipeline diagram
def fig_pipeline():
    # (title, detail, group)
    steps = [("Input", "image · video\nwebcam", 0),
             ("Preprocessing", "Gaussian blur\nCLAHE · gamma", 0),
             ("Pose estimation", "MediaPipe\n33 landmarks", 1),
             ("Feature extraction", "8 joint angles\ntorso / leg tilt", 1),
             ("Classification", "rule matching\n10 poses", 2),
             ("Form evaluation", "score · joint colours\ncoaching tips", 2)]
    groups = [("IMAGE PROCESSING", "#2f5d8a", "#eaf1f8"),
              ("POSE ANALYSIS", "#3d7a52", "#ebf5ee"),
              ("RECOGNITION & FEEDBACK", "#9a5b13", "#fbf2e6")]
    W, H, GAP = 2.0, 1.15, 0.55
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(13.5, 3.6))
    ax.set_xlim(-0.3, len(steps) * (W + GAP) - GAP + 0.3)
    ax.set_ylim(-1.35, 2.05)
    ax.axis("off")
    for g, (name, edge, fill) in enumerate(groups):
        x0 = 2 * g * (W + GAP) - 0.18
        ax.add_patch(FancyBboxPatch((x0, -0.22), 2 * W + GAP + 0.36, H + 0.95,
                                    boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fill, ec=edge, lw=1.0, ls=(0, (4, 3))))
        ax.text(x0 + 0.14, H + 0.55, name, color=edge, fontsize=8.5, weight="bold", va="center")
    for i, (title, detail, g) in enumerate(steps):
        x = i * (W + GAP)
        edge = groups[g][1]
        ax.add_patch(FancyBboxPatch((x, 0), W, H, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="white", ec=edge, lw=1.6))
        ax.text(x + 0.02, H, str(i + 1), color="white", fontsize=8, weight="bold", ha="center",
                va="center", bbox=dict(boxstyle="circle,pad=0.3", fc=edge, ec="white", lw=1.2))
        ax.text(x + W / 2, H - 0.25, title, fontsize=8.8, weight="bold", ha="center", va="center")
        ax.text(x + W / 2, 0.38, detail, fontsize=8.3, ha="center", va="center", color="#444",
                linespacing=1.4)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + W + GAP - 0.04, H / 2), xytext=(x + W + 0.04, H / 2),
                        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#333", mutation_scale=12))
    # video-only branch: temporal smoothing between feature extraction and classification
    fx = 3 * (W + GAP) + W / 2
    cx = 4 * (W + GAP) + W / 2
    bx = (fx + cx) / 2 - 0.95
    ax.add_patch(FancyBboxPatch((bx, -1.2), 1.9, 0.62, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="white", ec="#666", lw=1.2, ls=(0, (3, 2))))
    ax.text(bx + 0.95, -0.89, "EMA smoothing\n(video only)", fontsize=8, ha="center", va="center",
            color="#444", style="italic")
    ax.annotate("", xy=(bx, -0.89), xytext=(fx, -0.22),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#666", ls="--",
                                connectionstyle="angle,angleA=-90,angleB=180", mutation_scale=10))
    ax.annotate("", xy=(cx, -0.22), xytext=(bx + 1.9, -0.89),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#666", ls="--",
                                connectionstyle="angle,angleA=0,angleB=-90", mutation_scale=10))
    fig.savefig(os.path.join(OUT, "fig_pipeline.png"))
    plt.close(fig)


# ------------------------------------------------------------ 2. landmarks + angles
def fig_landmarks_and_angles():
    img = resize_max(imread_unicode(EXAMPLE))
    pts, vis = detector.detect(img)
    a = img.copy()
    for p, q in SKELETON:
        cv2.line(a, tuple(map(int, pts[LM[p]])), tuple(map(int, pts[LM[q]])), (255, 255, 255), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if i in range(1, 11):          # skip the face points except the nose
            continue
        c = tuple(map(int, p))
        cv2.circle(a, c, 4, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.putText(a, str(i), (c[0] + 5, c[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(a, str(i), (c[0] + 5, c[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)

    feats, fvis = compute_features(pts, vis)
    result = evaluate_pose("Warrior II", feats, fvis)
    b = draw_overlay(img, pts, vis, result)
    # draw the torso-tilt reference: vertical line through the hip centre
    hip = (pts[LM["LEFT_HIP"]] + pts[LM["RIGHT_HIP"]]) / 2
    sh = (pts[LM["LEFT_SHOULDER"]] + pts[LM["RIGHT_SHOULDER"]]) / 2
    cv2.line(b, tuple(map(int, hip)), (int(hip[0]), int(hip[1] - 1.3 * (hip[1] - sh[1]))), (0, 255, 255), 1, cv2.LINE_AA)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(rgb(a)); ax[0].set_title("(a) Detected body landmarks (MediaPipe indices)")
    ax[1].imshow(rgb(b)); ax[1].set_title("(b) Measured joint angles (degrees)")
    for x in ax:
        x.axis("off")
    fig.savefig(os.path.join(OUT, "fig_landmarks_angles.png"))
    plt.close(fig)
    note("Example Warrior II angles: " + ", ".join(f"{k}={v:.0f}" for k, v in feats.items()))


# ------------------------------------------------------------ 3. rule score function
def fig_rule_score():
    x = np.linspace(20, 180, 400)
    lo, hi = 80, 115

    def score(v, tol):
        d = np.where(v < lo, lo - v, np.where(v > hi, v - hi, 0))
        return np.clip(1 - d / tol, 0, 1)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x, score(x, TOL), label=f"form scoring (TOL = {TOL:.0f}°)", lw=2)
    ax.plot(x, score(x, CLASSIFY_TOL), "--", label=f"recognition (TOL = {CLASSIFY_TOL:.0f}°)", lw=2)
    ax.axvspan(lo, hi, color="green", alpha=0.12, label="ideal range (80°–115°)")
    ax.axhline(0.8, color="grey", ls=":", lw=1)
    ax.text(22, 0.82, "OK threshold 0.8", color="grey", fontsize=8)
    ax.set_xlabel("measured angle (degrees)")
    ax.set_ylabel("rule score")
    ax.set_title("Rule score for the front knee in Warrior II")
    ax.legend(fontsize=8, loc="lower center")
    fig.savefig(os.path.join(OUT, "fig_rule_score.png"))
    plt.close(fig)


# ------------------------------------------------------------ 4. low-light experiment
SETTINGS = {
    "No preprocessing": dict(),
    "CLAHE": dict(clahe=True),
    "Gamma (γ = 2.0)": dict(gamma=2.0),
    "Blur + CLAHE + γ = 1.8": dict(denoise=True, clahe=True, gamma=1.8),
}


def darken(img, level, rng):
    return np.clip(img.astype(np.float32) * level + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def experiment_low_light():
    rng = np.random.default_rng(0)
    rows = []
    for level in (1.0, 0.25, 0.12, 0.06):
        det = {k: 0 for k in SETTINGS}
        cls = {k: 0 for k in SETTINGS}
        for f, truth in POSE_FILES:
            img = resize_max(imread_unicode(f))
            dark = img if level == 1.0 else darken(img, level, rng)
            for k, s in SETTINGS.items():
                pts, vis = detector.detect(preprocess(dark, **s))
                if pts is not None:
                    det[k] += 1
                    cls[k] += classify(*compute_features(pts, vis))[0].name == truth
        rows.append((level, det, cls))
    n = len(POSE_FILES)
    note(f"\nLow-light experiment ({n} pose photos; detected / correctly classified):")
    note("brightness | " + " | ".join(SETTINGS))
    for level, det, cls in rows:
        note(f"{level:>9.0%} | " + " | ".join(f"{det[k]}/{n}, {cls[k]}/{n}" for k in SETTINGS))

    # figure on one image where preprocessing makes the difference
    rng = np.random.default_rng(1)
    for f, truth in POSE_FILES:
        img = resize_max(imread_unicode(f))
        dark = darken(img, 0.06, rng)
        found = {k: detector.detect(preprocess(dark, **s)) for k, s in SETTINGS.items()}
        if found["No preprocessing"][0] is None and found["Blur + CLAHE + γ = 1.8"][0] is not None:
            break
    aspect = dark.shape[0] / dark.shape[1]
    fig, ax = plt.subplots(2, 4, figsize=(14, 3.5 * aspect * 1.25 + 2.2), constrained_layout=True,
                           gridspec_kw={"height_ratios": [3.5 * aspect * 1.25, 1.6]})
    for i, (k, s) in enumerate(SETTINGS.items()):
        pre = preprocess(dark, **s)
        pts, vis = found[k]
        shown = pre if pts is None else draw_overlay(pre, pts, vis, None, show_angles=False)
        ax[0, i].imshow(rgb(shown))
        ax[0, i].set_title(f"{k}\n" + ("person detected" if pts is not None else "NO person detected"),
                           color="green" if pts is not None else "red", fontsize=10)
        ax[0, i].axis("off")
        gray = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
        ax[1, i].hist(gray.ravel(), bins=64, range=(0, 255), color="#4a6fa5")
        ax[1, i].set_xlim(0, 255)
        ax[1, i].set_yticks([])
        ax[1, i].set_xlabel("intensity")
    fig.suptitle(f"Low-light test image (brightness reduced to 6 %, noise σ = 3): {truth}", fontsize=11)
    fig.savefig(os.path.join(OUT, "fig_low_light.png"))
    plt.close(fig)


# ------------------------------------------------------------ 5. real-photo evaluation
def experiment_real_photos():
    labels = [*POSE_NAMES, UNKNOWN]
    conf = np.zeros((len(labels), len(labels)), int)
    tiles, lines = [], []
    for f, truth in FILES:
        img = resize_max(imread_unicode(f))
        pts, vis = detector.detect(img)
        if pts is None:
            pred, c, form, ann = UNKNOWN, 0, None, img
        else:
            feats, fvis = compute_features(pts, vis)
            best, _ = classify(feats, fvis)
            pred, c = best.name, best.confidence
            target = evaluate_pose(truth, feats, fvis) if truth != UNKNOWN else None
            form = target.score if target else None
            ann = draw_overlay(img, pts, vis, target or best, show_angles=False)
        conf[labels.index(truth), labels.index(pred)] += 1
        lines.append(f"{truth:<14} -> {pred:<22} conf {c:4.0%}" + ("" if form is None else f"  form {form:4.0%}"))
        h = 260
        t = cv2.resize(ann, (int(ann.shape[1] * h / ann.shape[0]), h))
        tiles.append((t, truth, pred, form))
    note(f"\nReal photos: {np.trace(conf)}/{conf.sum()} correct ({np.trace(conf) / conf.sum():.1%})")
    for l in lines:
        note("  " + l)

    short = [l.split(" /")[0].replace("Unknown", "Unknown") for l in labels]
    used = [i for i in range(len(labels)) if conf[i].sum() or conf[:, i].sum()]
    m = conf[np.ix_(used, used)]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(used)))
    ax.set_xticklabels([short[i] for i in used], rotation=45, ha="right")
    ax.set_yticks(range(len(used)))
    ax.set_yticklabels([short[i] for i in used])
    for r in range(len(used)):
        for c in range(len(used)):
            if m[r, c]:
                ax.text(c, r, m[r, c], ha="center", va="center", color="white" if m[r, c] > 1 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix on real photos")
    fig.savefig(os.path.join(OUT, "fig_confusion.png"))
    plt.close(fig)

    # grid of annotated results, one figure, 4 columns
    cols = 4
    rows = int(np.ceil(len(tiles) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(14, 3.3 * rows))
    for i, a in enumerate(ax.ravel()):
        a.axis("off")
        if i < len(tiles):
            t, truth, pred, form = tiles[i]
            a.imshow(rgb(t))
            ok = truth == pred
            ftxt = "" if form is None else f", form {form:.0%}"
            a.set_title(f"true: {truth.split(' /')[0]}\npred: {pred.split(' /')[0]}{ftxt}",
                        color="green" if ok else "red", fontsize=9)
    fig.savefig(os.path.join(OUT, "fig_results_grid.png"))
    plt.close(fig)


# ------------------------------------------------------------ 6. video + EMA
def experiment_video():
    """No webcam available: a test video is built from the photos (each held for
    2 s at 30 fps, fresh sensor noise every frame) and run through VIDEO mode."""
    rng = np.random.default_rng(2)
    detector.reset_video()
    smoother = FeatureSmoother()
    seg_correct, ts, fps, hold, size = 0, 0, 30, 60, 640
    for f, truth in POSE_FILES:
        img = resize_max(imread_unicode(f), size)
        # letterbox into a fixed-size frame (stretching would distort the angles)
        base = np.zeros((size, size, 3), np.uint8)
        y0, x0 = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
        base[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        smoother.reset()
        votes = []
        for k in range(hold):
            frame = np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
            pts, vis = detector.detect(frame, ts)
            ts += 1000 / fps
            if pts is None:
                continue
            feats, fvis = compute_features(pts, vis)
            votes.append(classify(smoother(feats), fvis)[0].name)
        if votes and max(set(votes), key=votes.count) == truth:
            seg_correct += 1
        else:
            note(f"  video miss: {truth} -> {max(set(votes), key=votes.count) if votes else 'none'}")
    note(f"\nVideo test: {seg_correct}/{len(POSE_FILES)} segments correct (majority vote over 2 s, 30 fps)")

    # EMA demo, worst case: independent per-frame detections (no tracker) + strong noise
    base = resize_max(imread_unicode(EXAMPLE))
    smoother.reset()
    raw_trace, smooth_trace = [], []
    for k in range(90):
        frame = np.clip(base + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)
        pts, vis = detector.detect(frame)
        if pts is None:
            continue
        feats, _ = compute_features(pts, vis)
        raw_trace.append(feats["R_knee"])
        smooth_trace.append(smoother(feats)["R_knee"])
    raw, sm = np.array(raw_trace), np.array(smooth_trace)
    note(f"EMA (alpha=0.35) on front knee angle, per-frame detection, noise sigma 20: "
         f"std raw {raw[10:].std():.2f} deg -> smoothed {sm[10:].std():.2f} deg")

    t = np.arange(len(raw)) / fps
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t, raw, lw=1, alpha=0.7, label="raw angle (per-frame landmarks)")
    ax.plot(t, sm, lw=2, label="EMA smoothed, α = 0.35")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("front knee angle (degrees)")
    ax.set_title("EMA smoothing of the Warrior II front-knee angle (noisy frames, σ = 20)")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(OUT, "fig_ema.png"))
    plt.close(fig)


# ------------------------------------------------------------ 7. speed
def experiment_speed():
    import time
    img = resize_max(imread_unicode(EXAMPLE))
    detector.detect(img)
    t = time.perf_counter()
    for _ in range(30):
        pts, vis = detector.detect(img)
        classify(*compute_features(pts, vis))
    note(f"\nSpeed: {(time.perf_counter() - t) / 30 * 1000:.1f} ms per frame (detection + features + "
         f"classification, IMAGE mode, {img.shape[1]}x{img.shape[0]}, CPU)")


if __name__ == "__main__":
    fig_pipeline()
    fig_landmarks_and_angles()
    fig_rule_score()
    experiment_real_photos()
    experiment_low_light()
    experiment_video()
    experiment_speed()
    with open(os.path.join(OUT, "numbers.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(numbers))
    detector.close()
