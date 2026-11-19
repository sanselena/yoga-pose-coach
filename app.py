"""Yoga Pose Coach - EEE 451 Digital Image Processing project (#140).

Classifies yoga / Pilates poses from an image, a video file or the webcam
and evaluates whether they are performed correctly using joint angles.
"""
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image

from pose_detector import PoseDetector, preprocess, resize_max, LM, SKELETON
from angles import compute_features, FeatureSmoother, JOINTS, LABELS
from classifier import classify, evaluate_pose, UNKNOWN
from poses import POSES, POSE_NAMES

AUTO = "Auto-detect"
GREEN, RED, GREY, WHITE = (80, 200, 80), (60, 60, 230), (160, 160, 160), (255, 255, 255)

# feature -> landmark where its colour/angle is drawn
FEATURE_LANDMARK = {name: abc[1] for name, abc in JOINTS.items()}


IMAGE_EXT = (".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".avif", ".tif", ".tiff", ".gif")


def imread_unicode(path):
    """cv2.imread fails on non-ASCII Windows paths; decode from bytes instead.
    Formats OpenCV can't decode (e.g. AVIF) fall back to Pillow."""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        try:
            with Image.open(path) as pil:
                img = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    return img


def imwrite_unicode(path, img):
    ext = "." + path.rsplit(".", 1)[-1] if "." in path else ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def draw_overlay(frame, points, vis, result, show_angles=True):
    out = frame.copy()
    h, w = out.shape[:2]
    thick = max(2, int(round(max(h, w) / 400)))

    for a, b in SKELETON:
        if vis[LM[a]] > 0.3 and vis[LM[b]] > 0.3:
            pa = tuple(int(v) for v in points[LM[a]])
            pb = tuple(int(v) for v in points[LM[b]])
            cv2.line(out, pa, pb, WHITE, thick, cv2.LINE_AA)

    rule_by_feat = {}
    if result is not None:
        for r in result.rules:
            # keep the worst rule per joint
            if r.feature not in rule_by_feat or r.score < rule_by_feat[r.feature].score:
                rule_by_feat[r.feature] = r

    for feat, lm_name in FEATURE_LANDMARK.items():
        idx = LM[lm_name]
        if vis[idx] < 0.3:
            continue
        p = tuple(int(v) for v in points[idx])
        r = rule_by_feat.get(feat)
        colour = GREY if r is None or r.weight == 0 else (GREEN if r.ok else RED)
        cv2.circle(out, p, thick * 3, colour, -1, cv2.LINE_AA)
        cv2.circle(out, p, thick * 3, WHITE, 1, cv2.LINE_AA)
        if show_angles and r is not None and not np.isnan(r.value):
            txt = f"{r.value:.0f}"
            cv2.putText(out, txt, (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * thick / 2, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(out, txt, (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * thick / 2, colour, thick, cv2.LINE_AA)
    return out


class YogaApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Yoga Pose Coach - EEE 451")
        self.geometry("1280x760")
        self.minsize(1000, 620)

        self.detector = PoseDetector()
        self.smoother = FeatureSmoother()
        self.cap = None
        self.is_webcam = False
        self.frame_idx = 0
        self.still = None          # current still image (BGR), re-analysed on setting change
        self.annotated = None      # last annotated frame, for snapshots
        self.fps_t = time.perf_counter()

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # left: controls
        left = ctk.CTkFrame(self, width=220)
        left.grid(row=0, column=0, sticky="ns", padx=(10, 5), pady=10)
        ctk.CTkLabel(left, text="Input", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(12, 6))
        ctk.CTkButton(left, text="Open image", command=self.open_image).pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(left, text="Open video", command=self.open_video).pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(left, text="Start webcam", command=self.start_webcam).pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(left, text="Stop", fg_color="#8a3b3b", hover_color="#6e2f2f",
                      command=self.stop_stream).pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(left, text="Save snapshot", command=self.save_snapshot).pack(fill="x", padx=12, pady=(4, 14))

        ctk.CTkLabel(left, text="Target pose", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(6, 4))
        self.target_var = tk.StringVar(value=AUTO)
        ctk.CTkOptionMenu(left, values=[AUTO] + POSE_NAMES, variable=self.target_var,
                          command=lambda _: self.refresh_still(), dynamic_resizing=False,
                          width=196).pack(padx=12, pady=4)

        ctk.CTkLabel(left, text="Preprocessing", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(14, 4))
        self.denoise_var = tk.BooleanVar(value=False)
        self.clahe_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(left, text="Gaussian denoise", variable=self.denoise_var,
                        command=self.refresh_still).pack(anchor="w", padx=16, pady=3)
        ctk.CTkCheckBox(left, text="CLAHE contrast", variable=self.clahe_var,
                        command=self.refresh_still).pack(anchor="w", padx=16, pady=3)
        self.gamma_label = ctk.CTkLabel(left, text="Gamma: 1.00")
        self.gamma_label.pack(anchor="w", padx=16, pady=(6, 0))
        self.gamma = ctk.CTkSlider(left, from_=0.4, to=2.5, number_of_steps=42, command=self.on_gamma)
        self.gamma.set(1.0)
        self.gamma.pack(fill="x", padx=12, pady=(0, 6))

        ctk.CTkLabel(left, text="Display", font=ctk.CTkFont(size=16, weight="bold")).pack(pady=(10, 4))
        self.show_pre_var = tk.BooleanVar(value=False)
        self.show_angles_var = tk.BooleanVar(value=True)
        ctk.CTkSwitch(left, text="Show preprocessed", variable=self.show_pre_var,
                      command=self.refresh_still).pack(anchor="w", padx=16, pady=3)
        ctk.CTkSwitch(left, text="Show angles", variable=self.show_angles_var,
                      command=self.refresh_still).pack(anchor="w", padx=16, pady=3)

        # centre: image
        self.view = ctk.CTkLabel(self, text="Open an image, a video or start the webcam",
                                 fg_color=("gray85", "gray15"), corner_radius=8)
        self.view.grid(row=0, column=1, sticky="nsew", padx=5, pady=10)

        # right: results
        right = ctk.CTkFrame(self, width=330)
        right.grid(row=0, column=2, sticky="ns", padx=(5, 10), pady=10)
        right.grid_propagate(False)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(8, weight=1)

        self.pose_label = ctk.CTkLabel(right, text="-", wraplength=300,
                                       font=ctk.CTkFont(size=22, weight="bold"))
        self.pose_label.grid(row=0, column=0, pady=(14, 0), padx=12)
        self.sanskrit_label = ctk.CTkLabel(right, text="", wraplength=300,
                                           font=ctk.CTkFont(size=17, slant="italic"),
                                           text_color=("#8a5a00", "#f0b45a"))
        self.sanskrit_label.grid(row=1, column=0, padx=12)
        self.meaning_label = ctk.CTkLabel(right, text="", wraplength=300, font=ctk.CTkFont(size=12),
                                          text_color=("gray30", "gray70"))
        self.meaning_label.grid(row=2, column=0, padx=12)
        self.conf_label = ctk.CTkLabel(right, text="", wraplength=300, text_color=("gray30", "gray70"))
        self.conf_label.grid(row=3, column=0, pady=(2, 8))

        ctk.CTkLabel(right, text="Form score", font=ctk.CTkFont(size=14, weight="bold")).grid(row=4, column=0)
        self.score_bar = ctk.CTkProgressBar(right, height=16)
        self.score_bar.set(0)
        self.score_bar.grid(row=5, column=0, sticky="ew", padx=16, pady=(4, 0))
        self.score_label = ctk.CTkLabel(right, text="0 %", font=ctk.CTkFont(size=18, weight="bold"))
        self.score_label.grid(row=6, column=0, pady=(0, 6))

        self.tips_box = ctk.CTkTextbox(right, height=120, wrap="word", font=ctk.CTkFont(size=13))
        self.tips_box.grid(row=7, column=0, sticky="ew", padx=10, pady=4)

        self.table_box = ctk.CTkTextbox(right, wrap="none", font=ctk.CTkFont(family="Consolas", size=12))
        self.table_box.grid(row=8, column=0, sticky="nsew", padx=10, pady=(4, 10))

        self.status = ctk.CTkLabel(self, text="Ready", anchor="w", text_color=("gray30", "gray70"))
        self.status.grid(row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 6))

    def on_gamma(self, value):
        self.gamma_label.configure(text=f"Gamma: {value:.2f}")
        self.refresh_still()

    def _set_text(self, box, text):
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state="disabled")

    # ------------------------------------------------------------------ analysis
    def analyse(self, frame, timestamp_ms=None):
        """Full pipeline for one frame; updates the GUI and returns the annotated image."""
        frame = resize_max(frame)
        pre = preprocess(frame, self.denoise_var.get(), self.clahe_var.get(), self.gamma.get())
        points, vis = self.detector.detect(pre, timestamp_ms)
        base = pre if self.show_pre_var.get() else frame

        if points is None:
            self.smoother.reset()
            self._show_results(None, None, None)
            return base

        feats, fvis = compute_features(points, vis)
        if timestamp_ms is not None:
            feats = self.smoother(feats)

        best, ranking = classify(feats, fvis)
        target = self.target_var.get()
        if target != AUTO:
            shown = evaluate_pose(target, feats, fvis)    # coach mode: always judge the chosen pose
        else:
            shown = best if best.name != UNKNOWN else None

        self._show_results(best, shown, ranking)
        return draw_overlay(base, points, vis, shown, self.show_angles_var.get())

    def _show_results(self, best, shown, ranking):
        self._show_name(None if best is None else best.name)
        if best is None:
            self.pose_label.configure(text="No person detected")
            self.conf_label.configure(text="")
            self.score_bar.set(0)
            self.score_label.configure(text="-")
            self._set_text(self.tips_box, "Make sure your whole body is in the frame.")
            self._set_text(self.table_box, "")
            return

        top3 = "   ".join(f"{r.name} {r.score:.0%}" for r in ranking[:3])
        self.conf_label.configure(text=top3)

        if shown is None:
            self.score_bar.set(0)
            self.score_label.configure(text="-")
            self._set_text(self.tips_box, "Pose not recognised. Hold one of the supported poses, "
                                          "or choose a target pose on the left.")
            self._set_text(self.table_box, "")
            return

        score = shown.score
        self.score_bar.set(score)
        self.score_bar.configure(progress_color="#3fa34d" if score >= 0.8 else
                                 "#d9a23a" if score >= 0.6 else "#c94040")
        label = f"{score:.0%}"
        if self.target_var.get() != AUTO:
            label += f"  ({shown.name})"
        self.score_label.configure(text=label)

        tips = shown.tips()
        self._set_text(self.tips_box, "\n".join(f"- {t}" for t in tips) if tips else "Great form - hold it!")

        lines = [f"{'Joint':<15}{'Angle':>6}  {'Ideal':>9}", "-" * 34]
        for r in shown.rules:
            if r.weight == 0:
                continue
            val = "  -" if np.isnan(r.value) else f"{r.value:5.0f}"
            mark = "OK" if r.ok else "X"
            lines.append(f"{LABELS.get(r.feature, r.feature):<15}{val:>6}  {r.lo:>3.0f}-{r.hi:<3.0f}  {mark}")
        self._set_text(self.table_box, "\n".join(lines))

    def _show_name(self, name):
        info = POSES.get(name)
        self.pose_label.configure(text=name or "-")
        if info is None:
            self.sanskrit_label.configure(text="")
            self.meaning_label.configure(text="")
            return
        self.sanskrit_label.configure(text=info["sanskrit"])
        self.meaning_label.configure(
            text=f"{info['meaning']}, āsana = posture\nbest viewed from the {info['view']}")

    def display(self, bgr):
        self.annotated = bgr
        lw, lh = max(self.view.winfo_width(), 100), max(self.view.winfo_height(), 100)
        h, w = bgr.shape[:2]
        scale = min(lw / w, lh / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self._ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=size)
        self.view.configure(image=self._ctk_img, text="")

    # ------------------------------------------------------------------ inputs
    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", " ".join("*" + e for e in IMAGE_EXT)),
                                                     ("All files", "*.*")])
        if not path:
            return
        img = imread_unicode(path)
        if img is None:
            messagebox.showerror("Error", "Could not read this image.")
            return
        self.stop_stream()
        self.still = img
        self.refresh_still()
        self.status.configure(text=f"Image: {path}")

    def refresh_still(self):
        if self.still is not None and self.cap is None:
            self.display(self.analyse(self.still))

    def open_video(self):
        path = filedialog.askopenfilename(filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"),
                                                     ("All files", "*.*")])
        if path:
            self._start_capture(cv2.VideoCapture(path), webcam=False, name=path)

    def start_webcam(self):
        self._start_capture(cv2.VideoCapture(0, cv2.CAP_DSHOW), webcam=True, name="Webcam")

    def _start_capture(self, cap, webcam, name):
        self.stop_stream()
        if not cap.isOpened():
            messagebox.showerror("Error", f"Could not open {'the webcam' if webcam else 'the video'}.")
            return
        self.cap, self.is_webcam, self.frame_idx = cap, webcam, 0
        self.still = None
        self.smoother.reset()
        self.detector.reset_video()
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
        self.t0 = time.perf_counter()
        self.status.configure(text=f"Running: {name}")
        self._next_frame()

    def _next_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.stop_stream()
            self.status.configure(text="Video finished")
            return
        if self.is_webcam:
            frame = cv2.flip(frame, 1)                       # mirror, like a real mirror
            ts = (time.perf_counter() - self.t0) * 1000
        else:
            ts = self.frame_idx * 1000.0 / self.fps
        self.frame_idx += 1

        self.display(self.analyse(frame, ts))

        now = time.perf_counter()
        fps = 1.0 / max(now - self.fps_t, 1e-6)
        self.fps_t = now
        self.status.configure(text=f"{'Webcam' if self.is_webcam else 'Video'}  |  {fps:4.1f} FPS")
        self.after(1, self._next_frame)

    def stop_stream(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.status.configure(text="Stopped")

    def save_snapshot(self):
        if self.annotated is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path and imwrite_unicode(path, self.annotated):
            self.status.configure(text=f"Saved {path}")

    def on_close(self):
        self.stop_stream()
        self.detector.close()
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    YogaApp().mainloop()
