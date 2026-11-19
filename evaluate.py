"""Batch evaluation on a folder of labelled photos.

Folder layout (one sub-folder per pose, name = English pose name):
    test_images/
        mountain/  tree/  warrior_ii/  triangle/  chair/
        plank/  downward_dog/  cobra/  bridge/  boat/
        other/        <- optional: non-yoga photos, should come out "Unknown"

Usage:
    python evaluate.py [test_images] [--clahe] [--gamma 1.2] [--out results]

Writes annotated images + results.csv into the output folder and prints the
accuracy and the confusion matrix (rows = true pose, columns = predicted).
"""
import argparse
import csv
import os
import re

from pose_detector import PoseDetector, preprocess, resize_max
from angles import compute_features
from classifier import classify, evaluate_pose, UNKNOWN
from poses import POSE_NAMES
from app import draw_overlay, imread_unicode, imwrite_unicode

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
ALIASES = {"warrior2": "Warrior II", "downdog": "Downward Dog", "other": UNKNOWN, "none": UNKNOWN}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def folder_to_pose(folder):
    key = norm(folder)
    if key in ALIASES:
        return ALIASES[key]
    for name in POSE_NAMES:
        if norm(name) == key:
            return name
    return None


def short(name):
    return "Unknown" if name == UNKNOWN else name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="test_images")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    detector = PoseDetector()
    os.makedirs(args.out, exist_ok=True)
    rows, labels = [], [*POSE_NAMES, UNKNOWN]
    confusion = {t: {p: 0 for p in labels} for t in labels}

    for sub in sorted(os.listdir(args.folder)):
        path = os.path.join(args.folder, sub)
        if not os.path.isdir(path):
            continue
        truth = folder_to_pose(sub)
        if truth is None:
            print(f"skipping folder '{sub}' (not a known pose name)")
            continue
        for fn in sorted(os.listdir(path)):
            if not fn.lower().endswith(IMAGE_EXT):
                continue
            img = imread_unicode(os.path.join(path, fn))
            if img is None:
                print(f"  cannot read {fn}")
                continue
            img = resize_max(img)
            pre = preprocess(img, args.denoise, args.clahe, args.gamma)
            points, vis = detector.detect(pre)
            if points is None:
                pred, conf, form, tips, annotated = "No person", 0.0, None, [], img
            else:
                feats, fvis = compute_features(points, vis)
                best, _ = classify(feats, fvis)
                pred, conf = best.name, best.score
                target = evaluate_pose(truth, feats, fvis) if truth != UNKNOWN else None
                form = target.score if target else None
                tips = target.tips() if target else []
                annotated = draw_overlay(img, points, vis, target or best)
            if pred in confusion[truth]:
                confusion[truth][pred] += 1
            ok = pred == truth
            mark = "OK " if ok else "XX "
            form_txt = "" if form is None else f"  form {form:4.0%}"
            print(f"{mark}{sub}/{fn:<28} -> {short(pred):<13} {conf:4.0%}{form_txt}"
                  + (f"  | {tips[0]}" if tips else ""))
            imwrite_unicode(os.path.join(args.out, f"{sub}__{os.path.splitext(fn)[0]}.jpg"), annotated)
            rows.append([sub, fn, short(truth), short(pred), f"{conf:.3f}",
                         "" if form is None else f"{form:.3f}", " / ".join(tips)])

    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["folder", "file", "true", "predicted", "confidence", "form_score", "tips"])
        w.writerows(rows)

    if not rows:
        print("no images found")
        return
    correct = sum(r[2] == r[3] for r in rows)
    print(f"\nAccuracy: {correct}/{len(rows)} = {correct / len(rows):.1%}")

    used = [l for l in labels if sum(confusion[l].values()) or any(confusion[t][l] for t in labels)]
    abbrev = {l: short(l)[:6] for l in used}
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(" " * 14 + "".join(f"{abbrev[l]:>8}" for l in used))
    for t in used:
        if sum(confusion[t].values()):
            print(f"{short(t):<14}" + "".join(f"{confusion[t][p]:>8}" for p in used))
    detector.close()


if __name__ == "__main__":
    main()
