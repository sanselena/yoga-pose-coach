"""Takes the GUI screenshots used in the report (the window must be visible).

Run from the project root:   .venv\\Scripts\\python report\\gui_screenshots.py
"""
import os
import sys

import numpy as np
from PIL import ImageGrab, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import customtkinter as ctk
import app
from app import imread_unicode

OUT = os.path.join("report", "figures")


def grab(win):
    win.update()
    win.lift()
    win.attributes("-topmost", True)
    win.update()
    win.after(400)
    win.update()
    x, y = win.winfo_rootx(), win.winfo_rooty()
    return ImageGrab.grab((x, y, x + win.winfo_width(), y + win.winfo_height()))


def widget_corner(win, w):
    """Badge at the widget's top-right corner."""
    return (w.winfo_rootx() - win.winfo_rootx() + w.winfo_width() - 4,
            w.winfo_rooty() - win.winfo_rooty() + 4)


def panel_edge(win, w):
    """Badge at the right edge of the widget's parent panel, level with the widget
    (for labels whose text would otherwise be covered)."""
    p = w.master
    return (p.winfo_rootx() - win.winfo_rootx() + p.winfo_width() - 18,
            w.winfo_rooty() - win.winfo_rooty() + w.winfo_height() // 2)


def annotate(img, items):
    """Numbered badges: items = [(number, (cx, cy))]."""
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arialbd.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for n, (cx, cy) in items:
        d.ellipse((cx - 15, cy - 15, cx + 15, cy + 15), fill=(220, 40, 40), outline="white", width=2)
        d.text((cx, cy), str(n), fill="white", font=font, anchor="mm")
    return img


ctk.set_appearance_mode("dark")
win = app.YogaApp()
win.geometry("1280x760+20+20")
win.update()

# 1) auto mode on the "sloppy" chair photo
win.still = imread_unicode(os.path.join("test_images", "chair", "images.jpg"))
win.refresh_still()
win.status.configure(text="Image: chair.jpg")
shot = grab(win)
shot.save(os.path.join(OUT, "gui_auto.png"))

# numbered callouts for the appendix
left = win.view.master.winfo_children()[0]
buttons = [w for w in left.winfo_children() if isinstance(w, ctk.CTkButton)]
menus = [w for w in left.winfo_children() if isinstance(w, ctk.CTkOptionMenu)]
checks = [w for w in left.winfo_children() if isinstance(w, (ctk.CTkCheckBox, ctk.CTkSlider))]
switches = [w for w in left.winfo_children() if isinstance(w, ctk.CTkSwitch)]
items = [
    (1, widget_corner(win, buttons[0])), (2, widget_corner(win, buttons[1])),
    (3, widget_corner(win, buttons[2])), (4, widget_corner(win, buttons[4])),
    (5, widget_corner(win, menus[0])), (6, panel_edge(win, checks[0])),
    (7, widget_corner(win, checks[2])), (8, panel_edge(win, switches[0])),
    (9, widget_corner(win, win.view)), (10, panel_edge(win, win.pose_label)),
    (11, panel_edge(win, win.sanskrit_label)), (12, widget_corner(win, win.score_bar)),
    (13, widget_corner(win, win.tips_box)), (14, widget_corner(win, win.table_box)),
]
annotate(shot.copy(), items).save(os.path.join(OUT, "gui_annotated.png"))

# 2) coach mode: same photo judged as Warrior II
win.target_var.set("Warrior II")
win.refresh_still()
grab(win).save(os.path.join(OUT, "gui_coach.png"))
win.target_var.set(app.AUTO)

# 3) dark image with preprocessing switched on and the preprocessed view shown
img = app.resize_max(imread_unicode(os.path.join("test_images", "boat", "L5AuKbaqZKwmMGfj2kywrA.jpg")))
# brightest level at which the raw image fails but the preprocessed one works
for level in (0.08, 0.07, 0.06, 0.05, 0.04, 0.03):
    dark = np.clip(img.astype(np.float32) * level, 0, 255).astype(np.uint8)
    raw_found = win.detector.detect(dark)[0] is not None
    pre_found = win.detector.detect(app.preprocess(dark, True, True, 1.8))[0] is not None
    if not raw_found and pre_found:
        break
print(f"dark screenshot at {level:.0%} brightness")
win.still = dark
win.status.configure(text=f"Image: boat_dark.jpg (brightness reduced to {level:.0%})")
win.refresh_still()
grab(win).save(os.path.join(OUT, "gui_dark_off.png"))
win.denoise_var.set(True)
win.clahe_var.set(True)
win.gamma.set(1.8)
win.on_gamma(1.8)
win.show_pre_var.set(True)
win.refresh_still()
grab(win).save(os.path.join(OUT, "gui_dark_on.png"))

win.on_close()
print("saved GUI screenshots")
