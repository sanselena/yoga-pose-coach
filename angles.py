"""Joint-angle features computed from the 2D pose landmarks.

Joint angle at B for the three points A-B-C:
    theta = arccos( (BA . BC) / (|BA| |BC|) )      (0 deg = fully folded, 180 deg = straight)
"""
import numpy as np

from pose_detector import LM

# feature name -> (A, B, C): angle measured at the middle landmark B
JOINTS = {
    "L_elbow":    ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
    "R_elbow":    ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"),
    "L_shoulder": ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"),
    "R_shoulder": ("RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"),
    "L_hip":      ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"),
    "R_hip":      ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"),
    "L_knee":     ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"),
    "R_knee":     ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"),
}

# Readable names for the GUI / report
LABELS = {
    "L_elbow": "Left elbow", "R_elbow": "Right elbow",
    "L_shoulder": "Left shoulder", "R_shoulder": "Right shoulder",
    "L_hip": "Left hip", "R_hip": "Right hip",
    "L_knee": "Left knee", "R_knee": "Right knee",
    "torso": "Torso tilt", "legs": "Leg tilt",
}


def joint_angle(a, b, c):
    ba, bc = a - b, c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return float("nan")
    cos = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def direction_angle(vec, ref):
    """Angle (0..180) between a body segment and a reference direction."""
    return joint_angle(vec, np.zeros(2), ref)


def compute_features(points, vis):
    """Returns (features, visibility) dicts.

    torso: hip-centre -> shoulder-centre vs straight up
           0 = upright, 90 = horizontal, 180 = upside down
    legs:  hip-centre -> ankle-centre vs straight down
           0 = standing, 90 = lying flat
    (image y axis points down, so "up" is (0, -1))
    """
    p = lambda n: points[LM[n]]
    v = lambda n: float(vis[LM[n]])

    feats, fvis = {}, {}
    for name, (a, b, c) in JOINTS.items():
        feats[name] = joint_angle(p(a), p(b), p(c))
        fvis[name] = min(v(a), v(b), v(c))

    sh_mid = (p("LEFT_SHOULDER") + p("RIGHT_SHOULDER")) / 2
    hip_mid = (p("LEFT_HIP") + p("RIGHT_HIP")) / 2
    ank_mid = (p("LEFT_ANKLE") + p("RIGHT_ANKLE")) / 2

    feats["torso"] = direction_angle(sh_mid - hip_mid, np.array([0.0, -1.0]))
    feats["legs"] = direction_angle(ank_mid - hip_mid, np.array([0.0, 1.0]))
    fvis["torso"] = min(v("LEFT_SHOULDER"), v("RIGHT_SHOULDER"), v("LEFT_HIP"), v("RIGHT_HIP"))
    # on side-view floor poses one ankle is hidden, so take the better side
    fvis["legs"] = min(fvis["torso"], max(v("LEFT_ANKLE"), v("RIGHT_ANKLE")))
    return feats, fvis


class FeatureSmoother:
    """Exponential moving average for video: y[n] = a*x[n] + (1-a)*y[n-1].
    A first-order low-pass filter on each angle; removes landmark jitter."""

    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.state = None

    def __call__(self, feats):
        if self.state is None:
            self.state = dict(feats)
        else:
            for k, x in feats.items():
                prev = self.state.get(k, x)
                if np.isnan(prev):
                    self.state[k] = x
                elif not np.isnan(x):
                    self.state[k] = self.alpha * x + (1 - self.alpha) * prev
        return dict(self.state)

    def reset(self):
        self.state = None
