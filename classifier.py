"""Rule-based pose classification and form evaluation.

For every reference pose, each rule gives a score in [0, 1]:
    1                       if lo <= angle <= hi
    1 - distance / TOL      if the angle is outside the range (clipped at 0)
The pose score is the weighted mean of its rule scores (weights are also
scaled by landmark visibility, so hidden joints count less), multiplied by
an orientation gate: body orientation (torso/legs) separates poses whose
joint angles look alike (e.g. Triangle while standing vs Boat while sitting),
so a wrong orientation must pull the whole score down, not just one term.
Classification = pose with the highest score; below UNKNOWN_THRESHOLD the
frame is labelled "Unknown / transition".

Two tolerances: recognising WHICH pose it is uses the forgiving CLASSIFY_TOL
(a sloppy chair is still a chair), while the form score and the tips use the
strict TOL (so that sloppy chair is told exactly what to fix).
"""
import math
from dataclasses import dataclass, field

from poses import POSES

TOL = 25.0                 # degrees outside the range at which a rule scores 0 (form)
CLASSIFY_TOL = 40.0        # same, when deciding which pose it is
GATE_TOL = 40.0            # same, for the orientation gate (more forgiving)
ORIENTATION = ("torso", "legs")
UNKNOWN_THRESHOLD = 0.65   # minimum pose score to accept a classification
OK_THRESHOLD = 0.8         # rule score above this counts as "correct" (green)
UNKNOWN = "Unknown / transition"


@dataclass
class RuleResult:
    feature: str           # e.g. "L_knee", "torso"
    value: float
    lo: float
    hi: float
    score: float
    weight: float
    tip: str = None

    @property
    def ok(self):
        return self.score >= OK_THRESHOLD


@dataclass
class PoseResult:
    name: str
    score: float                       # 0..1
    rules: list = field(default_factory=list)
    confidence: float = None           # recognition score, set by classify()

    def tips(self, n=3):
        # weight 0 = joint not visible: never coach a joint the camera can't see
        bad = sorted((r for r in self.rules if not r.ok and r.tip and r.weight > 0),
                     key=lambda r: r.weight * (1 - r.score), reverse=True)
        out = []
        for r in bad:
            if r.tip not in out:
                out.append(r.tip)
        return out[:n]


def _vis_weight(v):
    """0 when the landmark is barely visible (<0.3), 1 when clearly visible (>0.7)."""
    return min(1.0, max(0.0, (v - 0.3) / 0.4))


def _rule_score(value, lo, hi, tol=TOL):
    if math.isnan(value):
        return 0.0
    dist = lo - value if value < lo else value - hi if value > hi else 0.0
    return max(0.0, 1.0 - dist / tol)


def _expand(joint, mapping):
    """'both:knee' -> ['L_knee', 'R_knee'];  'A:knee' -> ['L_knee'] when A=L."""
    if ":" not in joint:
        return [joint]
    side, name = joint.split(":")
    if side == "both":
        return [f"L_{name}", f"R_{name}"]
    return [f"{mapping[side]}_{name}"]


def evaluate_pose(name, feats, fvis, tol=TOL):
    """Score one reference pose; tries both left/right assignments."""
    best = None
    for mapping in ({"A": "L", "B": "R"}, {"A": "R", "B": "L"}):
        results, wsum, ssum, gate = [], 0.0, 0.0, 1.0
        for joint, lo, hi, weight, tip_low, tip_high in POSES[name]["rules"]:
            for feat in _expand(joint, mapping):
                value = feats.get(feat, float("nan"))
                s = _rule_score(value, lo, hi, tol)
                w = weight * _vis_weight(fvis.get(feat, 0.0))
                if feat in ORIENTATION and w > 0:
                    gate *= _rule_score(value, lo, hi, GATE_TOL)
                tip = None
                if s < OK_THRESHOLD and not math.isnan(value):
                    tip = tip_low if value < lo else tip_high
                    if tip:
                        side = "left" if feat.startswith("L_") else "right"
                        tip = tip.replace("{side}", side)
                results.append(RuleResult(feat, value, lo, hi, s, w, tip))
                wsum += w
                ssum += w * s
        # if almost everything is hidden, the score is not trustworthy
        total_w = sum(r[3] for r in POSES[name]["rules"])
        coverage = min(1.0, wsum / (0.5 * total_w))
        score = (ssum / wsum) * coverage * gate if wsum > 0 else 0.0
        if best is None or score > best.score:
            best = PoseResult(name, score, results)
        # symmetric poses give identical results for both mappings
        if not any(r[0].startswith(("A:", "B:")) for r in POSES[name]["rules"]):
            break
    return best


def classify(feats, fvis):
    """Returns (best, ranking).

    ranking: every pose scored with the forgiving CLASSIFY_TOL, best first.
    best:    the winning pose re-scored strictly (form score + tips), with
             .confidence = its recognition score; or an UNKNOWN result.
    """
    ranking = sorted((evaluate_pose(n, feats, fvis, CLASSIFY_TOL) for n in POSES),
                     key=lambda r: r.score, reverse=True)
    top = ranking[0]
    if top.score < UNKNOWN_THRESHOLD:
        return PoseResult(UNKNOWN, top.score, top.rules, top.score), ranking
    best = evaluate_pose(top.name, feats, fvis)
    best.confidence = top.score
    return best, ranking
