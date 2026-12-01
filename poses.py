"""Reference pose library: ideal joint-angle ranges + coaching tips.

Each rule is  (joint, lo, hi, weight, tip_if_too_small, tip_if_too_large)

joint:
    "both:knee"  -> rule applied to the left AND right knee separately
    "A:knee"     -> knee on side A (e.g. bent/front leg of an asymmetric pose)
    "B:knee"     -> knee on the other side
    "torso", "legs" -> body orientation (see angles.compute_features)
For asymmetric poses the classifier tries A=left/B=right and A=right/B=left
and keeps the better match, so the pose can be done on either side.
"{side}" in a tip is replaced with "left"/"right".

Sanskrit names use IAST transliteration; every name ends in "āsana" (= seat, posture).

All angles in degrees. 180 = straight joint.
"""

POSES = {
    "Mountain": {
        "sanskrit": "Tāḍāsana",
        "meaning": "tāḍa = mountain",
        "view": "front",
        "rules": [
            ("torso", 0, 15, 2.0, None, "Stand up straight - stack shoulders over hips"),
            ("legs", 0, 12, 1.0, None, "Bring your feet together under your hips"),
            ("both:knee", 165, 180, 1.0, "Straighten your {side} knee", None),
            ("both:hip", 165, 180, 1.0, "Stand tall - don't bend at the {side} hip", None),
            ("both:shoulder", 0, 30, 1.0, None, "Relax your {side} arm down by your side"),
            ("both:elbow", 150, 180, 0.5, "Straighten your {side} arm", None),
        ],
    },
    "Tree": {
        "sanskrit": "Vṛkṣāsana",
        "meaning": "vṛkṣa = tree",
        "view": "front",
        "rules": [
            ("torso", 0, 15, 2.0, None, "Keep your torso upright, don't lean sideways"),
            ("A:knee", 165, 180, 1.5, "Straighten your standing ({side}) leg", None),
            ("A:hip", 160, 180, 1.0, "Push the {side} hip over the standing foot", None),
            ("B:knee", 20, 75, 2.0, "Lower the {side} foot a little on the leg",
             "Bend your {side} knee more and place the foot higher on the inner thigh"),
            ("B:hip", 100, 160, 1.5, "Lower your {side} knee slightly",
             "Open your {side} knee out to the side"),
            ("both:shoulder", 140, 180, 0.5, "Raise your {side} arm overhead", None),
            ("legs", 0, 40, 1.0, None, None),     # standing, not sitting/lying
        ],
    },
    "Warrior II": {
        "sanskrit": "Vīrabhadrāsana II",
        "meaning": "Vīrabhadra = a fierce warrior form of Shiva",
        "view": "front",
        "rules": [
            ("torso", 0, 15, 1.5, None, "Keep your torso upright over your hips"),
            ("A:knee", 80, 115, 2.0, "Don't let your front ({side}) knee go past 90 degrees",
             "Bend your front ({side}) knee more - aim for 90 degrees"),
            ("B:knee", 160, 180, 1.5, "Straighten your back ({side}) leg", None),
            ("A:hip", 85, 135, 1.0, None, "Sink lower - bring your front ({side}) thigh parallel to the floor"),
            ("B:hip", 125, 170, 0.5, None, None),
            ("legs", 0, 15, 1.0, None, None),
            ("both:shoulder", 75, 105, 1.5, "Raise your {side} arm to shoulder height",
             "Lower your {side} arm to shoulder height"),
            ("both:elbow", 160, 180, 1.0, "Straighten your {side} arm", None),
        ],
    },
    "Triangle": {
        "sanskrit": "Utthita Trikoṇāsana",
        "meaning": "utthita = extended, trikoṇa = triangle",
        "view": "front",
        "rules": [
            ("torso", 40, 100, 2.0, "Hinge further sideways over your front leg",
             "Don't collapse - lift your torso slightly"),
            ("both:knee", 160, 180, 1.5, "Straighten your {side} leg", None),
            ("A:hip", 25, 80, 1.5, None, "Reach further down toward your front ({side}) leg"),
            ("B:hip", 120, 180, 0.5, None, None),
            ("both:shoulder", 75, 125, 1.0, "Extend your {side} arm away from your body",
             "Bring your {side} arm in line with your shoulders"),
            ("both:elbow", 160, 180, 1.0, "Straighten your {side} arm", None),
            ("legs", 0, 20, 1.5, None, None),
        ],
    },
    "Chair": {
        "sanskrit": "Utkaṭāsana",
        "meaning": "utkaṭa = fierce, powerful",
        "view": "side",
        "rules": [
            ("both:knee", 90, 140, 2.0, "Don't sink too low - thighs at most parallel to the floor",
             "Bend your knees more - sit back as if into a chair"),
            ("both:hip", 70, 125, 1.5, "Lift your chest, you are folding too far",
             "Sit your hips further back"),
            ("torso", 10, 45, 1.0, "Lean your torso slightly forward",
             "Lift your chest - don't fold forward too much"),
            # arms overhead (classic) or reaching forward (common variant)
            ("both:shoulder", 80, 180, 1.0, "Raise your {side} arm - forward or overhead", None),
            ("both:elbow", 150, 180, 0.5, "Straighten your {side} arm", None),
            ("legs", 0, 35, 0.5, None, None),
        ],
    },
    "Plank": {
        "sanskrit": "Phalakāsana",
        "meaning": "phalaka = plank, board",
        "view": "side",
        "rules": [
            ("torso", 65, 100, 2.0, "Lower your chest - body parallel to the floor", None),
            ("legs", 65, 100, 1.5, None, None),
            ("both:hip", 160, 180, 2.0,
             "Keep a straight line from shoulders to heels - don't let the hips sag or pike", None),
            ("both:knee", 160, 180, 1.0, "Straighten your {side} knee", None),
            ("both:elbow", 160, 180, 1.5, "Straighten your {side} arm", None),
            ("both:shoulder", 65, 105, 1.0, "Bring your {side} shoulder over the wrist",
             "Bring your {side} shoulder over the wrist"),
        ],
    },
    "Downward Dog": {
        "sanskrit": "Adho Mukha Śvānāsana",
        "meaning": "adho = down, mukha = face, śvāna = dog",
        "view": "side",
        "rules": [
            ("torso", 110, 170, 2.0, "Push the floor away - drop your chest toward your thighs", None),
            ("legs", 20, 75, 1.0, None, None),
            ("both:hip", 45, 100, 2.0, "Walk your feet slightly back",
             "Push your hips higher and back - make an inverted V"),
            ("both:knee", 150, 180, 1.0, "Straighten your {side} knee if your hamstrings allow", None),
            ("both:elbow", 155, 180, 1.0, "Straighten your {side} arm", None),
            ("both:shoulder", 145, 180, 1.5, "Open your {side} shoulder - arms in line with your back", None),
        ],
    },
    "Cobra": {
        "sanskrit": "Bhujaṅgāsana",
        "meaning": "bhujaṅga = serpent, cobra",
        "view": "side",
        "rules": [
            ("torso", 10, 80, 2.0, "Don't over-arch - keep hips on the floor", "Lift your chest higher"),
            ("legs", 70, 100, 1.5, None, None),   # feet on the floor, never above hip level
            ("both:hip", 100, 165, 1.5, None, "Press into your hands to lift the chest"),
            ("both:knee", 160, 180, 1.0, "Keep your {side} leg straight on the floor", None),
            ("both:elbow", 120, 180, 0.5, "Press up - straighten your {side} arm a little", None),
            ("both:shoulder", 0, 50, 1.0, None, "Keep your {side} elbow close to your body"),
        ],
    },
    "Bridge": {
        "sanskrit": "Setu Bandha Sarvāṅgāsana",
        "meaning": "setu = bridge, bandha = lock, sarvāṅga = whole body",
        "view": "side",
        "rules": [
            ("both:knee", 60, 115, 2.0, "Walk your feet slightly away from your hips",
             "Bring your feet closer to your hips"),
            ("both:hip", 150, 180, 2.0, "Lift your hips higher - straight line from shoulders to knees", None),
            ("torso", 95, 155, 1.5, None, None),
            ("legs", 40, 100, 0.5, None, None),
            ("both:elbow", 150, 180, 0.5, "Keep your {side} arm straight on the floor", None),
            ("both:shoulder", 0, 45, 0.5, None, "Rest your {side} arm on the floor beside you"),
        ],
    },
    "Boat": {
        "sanskrit": "Nāvāsana",
        "meaning": "nāva = boat",
        "view": "side",
        "rules": [
            ("both:hip", 50, 100, 2.0, "Lean back slightly and lower the legs a little",
             "Lift your legs higher - make a V shape"),
            ("torso", 20, 60, 1.5, "Lean your torso back a bit more", "Lift your chest - don't round back"),
            ("legs", 100, 160, 1.5, None, None),
            ("both:knee", 140, 180, 1.0, "Straighten your {side} leg (bend it if it's too hard)", None),
            ("both:shoulder", 60, 115, 1.0, "Lift your {side} arm parallel to the floor",
             "Lower your {side} arm parallel to the floor"),
            ("both:elbow", 150, 180, 0.5, "Straighten your {side} arm", None),
        ],
    },
}

POSE_NAMES = list(POSES)
