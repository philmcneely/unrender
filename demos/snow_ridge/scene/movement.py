"""Rigid-axe staging. Contact pivots are in world space. Author positions in metres.
Angles are the pick's yaw about local vertical, before the shaft lean."""

import math
from bisect import bisect_right

import bpy
from mathutils import Quaternion, Vector

from .common import ANCHORS, body_track, cam_pose, key

SCALE = 0.838 / 0.620
UP = Vector((0, 0, 1))


def curve(rows, f):
    # Shape-preserving Hermite interpolation. Clamp slopes at local extrema.
    if f <= rows[0][0]:
        return Vector(rows[0][1:])
    if f >= rows[-1][0]:
        return Vector(rows[-1][1:])
    j = bisect_right([v[0] for v in rows], f) - 1
    a, b = rows[j], rows[j + 1]
    h = b[0] - a[0]
    t = (f - a[0]) / h

    def tangent(i, k):
        if i <= 0 or i + 1 >= len(rows):
            return 0.0
        p, q, r = rows[i - 1 : i + 2]
        d = (q[k] - p[k]) / (q[0] - p[0])
        e = (r[k] - q[k]) / (r[0] - q[0])
        return 2 * d * e / (d + e) if d * e > 0 else 0.0

    return Vector(
        [
            (1 - t * t * (3 - 2 * t)) * a[k]
            + (t * t * (3 - 2 * t)) * b[k]
            + h * t * (1 - t) * ((1 - t) * tangent(j, k) - t * tangent(j + 1, k))
            for k in range(1, len(a))
        ]
    )


def ease(u):
    t = max(0.0, min(1.0, u))
    return t * t * (3.0 - 2.0 * t)


# Relative rise of the tool tip above the estimated snow, pinned on each plant.
STOPS = [
    [
        (1, 0.207),
        (5, 0.081),
        (7, 0.011),
        (8, -0.004),
        (11, -0.036),
        (19, -0.032),
        (52, -0.029),
        (58, -0.020),
        (64, 0.049),
        (78, 0.125),
    ],
    [
        (501, 0.118),
        (503, 0.062),
        (505, 0.015),
        (507, -0.006),
        (510, -0.035),
        (522, -0.030),
        (603, -0.028),
        (623, -0.024),
        (625, -0.016),
    ],
    [
        (670, 0.073),
        (672, 0.004),
        (674, -0.014),
        (679, -0.036),
        (710, -0.027),
        (777, -0.026),
        (781, -0.013),
    ],
    [
        (817, 0.045),
        (818, 0.008),
        (819, 0.0),
        (820, -0.009),
        (823, -0.037),
        (835, -0.031),
        (872, -0.026),
        (885, 0.056),
        (899, 0.223),
    ],
]
# Measured projected grip centres converted to constrained shaft directions.
LEAN = [
    (1, 0.20, -0.033, -71),
    (8, 0.150, -0.010, -71),
    (20, 0.026, -0.111, -70),
    (38, -0.012, -0.137, -69),
    (50, 0.012, -0.101, -66),
    (65, -0.04, -0.12, -55),
    (115, 0.04, -0.22, -61),
    (250, 0.038, -0.12, -56),
    (350, -0.118, 0.118, -49),
    (380, -0.071, -0.108, -55),
    (435, -0.08, -0.13, -58),
    (480, 0.034, -0.089, -69),
    (495, 0.118, -0.079, -76),
    (507, 0.086, -0.048, -73),
    (521, 0.065, -0.058, -73),
    (541, 0.023, -0.099, -71),
    (561, 0.008, -0.066, -63),
    (580, 0.028, -0.029, -58),
    (601, 0.002, -0.032, -54),
    (623, -0.022, 0.03, -49),
    (640, 0.01, -0.121, -53),
    (652, -0.096, -0.198, -54),
    (667, -0.075, -0.162, -52),
    (674, -0.04, -0.12, -52),
    (695, 0.005, -0.106, -56),
    (721, -0.028, -0.17, -52),
    (745, 0.055, -0.045, -53),
    (752, 0.089, -0.037, -54),
    (771, 0.041, -0.087, -46),
    (784, 0.081, -0.076, -50),
    (795, 0.114, -0.183, -56),
    (805, 0.131, -0.242, -69),
    (812, 0.186, -0.176, -75),
    (820, 0.124, -0.106, -71),
    (825, 0.057, -0.093, -70),
    (830, 0.027, -0.103, -69),
    (835, 0.0, -0.129, -68),
    (845, 0.004, -0.104, -63),
    (855, 0.022, -0.098, -58),
    (868, 0.041, -0.073, -55),
    (890, 0.07, -0.099, -53),
    (930, 0.012, -0.15, -54),
    (980, -0.015, -0.17, -56),
    (1800, 0.006, -0.155, -52),
]
# Additional angular constraints measured from shaft crossings on the lift.
LEAN = [r for r in LEAN if not (450 < r[0] < 507 or 623 < r[0] < 674 or 780 < r[0] < 820)]
LEAN += [
    (465, 0.06, -0.073, 0),
    (480, 0.061, -0.149, 0),
    (484, 0.09, -0.184, 0),
    (490, 0.164, -0.225, 0),
    (496, 0.196, -0.171, 0),
    (501, 0.150, -0.101, 0),
    (630, 0.017, 0.057, 0),
    (635, 0.032, 0.009, 0),
    (640, 0.028, -0.028, 0),
    (645, -0.027, -0.103, 0),
    (650, -0.088, -0.191, 0),
    (655, -0.075, -0.314, 0),
    (660, -0.046, -0.32, 0),
    (665, -0.039, -0.26, 0),
    (670, -0.039, -0.188, 0),
    (780, 0.056, -0.061, 0),
    (785, 0.147, 0.018, 0),
    (789, 0.167, 0.027, 0),
    (793, 0.165, -0.009, 0),
    (797, 0.143, -0.089, 0),
    (801, 0.126, -0.157, 0),
    (805, 0.131, -0.245, 0),
    (809, 0.189, -0.288, 0),
    (813, 0.21, -0.222, 0),
    (817, 0.172, -0.157, 0),
]
LEAN.sort()


def direction(f):
    v = curve(LEAN, f)
    if f > 930:
        v.x += 0.033 * math.sin((f - 930) * 0.071)
        v.y += 0.085 * math.sin((f - 930) * 0.073)
    return Vector((v.x, v.y, math.sqrt(max(0, 1 - v.x * v.x - v.y * v.y))))


YAW = [
    (1, -114, 0),
    (8, -114, 0),
    (25, -121, 0),
    (52, -125, 0),
    (80, -119, 0),
    (310, -112, 0),
    (348, -139, 0),
    (368, -146, 0),
    (385, -141, 0),
    (440, -128, 0),
    (495, -146, 0),
    (507, -145, 0),
    (541, -140, 0),
    (561, -138, 0),
    (590, -143, 0),
    (625, -144, 0),
    (685, -153, 0),
    (735, -153, 0),
    (775, -152, 0),
    (810, -146, 0),
    (822, -149, 0),
    (835, -151, 0),
    (850, -155, 0),
    (875, -152, 0),
    (925, -133, 0),
    (1060, -129, 0),
]


def quat(f):
    return UP.rotation_difference(direction(f)) @ Quaternion(UP, math.radians(curve(YAW, f).x))


def lift(i, f):
    return curve([(p, v, 0) for p, v in STOPS[i]], f).x


def lock(i, f):
    return Vector(ANCHORS[i]["location"]) + direction(f) * lift(i, f)


def airborne(f, i, waypoints):
    a = STOPS[i][-1]
    b = STOPS[i + 1][0]
    return curve([(a[0], *lock(i, a[0])), *waypoints, (b[0], *lock(i + 1, b[0]))], f)


def carry(f):
    P = cam_pose(f)[0]
    if f < 480:
        d = curve(
            [
                (70, 0.35, -0.07, -0.52),
                (110, 0.56, -0.03, -0.68),
                (200, 0.6, -0.085, -0.81),
                (280, 0.55, -0.105, -0.715),
                (324, 0.534, 0.036, -0.557),
                (340, 0.584, 0.348, -0.237),
                (350, 0.448, 0.490, -0.090),
                (360, 0.348, 0.450, -0.314),
                (370, 0.338, 0.410, -0.374),
                (380, 0.308, 0.363, -0.442),
                (390, 0.325, 0.291, -0.509),
                (402, 0.34, 0.226, -0.55),
                (435, 0.43, -0.085, -0.665),
                (462, 0.49, -0.105, -0.704),
                (480, 0.581, 0.037, -0.591),
            ],
            f,
        )
    else:
        d = curve(
            [
                (891, 0.43, 0.15, -0.58),
                (925, 0.48, 0.21, -0.55),
                (955, 0.50, 0.30, -0.50),
                (977, 0.53, 0.22, -0.54),
                (1030, 0.56, -0.04, -0.68),
                (1150, 0.553, -0.10, -0.7),
            ],
            f,
        )
        d.x += 0.038 * math.sin((f - 891) * 0.065)
        d.y += 0.09 * math.sin((f - 891) * 0.073)
        d.z += 0.037 * math.sin((f - 891) * 0.146)
        # On the crest the optical centre rises. Lower the hand with the body.
        u = ease((f - 965) / 95)
        d.z += (body_track(f) + 0.233 - P.z + 0.044 * math.sin((f - 935) * 0.066) - d.z) * u
    return P + d - direction(f) * 0.838


def nominal(f):
    for i, s in enumerate(STOPS):
        if s[0][0] <= f <= s[-1][0]:
            return lock(i, f)
    if 78 < f < 501:
        if f < 111:
            return lock(0, f).lerp(carry(f), ease((f - 78) / 33))
        if f >= 468:
            return curve(
                [
                    (468, *carry(468)),
                    (475, 0.771, -0.931, -0.331),
                    (480, 0.698, -0.758, -0.188),
                    (484, 0.615, -0.603, -0.025),
                    (490, 0.457, -0.393, 0.182),
                    (496, 0.333, -0.253, 0.354),
                    (501, *lock(1, 501)),
                ],
                f,
            )
        return carry(f)
    if 625 < f < 670:
        return airborne(
            f,
            1,
            [
                (630, 0.371, -0.188, 0.218),
                (635, 0.446, -0.092, 0.316),
                (640, 0.458, 0.094, 0.49),
                (645, 0.40, 0.305, 0.656),
                (650, 0.318, 0.498, 0.811),
                (655, 0.22, 0.648, 0.969),
                (660, 0.121, 0.725, 1.10),
                (665, 0.073, 0.764, 1.138),
            ],
        )
    if 781 < f < 817:
        return airborne(
            f,
            2,
            [
                (785, 0.175, 0.827, 0.979),
                (789, 0.194, 0.917, 1.07),
                (793, 0.209, 1.08, 1.2),
                (797, 0.211, 1.291, 1.36),
                (801, 0.2, 1.509, 1.53),
                (805, 0.163, 1.714, 1.7),
                (809, 0.118, 1.859, 1.83),
                (813, 0.095, 1.953, 1.86),
            ],
        )
    if 899 < f < 923:
        return lock(3, f).lerp(carry(f), ease((f - 899) / 24))
    return carry(f)


def build(ctx):
    obj = ctx.axe
    obj.scale = (SCALE,) * 3
    obj["shaft_to_grip"] = 0.838
    obj["origin_note"] = "Rigid prop pivot at physical spike, not at hand"
    bpy.context.view_layer.update()
    wrist = (obj.matrix_world.inverted() @ ctx.wrist.matrix_world).translation * SCALE
    cache = {}
    for f in range(1, 1801):
        p, q = nominal(f), quat(f)
        if 60 <= f < 500 or 628 < f < 667 or 782 < f < 817 or f >= 882:
            # Ground collision in free flight. Never displace a loaded pivot sideways.
            clearance = ctx.ground(p.x, p.y) + 0.013
            p.z = max(p.z, min(p.z + 0.33, clearance))
        cache[f] = (p, q)
    for f, (p, q) in cache.items():
        key(obj, f, p, q)
    ctx.wrist_at = lambda f: (
        cache[int(max(1, min(1800, f)))][0] + cache[int(max(1, min(1800, f)))][1] @ wrist
    )
    ctx.spike_at = lambda f: cache[int(max(1, min(1800, f)))][0].copy()
    ctx.tool_rotation = lambda f: cache[int(max(1, min(1800, f)))][1].copy()
    bpy.context.scene.frame_set(820)
