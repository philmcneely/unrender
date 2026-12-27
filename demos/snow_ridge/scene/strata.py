"""Static weathering pass on the surveyed firn, before the pick seats.

Distances are metres. All changes are baked into the same height field
read by the contact solver. No camera, frame, or image inputs.
"""

import math

import numpy as np


def _protect(x, y, seats, anchors, ramp):
    # Include the sole perimeter, the two pre-roll stances and a margin
    # for interpolation between grid rows. Fade to the undisturbed drift.
    free = np.ones_like(x)
    for ax, ay, a in [(1.53, -4.31, 0.24), (1.045, -3.94, 0.28), *seats]:
        j = slice(*np.searchsorted(y[:, 0], (ay - 0.46, ay + 0.62)))
        dx = x[j] - ax
        dy = y[j] - ay
        c, s = math.cos(a), math.sin(a)
        across = abs(c * dx + s * dy) - 0.114
        along = abs(c * dy - s * dx - 0.073) - 0.242
        dist = np.hypot(np.maximum(across, 0), np.maximum(along, 0))
        free[j] *= ramp(dist, 0.033, 0.139)
    for anchor in anchors:
        a, b, _ = anchor["location"]
        free *= ramp(np.hypot(x - a, y - b), 0.136, 0.222)
    return free


def _old_steps(y, d, k, crust, ramp):
    # Short scoops of differing age. Side and yaw are independent of the
    # live climber. Each hollow has a narrower heel, a buried waist and
    # a broken clod of displaced snow at its uphill end.
    cut = np.zeros_like(d)
    rim = np.zeros_like(d)
    steps = [
        (-3.34, -0.38, 0.39, 0.078),
        (-3.00, 0.035, 0.18, 0.045),
        (-2.72, -0.16, 0.33, 0.088),
        (-2.42, 0.095, 0.08, 0.069),
        (2.11, -0.34, 0.13, 0.11),
        (2.38, 0.215, -0.14, 0.076),
        (2.74, -0.145, 0.43, 0.102),
        (3.17, -0.25, 0.26, 0.073),
        (3.37, 0.116, -0.13, 0.043),
        (3.77, 0.32, 0.08, 0.082),
    ]
    rng = np.random.default_rng(1876)
    cy = 4.03
    side = -1
    while cy < 18.5:
        steps.append(
            (
                cy,
                side * rng.uniform(0.075, 0.30),
                rng.uniform(-0.32, 0.4),
                rng.uniform(0.026, 0.086),
            )
        )
        cy += rng.uniform(0.24, 0.57)
        side *= -1
    for cy, cx, yaw, depth in steps:
        j = slice(*np.searchsorted(y[:, 0], (cy - 0.49, cy + 0.53)))
        a = d[j] - cx
        b = y[j] - cy
        c, s = math.cos(yaw), math.sin(yaw)
        v = c * b - s * a + 0.012 * k[j]
        u = c * a + s * b + 0.016 * k[j] + 0.007 * crust[j]
        width = rng.uniform(0.083, 0.129)
        sole = np.minimum(
            np.hypot(u / width, (v - 0.067) / 0.134),
            np.hypot((u - 0.012) / (0.83 * width), (v + 0.109) / 0.099),
        )
        load = ramp(sole, 1.34, 0.52) * (0.8 + 0.2 * ramp(v, -0.06, -0.13))
        edge = ramp(sole, 0.78, 1.1) * ramp(sole, 1.62, 1.14)
        toe = ramp(v, 0.025, 0.19) * ramp(k[j] + 0.41 * crust[j], -0.68, 0.31)
        cut[j] = np.maximum(cut[j], depth * load)
        rim[j] = np.maximum(rim[j], depth * edge * (0.12 + 0.48 * toe))
    return cut, rim


def weather(u, yy, x, z, ice, d, grade, n, k, crust, seats, anchors, ramp, settle):
    # Work locally, with a halo for metre-space filters on the irregular grid.
    rows = slice(*np.searchsorted(yy, (-4.8, 21.0)))
    cols = slice(*np.searchsorted(u, (-3.8, 3.45)))
    u = u[cols]
    yy = yy[rows]
    y = yy[:, None]
    x, z, ice, d, n, k, crust = (a[rows, cols] for a in (x, z, ice, d, n, k, crust))
    grade = grade[rows]
    free = _protect(x, y, seats, anchors, ramp)
    start = ramp(y, -3.86, -3.4) * ramp(y, -1.48, -2.04)
    head = ramp(y, 1.57, 1.99) * ramp(y, 5.47, 4.4)
    upper = ramp(y, 4.4, 5.47) * ramp(y, 19.0, 14.0)
    region = (start + head + upper) * ramp(abs(d), 2.37, 1.56)

    # Remove the narrow teeth produced by superimposed slabs. A smooth
    # limit on positive relief keeps isolated cuts below the rolling crown.
    old = z - grade
    soft = old
    for radius in (0.032, 0.056, 0.089, 0.126):
        soft = settle(u, yy, soft, radius)
    shoulder = ramp(abs(d), 0.20, 0.59)
    right = ramp(d, 0.16, 0.54)
    cap = 0.285 + 0.13 * ramp(d, 0.71, 1.42) + 0.075 * ramp(y, 10.7, 12.1)
    crown = np.minimum(soft, 0) + cap * np.tanh(np.maximum(soft, 0) / cap)
    # Preserve the large, asymmetric lobe at the west bend.
    west = np.exp(-(((y - 7.29) / 0.47) ** 2) - ((d + 1.03) / 0.58) ** 2)
    high = soft + (crown - soft) * (0.91 - 0.59 * west) * ramp(d, 2.2, 1.27)
    target = soft + upper * (high - soft)
    amount = 0.12 + shoulder * (0.36 + 0.25 * right + 0.10 * upper)
    h = old + amount * (target - old)

    # A diagonal storm layer is scoured into arcs. Oblique cuts have a
    # short, steep face followed by a much longer tail of settled snow.
    layer = np.zeros_like(h)
    for cy, cx, length, run, skew, depth in [
        (-3.29, 0.82, 0.46, 0.24, 0.38, 0.053),
        (-2.89, 0.75, 0.52, 0.20, 0.25, 0.041),
        (-2.47, 0.55, 0.47, 0.32, 0.44, 0.059),
        (2.16, 0.76, 0.57, 0.25, 0.6, 0.042),
        (2.52, 0.67, 0.50, 0.31, 0.41, 0.074),
        (2.98, 0.88, 0.56, 0.26, 0.33, 0.079),
        (3.18, 0.78, 0.43, 0.23, 0.34, 0.047),
        (3.75, 0.74, 0.6, 0.42, 0.1, 0.066),
        (4.32, 0.97, 0.61, 0.30, 0.22, 0.061),
        (5.74, 1.11, 0.88, 0.48, 0.21, 0.097),
        (6.54, -0.88, 0.71, 0.42, -0.34, 0.071),
        (7.14, 0.97, 0.61, 0.36, 0.24, 0.082),
        (7.82, 1.04, 0.75, 0.33, 0.24, 0.073),
        (8.86, -0.88, 0.76, 0.34, -0.35, 0.069),
        (9.16, 1.17, 0.73, 0.32, 0.38, 0.142),
        (9.72, 0.92, 0.62, 0.23, 0.53, 0.077),
        (10.45, -0.84, 0.63, 0.33, -0.41, 0.082),
        (11.04, 1.26, 0.97, 0.43, 0.47, 0.133),
        (12.41, 1.48, 1.11, 0.56, 0.4, 0.165),
        (14.22, 0.87, 0.76, 0.51, 0.24, 0.123),
    ]:
        ext = run * 1.65 + length * abs(skew) + 0.23
        j = slice(*np.searchsorted(yy, (cy - ext, cy + ext)))
        a = (d[j] - cx) / length
        b = (y[j] - cy - skew * (d[j] - cx) + 0.127 * a * a + 0.033 * n[j] + 0.01 * k[j]) / run
        tip = ramp(abs(a), 1.0, 0.28)
        ledge = ramp(b, -0.96, 0.04) * ramp(b, 0.42, 0.06)
        scoop = ramp(b, 0.11, 0.42) * ramp(b, 1.34, 0.43)
        layer[j] += depth * tip * (ledge - 0.49 * scoop)
    # On the high traverse successive drift tails overlap. Fill the
    # narrow re-entrants between them, leaving the wider scoops open.
    buried = settle(u, yy, settle(u, yy, h, 0.143), 0.218)
    overlap = upper * ramp(d, 0.28, 0.66) * ramp(d, 1.96, 1.26)
    h += overlap * (buried - h) * (0.66 + 0.18 * n)
    h += layer * (0.29 * start + 0.49 * head + 0.24 * upper)
    for cy, cx, length, run, pitch, rise in [
        (6.43, 0.88, 0.46, 0.22, -0.28, 0.086),
        (7.61, 0.68, 0.44, 0.22, 0.53, -0.058),
        (8.54, 1.08, 0.54, 0.28, -0.29, 0.082),
        (9.36, 0.87, 0.51, 0.18, -0.14, 0.061),
        (10.29, 1.14, 0.62, 0.24, 0.36, -0.074),
        (11.35, 0.84, 0.45, 0.39, -0.22, 0.069),
    ]:
        j = slice(*np.searchsorted(yy, (cy - 1.45, cy + 1.45)))
        a = d[j] - cx
        b = y[j] - cy - pitch * a + 0.23 * a * a + 0.051 * n[j]
        h[j] += rise * np.exp(-((a / length) ** 2) - (b / run) ** 2)
    # The exposed west flank rolls down toward the glacier. Recess its
    # crown except at the measured bump near the dogleg.
    roll = ramp(-d + 0.079 * n, 0.34, 1.49)
    h -= upper * roll * (0.365 - 0.243 * west + 0.046 * n) * ramp(-d, 2.34, 1.72)
    # Recess the second slot behind the exposed central spine. Leave a
    # pair of transverse bridges where wind has refilled the older cut.
    slot = d + 0.32 + 0.065 * n + 0.024 * k
    slot += 0.076 * ramp(y, 2.51, 2.18) * head + 0.157 * start
    pocket = np.exp(-((slot / 0.13) ** 2)) * (0.65 + 0.35 * ramp(k, -0.52, 0.38))
    gaps = ramp(y, 2.06, 2.39) * ramp(y, 2.71, 2.52) + ramp(y, 2.87, 3.21)
    h -= pocket * (0.069 * head * gaps + 0.065 * start + 0.023 * upper) * (0.8 + 0.2 * n)
    mound = np.exp(-(((d + 0.086 + 0.055 * n) / 0.159) ** 2))
    cross = np.exp(-(((y - 2.74 - 0.25 * d) / 0.137) ** 2)) + np.exp(
        -(((y - 3.38 + 0.23 * d) / 0.14) ** 2)
    )
    h += head * (0.119 * cross * ramp(abs(d - 0.105), 0.5, 0.20) - 0.021 * mound)
    h += (
        head
        * 0.073
        * np.exp(
            -(((d + 0.38 - 0.045 * n) / 0.19) ** 2) - ((y - 2.24 + 0.52 * d + 0.19) / 0.116) ** 2
        )
    )
    h += (
        start
        * (
            0.076 * np.exp(-(((y + 2.85 - 0.26 * d) / 0.183) ** 2))
            + 0.065 * np.exp(-(((y + 3.33 + 0.16 * d) / 0.135) ** 2))
        )
        * mound
    )
    # Tilt the broken left rim away from the low key, widening the dark
    # trough beside it without lowering the reserved sole planes.
    h -= (
        head * 0.055 * np.exp(-(((d + 0.245 + 0.05 * n) / 0.219) ** 2)) * ramp(y, 3.67, 2.94) * gaps
    )
    h += upper * 0.033 * mound * ramp(n + 0.36 * k, -0.48, 0.49)
    # Let the right-hand bank flare into the step, then taper out
    # before the toe. The lowered lip admits light to the crossing.
    h -= head * 0.101 * np.exp(-(((d - 0.514) / 0.214) ** 2) - ((y - 2.69) / 0.5) ** 2)
    h += (
        head
        * 0.157
        * np.exp(-(((d - 0.177 - 0.04 * n) / 0.114) ** 2) - ((y - 2.216 + 0.18 * d) / 0.164) ** 2)
    )
    cut, rim = _old_steps(y, d, k, crust, ramp)
    h += (rim - cut) * (0.64 + 0.22 * head - 0.32 * start)
    # Exposed seams follow the local stratum through the cut face. Avoid
    # periodic terracing on level snow and leave fresh drift tops intact.
    face = ramp(soft - h, 0.004, 0.082) * ramp(abs(d), 1.14, 0.52)
    seam = (h + 0.095 * d - 0.084 * n + 0.018 * k) / 0.071
    split = ramp(abs(seam - np.rint(seam)), 0.235, 0.029)
    h += face * (0.011 * crust - 0.014 * split)
    z += free * region * (h - old)
    pressure = ramp(cut + 0.046 * face + 0.029 * pocket, 0.008, 0.073)
    pressure = np.maximum(pressure, (1.0 - free) * ramp(abs(d), 0.38, 0.18) * (0.91 + 0.09 * k))
    ice += region * (np.maximum(ice, 0.89 * pressure) - ice)
    ice *= 1.0 - region * ramp(layer, 0.016, 0.083) * 0.37

    # Reopen the weathered surface in a later generation of tracks.
    _traverse(u, yy, x, z, ice, d, grade, n, k, crust, free, seats, anchors, ramp, settle)


def _traverse(u, yy, x, z, ice, d, grade, n, k, crust, free, seats, anchors, ramp, settle):
    """Break the old channel into runs of cut crust, fill and kicked steps.

    Heights are relative to the undisturbed grade. The western boot line
    and the eastern shear face wander independently around the load areas.
    """
    y = yy[:, None]
    h = z - grade
    start = ramp(y, -3.52, -3.35) * ramp(y, -1.88, -2.24)
    crest = ramp(y, 1.78, 2.13) * ramp(y, 5.53, 4.65)
    traverse = ramp(y, 4.65, 5.53) * ramp(y, 13.55, 11.41)
    # Include the projecting front points of the crampons. At close range
    # follow the actual width of the sole with a margin for interpolation.
    movable = np.ones_like(free)
    for ax, ay, a in seats:
        j = slice(*np.searchsorted(yy, (ay - 0.41, ay + 0.56)))
        c, s = math.cos(a), math.sin(a)
        rx = x[j] - ax + 0.345 * s
        ry = y[j] - ay - 0.345 * c
        across = np.abs(rx * c + ry * s)
        along = ry * c - rx * s
        distance = np.hypot(
            np.maximum(0.0, across - 0.064), np.maximum(0.0, abs(along + 0.277) - 0.191)
        )
        movable[j] *= ramp(distance, 0.051, 0.112)
        movable[j] *= ramp(
            np.hypot((rx * c + ry * s) / 0.112, (ry * c - rx * s) / 0.069), 1.0, 1.64
        )
    near = (start + crest) * ramp(y, -3.63, -3.42)
    movable *= 1.0 - (1.0 - near) * (1.0 - ramp(free, 0.0, 0.7))
    # No alteration to the surveyed planes or the adjacent shoulder.
    for anchor in anchors:
        ax, ay, _ = anchor["location"]
        movable *= ramp(np.hypot(x - ax, y - ay), 0.15, 0.224)
    old = h.copy()
    hard = np.zeros_like(h)
    fresh = np.zeros_like(h)

    # A cut is laid out in plan, then shaped in section. The low side
    # contains an intermittent refrozen ledge and a thin delamination seam.
    def cut_face(knots, width, side, reach):
        sy, sx, base, rise = np.array(knots).T
        j = slice(*np.searchsorted(yy, (sy[0], sy[-1])))
        t = y[j]
        a = (x[j] - np.interp(t, sy, sx)) * side
        a += 0.013 * k[j] + 0.007 * crust[j] + 0.019 * n[j]
        w = width * (1.0 + 0.21 * k[j] - 0.17 * n[j])
        active = ramp(t, sy[0], sy[0] + 0.096) * ramp(t, sy[-1], sy[-1] - 0.11)
        mask = active * ramp(a, -reach, -0.046) * ramp(a, reach + width, width)
        toe = np.interp(t, sy, base)
        rise = np.interp(t, sy, rise)
        bank = ramp(a, -0.026, w)
        ledge = ramp(a, -0.073, -0.032) * ramp(a, 0.032, 0.002)
        split = ramp(abs(a + 0.041 + 0.012 * k[j]), 0.027, 0.003)
        broken = ramp(k[j] + 0.48 * crust[j], -0.47, 0.45)
        profile = toe + rise * (0.76 * bank + 0.24 * ramp(a, -0.055, w + 0.076))
        profile += 0.026 * ledge * broken - 0.018 * split + 0.012 * k[j] + 0.006 * crust[j]
        h[j] += (0.86 if sy[0] < 0 else 0.59) * mask * (profile - h[j])
        hard[j] = np.maximum(hard[j], mask * (0.97 - 0.57 * bank + 0.21 * ledge))

    cut_face(
        [
            (-3.19, 1.24, -0.32, 0.28),
            (-2.96, 1.15, -0.306, 0.24),
            (-2.71, 1.005, -0.303, 0.226),
            (-2.50, 0.985, -0.34, 0.294),
            (-2.36, 1.06, -0.30, 0.263),
            (-2.16, 1.13, -0.18, 0.21),
        ],
        0.128,
        1,
        0.201,
    )
    cut_face(
        [
            (-3.4, 0.62, -0.18, 0.20),
            (-3.12, 0.49, -0.219, 0.196),
            (-2.94, 0.42, -0.224, 0.16),
            (-2.67, 0.276, -0.20, 0.134),
            (-2.46, 0.155, -0.225, 0.181),
            (-2.16, 0.045, -0.26, 0.205),
            (-2.02, -0.06, -0.191, 0.168),
        ],
        0.096,
        -1,
        0.143,
    )
    cut_face(
        [
            (2.01, -0.834, -0.209, 0.186),
            (2.29, -0.875, -0.234, 0.233),
            (2.48, -0.903, -0.227, 0.183),
            (2.79, -0.924, -0.209, 0.168),
            (2.98, -0.893, -0.211, 0.194),
            (3.23, -0.99, -0.134, 0.121),
        ],
        0.097,
        -1,
        0.158,
    )
    cut_face(
        [
            (2.05, -0.199, -0.153, 0.177),
            (2.29, -0.123, -0.19, 0.20),
            (2.45, -0.036, -0.169, 0.199),
            (2.77, -0.032, -0.137, 0.198),
            (2.99, -0.076, -0.166, 0.236),
            (3.24, -0.126, -0.143, 0.229),
            (3.58, -0.18, -0.16, 0.242),
            (3.92, -0.154, -0.151, 0.268),
            (4.33, -0.076, -0.12, 0.202),
        ],
        0.161,
        1,
        0.149,
    )

    # A rounded, torn crest and the steeper low side of a compact slab.
    # Positive depth adds settled snow. Negative depth cuts the old crust.
    def pieces(specs):
        for cx, cy, wx, wy, turn, depth in specs:
            ext = 1.55 * (wy + abs(turn) * wx) + 0.09
            j = slice(*np.searchsorted(yy, (cy - ext, cy + ext)))
            a = (x[j] - cx + 0.015 * k[j] + 0.007 * crust[j]) / wx
            b = (y[j] - cy - turn * (x[j] - cx) + 0.019 * n[j] + 0.009 * k[j]) / wy
            r = (abs(a + 0.13 * b) ** 2.6 + abs(b + 0.115 * a * a) ** 2.6) ** (1 / 2.6)
            skin = 0.47 * ramp(r, 1.28, 0.18) + 0.53 * ramp(r, 1.04, 0.55)
            shape = skin * (1.0 + 0.14 * k[j] + 0.079 * crust[j] - 0.15 * a)
            h[j] += depth * shape
            attr = fresh if depth > 0 else hard
            attr[j] = np.maximum(attr[j], skin * min(1.0, abs(depth) * 11.0))

    # Approach: one old heel below the diagonal split, a second cut in
    # the toe and a low plug forced up against the side of the next step.
    pieces(
        [
            (0.471, -3.29, 0.114, 0.182, 0.07, -0.062),
            (0.879, -3.322, 0.133, 0.207, -0.15, 0.091),
            (0.872, -3.141, 0.129, 0.096, 0.29, 0.042),
            (0.692, -3.062, 0.246, 0.077, -0.35, -0.063),
            (0.866, -2.917, 0.154, 0.077, 0.37, 0.026),
            (0.968, -2.785, 0.12, 0.141, 0.18, -0.023),
            (0.914, -2.691, 0.123, 0.108, -0.29, 0.015),
            (0.757, -2.602, 0.172, 0.086, 0.39, 0.026),
            (0.918, -2.491, 0.11, 0.144, 0.09, 0.029),
            (0.802, -2.386, 0.101, 0.152, -0.39, 0.056),
            (0.526, -2.553, 0.095, 0.147, -0.22, -0.077),
            (0.625, -2.524, 0.119, 0.119, 0.08, 0.061),
            (0.184, -2.286, 0.168, 0.157, 0.48, 0.064),
            (0.327, -2.263, 0.104, 0.122, 0.25, 0.048),
            (0.169, -2.517, 0.164, 0.062, -0.55, -0.041),
            (0.219, -2.696, 0.077, 0.217, -0.53, 0.046),
            (0.006, -2.30, 0.074, 0.184, -0.34, -0.067),
            (0.089, -2.443, 0.071, 0.114, 0.23, 0.038),
            (0.387, -2.905, 0.072, 0.132, -0.33, 0.035),
            (0.421, -3.012, 0.069, 0.082, 0.23, -0.056),
            (1.273, -2.366, 0.191, 0.097, 0.29, 0.019),
            (1.164, -2.492, 0.085, 0.115, 0.35, 0.027),
            (1.109, -2.643, 0.073, 0.069, 0.12, 0.017),
            (1.239, -2.749, 0.102, 0.06, 0.34, 0.009),
            (1.314, -2.916, 0.096, 0.089, 0.27, -0.04),
            (1.56, -3.206, 0.146, 0.165, 0.41, -0.051),
            (1.616, -3.077, 0.177, 0.143, 0.12, -0.024),
            (1.797, -2.979, 0.262, 0.121, 0.43, 0.026),
            (1.716, -2.718, 0.233, 0.146, -0.26, -0.019),
            (1.555, -2.638, 0.154, 0.116, 0.18, 0.019),
            (1.404, -2.493, 0.13, 0.079, -0.39, -0.018),
            (1.485, -2.374, 0.145, 0.091, 0.36, 0.018),
        ]
    )
    # Crest: a crossing that spills into the old track, two broken blocks
    # on the central spine and an eroded lip which admits raking light.
    pieces(
        [
            (-0.826, 2.237, 0.10, 0.14, -0.36, 0.047),
            (-0.705, 2.347, 0.143, 0.102, 0.23, -0.029),
            (-0.819, 2.552, 0.115, 0.19, -0.09, -0.012),
            (-0.771, 2.735, 0.104, 0.24, 0.14, -0.063),
            (-0.673, 2.736, 0.082, 0.107, 0.12, 0.036),
            (-0.541, 2.835, 0.103, 0.106, -0.39, -0.039),
            (-0.311, 2.19, 0.185, 0.198, 0.22, 0.033),
            (-0.165, 2.311, 0.123, 0.167, -0.36, -0.05),
            (-0.315, 2.48, 0.13, 0.154, 0.25, -0.025),
            (-0.263, 2.613, 0.117, 0.109, 0.38, -0.028),
            (-0.246, 2.724, 0.152, 0.076, -0.49, 0.006),
            (-0.094, 2.661, 0.121, 0.118, 0.17, 0.018),
            (0.203, 2.56, 0.319, 0.152, 0.19, -0.061),
            (0.152, 2.876, 0.247, 0.149, -0.31, -0.024),
            (0.15, 2.417, 0.186, 0.109, 0.24, 0.011),
            (0.315, 2.721, 0.213, 0.107, 0.36, 0.028),
            (-0.73, 3.059, 0.212, 0.12, 0.61, 0.079),
            (-0.748, 3.215, 0.22, 0.078, 0.64, -0.081),
            (-0.679, 3.351, 0.171, 0.111, 0.62, 0.043),
            (-0.961, 3.354, 0.19, 0.159, 0.1, 0.061),
            (-0.987, 3.618, 0.168, 0.298, 0.15, -0.047),
            (-0.343, 3.432, 0.18, 0.236, 0.21, -0.044),
            (-0.331, 3.748, 0.153, 0.143, -0.29, -0.036),
            (-0.132, 3.611, 0.178, 0.245, 0.14, 0.057),
            (-0.786, 3.853, 0.103, 0.177, -0.17, -0.068),
            (-0.712, 4.109, 0.184, 0.277, -0.21, -0.074),
            (-0.163, 4.14, 0.107, 0.294, 0.21, 0.044),
            (0.091, 4.372, 0.236, 0.218, 0.46, 0.043),
        ]
    )

    # A bevelled wind deposit with a long tail and a short shear face.
    # Taper the individual ends instead of stamping parallel ridges.
    for cx, cy, wx, wy, slope, rise in [
        (1.51, -2.407, 0.343, 0.123, 0.415, 0.049),
        (1.71, -2.571, 0.351, 0.179, 0.38, 0.083),
        (1.444, -2.802, 0.295, 0.15, 0.61, 0.063),
        (1.798, -2.891, 0.45, 0.117, 0.48, 0.069),
        (1.772, -3.32, 0.286, 0.194, 0.6, 0.106),
        (0.096, -2.754, 0.33, 0.12, -0.41, 0.043),
        (0.243, 2.347, 0.336, 0.153, 0.71, 0.056),
        (0.36, 2.56, 0.27, 0.141, 0.53, 0.051),
        (0.317, 2.91, 0.293, 0.171, 0.61, 0.071),
        (0.238, 3.226, 0.312, 0.21, 0.28, 0.092),
        (0.184, 3.487, 0.353, 0.194, 0.54, 0.059),
        (0.251, 3.857, 0.36, 0.228, 0.19, 0.088),
        (0.271, 4.416, 0.452, 0.356, 0.42, 0.071),
        (0.40, 4.965, 0.576, 0.283, 0.58, 0.157),
    ]:
        j = slice(*np.searchsorted(yy, (cy - 1.4, cy + 1.4)))
        a = (x[j] - cx) / wx
        b = (y[j] - cy - slope * (x[j] - cx) + 0.026 * n[j] + 0.015 * k[j] + 0.068 * a * a) / wy
        end = ramp(abs(a), 1.17, 0.42)
        lip = ramp(b, -1.23, 0.03) * ramp(b, 0.45, 0.06)
        scour = ramp(b, 0.16, 0.47) * ramp(b, 1.25, 0.52)
        gap = ramp(k[j] + 0.54 * crust[j] + 0.36 * n[j], -0.62, 0.36)
        drift = end * (0.19 + 0.81 * gap) * (0.26 if cy < 0 else 0.37)
        h[j] += rise * drift * (lip - 0.32 * scour)
        fresh[j] = np.maximum(fresh[j], lip * drift)

    # Higher up, break up the uniformly bright western lip and soften
    # the closely spaced storm ridges on the eastern bank.
    mellow = settle(u, yy, settle(u, yy, h, 0.063), 0.094)
    flank = ramp(d, 0.29, 0.61) * ramp(d, 1.77, 1.21)
    h += traverse * flank * (mellow - h) * 0.11
    edge = np.exp(-(((d + 0.23 + 0.056 * n) / 0.234) ** 2))
    h -= traverse * edge * (0.091 + 0.047 * n + 0.024 * k)
    h += traverse * np.exp(-(((d - 0.556 - 0.058 * n) / 0.24) ** 2)) * (0.021 + 0.008 * k)
    # Refill the approach from the low side of a broken transverse step.
    # A ledge of compacted snow extends past the old bearing into the cut.
    toe = x - 0.895 + 0.21 * (y + 2.68) + 0.012 * k
    plug = start * ramp(abs(y + 2.714 - 0.21 * toe + 0.009 * k), 0.211, 0.094)
    plug = plug * ramp(toe, 0.078, -0.004) * ramp(toe, -0.24, -0.058)
    h += plug * (-0.282 - 0.17 * toe + 0.019 * crust + 0.014 * k - h)
    h -= (
        start
        * 0.039
        * np.exp(-(((x - 1.166) / 0.176) ** 2) - ((y + 2.769 + 0.37 * (x - 1.17)) / 0.109) ** 2)
    )
    # A second drift rounds the old edges, retaining torn fragments of
    # the harder layer. Work in metres so the dense pick grids match.
    local = settle(u, yy, settle(u, yy, h, 0.025), 0.037)
    h += (0.44 * start + 0.58 * crest) * (local - h)
    east = crest * ramp(d, 0.38, 0.64) * ramp(d, 1.61, 1.03)
    h += east * (settle(u, yy, local, 0.073) - h) * 0.69
    eroded = ramp(abs(d), 0.98, 0.60)
    patch = ramp(k + 0.41 * crust - 0.38 * n, -0.42, 0.47)
    h += (start + crest) * (0.002 + 0.007 * eroded + 0.004 * patch) * crust
    h += (start + crest) * (0.009 * k + 0.006 * patch - 0.003) * ramp(abs(d), 0.24, 0.49)
    # Thin discontinuous remnants of a harder layer follow the cut
    # rather than the surface of the later wind deposit.
    exposed = ramp(mellow - h, 0.007, 0.084) * ramp(abs(d), 1.04, 0.55)
    fracture = ramp(abs(h + 0.126 + 0.083 * d + 0.019 * k - 0.042 * n), 0.026, 0.004)
    h += exposed * (0.014 * crust + 0.009 * k - 0.016 * fracture)
    # Settle the new windward skin without rounding off the two long cuts.
    bank = start * ramp(x, 1.04, 1.22) + crest * ramp(d, 0.39, 0.59)
    h += bank * (settle(u, yy, settle(u, yy, h, 0.026), 0.049) - h) * 0.54
    # The eastern lip curves in at the oldest tread. A broad low pillow
    # overhangs the cut in plan, petering out before the next rise.
    neck = x - 1.228 + 0.19 * (y + 2.58) - 0.027 * n
    h += start * 0.094 * np.exp(-((neck / 0.213) ** 2) - ((y + 2.582 + 0.18 * neck) / 0.127) ** 2)
    h -= (
        start
        * 0.058
        * np.exp(-(((x - 0.967) / 0.144) ** 2) - ((y + 2.439 - 0.37 * (x - 0.96)) / 0.133) ** 2)
    )
    # Scoop behind the frozen cap on the low shoulder. The highest part
    # stays on the cap, not on the far side of the excavation.
    heel = x - 1.56
    h -= start * 0.094 * np.exp(-((heel / 0.135) ** 2) - ((y + 3.213 + 0.44 * heel) / 0.142) ** 2)
    h -= (
        crest * 0.057 * np.exp(-(((x - 0.255) / 0.202) ** 2) - ((y - 2.574 + 0.1 * x) / 0.093) ** 2)
    )
    h -= (
        crest
        * 0.052
        * np.exp(-(((x + 0.255) / 0.16) ** 2) - ((y - 2.376 + 0.071 * k) / 0.173) ** 2)
    )
    # Low ripples end in shallow bowls where the snow has been blown out
    # around protruding crust. Keep the outer slope in one continuous fan.
    fan = start * ramp(x, 1.128, 1.361) * ramp(x, 2.26, 1.78)
    h += fan * (0.016 * k + 0.009 * crust + 0.015 * n)
    h += (
        fan
        * 0.045
        * np.exp(-(((x - 1.575) / 0.229) ** 2) - ((y + 2.651 - 0.29 * (x - 1.53)) / 0.134) ** 2)
    )
    h -= (
        fan
        * 0.032
        * np.exp(-(((x - 1.462) / 0.179) ** 2) - ((y + 2.677 + 0.17 * (x - 1.53)) / 0.086) ** 2)
    )
    # Splinters spalled from the cut and dragged to the toe of the next
    # step. Use the union of tilted facets to join the fragments to their
    # beds. Very small chips already belong to the loose snow mesh.
    chunks = np.zeros_like(h)
    rng = np.random.default_rng(9752)
    for cx, cy, sx, sy, count in [
        (0.118, -2.215, 0.095, 0.075, 9),
        (0.488, -2.495, 0.064, 0.11, 12),
        (0.566, -2.612, 0.065, 0.079, 7),
        (0.446, -3.035, 0.1, 0.141, 10),
        (0.855, -3.173, 0.096, 0.115, 12),
        (0.882, -2.56, 0.071, 0.097, 13),
        (0.976, -2.43, 0.076, 0.122, 19),
        (1.165, -2.465, 0.056, 0.12, 16),
        (1.024, -2.867, 0.073, 0.146, 7),
        (-0.832, 2.318, 0.119, 0.09, 13),
        (-0.749, 2.604, 0.071, 0.134, 8),
        (-0.266, 2.395, 0.076, 0.105, 9),
        (-0.188, 2.646, 0.076, 0.14, 15),
        (-0.691, 2.966, 0.105, 0.086, 12),
        (-0.817, 3.35, 0.147, 0.126, 12),
        (-0.314, 3.568, 0.073, 0.146, 8),
    ]:
        for _ in range(count):
            a = cx + sx * rng.normal() * 0.72
            b = cy + sy * rng.normal() * 0.72
            j = slice(*np.searchsorted(yy, (b - 0.18, b + 0.18)))
            radius = rng.uniform(0.028, 0.064)
            tilt = rng.uniform(-1.2, 1.2)
            du = (x[j] - a) / radius
            dv = (y[j] - b) / radius
            v = (dv - tilt * du) * rng.uniform(0.66, 1.42)
            edge = np.maximum(abs(du), np.maximum(abs(v), abs(0.67 * du + 0.77 * v)))
            top = radius * rng.uniform(0.35, 0.83) * (1.0 + 0.26 * du - 0.19 * v + 0.13 * crust[j])
            chunks[j] = np.maximum(chunks[j], ramp(edge, 1.09, 0.33) * top)
    h += chunks
    fresh = np.maximum(fresh, ramp(chunks, 0.006, 0.037))
    # The upper crest merges back into the older, barely visible steps.
    mask = (
        movable
        * ramp(abs(d), 1.96, 1.34)
        * (
            start * (1.0 - 0.43 * ramp(x, 1.1, 1.285))
            + crest
            * (1.0 - (0.81 - 0.32 * ramp(d, 0.31, 0.57)) * ramp(y, 3.05, 3.83))
            * (1.0 - 0.38 * ramp(d, 0.29, 0.61))
            + traverse * 0.38 * ramp(abs(d), 0.94, 0.46)
        )
    )
    z += mask * (h - old)
    pressure = np.minimum(1.0, np.maximum(hard, exposed))
    ice += mask * (np.maximum(ice, 0.9 * pressure) - ice)
    ice *= 1.0 - 0.56 * mask * fresh

    # Under the buttress the lip is sheltered. Dense, exposed ice extends
    # across the older boot shelves up to the edge of the intact wind slab.
    rows = slice(*np.searchsorted(yy, (-0.67, 1.24)))
    _sheltered_cut(
        x[rows],
        y[rows],
        d[rows],
        z[rows],
        ice[rows],
        grade[rows],
        n[rows],
        k[rows],
        crust[rows],
        movable[rows],
        anchors,
        ramp,
    )


def _sheltered_cut(x, y, d, z, ice, grade, n, k, crust, movable, anchors, ramp):
    """Cut through a capped layer of old snow in the shadow of the spur."""
    run = ramp(y, -0.62, -0.32) * ramp(y, 1.14, 0.78)
    line = np.interp(
        y,
        [-0.64, -0.32, -0.17, 0.05, 0.26, 0.49, 0.71, 1.14],
        [0.17, 0.151, 0.111, 0.043, -0.036, -0.077, -0.129, -0.158],
    )
    a = x - line + 0.022 * n + 0.011 * k + 0.004 * crust
    face = ramp(a, -0.054, 0.038)
    bank = ramp(a, -0.293, -0.074) * ramp(a, 0.263, 0.086)
    floor = -0.197 + 0.037 * n + 0.016 * k + 0.012 * crust
    # Thin lenses of ice break off the base of the face. Leave rock-side
    # snow rounded above a much steeper, chipped contact between layers.
    lens = ramp(abs(a + 0.068 + 0.013 * k), 0.031, 0.007)
    cap = floor + (0.208 + 0.026 * n - 0.017 * k) * face - 0.024 * lens
    relief = bank * (cap - (z - grade)) * 0.88
    # Discontinuous sidewalls on the older, lower step. The upper end
    # has accumulated a knuckle of refrozen debris from a crossing track.
    inside = ramp(a, -0.05, -0.125) * ramp(a, -0.79, -0.55)
    heel = ramp(abs(a + 0.387 + 0.057 * n), 0.205, 0.085)
    plane = y + 0.23 * a + 0.032 * n + 0.011 * k
    fill = ramp(abs(plane - 0.187), 0.124, 0.026) * ramp(abs(a + 0.23), 0.238, 0.05)
    relief += inside * (-0.049 * heel - 0.038 + 0.041 * k + 0.013 * crust + 0.073 * fill)
    relief += ramp(a, 0.026, 0.138) * ramp(a, 0.64, 0.25) * (0.016 * n + 0.009 * k + 0.005 * crust)
    z += movable * run * np.clip(relief, -0.142, 0.098)
    # Bearing heights remain locked while the pressure ice continues
    # across the load area. Exclude pick sites from the optical changes.
    weight = run * ramp(abs(d), 1.17, 0.77)
    for anchor in anchors:
        ax, ay, _ = anchor["location"]
        weight = weight * ramp(np.hypot(x - ax, y - ay), 0.151, 0.231)
    core = np.clip(0.929 + 0.057 * k + 0.041 * crust - 0.117 * fill, 0.7, 0.98)
    snow = 0.075 + 0.072 * ramp(k + 0.37 * crust, -0.41, 0.35)
    ice += weight * (core + (snow - core) * ramp(a, -0.021, 0.061) - ice)
