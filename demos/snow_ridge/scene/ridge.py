"""Surveyed ascent, old boot channels, cornices and the jointed right spur.

Height arrays are needed only during generation. All shape, deposits and
pressure data live in ordinary editable meshes in the finished scene.
"""

import math

import numpy as np

from .common import ANCHORS, ROOT, coll, mesh

# y, x of survey grid spine, x of path, z on undisturbed bank, left / right
# break of slope. Crest continuation from triangulated landmarks.
SECTIONS = np.array(
    [
        (-29, 6, 5.5, -24, 1, 8),
        (-10, 3.6, 3.25, -6.7, 0.5, 5),
        (-4.4, 1.97, 1.68, -2.88, -0.14, 3),
        (-3.4, 1.55, 1.26, -2.16, -0.14, 2.92),
        (-3.12, 1.405, 1.02, -1.96, -0.54, 2.95),
        (-2.7, 1.3, 0.84, -1.66, -1.21, 2.64),
        (-2.3, 0.99, 0.62, -1.37, -1.28, 2.06),
        (-1.8, 0.67, 0.26, -1.03, -1.2, 1.77),
        (-1.45, 0.53, 0.08, -0.78, -1.19, 1.6),
        (-1, 0.42, -0.05, -0.43, -1.2, 1.4),
        (-0.52, 0.345, -0.105, -0.065, -1.29, 1.26),
        (-0.18, 0.272, -0.105, 0.186, -1.49, 1.22),
        (0.1, 0.21, -0.24, 0.40, -1.47, 1.20),
        (0.57, 0.13, -0.32, 0.76, -1.67, 1.11),
        (0.84, 0.102, -0.36, 0.963, -1.79, 0.92),
        (1.3, 0.07, -0.45, 1.25, -1.54, 0.81),
        (1.73, 0.069, -0.45, 1.51, -1.29, 0.705),
        (2.02, 0.09, -0.4, 1.686, -1.22, 0.634),
        (2.3, 0.1, -0.46, 1.86, -1.23, 0.62),
        (2.68, 0.03, -0.55, 2.05, -1.38, 0.62),
        (3.0, -0.015, -0.6, 2.16, -1.62, 0.56),
        (3.68, -0.08, -0.64, 2.46, -1.83, 0.51),
        (4.3, -0.12, -0.571, 2.64, -1.63, 0.47),
        (5, -0.19, -0.64, 2.79, -1.7, 0.32),
        (5.9, -0.35, -0.88, 2.94, -2.17, 0.81),
        (6.45, -0.54, -1.08, 3.03, -2.4, 0.57),
        (7.2, -0.73, -1.31, 3.16, -2.62, -0.15),
        (8.2, -0.98, -1.52, 3.25, -2.95, -0.1),
        (9.2, -1.22, -1.77, 3.34, -3.13, -0.46),
        (10.4, -1.57, -2.14, 3.54, -3.5, -0.81),
        (11.1, -2.05, -2.57, 3.75, -4.3, -0.81),
        (12.38, -2.85, -3.37, 4.22, -5.5, -0.63),
        (13.6, -3.45, -3.95, 4.43, -5.9, -2.36),
        (14.9, -4.23, -4.7, 4.74, -6.4, -3.43),
        (16.1, -4.82, -5.34, 4.97, -6.99, -4.08),
        (17.6, -4.93, -5.43, 5.28, -6.86, -4.13),
        (18.9, -4.61, -5.12, 5.79, -6.74, -3.24),
        (19.8, -4.44, -4.96, 6.2, -6.95, -3.2),
        (21, -4.37, -4.91, 6.65, -7.1, -3.57),
        (22.1, -4.46, -4.96, 6.99, -7.38, -3.6),
        (23.7, -4.43, -4.93, 7.16, -7.58, -3.35),
        (24.5, -4.31, -4.8, 7.36, -7.52, -3.68),
        (27, -4.94, -5.54, 7.55, -6.74, -4.89),
        (32, -5.18, -5.74, 7.43, -6.65, -5.31),
        (39, -5.28, -5.8, 7.5, -6.58, -5.23),
        (49, -5.41, -5.92, 9.47, -6.98, -5.58),
        (66, -8.22, -8.71, 14.02, -9.22, -8.03),
        (76, -9.01, -9.5, 15.74, -10.25, -8.6),
        (81, -9.77, -10.28, 16.4, -11.21, -9.08),
        (86, -11, -11.5, 15.87, -12.38, -10.9),
        (103, -15.1, -15.63, 7.15, -18, -14),
        (135, -17, -17.5, -22, -24, -13),
    ],
    float,
).T


def blend(a, b, t):
    return a + (b - a) * t


def ramp(x, a=0, b=1):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def field(y, col):
    return np.interp(y, SECTIONS[0], SECTIONS[col])


def noise(x, y, k):
    # Cubic lattice with a rotated domain. Independent deterministic seeds.
    u, v = x * 0.952 + y * 0.306, y * 0.952 - x * 0.306
    i, j = np.floor(u).astype("i"), np.floor(v).astype("i")
    s, t = ramp(u - i), ramp(v - j)
    r = np.random.default_rng(k).uniform(-1.0, 1.0, (256, 256))
    return blend(
        blend(r[j & 255, i & 255], r[j & 255, (i + 1) & 255], s),
        blend(r[(j + 1) & 255, i & 255], r[(j + 1) & 255, (i + 1) & 255], s),
        t,
    )


def sample_grid(grid, x, y):
    x = np.clip(x, 0, grid.shape[1] - 1.001)
    y = np.clip(y, 0, grid.shape[0] - 1.001)
    i, j = x.astype("i"), y.astype("i")
    a, b = x - i, y - j
    return blend(
        blend(grid[j, i], grid[j, i + 1], a), blend(grid[j + 1, i], grid[j + 1, i + 1], a), b
    )


def blur(a):
    a = np.pad(a, 1, mode="edge")
    return (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2]) * 0.125 + a[1:-1, 1:-1] * 0.5


def survey(x, y, base):
    # Work in detrended elevation to keep the grade through occluded regions.
    # Use only spatial coordinates, never source colours.
    px, py, pz = np.loadtxt(ROOT / "data" / "snow_heights.csv", delimiter=",", skiprows=1).T
    a = np.zeros((380, 177))
    c = np.zeros_like(a)
    j = np.rint((py + 4) * 25).astype("i")
    i = np.rint((px + 4) * 25).astype("i")
    a[j, i] = pz - field(py, 3)
    c[j, i] = 1.0
    w = c.copy()
    for _ in range(12):
        a = np.where(c, a, blur(a))
        w = np.where(c, w, blur(w))
    a = blur(a / np.maximum(w, 0.008))
    i = (x + 4) * 25
    j = (y + 4) * 25
    weight = ramp(sample_grid(w, i, j), 0.02, 0.93) * ramp(y, -3.68, -3.27) * ramp(y, 10.76, 10.06)
    return blend(base, field(y, 3) + sample_grid(a, i, j), weight)


def _grid():
    def axis(lo, steps):
        vals = [
            np.linspace(p, q, n, endpoint=False) for (p, _), (q, n) in zip([(lo, 0)] + steps, steps)
        ]
        return np.concatenate(vals)

    # Spine passes directly through all axe placements.
    u = axis(
        -46,
        [
            (-4, 20),
            (-1.4, 34),
            (-0.86, 30),
            (-0.18, 75),
            (0.18, 100),
            (0.72, 34),
            (1.48, 25),
            (4, 24),
            (49, 24),
        ],
    )
    yy = axis(-29, [(-6, 20), (-3.6, 51)])
    y = -3.6
    fine = []
    while y < 3.65:
        fine.append(y)
        dist = min(abs(y - a["location"][1]) for a in ANCHORS)
        y += np.interp(dist, [0.135, 0.21], [0.0035, 0.0098])
    yy = np.r_[
        yy,
        fine,
        axis(
            y, [(6, 130), (11, 224), (16, 131), (26, 142), (36, 60), (59, 55), (85, 40), (135, 26)]
        ),
    ]
    return u, yy, field(yy, 1)


def _topography(u, yy, spine):
    y = yy[:, None]
    x = spine[:, None] + u[None, :]
    trail = field(y, 2)
    grade = field(y, 3)
    dx = x - trail
    n = noise(x / 0.38, y / 0.47, 11)
    k = noise(x / 0.116, y / 0.115, 12)
    irregular = 0.031 * n + 0.016 * k
    w = 0.38 + 0.095 * ramp(y, 3, 13) + 0.042 * noise(y, y * 2, 7)
    p = dx + irregular
    path = ramp(abs(p), w + 0.15, w - 0.075)
    high = ramp(y, 10, 16)
    left = field(y, 4) + 0.065 * n
    right = field(y, 5) + 0.047 * n
    edge = np.maximum(left - x, x - right)
    far = ramp(y, 25, 65)
    base = grade - 0.055 * path + 0.034 * n + 0.014 * k
    base += 0.095 * ramp(-dx, 0.38, 1.2) * (1 - high)
    # Twin cornices above the saddle, the inside of each follows the chute.
    for a, b, h, s, t in [
        (-0.95, 12.36, 0.13, 0.96, 0.76),
        (-6.84, 16.09, 0.29, 0.57, 0.76),
        (-6.95, 21.34, 0.96, 1.21, 1.75),
        (-7.5, 23, 0.575, 1.14, 1.71),
        (-3.7, 19.65, 0.26, 0.51, 0.95),
        (-4.12, 24.36, 0.19, 0.58, 0.93),
    ]:
        base += h * np.exp(-(((x - a) / s) ** 2) - ((y - b) / t) ** 2)
    # Below the measured area the far face rolls over into the glacier.
    slope = blend(np.where(dx < 0, 1.74, 1.59), np.where(dx < 0, 1.18, 1.08), high)
    slope = blend(slope, 0.81, far)
    eroded = np.maximum(0, edge + 0.12)
    fall = eroded**2 / (eroded + 0.32 + far * 2.35) * slope
    base -= fall * 0.16
    z = survey(x + irregular * 0.43, y + k * 0.007, base) - fall * 0.84
    # Cornice wind lip over the left wall. Soft transition keeps the
    # measured/interpolated boundary from making a seam in grazing light.
    z -= 0.185 * np.exp(-(((x + 1.79) / 0.61) ** 2) - ((y - 3.34) / 0.91) ** 2)
    z += 0.051 * np.exp(-(((x - 0.825) / 0.38) ** 2) - ((y - 5.81) / 0.51) ** 2)
    z += 0.032 * np.exp(-(((x - 0.48) / 0.31) ** 2) - ((y - 1.76) / 0.43) ** 2)
    z += 0.045 * np.exp(-(((x + 1.4) / 0.35) ** 2) - ((y - 1.52) / 1.16) ** 2)
    z += 0.061 * np.exp(-(((x - 0.3) / 0.32) ** 2) - ((y + 3.1) / 0.36) ** 2)
    # Long fluting down the steep flanks and drifting lips. The windward
    # shoulder is steeper, the lee slope flows down over older snow.
    ledge = ramp(edge, -0.44, 0.26)
    z += ledge * (0.118 * noise(x / 1.13, y / 0.56, 52) + 0.048 * noise(x / 1.13, y / 0.205, 51))
    z += 0.093 * high * (1 - far) * noise(x / 0.56, y / 0.39, 60) * ramp(edge, 1.2, 0.1)
    z += 0.074 * high * noise(x / 0.93, y / 0.69, 61) * ramp(edge, 2.0, 0.33)
    z += ramp(edge, 0.3, 8) * (0.49 * noise(x / 5, y / 3, 24) + 1.34 * noise(x / 12, y / 9, 17))
    # Reduce short steep edges at the transition between measured height
    # samples, without flattening the two measured lobes of the cornice.
    z = _settle(u, yy, z, 0.038)
    # Wind ripples under older tracks.
    crust = noise(x / 0.051, y / 0.065, 14)
    grain = noise(x / 0.021, y / 0.02, 15)
    wave = noise(x / 0.175, (y + 0.016 * k + 0.14 * x) / 0.034, 72)
    z += (0.006 * wave + 0.003 * crust + 0.0018 * grain) * ramp(edge, 1.2, -0.05)
    # Corrugated rime on cut banks, worn down the centre by old traffic.
    rim = ramp(abs(p), w - 0.13, w - 0.018) * ramp(abs(p), w + 0.116, w + 0.008)
    z += rim * (0.014 + 0.014 * n + 0.008 * crust + 0.014 * k)
    slope_track = ramp(y, 6, 1)
    local = p - 0.035 * n
    split = abs(local) - (0.18 * w / 0.38)
    channel = ramp(abs(split), w * 0.5, w * 0.2)
    echo = noise(x / 0.19, y / 0.25, 28)
    scour = np.clip(0.019 + 0.014 * echo + 0.015 * ramp(y, 3, 13) + 0.14 * far, 0, 1)
    z += path * (
        0.026 * k
        + 0.011 * crust
        + 0.006 * grain
        - (0.34 + 0.66 * channel) * scour
        + 0.026 * echo * slope_track
    )
    z += 0.061 * high * noise(x / 0.32, y / 0.35, 71) * ramp(edge, 1, -0.1)
    # A second, older ascent line. Paired hollows are asymmetric, with the
    # compressed forward shelf broken into the next climber's kicked step.
    index = (y + 0.039 * n + 0.076 * np.cos(4 * y) + 0.09 * echo) / (0.36 + 0.1 * ramp(y, 12, 61))
    step = np.floor(index)
    offset = local - (0.175 + 0.056 * k) * np.where(step % 2, 1, -1)
    tread = np.hypot(offset / 0.143, (index - step - 0.5) * 2.11)
    print_mask = ramp(tread, 1.26, 0.72)
    z += ramp(y, 2.4, 5.2) * (
        0.018 * np.exp(-(((tread - 1.12) / 0.32) ** 2)) - print_mask * (0.043 + 0.032 * k)
    )
    z -= channel * path * (0.021 * k + 0.014) * ramp(y, 2.28, 3.28) * ramp(y, 6.9, 5.8)
    # The far route opens into an undulating saddle. Avoid front-lit,
    # longitudinal tramlines on the crown.
    z += far * path * (0.12 * channel + 0.024)
    z -= far * 0.095 * print_mask
    # Ease low-frequency elevation across sparsely sampled flanks.
    smooth = ramp(abs(p), 0.5, 1.28) * ramp(y, 3, 8)
    z = blend(z, blur(blur(z)), smooth * 0.93)
    # Compaction is smooth over several vertices. Blue exposed vertical ice
    # stays concentrated inside the boot trench and its sharply cut sides.
    ice = path * np.clip(
        0.19
        + 0.16 * channel
        + 0.17 * echo
        + 0.105 * crust
        + 0.23 * slope_track
        + 0.21 * print_mask,
        0.06,
        0.92,
    )
    ice *= 1.0 - 0.22 * far
    _firn_features(x, y, z, ice, grade, trail, n, k, crust, grain)
    _cornices(x, y, z, grade, trail, n, k, crust)
    z = _settle(u, yy, z, 0.043)
    # Wind-filled hollows leave the broken, alternating print surfaces
    # distinguishable. The occupied track broadens above the main step.
    highwalk = ramp(y, 2.1, 3.64) * ramp(y, 25.0, 21.0)
    mask = ramp(abs(dx), 0.74, 0.245)
    lift = 0.32 * mask * ramp(y, 1.34, 2.16) + 0.18 * mask * highwalk
    z = blend(z, grade - 0.042 + 0.021 * n + 0.024 * k, lift * ramp(y, 24.0, 20.0))
    z = _settle(u, yy, z, 0.021)
    # Scattered clumps kicked out of the old steps. Irregular terraces
    # crossing the median prevent an unnaturally straight visible channel.
    packed = ramp(abs(dx), 0.96, 0.5) * ramp(y, 24.0, 19.0)
    eddy = noise(x / 0.146, (y + 0.21 * x + 0.044 * n) / 0.102, 171)
    group = noise(x / 0.29, y / 0.27, 172)
    crusted = ramp(eddy + 0.46 * k, -0.14, 0.58) * (0.82 + 0.38 * group)
    z += packed * (0.022 * crusted + 0.008 * k + 0.007 * crust) * (0.6 + 0.4 * highwalk)
    z += packed * highwalk * (0.034 * group + 0.009 * eddy - 0.012 * ramp(k, -0.06, -0.58))
    ice *= 1.0 - 0.42 * crusted * packed
    # Chipped edges of the compacted banks. Avoid uniform erosion through
    # the centre of a tread, and leave the fitted sole seats undisturbed.
    weathered = ramp(abs(dx), 0.12, 0.315) * ramp(abs(dx), 0.72, 0.445) * ramp(y, 13.0, 8.0)
    pockets = ramp(k + 0.42 * crust, -0.08, 0.46)
    fissure = ramp(abs(crust + 0.4 * grain), 0.29, 0.04)
    z += weathered * (
        pockets * (0.017 * crust + 0.008 * grain - 0.018 * fissure) + 0.023 * ramp(k, 0.35, 0.66)
    )
    ice[:] = np.maximum(ice, 0.64 * weathered * pockets * fissure)
    # Soften newly cut arrises, retaining the larger scoured flutes.
    z = blend(z, blur(blur(z)), ramp(abs(dx), 1.2, 0.52) * 0.69)
    # Angular snow left behind along both edges by other ascents. Keep a
    # compressed centre and scattered low clods, rather than continuous rails.
    chips = noise(x / 0.066, y / 0.08, 611)
    shoulder = ramp(abs(dx), 0.075, 0.23) * ramp(abs(dx), 0.88, 0.56)
    bits = ramp(k + 0.46 * echo, -0.27, 0.44)
    z += (
        ramp(y, 20, 14)
        * shoulder
        * (
            bits * (0.021 * chips + 0.009 * crust + 0.007 * grain)
            + 0.014 * echo
            + 0.014 * ramp(crust, 0.17, 0.62)
        )
    )
    # Fused fragments and local transverse wind-scour across the toe of the
    # ridge. The pointed scarps are interrupted by small drifted lobes.
    bands = noise(x / 0.32, (y - 0.29 * x + 0.018 * n + 0.01 * k) / 0.059, 441)
    mask = ramp(y, 1.65, 2.22) * ramp(y, 5.9, 4.81)
    z += mask * ramp(dx, 0.27, 0.56) * ramp(dx, 1.42, 0.79) * (0.009 * bands + 0.005 * k)
    # Build shallow ripples across the right bank. Short fine flutes die
    # out at the rounded edge of the lip; their spacing follows the slope.
    q = dx - 0.86
    sastrugi = y + 0.148 * q + 0.166 * q * q + 0.013 * k + 0.043 * n
    transverse = noise(x / 0.47, sastrugi / 0.057, 452)
    shoulder = ramp(dx, 0.29, 0.53) * ramp(dx, 1.87, 1.11) * ramp(y, 6.45, 4.7)
    z += shoulder * 0.018 * transverse
    sweep = noise(x / 0.33, (y + 0.29 * dx - 0.031 * n + 0.05 * q * q) / 0.098, 118)
    z += shoulder * (0.021 * sweep + 0.013 * ramp(sweep, -0.26, 0.33))
    right_edge = ramp(dx, 0.12, 0.24) * ramp(dx, 0.6, 0.42) * mask
    z -= 0.046 * right_edge * (0.73 + 0.24 * group)
    ice = np.maximum(ice, 0.48 * right_edge)
    # Worn terminal steps on the right ledge.
    for cx, cy, width, depth in [
        (0.95, 7.76, 0.75, 0.05),
        (1.09, 8.88, 0.96, 0.064),
        (0.83, 9.74, 0.63, 0.054),
        (1.11, 10.48, 1.15, 0.076),
        (1.63, 11.75, 1.71, 0.105),
        (1.85, 12.12, 1.44, 0.094),
    ]:
        j = slice(*np.searchsorted(yy, (cy - 0.9, cy + 0.9)))
        tx = (dx[j] - cx) / width
        ty = y[j] - cy - 0.22 * tx + 0.031 * n[j]
        lip = ramp(abs(tx), 1.21, 0.46) * ramp(abs(ty), 0.38, 0.06)
        ribbed = noise(tx / 0.082, ty / 0.28, 122)
        z[j] += lip * (depth * (0.39 + 0.5 * ribbed) + 0.011 * crust[j])
    z += 0.129 * np.exp(-(((x + 0.36) / 0.69) ** 2) - ((y - 12.32) / 0.61) ** 2)
    z += 0.062 * np.exp(-(((x + 3.86) / 0.55) ** 2) - ((y - 11.83) / 0.28) ** 2)
    # The old seats are the last consolidated surface. Allow granular
    # variation in their centres but leave loose material around the rims.
    seats_xy = _shelves(x, y, z, ice, k, grain)
    z = _settle(u, yy, z, 0.014)
    seats = z.copy()
    _lee_steps(x, y, z, grade, dx, n, k, crust)
    # Preserve the measured bearing and pitch under the five outer steps.
    for ax, ay in (
        (-0.311, 2.921),
        (-0.346, 4.108),
        (-1.251, 7.767),
        (-1.51, 8.86),
        (-1.761, 10.05),
    ):
        j = slice(*np.searchsorted(yy, (ay - 0.44, ay + 0.59)))
        r = np.hypot((x[j] - ax) / 0.146, (y[j] - ay - 0.066) / 0.282)
        z[j] = blend(seats[j], z[j], ramp(r, 1.12, 1.64))
    # Rounded cut around the final boot slot.
    groove = (
        np.exp(-(((dx - 0.22 - 0.031 * n) / 0.124) ** 2))
        * ramp(y, 1.95, 2.14)
        * ramp(y, 4.16, 3.57)
    )
    z -= groove * (0.029 + 0.008 * k)
    ice = np.maximum(ice, groove * 0.64)
    # Rework only the exposed snow. Keep the consolidated seats and the
    # measured pick planes independent of all later wind deposition.
    from .strata import weather

    weather(u, yy, x, z, ice, dx, grade, n, k, crust, seats_xy, ANCHORS, ramp, _settle)
    for anchor in ANCHORS:
        a, b, c = anchor["location"]
        nx, ny, nz = anchor["normal"]
        r = np.hypot(x - a, y - b)
        plane = c - ((x - a) * nx + (y - b) * ny) / nz
        dent = 0.005 * ramp(r, 0.027, 0.07) - 0.004 * np.exp(-(((r - 0.078) / 0.008) ** 2))
        z = blend(z, plane + dent, ramp(r, 0.135, 0.044))
        ice *= ramp(r, 0.044, 0.137)
        ice += 0.098 * ramp(r, 0.084, 0.059)
    return x, y, z, ice


def _lee_steps(x, y, z, grade, d, n, k, crust):
    """Later wind deposits, broken across the trail by older boot traffic."""
    early = ramp(y, 2.23, 2.66) * ramp(y, 5.5, 4.66)
    top = ramp(y, 4.41, 5.66) * ramp(y, 17.4, 14.3)
    # Excavation along the left lip. Leave intermittent towers standing at
    # the bends, with a broad scoop on the inside of each.
    left = ramp(-d, 0.30, 0.59) * ramp(-d, 1.91, 1.16)
    pattern = noise(x / 0.46, (y - 0.38 * d + 0.04 * n) / 0.29, 845)
    z -= left * (top + 0.54 * early) * (0.39 * np.maximum(0, z - grade - 0.04) + 0.048)
    z += (
        left
        * (top + 0.46 * early)
        * (0.122 * pattern + 0.062 * ramp(pattern, 0.15, 0.51) + 0.031 * k)
    )
    strike = noise(x / 0.22, (y - 0.28 * d + 0.026 * n) / 0.121, 849)
    z += left * (top + 0.57 * early) * (0.031 * strike + 0.046 * ramp(strike, 0.07, 0.58))
    # The leeward sides of these ridges are high enough to shelter the old
    # trail. Windward ends spread down over the convex outer face.
    h = np.zeros_like(z)
    for cy, cx, sx, sy, height, dip in [
        (2.42, 0.74, 0.39, 0.15, 0.094, 0.21),
        (2.75, 0.74, 0.38, 0.16, 0.103, 0.14),
        (3.09, 0.91, 0.57, 0.16, 0.112, 0.31),
        (3.33, 0.77, 0.49, 0.19, 0.142, 0.22),
        (3.69, 0.77, 0.51, 0.16, 0.108, 0.16),
        (4.11, 0.81, 0.58, 0.27, 0.148, 0.28),
        (4.51, 0.85, 0.49, 0.14, 0.158, 0.32),
        (4.78, 0.63, 0.34, 0.21, 0.115, 0.21),
        (5.31, 0.73, 0.61, 0.24, 0.126, 0.36),
        (5.51, 0.76, 0.49, 0.31, 0.207, 0.17),
        (5.82, 0.77, 0.56, 0.25, 0.182, 0.23),
        (6.13, 0.76, 0.41, 0.23, 0.195, 0.31),
        (6.53, 0.79, 0.63, 0.26, 0.147, 0.33),
        (7.03, 0.86, 0.59, 0.19, 0.091, 0.23),
        (7.64, 0.73, 0.54, 0.25, 0.173, 0.26),
        (7.97, 0.74, 0.55, 0.26, 0.112, 0.14),
        (8.36, 0.89, 0.65, 0.31, 0.149, 0.26),
        (8.92, 0.75, 0.51, 0.21, 0.117, 0.14),
        (9.32, 0.72, 0.59, 0.28, 0.129, 0.21),
        (9.82, 0.81, 0.61, 0.27, 0.106, 0.23),
        (10.31, 0.82, 0.69, 0.35, 0.173, 0.48),
        (10.93, 0.91, 0.74, 0.36, 0.134, 0.27),
        (11.54, 0.91, 0.69, 0.31, 0.233, 0.31),
        (12.03, 1.11, 0.87, 0.35, 0.212, 0.27),
        (12.56, 1.24, 0.81, 0.34, 0.184, 0.39),
        (13.47, 0.85, 0.56, 0.34, 0.142, 0.29),
    ]:
        j = slice(*np.searchsorted(y[:, 0], (cy - 1.0, cy + 1.0)))
        a = (d[j] - cx + 0.052 * n[j] + 0.017 * k[j]) / sx
        b = (y[j] - cy - dip * (d[j] - cx) + 0.039 * n[j] + 0.021 * k[j]) / sy
        h[j] += height * ramp(abs(a), 1.17, 0.35) * ramp(b, -0.95, 0.21) * ramp(b, 1.23, 0.44)
    shoulder = ramp(d, 0.32, 0.61) * ramp(d, 1.96, 1.25)
    z += h * ramp(d, 0.28, 0.49) * (0.59 + 0.18 * n)
    z += top * shoulder * (0.026 + 0.052 * n + 0.024 * k)
    # Subordinate flutes converge at the lowered lip.
    q = y - 0.34 * d + 0.061 * n + 0.012 * k + 0.082 * np.sin(5 * d + 1.37 * y)
    flute = noise(x / 0.51, q / 0.128, 846)
    bed = noise(x / 0.28, (q + 0.055 * flute) / 0.064, 847)
    z += (
        shoulder
        * (top + 0.72 * early)
        * (0.053 * flute + 0.032 * ramp(flute, 0.04, 0.42) + 0.023 * bed + 0.007 * crust)
    )
    # The outer apron rolls over at the lip, where the snow builds up in
    # broad fingers extending away from the sharp, broken inner face.
    outer = ramp(d, 0.83, 1.28) * ramp(d, 3.61, 2.26)
    apron = noise(x / 0.61, (y - 0.61 * d + 0.067 * n) / 0.237, 850)
    z += (
        outer
        * (top + 0.64 * early)
        * (0.189 * apron + 0.089 * ramp(apron, -0.08, 0.42) + 0.035 * flute + 0.016 * bed)
    )
    # Shorter flutes run out over the rim at a steeper angle. Inner ends
    # collect loose clods where the broken crust meets the trampled track.
    lee = noise(x / 0.28, (y - 0.75 * d + 0.057 * apron + 0.043 * n) / 0.127, 851)
    bands = ramp(d, 0.45, 0.78) * ramp(d, 2.48, 1.13)
    z += bands * (0.86 * top + 0.64 * early) * (0.057 * lee + 0.039 * ramp(lee, -0.07, 0.41))
    clod = noise(x / 0.107, (y - 0.34 * d + 0.036 * k) / 0.107, 852)
    z += (
        ramp(abs(d), 0.30, 0.445)
        * ramp(abs(d), 0.85, 0.59)
        * (top + early)
        * (0.034 * clod + 0.024 * ramp(clod + 0.52 * k, 0.09, 0.42) + 0.012 * crust)
    )
    # The upper shoulder carries several wind scoops opening onto the trail.
    for cy, drop, sy in (
        (5.06, 0.068, 0.24),
        (6.87, 0.136, 0.33),
        (7.43, 0.127, 0.23),
        (8.53, 0.116, 0.28),
        (9.06, 0.126, 0.19),
        (9.86, 0.106, 0.22),
        (10.41, 0.146, 0.32),
        (11.44, 0.126, 0.31),
    ):
        j = slice(*np.searchsorted(y[:, 0], (cy - 1.0, cy + 1.0)))
        t = (y[j] - cy + 0.38 * (d[j] - 0.82) + 0.033 * n[j]) / sy
        z[j] -= drop * shoulder[j] * ramp(abs(t), 1.12, 0.21)
    # Steepen the western wall where it falls out of sight below the spur.
    z -= (
        ramp(-d, 3.0, 10.0)
        * ramp(y, -1.0, 5.0)
        * ramp(y, 41.0, 30.0)
        * 0.76
        * np.maximum(-d - 3.0, 0.0)
    )


def _settle(u, yy, z, radius):
    """Round displaced snow ridges in metre space at variable mesh density."""
    out = z
    for coords in (u, yy):
        ids = np.arange(coords.size)
        shifted = out * 0.46
        for delta in (-radius, radius):
            ix = np.interp(coords + delta, coords, ids)
            left = np.minimum(ix.astype("i"), len(coords) - 2)
            shifted += 0.27 * blend(out[:, left], out[:, left + 1], ix - left)
        out = shifted.T
    return out


def _cornices(x, y, z, grade, trail, n, k, crust):
    """Wind slabs across the crest, with a soft crown and broken lee edge.

    Position along the crest, x offset from the boot line, height, half-
    width, half-run and skew of the ridgeline. Positive height is a slab,
    negative is wind excavation on the lee side.
    """
    d = x - trail
    ribs = [
        (2.22, 0.61, 0.049, 0.43, 0.15, -0.31),
        (2.55, 0.82, 0.067, 0.61, 0.18, -0.22),
        (2.72, 0.54, 0.054, 0.51, 0.16, -0.44),
        (2.94, 0.89, 0.053, 0.51, 0.23, -0.38),
        (3.27, 0.66, 0.041, 0.46, 0.19, -0.25),
        (3.37, -0.76, 0.08, 0.46, 0.19, 0.24),
        (3.64, -0.99, 0.086, 0.44, 0.27, 0.4),
        (4.30, -0.85, 0.085, 0.58, 0.27, 0.41),
        (4.65, 0.81, 0.072, 0.64, 0.16, -0.27),
        (4.92, -0.79, 0.117, 0.54, 0.34, 0.18),
        (5.19, 0.56, 0.135, 0.48, 0.27, -0.41),
        (5.48, 1.03, 0.138, 0.58, 0.28, -0.24),
        (5.79, 0.87, 0.169, 0.62, 0.36, -0.45),
        (6.12, 1.27, 0.144, 0.76, 0.44, -0.32),
        (6.37, 0.88, 0.158, 0.68, 0.52, -0.32),
        (6.56, -0.93, 0.113, 0.56, 0.46, 0.27),
        (6.88, 0.92, 0.247, 0.74, 0.45, -0.33),
        (7.19, 0.67, 0.108, 0.46, 0.29, -0.14),
        (7.58, 0.93, 0.205, 0.61, 0.38, -0.35),
        (7.78, -0.96, 0.095, 0.65, 0.29, 0.22),
        (8.12, 1.15, 0.131, 0.81, 0.51, -0.28),
        (8.35, 0.69, 0.137, 0.55, 0.34, -0.54),
        (8.52, -1.1, 0.105, 0.74, 0.18, 0.42),
        (8.93, 0.91, 0.208, 0.72, 0.40, -0.21),
        (9.12, -0.85, 0.185, 0.67, 0.34, 0.39),
        (9.42, 1.27, 0.219, 0.63, 0.36, -0.37),
        (9.68, 0.72, 0.160, 0.61, 0.28, -0.52),
        (9.91, -0.86, 0.121, 0.72, 0.24, 0.41),
        (10.1, 1.01, 0.196, 0.92, 0.44, -0.51),
        (10.64, -0.73, 0.119, 0.58, 0.27, 0.29),
        (10.83, 1.23, 0.169, 1.09, 0.31, -0.37),
        (11.08, 1.07, 0.081, 0.74, 0.21, -0.56),
        (11.41, -1.1, 0.112, 0.98, 0.35, 0.35),
        (11.63, 1.86, 0.176, 1.22, 0.48, -0.28),
        (12.05, 1.72, 0.211, 1.28, 0.52, -0.23),
        (12.29, 2.24, 0.219, 1.43, 0.64, -0.31),
        (12.47, -1.54, 0.154, 1.12, 0.49, 0.24),
        (13.57, 1.53, 0.112, 0.89, 0.31, -0.49),
        (14.4, 1.1, 0.181, 0.88, 0.47, -0.42),
        (15.14, 1.02, 0.172, 1.02, 0.35, -0.31),
        (15.68, -0.96, 0.094, 0.79, 0.32, 0.27),
        (16.14, 0.76, 0.107, 0.69, 0.34, -0.28),
        (18.15, 0.91, 0.186, 0.97, 0.44, -0.28),
        (18.74, -1.12, 0.146, 0.78, 0.34, 0.17),
        (19.62, 1.48, 0.169, 1.35, 0.52, -0.21),
        (21.11, 1.24, 0.181, 1.12, 0.43, -0.27),
        (22.62, 1.37, 0.134, 1.24, 0.58, -0.23),
    ]
    shelf = np.zeros_like(z)
    for cy, cx, h, rx, ry, slope in ribs:
        ext = 1.65 * (ry + abs(slope) * rx)
        j = slice(*np.searchsorted(y[:, 0], (cy - ext, cy + ext)))
        sx = d[j] - cx
        tx = (sx + 0.055 * n[j] + 0.015 * k[j]) / rx
        ty = (y[j] - cy - sx * slope + 0.034 * n[j] + 0.019 * k[j] + 0.048 * tx**2) / ry
        # Packed snow breaks more sharply on the uphill, wind-exposed face.
        profile = np.hypot(tx, ty * blend(0.91, 1.43, ramp(ty, -0.17, 0.48)))
        hump = 0.78 * ramp(profile, 1.19, 0.12) + 0.22 * ramp(profile, 0.91, 0.52)
        shelf[j] += h * hump * (1 + 0.115 * n[j] + 0.042 * k[j] + 0.027 * crust[j])
    # Keep isolated terraces rather than a raised continuous wall down the
    # entire track. Existing surveyed cornices need less deposited snow.
    rim = ramp(d, 0.42, 0.92) * ramp(d, 2.32, 1.35) * ramp(y, 4.8, 5.8) * ramp(y, 12, 10.4)
    z -= rim * 0.4 * np.maximum(0, z - grade - 0.12)
    z += shelf * (0.69 - 0.17 * ramp(y, 4.71, 5.84) + 0.27 * ramp(y, 10.8, 12.1))
    # Rounded infill against the ice, with a wind scoop just below each lip.
    cap = ramp(y, 4.1, 6.1) * ramp(y, 22.0, 17.7)
    z += cap * 0.037 * np.exp(-(((d - 1.17) / 0.56) ** 2))
    z += cap * 0.04 * np.exp(-(((d - 1.41) / 0.63) ** 2)) * ramp(y, 16.0, 11.1)
    # A lower apron behind the nearer shoulder. A concavity separating
    # these slopes shows up as a long diagonal shadow from above.
    apron = ramp(y, 8.6, 12.8) * ramp(y, 34.0, 22.0) * ramp(d, 1.0, 2.19)
    z += apron * (0.31 * np.sin((d + 0.49 * y) * 1.35) + 0.14 * noise(x / 1.3, y / 0.78, 97))
    z += (
        ramp(y, 7.0, 14.0)
        * ramp(y, 36.0, 25.0)
        * ramp(d, 0.7, 1.88)
        * (
            0.051 * noise(x / 0.91, (y + 0.35 * x) / 0.31, 99)
            + 0.042 * noise(x / 1.5, y / 0.42, 101)
        )
    )
    # Long fans flow down the steep right face. A low secondary lip lies
    # below the break of slope and meets the skyline behind the first one.
    down = ramp(d, 1.0, 3.5) * ramp(y, 12.0, 18.0) * ramp(y, 89.0, 68.0)
    valley = y + 0.41 * x - 0.018 * x**2 + 0.28 * n
    z += down * (
        1.04 * np.exp(-(((valley - 20.9) / 2.9) ** 2))
        - 0.73 * np.exp(-(((valley - 24.4) / 1.86) ** 2))
        + 0.32 * noise(x / 4.9, valley / 1.93, 411)
        + 0.094 * noise(x / 1.9, valley / 0.54, 412)
    )
    # Broader crosswind breaks along the exposed summit. The vertical
    # leeward cut is constrained between the trail and the roll-over.
    for cy, cx, sx, sy, h, dip in [
        (5.64, -0.92, 0.72, 0.48, 0.128, 0.26),
        (5.34, 0.89, 0.65, 0.43, 0.12, -0.24),
        (6.28, 0.92, 0.87, 0.47, 0.09, 0.27),
        (6.92, 0.98, 0.77, 0.32, 0.143, 0.17),
        (7.42, 1.08, 0.62, 0.42, 0.154, 0.31),
        (8.18, 1.02, 0.76, 0.43, 0.17, 0.29),
        (8.86, 0.65, 0.63, 0.48, 0.09, 0.19),
        (9.12, 1.13, 0.74, 0.33, 0.17, 0.42),
        (9.61, -1.15, 0.69, 0.33, 0.145, -0.23),
        (10.12, 0.83, 0.76, 0.26, 0.104, 0.15),
        (10.56, 1.02, 0.68, 0.46, 0.084, 0.26),
        (11.12, 1.46, 1.31, 0.45, 0.245, 0.24),
        (11.96, 1.97, 1.48, 0.47, 0.244, 0.27),
        (12.18, 2.53, 1.42, 0.56, 0.228, 0.19),
        (12.54, -1.5, 1.04, 0.38, 0.177, -0.17),
        (14.45, 0.81, 0.84, 0.39, 0.135, 0.23),
        (15.48, 1.21, 0.93, 0.46, 0.176, 0.21),
        (17.58, 1.17, 1.09, 0.61, 0.19, 0.18),
        (19.42, 1.45, 1.15, 0.66, 0.192, 0.4),
        (22.02, 1.07, 0.9, 0.54, 0.21, 0.32),
        (22.44, 1.47, 0.94, 0.49, 0.157, 0.27),
        (23.63, 1.48, 1.07, 0.41, 0.128, 0.49),
    ]:
        ext = 1.5 * (sy + abs(dip) * sx)
        j = slice(*np.searchsorted(y[:, 0], (cy - ext, cy + ext)))
        wx = (d[j] - cx) / sx
        wy = (y[j] - cy - dip * (d[j] - cx) + 0.061 * n[j] + 0.018 * k[j]) / sy
        depth = ramp(wy, -0.36, 0.15) * ramp(wy, 1.15, 0.21)
        z[j] += (
            h
            * depth
            * ramp(abs(wx), 1.22, 0.35)
            * (1 + 0.116 * n[j] + 0.052 * k[j])
            * (0.67 if cx < 0 else 1.0)
        )


def _firn_features(x, y, z, ice, grade, trail, n, k, crust, grain):
    # Sastrugi on the shoulders, truncated by a hard snow crust. The wide
    # column is cohesive snow; the cut through it is darker refrozen ice.
    p = x - trail
    wind = noise(x / 0.26, (y + 0.027 * n + 0.015 * k + 0.19 * x) / 0.07, 81)
    cuts = noise(x / 0.32, (y + 0.035 * n + 0.018 * k + 0.31 * x) / 0.115, 82)
    exposed = ramp(abs(p), 0.39, 0.565) * ramp(abs(p), 1.99, 1.05)
    z += exposed * (0.009 * wind + 0.017 * cuts + 0.023 * n + 0.009 * k + 0.004 * crust)
    z += exposed * 0.023 * (ramp(cuts, 0.025, 0.45) - 0.5)
    # Swept crests of old wind slabs. Vary the wavelength, amplitude and
    # direction continuously across each shelf, so that the sun grazes only
    # narrow parts of the waves. Their profile has a soft windward side and
    # a steeper scarp. The next stratum nearly buries the previous one.
    bank = ramp(p, 0.365, 0.60) * ramp(p, 1.95, 1.33) * ramp(y, 16.5, 8.3)
    phase = y + 0.34 * p + 0.077 * n + 0.026 * k + 0.11 * np.sin(x * 5.1 + y * 1.23)
    lobe = noise(x / 0.45, phase / 0.169, 87)
    ridges = noise(x / 0.35, (phase + 0.037 * lobe) / 0.075, 88)
    flow = 0.46 * ramp(lobe, -0.35, 0.29) + 0.54 * lobe - 0.23
    z += bank * (0.022 * flow + 0.008 * ridges + 0.005 * ramp(ridges, 0.22, 0.63))
    # Long uneven groove along the ascent, broken by crossings lower down.
    center = trail + np.interp(
        y,
        [-4, -2.8, -2, -0.3, 0.88, 1.56, 2.2, 2.7, 3.5, 4.4, 5, 6, 7.2, 10, 12, 16, 25],
        [
            0.17,
            0.16,
            0.175,
            0.17,
            0.169,
            0.215,
            0.215,
            0.244,
            0.27,
            0.21,
            0.209,
            0.185,
            0.123,
            0.075,
            0.12,
            0.115,
            0.16,
        ],
    )
    # A real boot trail consists of overlapping oval steps. At higher
    # elevations it opens into a broad, nearly level trampled saddle.
    height = ramp(y, 4.0, 7.55)
    ran = 0.034 * n + 0.013 * k + 0.066 * height * np.sin(y * 3.2)
    t = x - center + ran
    w = 0.156 + 0.032 * n + 0.015 * k + 0.086 * height
    groove = np.exp(-((t / w) ** 2) * 0.83) * ramp(y, -3.91, -2.7) * ramp(y, 15.0, 10.2)
    lip = np.exp(-(((t - w - 0.155) / 0.185) ** 2)) * ramp(y, -3.91, -2.7) * ramp(y, 10.0, 5.0)
    z += lip * (0.026 + 0.022 * n + 0.014 * k + 0.009 * wind + 0.014 * cuts)
    bed = grade - (0.152 - 0.105 * height + 0.026 * n) + 0.029 * k + 0.016 * crust + 0.009 * grain
    strength = 0.68 * ramp(y, 1.21, 1.87) + 0.08
    strength *= 1 - 0.30 * ramp(y, 2.89, 3.55) - 0.38 * height
    crossing = ramp(y, 2.29, 2.51) * ramp(y, 2.88, 2.68)
    z[:] = blend(z, bed, groove * strength * (1.0 - 0.63 * crossing))
    ice[:] = np.maximum(ice, (0.64 + 0.09 * crust - 0.25 * height) * groove)
    # Top of the boot channel at the head of the ridge has filled with
    # drifted snow. Tread marks here are staggered, not repeated at pitch.
    infill = ramp(y, 4.6, 6.6) * ramp(y, 23, 18) * ramp(abs(p), 0.68, 0.236)
    z[:] = blend(z, grade - 0.035 + 0.029 * n + 0.036 * k + 0.019 * crust, 0.41 * infill)
    # Fractured wind lips. Each placement is an embedded rise in the same
    # continuous surface. Finer rime grows in sheltered recesses behind it.
    rises = [
        (-1.11, 0.73, 0.17, 0.26, 0.08),
        (-0.23, 0.7, 0.19, 0.24, 0.06),
        (-0.47, 1.98, 0.19, 0.16, 0.103),
        (-0.46, 2.57, 0.172, 0.32, 0.116),
        (-0.64, 2.67, 0.143, 0.24, 0.099),
        (-0.98, 2.32, 0.145, 0.39, 0.08),
        (0.096, 2.284, 0.187, 0.20, 0.056),
        (0.285, 2.394, 0.26, 0.225, 0.052),
        (0.135, 2.68, 0.31, 0.195, 0.086),
        (0.37, 2.732, 0.28, 0.144, 0.06),
        (-0.535, 2.14, 0.173, 0.17, 0.111),
        (-0.65, 2.528, 0.134, 0.11, 0.094),
        (-0.45, 2.665, 0.14, 0.139, 0.104),
        (-0.537, 2.86, 0.18, 0.121, 0.13),
        (-0.826, 3.13, 0.186, 0.188, 0.095),
        (-0.623, 3.14, 0.147, 0.117, 0.075),
        (0.18, 2.93, 0.27, 0.25, 0.055),
        (0.256, 3.16, 0.34, 0.33, 0.07),
        (0.026, 3.31, 0.24, 0.25, 0.027),
        (0.24, 3.71, 0.47, 0.36, 0.042),
        (0.31, 3.928, 0.26, 0.28, 0.077),
        (0.15, 4.155, 0.211, 0.36, 0.056),
        (-1.65, 3.23, 0.315, 0.31, 0.183),
        (-1.27, 3.09, 0.234, 0.425, 0.116),
        (-1.32, 4.12, 0.43, 0.349, 0.113),
        (-1.84, 3.98, 0.36, 0.57, 0.115),
        (-0.21, 4.77, 0.18, 0.28, 0.104),
        (0.036, 4.86, 0.25, 0.25, 0.136),
        (0.805, 5.91, 0.254, 0.42, 0.185),
        (0.22, 6.12, 0.271, 0.279, 0.159),
        (-0.071, 6.28, 0.26, 0.33, 0.107),
        (-2.34, 7.32, 0.34, 0.56, 0.097),
        (-0.47, 8.41, 0.22, 0.43, 0.112),
        (-0.38, 9.21, 0.187, 0.338, 0.15),
        (-0.79, 11.82, 0.68, 0.41, 0.186),
        (-1.19, 12.15, 0.31, 0.79, 0.216),
        (-1.57, 12.52, 0.42, 0.49, 0.122),
        (-3.58, 14.89, 0.3, 0.42, 0.24),
        (-6.68, 16.35, 0.39, 0.54, 0.23),
        (-4.23, 16.78, 0.52, 0.73, 0.185),
        (-3.69, 19.45, 0.6, 0.31, 0.153),
        (-6.67, 19.76, 0.41, 0.64, 0.26),
    ]
    rng = np.random.default_rng(38744)
    for i in range(125):
        cy = rng.uniform(4.14, 24.6)
        side = 1 if rng.uniform() < 0.53 else -1
        cx = field(cy, 2) + side * rng.uniform(0.43, 1.63)
        size = rng.uniform(0.185, 0.411) * min(1.72, cy / 6.5)
        rises.append((cx, cy, size, size * rng.uniform(0.73, 1.8), size * rng.uniform(0.095, 0.26)))
    for cx, cy, sx, sy, h in rises:
        j1, j2 = np.searchsorted(y[:, 0], [cy - 1.55 * sy, cy + 1.55 * sy])
        j = slice(j1, j2)
        u = (x[j] - cx) / sx
        v = (y[j] - cy) / sy
        u += 0.18 * v + 0.12 * n[j] + 0.057 * k[j]
        r = np.hypot(u, v + 0.1 * k[j])
        terrain = ramp(r, 1.17, 0.24)
        ledge = ramp(r + 0.063 * k[j], 0.9, 0.622)
        z[j] += (
            h
            * (0.78 - 0.46 * ramp(cy, 2.72, 4.9))
            * (terrain * 0.77 + ledge * 0.23)
            * (1 + 0.24 * k[j] + 0.116 * crust[j])
        )


def _shelves(x, y, z, ice, k, grain):
    # Local grade of the old steps. Fit small weathered shelves under the
    # actual approach in metres, allowing the animated teeth to bite later.
    # Mesh generation only. No driver or armature dependencies in the file.
    contacts = [
        (1.207, -3.49, 0.243),
        (0.695, -3.31, 0.614),
        (0.751, -2.93, 0.303),
        (0.30, -2.72, 0.346),
        (0.529, -2.24, 0.071),
        (0.087, -1.945, 0.299),
        (0.329, -1.441, 0.003),
        (-0.086, -0.958, 0.402),
        (-0.052, -0.58, -0.042),
        (-0.482, -0.161, 0.185),
        (-0.221, 0.412, -0.076),
        (-0.572, 0.914, 0.185),
        (-0.153, 1.602, -0.147),
        (-0.502, 2.302, 0.208),
        (-0.311, 2.921, -0.065),
        (-0.598, 3.515, 0.143),
        (-0.346, 4.108, -0.003),
        (-0.832, 4.923, 0.298),
        (-0.689, 5.484, 0.069),
        (-1.095, 5.893, 0.315),
        (-0.932, 6.367, 0.066),
        (-1.418, 7.103, 0.283),
        (-1.251, 7.767, 0.039),
        (-1.679, 8.254, 0.29),
        (-1.51, 8.86, 0.029),
        (-1.95, 9.53, 0.29),
        (-1.761, 10.05, -0.122),
    ]
    for cx, cy, yaw in contacts:
        j = slice(*np.searchsorted(y[:, 0], [cy - 0.47, cy + 0.59]))
        dx = x[j] - cx
        dy = y[j] - cy
        co, si = math.cos(yaw), math.sin(yaw)
        u = dx * co + dy * si
        v = dy * co - dx * si
        seat = 1.135 if cy in (-1.441, -0.958, 2.302) else 1.0
        r = (abs(u / 0.142) ** 2.72 + abs((v - 0.076) / 0.28) ** 2.72) ** (1 / 2.72) / seat
        active = r < 0.83
        probe = np.stack([u[active], v[active], np.ones(active.sum())], axis=1)
        a, b, _h = np.linalg.lstsq(probe, z[j][active], rcond=None)[0]
        a = np.clip(a, -0.14, 0.14)
        b = np.clip(b, -0.135, 0.365)
        base = np.median(z[j][active] - a * u[active] - b * v[active])
        plane = a * u + b * v + base - 0.008 + 0.009 * k[j] + 0.006 * grain[j]
        mask = 0.95 * ramp(r + 0.05 * k[j] + 0.023 * grain[j], 1.56, 0.84)
        # The left traverse is recessed below the heel of the next step.
        floor = -0.267 if cy == -0.958 else (-0.213 if seat > 1.0 else -0.142)
        delta = np.clip(plane - z[j], floor, 0.126)
        if cy == -0.58:
            mask *= ramp(y[j], -0.797, -0.700)
        z[j] += delta * mask
        ice[j] = np.maximum(ice[j], (0.5 + 0.16 * k[j]) * mask)
    return contacts


def _query(u, ys, spine, z):
    from bisect import bisect_right

    u = u.tolist()
    ys = ys.tolist()
    spine = spine.tolist()

    def ground(x, y):
        j = max(0, min(len(ys) - 2, bisect_right(ys, y) - 1))
        t = max(0.0, min(1.0, (y - ys[j]) / (ys[j + 1] - ys[j])))
        d = x - blend(spine[j], spine[j + 1], t)
        i = max(0, min(len(u) - 2, bisect_right(u, d) - 1))
        s = max(0.0, min(1.0, (d - u[i]) / (u[i + 1] - u[i])))
        return float(
            blend(blend(z[j, i], z[j, i + 1], s), blend(z[j + 1, i], z[j + 1, i + 1], s), t)
        )

    return ground


def _cavity(u, ys, spine, z):
    # Ambient compression under overhanging walls of a boot print. Sample in
    # metres, not grid indices, since the sampling density changes along Y.
    def ring(radius):
        height = np.zeros_like(z)
        for sign in (-1, 1):
            a = np.interp(u + radius * sign, u, np.arange(len(u)))
            i = a.astype("i").clip(0, len(u) - 2)
            height += blend(z[:, i], z[:, i + 1], a - i)
            a = np.interp(ys + radius * sign, ys, np.arange(len(ys)))
            j = a.astype("i").clip(0, len(ys) - 2)
            height += blend(z[j, :], z[j + 1, :], (a - j)[:, None])
        return np.maximum(0.0, height * 0.25 - z)

    channel = ramp(abs(u[None, :] + spine[:, None] - field(ys[:, None], 2)), 1.12, 0.52)
    return channel * np.clip((0.6 * ring(0.115) + 0.4 * ring(0.24)) / 0.1, 0, 1)


def _snow(ctx, collection):
    u, ys, spine = _grid()
    x, y, z, ice = _topography(u, ys, spine)
    verts = np.column_stack((x.ravel(), np.broadcast_to(y, x.shape).ravel(), z.ravel()))
    ix = np.arange(x.size, dtype=np.int32).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.column_stack([ix, ix + 1, ix + u.size + 1, ix + u.size])
    ob = mesh(collection, "01   •   Firn   |   survey & boot channel", verts, faces, ctx.snow)
    attr = ob.data.attributes.new("ice", "FLOAT", "POINT")
    attr.data.foreach_set("value", ice.astype("f").ravel())
    attr = ob.data.attributes.new("cavity", "FLOAT", "POINT")
    attr.data.foreach_set("value", _cavity(u, ys, spine, z).astype("f").ravel())
    ctx.ground = _query(u, ys, spine, z)
    ctx.surface = ob


def _block_grid(n):
    """Welded cube topology shared by monoliths and loose chips."""
    vs = []
    fs = []
    ids = {}

    def vert(coord):
        k = tuple(coord)
        if k not in ids:
            ids[k] = len(vs)
            vs.append(coord)
        return ids[k]

    for axis in range(3):
        for end in (0, n):
            rows = []
            for j in range(n + 1):
                row = []
                for i in range(n + 1):
                    p = [end, i, j]
                    row.append(vert(p[-axis:] + p[:-axis]))
                rows.append(row)
            for j in range(n):
                for i in range(n):
                    f = [rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]]
                    fs.append(f if end else f[::-1])
    return np.asarray(vs, float) * 2 / n - 1, np.asarray(fs, dtype="i")


def _deposits(ctx, collection):
    """Small angular remnants of old steps, and a fan of gneiss chips."""
    rng = np.random.default_rng(17701)
    for rock in (False, True):
        if rock:
            rng = np.random.default_rng(6783)
        loc = []
        scales = []
        for cluster in range(88 if rock else 394):
            y = rng.uniform(-1.48, 0.69) if rock else rng.uniform(-3.35, 13.34)
            side = 1 if rng.uniform() < 0.5 else -1
            if rock:
                x = 1.18 + rng.normal(0, 0.073) + 0.51 * max(-0.91 - y, 0)
            else:
                x = field(y, 2) + side * rng.uniform(0.112, 0.507)
            count = int(rng.uniform(2, 8) if rock else rng.uniform(3, 10))
            scale = rng.uniform(0.013, 0.051) if not rock else rng.uniform(0.006, 0.033)
            for j in range(count):
                px = x + rng.normal() * scale * 1.33
                py = y + rng.normal() * scale * 1.33
                if any(
                    math.hypot(px - a["location"][0], py - a["location"][1]) < 0.109
                    for a in ANCHORS
                ):
                    continue
                radius = scale * (0.98 if j == 0 else rng.uniform(0.14, 0.69))
                z = ctx.ground(px, py)
                if (
                    max(
                        abs(ctx.ground(px + radius * side, py) - z),
                        abs(ctx.ground(px, py + radius) - z),
                    )
                    > radius * 1.34
                ):
                    continue
                if not rock and (1.6 < py < 4.1 and abs(px - field(py, 2) - 0.204) < 0.128):
                    continue
                loc.append([px, py, z - radius * (0.105 if rock else 0.037)])
                scales.append(radius)
        chunks = len(loc)
        pts, faces = _block_grid(2 if rock else 3)
        power = rng.uniform(1.8, 5.0, (chunks, 1, 1))
        p = pts[None, :, :] / np.sum(abs(pts[None, :, :]) ** power, axis=2, keepdims=True) ** (
            1.0 / power
        )
        p *= rng.uniform(0.71, 1.24, (chunks, len(pts), 1))
        p *= rng.uniform(0.49, 1.16, (chunks, 1, 3)) * np.array([1.0, 1.0, 0.61 if rock else 0.642])
        p *= np.array(scales)[:, None, None]
        a = rng.uniform(0, 2 * np.pi, (chunks, 1))
        c, s = np.cos(a), np.sin(a)
        x, y, z = p.transpose(2, 0, 1)
        vx = x * c - y * s
        vy = x * s + y * c
        verts = np.stack((vx, vy, z + 0.48 * vy), axis=2) + np.array(loc)[:, None, :]
        fs = faces[None, :, :] + len(pts) * np.arange(chunks)[:, None, None]
        label = (
            "04   •   Talus   |   small rockfall"
            if rock
            else "05   •   Churned rime   |   old chips"
        )
        mesh(
            collection,
            label,
            verts.reshape(-1, 3),
            fs.reshape(-1, 4),
            ctx.rock if rock else ctx.snow,
            not rock,
        )


def build(ctx):
    collection = coll("02  /  Ascent    ·    cornice & rock spur")
    _snow(ctx, collection)
    from .buttress import _masonry
    from .daylight import trim_spur

    _masonry(ctx, collection)
    trim_spur()
    _deposits(ctx, collection)
