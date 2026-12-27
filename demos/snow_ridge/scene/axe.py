"""Classic alpine axe. Parts drawn in mm in the local frame of the spike.
No external assets, images or runtime dependencies in the resulting blend.
"""

import itertools
from math import copysign, cos, pi, sin, sqrt, tau
from random import Random

import numpy as np

from .common import attach, coll, link, material, mesh


def finish(name, rgb, rough, metal, grain, coat=0, patina=None):
    """Small-scale directional milling, with roughness varying across the finish."""
    m = material("Axe | " + name, rgb, rough, metal)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bs = nodes.get("Principled BSDF")
    bs.inputs["Coat Weight"].default_value = coat
    bs.inputs["Coat Roughness"].default_value = 0.205

    def node(kind, x, y):
        n = nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    v = node("TexCoord", -1050, 100)
    stretch = node("VectorMath", -850, 100)
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = grain
    links.new(v.outputs["Object"], stretch.inputs[0])
    noise = node("TexNoise", -640, 100)
    noise.inputs["Scale"].default_value = 1
    noise.inputs["Detail"].default_value = 1
    noise.inputs["Roughness"].default_value = 0.58
    links.new(stretch.outputs[0], noise.inputs["Vector"])
    field = noise.outputs["Fac"]
    if patina:
        # Cross the finer mill marks with broader tarnished patches, which
        # remain visible when a pixel spans several millimetres of the blade.
        blotch = node("TexNoise", -835, 475)
        blotch.inputs["Scale"].default_value = patina
        blotch.inputs["Detail"].default_value = 2
        links.new(v.outputs["Object"], blotch.inputs["Vector"])
        mix = node("Math", -595, 433)
        mix.operation = "MULTIPLY_ADD"
        links.new(field, mix.inputs[0])
        mix.inputs[1].default_value = 0.34
        links.new(blotch.outputs["Fac"], mix.inputs[2])
        field = mix.outputs[0]
    remap = node("MapRange", -375, 0)
    remap.inputs["From Min"].default_value = 0.49 if patina else 0.24
    remap.inputs["From Max"].default_value = 0.85 if patina else 0.76
    remap.inputs["To Min"].default_value = rough + 0.13
    remap.inputs["To Max"].default_value = rough - 0.082
    links.new(field, remap.inputs[0])
    links.new(remap.outputs["Result"], bs.inputs["Roughness"])
    col = node("ValToRGB", -365, 250)
    ends = ((0.55, 1.28), (0.47, 0.88)) if patina else ((0.77, 1.17), (0.24, 0.76))
    for elem, factor, t in zip(col.color_ramp.elements, *ends):
        elem.position = t
        elem.color = (*(a * factor for a in rgb), 1)
    links.new(field, col.inputs[0])
    links.new(col.outputs[0], bs.inputs["Base Color"])
    bump = node("Bump", -310, -270)
    bump.inputs["Strength"].default_value = 0.19
    bump.inputs["Distance"].default_value = 0.000075
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    return m


def build(ctx):
    c = coll("05 | Ice axe • classic 66")
    ctx.axe = root = link(c, "Axe | spike • plant pivot")
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.043
    root["grip_center_m"] = [0.0, 0.0, 0.620]
    root["pick_axis"] = "-Y"
    stem = finish(
        "Glacier green • anodised alloy", (0.095, 0.368, 0.301), 0.28, 0.53, (630, 630, 38), 0.33
    )
    dull = finish(
        "Frosted lower shaft", (0.152, 0.349, 0.293), 0.41, 0.39, (570, 570, 49), 0.18, 83
    )
    gun = finish("Graphite • moulded ferrule", (0.065, 0.057, 0.062), 0.51, 0.19, (740, 740, 460))
    tape = finish("Braided black tape", (0.063, 0.050, 0.044), 0.66, 0.02, (240, 240, 650))
    steel = finish(
        "Pick • satin CrMo", (0.301, 0.30, 0.307), 0.394, 0.73, (540, 48, 630), patina=51
    )
    adze = finish(
        "Adze • forged steel", (0.35, 0.307, 0.254), 0.369, 0.89, (540, 45, 96), patina=76
    )
    edge = finish("Honed edges", (0.71, 0.677, 0.621), 0.27, 0.91, (180, 640, 155))
    bright = finish(
        "Stoned blade facets", (0.535, 0.523, 0.481), 0.39, 0.61, (195, 430, 160), patina=117
    )
    nick = material("Axe | Chipped enamel", (0.489, 0.486, 0.43), 0.42, 0.49)
    black = material("Axe | Black etching", (0.018, 0.02, 0.021), 0.52, 0.14)
    ink = material("Axe | Foil • ivory", (0.486, 0.475, 0.406), 0.51, 0.3)
    printmat = material("Axe | Foil • pewter", (0.18, 0.181, 0.16), 0.43, 0.38)
    snow = material("Axe | Packed snow grains", (0.793, 0.846, 0.873), 0.82)

    def part(name, V, F, mats, idx=None, smooth=True, bevel=0):
        if not isinstance(mats, (tuple, list)):
            mats = [mats]
        ob = attach(
            mesh(c, "Axe | " + name, np.asarray(V, dtype=float) * 0.001, F, mats[0], smooth), root
        )
        for mat in mats[1:]:
            ob.data.materials.append(mat)
        if idx is not None:
            ob.data.polygons.foreach_set("material_index", np.asarray(idx, dtype=np.int32))
        if bevel:
            b = ob.modifiers.new(f"Edge break • {bevel:.2f} mm", "BEVEL")
            b.width = bevel * 0.001
            b.segments = 3
            b.limit_method = "ANGLE"
            b.angle_limit = 0.56
            b.harden_normals = True
            b.use_clamp_overlap = False
        return ob

    def loft(name, rings, mats, band=None, smooth=True, bevel=0):
        n = len(rings[0])
        f, indices = [], []
        for i in range(len(rings) - 1):
            for j in range(n):
                a = i * n + j
                b = i * n + (j + 1) % n
                f.append((a, b, b + n, a + n))
                indices.append(band(i, j) if band else 0)
        f.extend((tuple(reversed(range(n))), tuple(range(n * (len(rings) - 1), n * len(rings)))))
        indices.extend([0, 0])
        return part(name, [p for r in rings for p in r], f, mats, indices, smooth, bevel)

    def power(a, p=0.82):
        return copysign(abs(a) ** p, a)

    def oval(name, profile, mats, band=None):
        return loft(
            name,
            [
                [(rx * power(cos(t)), ry * power(sin(t)), z) for t in np.arange(80) * tau / 80]
                for z, rx, ry in profile
            ],
            mats,
            band,
        )

    def button(name, y, z, profile, mats, band=None, n=48):
        return loft(
            name,
            [
                [(x, y + r * cos(t), z + r * sin(t)) for t in np.arange(n) * tau / n]
                for x, r in profile
            ],
            mats,
            band,
        )

    # Oval aluminium extrusion and stepped black haft socket.
    oval(
        "Shaft • oval tube",
        [
            (28, 10.36, 14.94),
            (29, 10.55, 15.2),
            (31, 10.6, 15.25),
            (245, 10.6, 15.25),
            (246, 10.6, 15.25),
            (560, 10.6, 15.25),
            (561, 10.35, 15),
        ],
        [stem, dull],
        lambda i, j: int(i < 4),
    )
    oval(
        "Head socket • injection moulding",
        [
            (556, 10.44, 15.09),
            (556.6, 11.15, 15.8),
            (557.2, 11.4, 16.1),
            (558, 11.46, 16.14),
            (559, 11.58, 16.25),
            (561, 11.7, 16.4),
            (585, 12.1, 16.98),
            (600, 12.83, 17.27),
            (605, 12.8, 17.28),
            (607, 12.5, 17.2),
            (615, 10.54, 16.74),
            (621, 9.72, 16.44),
            (626, 8, 16.33),
            (627, 7.05, 15.98),
        ],
        [gun, black, nick],
        lambda i, j: 2 if i == 0 else int(i == 3),
    )
    for s in (-1, 1):
        profile = [
            (11.69, 4.92),
            (12.17, 4.82),
            (12.27, 4.41),
            (12.31, 3.98),
            (12.72, 3.85),
            (12.99, 3.32),
            (13.06, 2.34),
            (12.69, 2.03),
            (12.16, 1.65),
        ]
        button(
            "Hollow cross rivet",
            0,
            583,
            [(s * x, r) for x, r in profile[::s]],
            [steel, black, edge, bright],
            lambda i, j, t=s: [1, 1, 0, 2, 3, 3, 0, 1][i if t > 0 else 7 - i],
        )
        button(
            "Rivet recess",
            0,
            583,
            [(s * x, r) for x, r in [(12.2, 1.7), (12.38, 1.69)][::s]],
            steel,
            n=6,
        )

    # Forging. Section rings progress from pick tip to the back of the socket.
    # Negative rake at the tip, ten teeth and a ground, thinning blade.
    def top(y):
        return 630.1 - 0.00172 * min(0, y + 24) ** 2

    def base(y):
        return 607.9 - 0.00147 * min(0, y + 25) ** 2

    profile = [(-166, 580.3), (-164, 581.2), (-161, 581.6), (-158.9, 581.14)]
    for k in range(10):
        a = -158.9 + 7.72 * k
        d = 3.05 + 1.75 * k / 9
        for offset, b in ((2.96, 0.93), (3.8, 1), (4.2, 0.96), (7.72, 0)):
            y = a + offset
            profile.append((y, base(y) + b * d))
    profile.extend(
        [
            (-76, base(-76)),
            (-62, base(-62)),
            (-48, base(-48)),
            (-40, 607),
            (-34, 605),
            (-28, 601),
            (-22, 596),
            (-17, 594),
            (-7, 594),
            (9, 594),
            (17, 594),
            (23, 597),
            (29, 601),
            (35, 606),
            (40, 612),
            (42, 619),
        ]
    )
    rings = []
    for y, lo in profile:
        hi = min(top(y), 580.8 + (y + 166) * 1.52) - max(0, y - 15) ** 2 * 0.008
        x = min(3.22, 0.43 + (y + 166) * 0.08)
        r = min(0.6, (hi - lo) * 0.15, x * 0.28)
        a = min((hi - lo) * 0.31, 3.45)
        section = [
            (-x + r, hi),
            (x - r, hi),
            (x - 0.16 * r, hi - 0.28 * r),
            (x, hi - r),
            (x, lo + a),
            (x * 0.41, lo + 0.24 * r),
            (x * 0.30, lo),
            (-x * 0.30, lo),
            (-x * 0.41, lo + 0.24 * r),
            (-x, lo + a),
            (-x, hi - r),
            (-x + 0.16 * r, hi - 0.28 * r),
        ]
        rings.append([(u, y, v) for u, v in section])

    # The alternating flats belong to the actual teeth. Leave the stations,
    # outer section and pick tip untouched when dressing the grind.
    def grind(i, j):
        if i < 3 or j in (1, 5, 6, 7, 11):
            return 1
        if j in (4, 8) and i < 43:
            return 3 if i % 4 in (0, 3) else 2
        if j in (2, 10):
            return 3
        return 0

    loft("Pick • forged and serrated", rings, [steel, edge, adze, bright], grind, False)
    # Raised spine arch over the hand.
    oval(
        "Crown • forged palm rest",
        [
            (616, 8.2, 19),
            (622, 8.88, 20.86),
            (627, 8.6, 21),
            (629, 7.9, 20.83),
            (630.2, 5.91, 19.23),
            (630.37, 4.98, 18.5),
        ],
        steel,
    )
    for s in [-1, 1]:
        # The ring is an engraved mark. The opening in the adze is a through-hole.
        button(
            "Circled makers mark",
            -102,
            611.55,
            [(s * x, r) for x, r in [(3.17, 6.99), (3.26, 6.99), (3.27, 5.88), (3.23, 5.85)][::s]],
            [steel, black],
            lambda i, j: int(i == 1),
        )
        A = [(-105, 609), (-102, 614.96), (-99, 609), (-100.6, 609), (-102, 611.95), (-103.6, 609)]
        part(
            "Pick stamp",
            [(s * 3.285, y, z) for y, z in A],
            [tuple(range(6))[::-s]],
            black,
            smooth=False,
        )

    # Adze. Mirror strips stop at the edge of a real elongated hole, and wrap
    # back along the underside to form its inner wall. Slight dish across X.
    def adzep(x, y, k):
        u = max(0, (y - 15) / 101)
        w = 8.0 + 17.7 * u**1.46
        h = 629.91 - 41.8 * u**2.07 + 1.43 * u * x**2
        b = 4.95 - 1.98 * u
        if y > 111:
            b -= (y - 111) * 0.49
        # A shallow twist in the neck exposes the eye of the adze in profile.
        t = min(1.0, u / 0.49)
        angle = 0.183 * t * t * (3 - 2 * t)
        return (w * x * cos(angle), y, h - b * k - w * x * sin(angle))

    ys = [12, 14, 17, 21, 27, 32, 37, 42, 47, 52, 56, 59, 61]
    ys += [78 - 16 * cos(i * pi / 40) for i in range(41)]
    ys += [95, 97, 100, 103, 106, 109, 111, 112, 113, 114, 115, 116]
    V, F, I, seen = [], [], [], {}

    def idx(p):
        if p not in seen:
            seen[p] = len(V)
            V.append(p)
        return seen[p]

    def add(face, mat=0):
        F.append(tuple(face))
        I.append(mat)

    for s in (1, -1):
        rows = []
        for y in ys:
            w = adzep(1, y, 0)[0]
            # Taper the inside of the eye away from the upper face. A fine
            # shoulder and ground rails catch light even at a shallow angle.
            eye = sqrt(max(0.0, 1 - ((y - 78) / 16) ** 2)) / w
            rows.append(
                [
                    [
                        idx(adzep(s * (a + (1 - a) * u), y, k))
                        for u in (0, 0.074, 0.18, 0.31, 0.44, 0.57, 0.70, 0.83, 0.94, 1)
                    ]
                    for k, a in ((0, 10.04 * eye), (1, 10.68 * eye))
                ]
            )
        for i, (r, q) in enumerate(itertools.pairwise(rows)):
            for k in (0, 1):
                for j in range(9):
                    band = 1 if ys[i] >= 111 else 0
                    if j == 8 or (j == 7 and ys[i] < 66):
                        band = 2
                    if 109 <= ys[i] < 111:
                        band = 3
                    if j == 0 and 62 <= ys[i] < 94:
                        band = 3
                    add((r[k][j], r[k][j + 1], q[k][j + 1], q[k][j])[:: s * (1 - 2 * k)], band)
            add((r[1][-1], q[1][-1], q[0][-1], r[0][-1])[::s], 2)
            if 62 <= ys[i] < 94:
                add((r[0][0], q[0][0], q[1][0], r[1][0])[::s], 2)
        for r, u in ((rows[0], 1), (rows[-1], -1)):
            for j in range(9):
                add((r[1][j], r[1][j + 1], r[0][j + 1], r[0][j])[:: s * u], 1)
    part("Adze • dished and pierced", V, F, [adze, edge, steel, bright], I, True, 0.065)
    # Nicks and scoring left by sharpening on a stone. These ribbons follow
    # the curvature of the adze and fade into hairlines at both ends.
    rng = Random(49)
    sv, sf, si = [], [], []

    def score(mat, steps=5):
        """Yield the two tapered sides of a scratch and connect each completed pair."""
        for i in range(steps + 1):
            a = i / steps
            for t in (-1, 1):
                yield a, t * (sin(pi * a) * 0.95 + 0.05)
            if i:
                j = len(sv) - 4
                sf.append((j, j + 1, j + 3, j + 2))
                si.append(mat)

    for i in range(57):
        start = rng.uniform(-0.96, 0.96)
        length = rng.uniform(0.027, 0.27)
        if start + length > 0.96:
            length = -length
        a = rng.uniform(97.4, 110.7)
        b = rng.uniform(-1.2, 1.2)
        r = rng.uniform(0.085, 0.275)
        for u, t in score(rng.choice((0, 1, 2, 3))):
            sv.append(adzep(start + length * u, a + u * b + t * r, -0.019))
    for i in range(50):
        x = rng.choice((-1, 1)) * rng.uniform(0.77, 0.938)
        y = rng.uniform(36, 96)
        l = rng.uniform(3, 18)
        w = rng.uniform(0.004, 0.013)
        dx = rng.uniform(-0.045, 0.045)
        for u, t in score(rng.choice((0, 1, 2))):
            sv.append(adzep(x + dx * u + w * t, y + u * l, -0.018))
    for i in range(66):
        s = rng.choice((-1, 1))
        y0 = rng.uniform(-128, -52)
        z0 = rng.uniform(2.0, 9.0)
        slope = rng.uniform(-0.08, 0.08)
        w = rng.uniform(0.073, 0.203)
        l = rng.uniform(2.4, 17)
        for u, t in score(rng.choice((1, 1, 1, 2))):
            sv.append((s * 3.249, y0 + u * l, top(y0 + u * l) - z0 + slope * u * l + w * t))
    for s in (-1, 1):
        for y0, z0, l, d in [(-79, 621, 19, -5), (-93, 616, 11, 3), (-71, 613, 9, -3)]:
            for u, t in score(1):
                sv.append((s * 3.255, y0 + l * u, z0 + u * d + t * 0.172))
        # Flashes of wear stride along the pick spine, interrupted by the die.
        for y0, z0, l, d in [
            (-142, 1.21, 13, 0.11),
            (-132, 1.36, 28, 0.12),
            (-125, 2.32, 15, -0.53),
            (-100, 1.4, 21, 0.17),
            (-80, 1.45, 13, -0.29),
        ]:
            for u, t in score(3):
                y = y0 + u * l
                x = min(3.22, 0.43 + (y + 166) * 0.08)
                sv.append((s * (x + 0.038), y, top(y) - z0 + u * d + t * 0.47))
    for x, y, d, l in [
        (-0.89, 76, 0.077, 23),
        (-0.68, 92, 0.29, 15),
        (0.75, 82, -0.16, 26),
        (0.78, 98, -0.07, 13),
        (-0.15, 97, -0.42, 10),
        (0.43, 100, -0.28, 11),
    ]:
        for u, t in score(3, 12):
            sv.append(adzep(x + d * u + t * 0.019, y + l * u, -0.033))
    for y in (104.6, 109.4):
        for u, t in score(2, 20):
            sv.append(adzep(-0.97 + 1.91 * u, y + 1.01 * u + t * 0.35, -0.034))
    part("Sharpening marks • exposed steel", sv, sf, [edge, nick, steel, bright], si, False)

    # Bottom spike. Drawn-in shoulder and double-sided pressed steel point.
    oval(
        "Spike • ferrule",
        [
            (23.6, 8.88, 13.87),
            (24.5, 10.12, 14.7),
            (26, 10.5, 15.12),
            (27.6, 10.62, 15.23),
            (28.4, 10.55, 15.21),
            (29.2, 10.56, 15.19),
        ],
        [steel, black, nick],
        lambda i, j: [0, 0, 1, 2, 0][i],
    )
    profile = [
        (0, 0.17, 0.22),
        (1, 0.75, 1.18),
        (9, 3.7, 6.37),
        (19, 6.91, 11.57),
        (24, 9.05, 14.1),
        (27, 9.11, 14.2),
    ]
    loft(
        "Spike • diamond grind",
        [[(x * cos(t), y * sin(t), z) for t in np.arange(8) * pi / 4] for z, x, y in profile],
        [steel, edge, adze],
        lambda i, j: 1 if i <= 1 else (2 if j in (1, 2, 5, 6) else 0),
        False,
    )
    for s in [-1, 1]:
        button(
            "Spike pin",
            0,
            37,
            [
                (s * x, r)
                for x, r in [(10.25, 2.66), (10.71, 2.54), (10.78, 1.96), (10.91, 1.61)][::s]
            ],
            [steel, edge],
            lambda i, j: int(i == 1),
        )
    oval(
        "Black grip wrap",
        [
            (230, 10.65, 15.38),
            (231, 11.38, 16),
            (232, 11.55, 16.14),
            (260, 11.55, 16.14),
            (261, 11.4, 16),
            (262, 10.6, 15.32),
        ],
        tape,
    )
    for z in [232, 235.2, 238.4, 241.6, 244.8, 248, 251.2, 254.4, 257.6, 260]:
        oval(
            "Wrap seam", [(z - 0.6, 11.48, 16.09), (z, 11.74, 16.36), (z + 0.52, 11.51, 16.12)], gun
        )
    graphics(part, [black, ink, printmat, nick, steel, snow])
    return root


def graphics(part, mats):
    """Screenprint and scratches conformed to both cheeks of the oval tube."""
    V, F, I = [], [], []

    def paint(s, y, z, d):
        x = 10.6 * poweroval(y)
        return (s * (x + d), y, z)

    def poweroval(y):
        return max(0.001, 1 - (abs(y) / 15.25) ** (2 / 0.82)) ** (0.82 / 2)

    def strip(s, y1, z1, y2, z2, y3, z3, y4, z4, m, d):
        n = max(1, int(max(abs(y2 - y1), abs(y4 - y3)) / 0.8 + 0.9))
        h = max(1, int(max(abs(y1 - y3), abs(y2 - y4)) / 0.8 + 0.9))
        for j in range(h + 1):
            t = j / h
            for i in range(n + 1):
                u = i / n
                V.append(
                    paint(
                        s,
                        (y1 + (y2 - y1) * u) * (1 - t) + (y3 + (y4 - y3) * u) * t,
                        (z1 + (z2 - z1) * u) * (1 - t) + (z3 + (z4 - z3) * u) * t,
                        d,
                    )
                )
                if i and j:
                    a = len(V) - 1
                    F.append((a - n - 2, a - n - 1, a, a - 1)[::s])
                    I.append(m)

    for s in [1, -1]:
        strip(s, -9.5, 335, 9.5, 350, -9.5, 493, 9.5, 503, 0, 0.062)
        for sign in (-1, 1):
            strip(s, sign * 2.38, 459, sign * 7.84, 459, 0, 479, sign * 0.82, 479, 1, 0.141)
        strip(s, -2.94, 451, 2.91, 451, -2.94, 455, 2.91, 455, 1, 0.147)
        # Pair of outlined sixes.
        for y in (-4.54, 4.54):
            for i in range(32):
                t = (tau / 32) * i
                P = []
                for a in (t, t + tau / 32):
                    for r in (1.83, 3.72):
                        P.extend((y + cos(a) * r, 431 + sin(a) * r * 1.13))
                strip(s, *P, 1, 0.143)
            strip(s, y - 3.5, 432, y - 1.84, 432, y + 0.4, 440, y + 3.6, 440, 1, 0.146)
        for k in range(7):
            a = -7.3 + k * 2.14
            strip(
                s,
                a,
                346 + k * 1.88,
                a + 1.17,
                347 + k * 1.88,
                a,
                385 + k * 1.64,
                a + 1.17,
                386 + k * 1.64,
                2 if k != 2 else 1,
                0.134,
            )
    rng = Random(782)
    for i in range(304):
        y = rng.uniform(-13.1, 13.1)
        z = rng.uniform(31, 215) if i < 250 else rng.uniform(265, 539)
        s = rng.choice([-1, 1])
        l = rng.uniform(1.4, 15.4)
        slope = rng.uniform(-0.36, 0.36)
        end = max(-13, min(13, y + l * slope))
        strip(
            s,
            y,
            z,
            y + rng.uniform(0.18, 0.91),
            z,
            end,
            z + l,
            end + 0.07,
            z + l,
            rng.choice((2, 3, 3, 4, 5)),
            0.205,
        )
    # Stone strikes and long, pale drag marks through the lower foil.
    for s, y, z, dy, dz in [
        (1, -10, 38, 19, 19),
        (1, -8, 41, 18, 19),
        (1, -9, 172, 16, -1.5),
        (1, -11, 304, 10, -13),
        (1, -10, 382, 14, -51),
        (1, -9, 461, 15, -8),
        (1, 5, 405, 8, 39),
        (1, -7, 345, 5, -18),
        (1, -5, 359, 15, 46),
        (1, 4, 371, 8, 28),
        (-1, -7, 81, 13, 19),
        (-1, 3, 154, 7, 36),
    ]:
        strip(s, y, z, y + 1.5, z + 0.62, y + dy, z + dz, y + dy + 0.30, z + dz + 0.15, 3, 0.27)
    # Build broken crusts on the shaft above the ferrule. Do not extend
    # the bottom point, the cutting edge or the contact diameter.
    for s in (-1, 1):
        for z0, y0 in ((34, -7), (55, 6), (67, -10), (121, 11), (219, -9)):
            for _ in range(11):
                y = max(-12.8, min(12, rng.gauss(y0, 1.53)))
                z = max(30, rng.gauss(z0, 3.34))
                dx = rng.uniform(0.38, 1.29)
                dy = rng.uniform(0.66, 3.8)
                strip(
                    s,
                    y,
                    z,
                    y + dx,
                    z + 0.21,
                    y + 0.5,
                    z + dy,
                    y + dx * 0.71 + 0.5,
                    z + dy + 0.06,
                    5,
                    0.244,
                )
    part("Screenprint • 66 and scars", V, F, mats, I, False)
