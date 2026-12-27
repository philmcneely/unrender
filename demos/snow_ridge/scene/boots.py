"""Expedition boots and detachable twelve-point crampons. All design dimensions in mm."""

import itertools
from functools import partial
from math import copysign, cos, exp, pi, sin
from random import Random
from types import SimpleNamespace

import numpy as np
from mathutils import Vector

from .common import attach, coll, link, material, mesh

TAU = 2 * pi
# X offsets from centreline, station on Y, sweep of each ground tooth.
_POINTS = [(40, -82, -12), (47, -15, 4), (53, 80, -8), (55, 140, 6), (43, 191, 17)]
_FORWARD = (30, 265, 8)
_BAIL = [
    (56, 176, 43),
    (57, 180, 54),
    (55, 185, 62),
    (50, 192, 69),
    (42, 200, 73),
    (30, 208, 76),
    (19, 213, 78),
    (9, 216, 78),
    (0, 217, 78),
]


def _width(z):
    # Wide toe box for the insulated liner, tapering to a regular gaiter.
    u = min(1.0, max(0.0, (z - 115.0) / 60.0))
    return 1.10 - 0.10 * u * u * (3 - 2 * u)


def _materials():
    def surface(name, rgb, rough=0.5, metal=0, grain=0, wear=None):
        m = material("Altitude | " + name, rgb, rough, metal)
        if not grain:
            return m
        tree = m.node_tree
        shader = tree.nodes.get("Principled BSDF")

        def node(kind, x, y):
            n = tree.nodes.new("ShaderNode" + kind)
            n.location = (x, y)
            return n

        tex = node("TexCoord", -900, 90)

        def noise(scale, y, detail):
            n = node("TexNoise", -670, y)
            n.inputs["Scale"].default_value = scale
            n.inputs["Detail"].default_value = detail
            n.inputs["Roughness"].default_value = 0.65
            tree.links.new(tex.outputs["Object"], n.inputs["Vector"])
            return n.outputs["Fac"]

        dirt = node("ValToRGB", -390, 320)
        ramp = dirt.color_ramp
        ramp.elements[0].position = 0.29
        ramp.elements[0].color = (*[x * 0.48 for x in rgb], 1)
        ramp.elements[1].position = 0.69
        ramp.elements[1].color = (*[x * 1.38 for x in rgb], 1)
        if wear:
            ramp.elements.new(0.735).color = (*wear, 1)
        marks = noise(92 if metal else 61, 320, 2)
        tree.links.new(marks, dirt.inputs["Fac"])
        tree.links.new(dirt.outputs["Color"], shader.inputs["Base Color"])
        if metal:
            # Exposed metal is smoother than the dark conversion coating.
            finish = node("MapRange", -325, -360)
            finish.inputs["From Min"].default_value = 0.28
            finish.inputs["From Max"].default_value = 0.74
            finish.inputs["To Min"].default_value = rough + 0.14
            finish.inputs["To Max"].default_value = rough - 0.085
            tree.links.new(marks, finish.inputs[0])
            tree.links.new(finish.outputs[0], shader.inputs["Roughness"])
        bump = node("Bump", -330, -50)
        bump.inputs["Strength"].default_value = 0.34
        bump.inputs["Distance"].default_value = grain * 0.001
        tree.links.new(noise(450, -85, 1), bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
        return m

    dirt = (0.14, 0.087, 0.048)
    return SimpleNamespace(
        shell=surface("Storm blue ripstop", (0.069, 0.116, 0.146), 0.68, 0, 0.24, dirt),
        edge=surface("Petrol seam binding", (0.029, 0.061, 0.074), 0.58, 0, 0.15),
        cuff=surface("Charcoal gaiter", (0.025, 0.028, 0.031), 0.73, 0, 0.25, dirt),
        sole=surface("Vulcanised rubber", (0.010, 0.011, 0.013), 0.63, 0, 0.20, dirt),
        rand=surface("Rubber toe guard", (0.033, 0.036, 0.041), 0.56, 0, 0.13, dirt),
        trim=surface("Weathered welt", (0.172, 0.161, 0.137), 0.53, 0, 0.10),
        tape=surface("Oxide webbing", (0.286, 0.077, 0.037), 0.68, 0, 0.24),
        leather=surface("Oiled leather", (0.204, 0.078, 0.045), 0.57, 0, 0.27, dirt),
        thread=surface("Waxed yarn", (0.30, 0.205, 0.116), 0.63),
        stitch=surface("Bonded nylon", (0.083, 0.132, 0.143), 0.58),
        bronze=surface("Antique zipper", (0.36, 0.237, 0.099), 0.4, 0.57, 0.052),
        steel=surface(
            "Hardened points", (0.082, 0.088, 0.097), 0.40, 0.64, 0.055, (0.415, 0.394, 0.357)
        ),
        honed=surface("Honed edges", (0.427, 0.431, 0.406), 0.36, 0.69, 0.072),
        wire=surface("Bail wire", (0.421, 0.414, 0.382), 0.39, 0.78, 0.062),
        ice=surface("Rime", (0.743, 0.793, 0.833), 0.74),
        grit=surface("Icy grit", (0.275, 0.321, 0.349), 0.44),
        mud=surface("Silt", (0.116, 0.076, 0.044), 0.82),
    )


class _Part:
    """One editable mesh per assembly, with material slots for its components."""

    def __init__(self, root, collection, side, name):
        self.root, self.collection, self.side, self.name = root, collection, side, name
        self.v, self.f, self.ids, self.mats = [], [], [], []

    def add(self, vs, fs, mat, reverse=False):
        if mat not in self.mats:
            self.mats.append(mat)
        start = len(self.v)
        self.v.extend(vs)
        inv = reverse != (self.side < 0)
        self.f.extend(tuple(start + i for i in (face[::-1] if inv else face)) for face in fs)
        self.ids.extend([self.mats.index(mat)] * len(fs))

    def grid(self, rows, mat, loop=False, end=False, reverse=False):
        n = len(rows[0])
        fs = []
        for j in range(len(rows) - 1):
            for i in range(n if loop else n - 1):
                a, b = j * n + i, j * n + (i + 1) % n
                fs.append((a, b, b + n, a + n))
        if end:
            fs += [tuple(reversed(range(n))), tuple(range((len(rows) - 1) * n, len(rows) * n))]
        self.add([v for row in rows for v in row], fs, mat, reverse)

    def tube(self, path, mat, radius, axis=(0, 0, 1), count=8, flat=None):
        points = [Vector(p) for p in path]
        rows = []
        for i, p in enumerate(points):
            t = (points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]).normalized()
            up = Vector(axis[i] if isinstance(axis, list) else axis)
            v = t.cross(up)
            if v.length < 0.001:
                v = t.orthogonal()
            v.normalize()
            u = v.cross(t)
            if flat is None:
                rows.append(
                    [
                        p + radius * (cos(TAU * j / count) * u + sin(TAU * j / count) * v)
                        for j in range(count)
                    ]
                )
            else:
                rows.append(
                    [
                        p + flat * a * u + radius * b * v
                        for a, b in (
                            (1, 0.88),
                            (0.64, 1),
                            (-0.64, 1),
                            (-1, 0.88),
                            (-1, -0.88),
                            (-0.64, -1),
                            (0.64, -1),
                            (1, -0.88),
                        )
                    ]
                )
        self.grid(rows, mat, True, True)

    def stamp(self, poly, extrusion, mat, ground=None, facets=()):
        """Extrude a flat cut shape from a centre plane."""
        e = Vector(extrusion) * 0.5
        p = [Vector(v) for v in poly]
        normal = Vector((0, 0, 0))
        for i, a in enumerate(p):
            normal += a.cross(p[(i + 1) % len(p)])
        start = len(self.ids)
        self.grid([[v - e for v in p], [v + e for v in p]], mat, True, True, normal.dot(e) < 0)
        if ground is not None:
            if ground not in self.mats:
                self.mats.append(ground)
            for i in facets:
                self.ids[start + i] = self.mats.index(ground)

    def finish(self, smooth=True, bevel=0):
        if not self.f:
            return
        name = self.name + (" • L" if self.side < 0 else " • R")
        verts = [(self.side * x * 0.001 * _width(z), y * 0.001, z * 0.001) for x, y, z in self.v]
        obj = attach(mesh(self.collection, name, verts, self.f, smooth=smooth), self.root)
        for mat in self.mats:
            obj.data.materials.append(mat)
        obj.data.polygons.foreach_set("material_index", np.asarray(self.ids, dtype=np.int32))
        if bevel:
            m = obj.modifiers.new("Machined radii", "BEVEL")
            m.width = bevel * 0.001
            m.segments = 2
            m.harden_normals = True
        return obj


def _range(a, b, n):
    return [a + (b - a) * i / n for i in range(n + 1)]


# Horizontal lasts, from midsole to the inside of the rolled cuff.
# z, front, heel, half-width, roundness, medial curve
_LAST = [
    (53, 202, -93, 55, 0.82, 8),
    (62, 213, -99, 58, 0.77, 9),
    (77, 211, -96, 58, 0.77, 10),
    (91, 204, -92, 57, 0.78, 10),
    (102, 191, -88, 56, 0.79, 9),
    (111, 171, -85, 56, 0.81, 8),
    (117, 143, -80, 56, 0.83, 7),
    (123, 113, -76, 55, 0.86, 5),
    (131, 91, -72, 54, 0.89, 4),
    (143, 77, -69, 54, 0.91, 2),
    (159, 68, -66, 53, 0.95, 1),
    (175, 62, -64, 54, 0.98, 0),
    (194, 61, -65, 55, 1, 0),
    (210, 63, -67, 57, 1, 0),
    (217, 62, -66, 56, 1, 0),
    (219, 57, -61, 51, 1, 0),
    (215, 51, -56, 46, 1, 0),
    (191, 49, -53, 43, 1, 0),
]


def _profile(t):
    i = int(t)
    u = t - i
    a, b, c, d = [_LAST[min(max(j, 0), len(_LAST) - 1)] for j in range(i - 1, i + 3)]
    return tuple(
        B + 0.5 * u * (C - A + u * (2 * A - 5 * B + 4 * C - D + u * (3 * (B - C) + D - A)))
        for A, B, C, D in zip(a, b, c, d)
    )


def _last(a, z, front, heel, width, power, offset):
    s, c = sin(a), cos(a)
    y = (front + heel) * 0.5 + (front - heel) * 0.5 * copysign(abs(c) ** power, c)
    waist = 1 + (
        0.125 * exp(-(((y - 143) / 53) ** 2)) - 0.093 * exp(-(((y - 30) / 42) ** 2))
    ) * min(1.0, offset * 0.15)
    x = width * waist * copysign(abs(s) ** power, s) - offset * max(0.0, c) ** 3
    return Vector((x, y, z))


def _skin(a, t, lift=0):
    p = _last(a, *_profile(t))
    # Slightly compressed, wrinkled uppers and diagonal ankle flex folds.
    r = exp(-(((t - 9.15) / 2.05) ** 2))
    fold = r * (1.65 * sin(t * 6.15 + 2.7 * sin(a * 2 + t * 0.48)) + 0.65 * sin(12 * t + a * 5))
    p += Vector((sin(a), cos(a), 0.28)) * fold
    if lift:
        p += lift * _normal(a, t)
    return p


def _normal(a, t):
    return (
        (_skin(a, t + 0.008) - _skin(a, t - 0.008))
        .cross(_skin(a + 0.005, t) - _skin(a - 0.005, t))
        .normalized()
    )


def _upper(make, m, left):
    upper = make("01 • Insulated upper")
    trim = make("02 • Piping and saddle stitching")

    def band(obj, mat, start, stop, lift, steps=10):
        rows = []
        for u in _range(0, 1, steps):
            rows.append(
                [_skin(a, start(a) * (1 - u) + stop(a) * u, lift) for a in _range(0, TAU, 92)[:-1]]
            )
        obj.grid(rows, mat, True, False, True)

    band(upper, m.shell, lambda a: 0, lambda a: 17, 0, 94)
    cap = lambda a: (
        2.15 + 2.46 * max(cos(a), 0) ** 4 + 1.95 * max(-cos(a), 0) ** 3 + 0.1 * sin(3 * a)
    )
    band(upper, m.rand, lambda a: 0.13, cap, 1.45, 24)
    ankle = lambda a: 10.49 + 0.3 * cos(2 * a) + 0.26 * sin(a)
    band(upper, m.cuff, ankle, lambda a: 15.2, 1.32, 26)
    for tfunc, h, mat, rad in (
        (cap, 1.8, m.trim, 1.24),
        (ankle, 1.8, m.edge, 1.62),
        (lambda a: 13.5, 1.32, m.sole, 2.25),
    ):
        trim.tube([_skin(a, tfunc(a), h) for a in _range(0, TAU, 132)], mat, rad)
    for i in range(80):
        a = TAU * i / 80
        trim.tube([_skin(j, cap(j) - 0.19, 1.8) for j in (a, a + 0.046)], m.thread, 0.37, count=5)
        trim.tube([_skin(j, ankle(j) + 0.16, 1.7) for j in (a, a + 0.044)], m.stitch, 0.39, count=5)
    # Offset waterproof zip. Both shoes open towards the outside of the foot.
    zipper = make("03 • Storm zip and slider")

    def za(t):
        return 0.355 + 0.105 * cos((t - 6) * 0.63)

    def zp(t, d=0, h=2):
        return _skin(za(t) + d, t, h)

    ts = _range(4.31, 12.35, 96)
    zipper.grid([[zp(t, d, 2.3) for d in _range(-0.16, 0.16, 8)] for t in ts], m.sole, reverse=True)
    for s in (-1, 1):
        for off, mat, r in ((0.045, m.trim, 1.07), (0.142, m.edge, 1.51)):
            trim.tube([zp(t, s * off, 2.72) for t in ts], mat, r)
        for t in _range(4.44, 12.21, 68):
            zipper.tube([zp(t + x, s * 0.017, 3.15) for x in (0, 0.066)], m.bronze, 1.12, count=5)
    zipper.tube(
        [zp(t, 0, 4.68) for t in _range(11.48, 12.26, 6)], m.steel, 5.4, axis=(0, 1, 0), flat=2.3
    )
    zipper.tube(
        [
            zp(t, d, 7.7)
            for t, d in (
                (12.1, 0),
                (11.8, 0.059),
                (11.08, 0.05),
                (11.02, -0.047),
                (11.74, -0.052),
                (12.1, 0),
            )
        ],
        m.bronze,
        1.16,
        axis=(0, 1, 0),
    )
    if left:
        # L boot field repair with a diagonally worn corner and doubled thread.
        def patch(u, v, h=1.5):
            return _skin(
                -0.085 + 0.274 * u + 0.035 * v, 5.63 + 0.58 * v - 0.064 * u + 0.053 * u * v, h
            )

        upper.grid(
            [[patch(u, v) for u in _range(-1, 1, 22)] for v in _range(-1, 1, 14)],
            m.leather,
            reverse=True,
        )
        for k in (-1, 1):
            for side in (True, False):

                def edge(q, r, h, k=k, side=side):
                    return patch(q, k * r, h) if side else patch(k * r, q, h)

                trim.tube([edge(q, 1, 1.25) for q in _range(-1, 1, 16)], m.leather, 0.95)
                for j in range(8):
                    q = -0.88 + j * 0.22
                    trim.tube(
                        [edge(q, 0.89, 1.98), edge(q + 0.145, 0.89, 1.98)], m.thread, 0.35, count=5
                    )
        for v in (0, 0.087):
            trim.tube(
                [patch(u, 0.31 * u + v, 1.8) for u in _range(-0.75, 0.73, 9)], m.trim, 0.39, count=5
            )
    else:
        for t in (3.67, 3.81):
            trim.tube([_skin(a, t - 0.1 * a, 1.89) for a in _range(0.01, 0.35, 11)], m.bronze, 0.65)
        for t in (5.66, 6.21, 6.32):
            trim.tube(
                [_skin(a, t - 0.32 * a, 0.29) for a in _range(-0.64, -0.11, 18)], m.stitch, 0.39
            )
    # Embossed leather chevron on the high cuff.
    for k in (-1, 1):
        upper.grid(
            [
                [_skin(k * a, 11.58 + 0.98 * a + b, 2.21) for a in _range(0, 0.33, 9)]
                for b in (0, 0.37)
            ],
            m.leather,
            reverse=k > 0,
        )
    upper.finish()
    zipper.finish()
    trim.finish()


def _strap(make, m):
    band = make("04 • Webbing and bartacks")
    clip = make("05 • Strap buckle")
    # Fitted over the zip, wrapping under tension into the heel clamp.
    for s in (-1, 1):
        path, axes = [], []
        for a in _range(0, 1.18, 36):
            t = 7.21 + 0.104 * s * a - 0.28 * a * a
            path.append(_skin(s * a, t, 6.25 - 1.93 * a))
            axes.append(_normal(s * a, t))
        for x, y, z in (
            (55, 49, 119),
            (56, 35, 113),
            (57, 12, 103),
            (58, -12, 96),
            (53, -48, 90),
            (44, -74, 84),
            (34, -90, 82),
            (19, -98, 82),
            (9, -100, 83),
            (0, -101, 83),
        ):
            path.append(Vector((s * x, y, z)))
            axes.append(Vector((s * x, min(0, y + 48), max(0, y * 0.28))).normalized())
        for _ in range(3):
            path = (
                [path[0]]
                + [(p * 2 + path[i - 1] + path[i + 1]) * 0.25 for i, p in enumerate(path[1:-1], 1)]
                + [path[-1]]
            )
            axes = (
                [axes[0]]
                + [
                    (p * 2 + axes[i - 1] + axes[i + 1]).normalized()
                    for i, p in enumerate(axes[1:-1], 1)
                ]
                + [axes[-1]]
            )
        band.tube(path, m.tape, 7.1, axis=axes, flat=1.41)
        for k in (-1, 1):
            seam = []
            for i, p in enumerate(path):
                t = path[min(i + 1, len(path) - 1)] - path[max(0, i - 1)]
                seam.append(p + axes[i] * 1.42 + k * 5.45 * t.cross(axes[i]).normalized())
            band.tube(seam, m.leather, 0.49)
            for i in range(0, 35, 2):
                band.tube(
                    [seam[i] + axes[i] * 0.27, seam[i + 1] + axes[i + 1] * 0.27],
                    m.thread,
                    0.41,
                    count=5,
                )
        # Fine transverse ribs follow the untwisting webbing down either side.
        for i in range(1, len(path) - 1):
            p, q = path[i : i + 2]
            count = max(1, round((q - p).length / 2.3))
            for j in range(count):
                w = j / count
                n = axes[i].lerp(axes[i + 1], w)
                t = (q - path[i - 1]).lerp(path[min(i + 2, len(path) - 1)] - p, w)
                u = t.cross(n).normalized()
                v = u.cross(t).normalized()
                c = p.lerp(q, w) + v * 1.39
                band.tube([c - u * 4.86, c + u * 4.86], m.tape, 0.23, axis=v, count=5)

    # Keeper ferrules and the short doubled section on top of the instep.
    def keeper(x, half, mat):
        path = [
            Vector((x, y, z)) for y, z in ((98, 129), (100, 137), (119, 132), (117, 124), (98, 129))
        ]
        clip.tube(path, mat, half, axis=(1, 0, 0), flat=2.15)

    keeper(-15, 1.5, m.steel)
    keeper(8, 1.5, m.bronze)
    band.tube(
        [(-15, 109, 132.6), (-7, 109, 133.2), (7, 109, 132.5)],
        m.tape,
        6.5,
        axis=(0, 0.3, 1),
        flat=1.38,
    )
    for k in (-1, 1):
        band.tube(
            [(-13, 109 + k * 5, 134 - k * 1.49), (6, 109 - k * 5, 134 + k * 1.49)],
            m.thread,
            0.38,
            count=6,
        )
    # Roller buckle on the outside.
    for y, z in ((10, 103), (-12, 97)):
        clip.tube(
            [
                (57, y + 3, z - 10),
                (65, y + 3, z - 10),
                (65, y - 3, z + 10),
                (57, y - 3, z + 10),
                (57, y + 3, z - 10),
            ],
            m.honed,
            1.57,
            axis=(0, 1, 0),
        )
    for s in (-1, 1):
        clip.tube([(65, 10, 103 + s * 10), (65, -12, 97 + s * 10)], m.steel, 1.8)
    band.tube(
        [(64, 4, 102), (65, -4, 98), (62, -26, 90), (61, -36, 88)],
        m.tape,
        7,
        axis=(1, 0, 0),
        flat=1.52,
    )
    band.finish()
    clip.finish()


def _sole(make, m):
    sole = make("06 • Bonded outsole")
    lugs = make("07 • Chevron tread")

    def footprint(a, z, d=0):
        p = _last(a, z, 212 + d, -101 - d, 58 + 0.84 * d, 0.77, 8)
        p.z += 7 * max(0, (p.y - 132) / 80) ** 2 + 2 * max(0, (-p.y - 73) / 30) ** 2
        return p

    stations = [
        (43, -2),
        (44, 1),
        (47, 2),
        (51, 2),
        (52, 1),
        (53, 2),
        (54, 2),
        (56, 0.55),
        (58, 0.55),
        (61, -0.3),
        (64, -4),
    ]
    rows = [[footprint(a, z, d) for a in _range(0, TAU, 100)[:-1]] for z, d in stations]
    for j in range(len(rows) - 1):
        mat = m.sole if j < 4 else m.trim if j == 5 else m.rand
        sole.grid(rows[j : j + 2], mat, True, False, True)
    sole.add(rows[0], [tuple(range(100))], m.sole)
    sole.add(rows[-1], [tuple(range(100))], m.rand, True)
    # Discrete undercut shoulder blocks and opposing centre chevrons.
    for s in (-1, 1):
        for a, b in zip(_range(0, pi, 19)[:-1], _range(0, pi, 19)[1:]):
            p1, p2 = footprint(s * (a + 0.014), 41, 2), footprint(s * (b - 0.014), 41, 2)
            tangent = (p2 - p1).normalized()
            u = Vector((-s * tangent.y, s * tangent.x, 0))
            poly = (
                p1,
                p2,
                p2 - 9 * u,
                p2 - 22 * u - 3 * tangent,
                p1 - 22 * u + 3 * tangent,
                p1 - 13 * u + 4 * tangent,
            )
            lugs.stamp(poly, (0, 0, 11), m.sole)
        for y in range(-70, 180, 23):
            lugs.stamp(
                [(s * x, y + dy, 41) for x, dy in ((2, 4), (27, -5), (31, 5), (4, 15))],
                (0, 0, 10),
                m.sole,
            )
    sole.finish()
    lugs.finish(False, 0.68)


def _crampon(make, m):
    plate = make("08 • Crampon chassis and linking bar")
    blades = make("09 • Forged ice points")
    bail = make("10 • Spring wire and heel lever")
    clips = make("11 • Crampon fittings")
    # Anodised forefoot and heel baskets.
    for half in (
        [(32, -96), (43, -80), (47, -13), (37, 4)],
        [(42, 61), (55, 75), (57, 133), (51, 172), (38, 199), (18, 208)],
    ):
        poly = [(s * x, y, 33) for s in (1, -1) for x, y in (half if s > 0 else half[::-1])]
        plate.stamp(poly, (0, 0, 5), m.steel)
        plate.stamp([(0.83 * x, y, 29.5) for x, y, z in poly], (0, 0, 3.8), m.rand)
    plate.stamp([(-15, -27, 31), (15, -27, 31), (15, 92, 31), (-15, 92, 31)], (0, 0, 5.5), m.honed)
    for y in range(8, 64, 10):
        clips.tube([(0, y, 28), (0, y, 34)], m.steel, 2.85, axis=(1, 0, 0), count=10)
    for s in (-1, 1):
        for x, y, sweep in _POINTS:
            # Offset the root toward the inside edge of the rail.
            b = x - 2
            q = y - sweep
            outline = [
                (q - 13, 35),
                (q + 14, 35),
                (q + 11, 26),
                (y + 4, 6),
                (y, 0),
                (y - 4, 7),
                (q - 10, 27),
            ]
            blades.stamp(
                [(s * (x - (z / 35) * 2), yy, z) for yy, z in outline],
                (s * 4, 0, 0),
                m.steel,
                m.honed,
                (2, 3, 4),
            )
            clips.tube([(s * (b - 4), q, 32), (s * (b + 4), q, 32)], m.honed, 2.8)

        # Two serrated front blades. A raised spine folds over each top edge.
        def point(x, y, s=s):
            return (s * x, y, 8 + (265 - y) * 0.452)

        outline = [
            (17, 183),
            (39, 183),
            (39, 209),
            (35, 229),
            (30, 265),
            (28, 263),
            (24, 253),
            (26, 253),
            (22, 243),
            (25, 243),
            (21, 233),
            (23, 233),
            (18, 220),
        ]
        blades.stamp(
            [point(x, y) for x, y in outline], (0, 0, 4), m.steel, m.honed, (3, 4, 6, 8, 10)
        )
        blades.stamp(
            [
                (s * 30, y, z)
                for y, z in [
                    (187, 32),
                    (193, 49),
                    (212, 43),
                    (249, 21),
                    (265, 8),
                    (247, 12),
                    (228, 21),
                    (211, 23),
                ]
            ],
            (s * 3.8, 0, 0),
            m.steel,
            m.honed,
            (2, 3),
        )
        blades.stamp(
            [point(x, y) for x, y in ((39, 209), (35, 229), (30, 265), (33, 231), (37, 209))],
            (0, 0, 4.22),
            m.honed,
        )
        for y, z in ((176, 36), (-65, 35)):
            x = 51 if y > 0 else 47
            plate.stamp(
                [
                    (s * x, y + dy, z + dz)
                    for dy, dz in ((-13, -4), (10, -4), (8, 11), (3, 15), (-7, 14))
                ],
                (s * 6, 0, 0),
                m.steel,
            )
            clips.tube([(s * (x - 3), y, z + 7), (s * (x + 11), y, z + 7)], m.honed, 4.77, count=12)
            clips.tube([(s * (x + 10), y, z + 7), (s * (x + 13), y, z + 7)], m.steel, 2.92, count=6)
        bail.tube([(s * x, y, z) for x, y, z in _BAIL], m.wire, 2.45, axis=(0, 1, -0.75), count=12)
        bail.tube(
            [
                (s * 53, -65, 42),
                (s * 52, -73, 48),
                (s * 44, -88, 54),
                (s * 37, -98, 57),
                (s * 26, -105, 60),
                (s * 16, -108, 61),
                (0, -109, 61),
            ],
            m.wire,
            2.42,
        )
        bail.tube(
            [(s * 15, -109, 60), (s * 15, -111, 71), (s * 15, -102, 88), (s * 15, -95, 102)],
            m.steel,
            5.24,
            axis=(0, 1, 0),
            flat=4.6,
        )
    bail.tube([(-20, -106, 79), (20, -106, 79)], m.steel, 9, axis=(0, 1, 0), flat=4.8)
    bail.tube([(-21, -94, 102), (21, -94, 102)], m.rand, 7.8, axis=(0, 1, 0), flat=5.1)
    plate.finish(False, 0.55)
    blades.finish(False, 0.31)
    clips.finish(False, 0.22)
    bail.finish()


def _frost(make, m, seed):
    rng = Random(seed)
    snow = make("12 • Packed snow and trail dust")
    # Clumps of small angular ice crystals caught in the seam, zip, and wire bail.
    corners = [
        Vector((x, y, z))
        for x, y, z in ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    ]
    fs = [(i, (i + 1) % 4, 4) for i in range(4)] + [((i + 1) % 4, i, 5) for i in range(4)]

    def grain(p, size, mat):
        vs = [
            p + (corner + Vector([rng.uniform(-0.36, 0.36) for _ in range(3)])) * size
            for corner in corners
        ]
        snow.add(vs, fs, mat)

    def dust():
        v = rng.random()
        return m.ice if v > 0.49 else m.grit if v > 0.08 else m.mud

    for j in range(52):
        angle, level = rng.uniform(-1.2, 1.2), rng.uniform(1.05, 4.47)
        if j < 14:
            angle, level = rng.gauss(0.52, 0.13), rng.gauss(4.3, 0.29)
        for _ in range(rng.randrange(6, 19)):
            a = angle + rng.gauss(0, 0.063)
            t = max(0.45, level + rng.gauss(0, 0.19))
            size = rng.uniform(0.68, 2.21)
            grain(_skin(a, t, 1.45 + size * 0.36), size, dust())
    for s in (-1, 1):
        for j in range(20):
            a = s * rng.uniform(0.74, 3.14)
            for _ in range(8):
                grain(
                    _skin(a + rng.gauss(0, 0.043), rng.uniform(0.21, 2.14), 1.85),
                    rng.uniform(0.62, 2.04),
                    dust(),
                )
        # The high rib shelters snow at its root. Intermittent clumps leave
        # the serrations and the last 15 mm of sharpened steel exposed.
        for _ in range(11):
            y0 = rng.uniform(206, 246)
            for k in range(8):
                y = max(200, min(249, y0 + rng.gauss(0, 2.16)))
                if k < 5:
                    x = rng.uniform(28.34, 31.66)
                    z = min(49 - (y - 193) * 6 / 19, 43 - (y - 212) * 22 / 37)
                else:
                    x = rng.uniform(25.2, 32.1)
                    z = 10 + (265 - y) * 0.452
                grain(Vector((s * x, y, z + 0.28)), rng.uniform(0.88, 1.76), dust())
        # Leave the two inner segments of the front bail free of snow.
        for p, q in itertools.pairwise(_BAIL[2:]):
            start = Vector((s * p[0], *p[1:]))
            end = Vector((s * q[0], *q[1:]))
            if rng.random() < 0.24:
                continue
            u = rng.random()
            for _ in range(11):
                pos = start.lerp(end, min(1, max(0, u + rng.gauss(0, 0.20))))
                pos += Vector((rng.uniform(-0.98, 0.98), rng.uniform(-1.86, 1.86), 2.08))
                grain(pos, rng.uniform(0.87, 2.37), dust())
    snow.finish(False)


def build(ctx):
    ctx.boots = {}
    ctx.teeth = [
        (s * x * 0.001 * _width(0), y * 0.001) for s in (-1, 1) for x, y, _ in _POINTS + [_FORWARD]
    ]
    mats = _materials()
    for side, sign in (("L", -1), ("R", 1)):
        collection = coll("08 • Boot and crampon • " + side)
        root = link(collection, "Boot • " + side)
        root.empty_display_size = 0.048
        ctx.boots[side] = root

        make = partial(_Part, root, collection, sign)

        _upper(make, mats, side == "L")
        _strap(make, mats)
        _sole(make, mats)
        _crampon(make, mats)
        _frost(make, mats, 3016 + sign)
