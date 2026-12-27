"""Right alpine glove. Cut patterns, seam welts and thread follow swept 3D lasts.

Coordinates in this file are millimetres in the axe's rest frame. Each finger
has independent sections for the knuckle, joint folds, pad and boxed fingertip.
"""

import math

import numpy as np
from mathutils import Vector

from .common import attach, coll, link, material, mesh

PI = math.pi
WRIST = (-5, 78, 688)


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def spline(ctrl, t):
    p = np.asarray(ctrl, float)
    i = np.clip(np.floor(t).astype(int), 0, len(p) - 2)
    u = np.clip(t - i, 0.0, 1.0)[..., None]
    a, b, c, d = p[np.maximum(i - 1, 0)], p[i], p[i + 1], p[np.minimum(i + 2, len(p) - 1)]
    return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))


def textile(name, color, rough=0.64, woven=False):
    mat = material("Grip • " + name, color, rough)
    nt = mat.node_tree

    def node(kind, x, y):
        n = nt.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    def feed(a, b):
        nt.links.new(a, b)

    bs = nt.nodes.get("Principled BSDF")
    bs.location = (120, 120)
    bs.inputs["Sheen Weight"].default_value = 0.19 if woven else 0.082
    bs.inputs["Specular IOR Level"].default_value = 0.32 if woven else 0.385
    # Coordinates travel with the leather under all camera and shaft motion.
    obj = node("TexCoord", -1040, 90).outputs["Object"]

    def grain(freq, y, detail):
        n = node("TexNoise", -785, y)
        n.inputs["Scale"].default_value = freq
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = 0.67
        feed(obj, n.inputs["Vector"])
        return n.outputs["Fac"]

    stain = grain(93, 355, 2.5)
    ramp = node("ValToRGB", -478, 350)
    ramp.color_ramp.elements[0].position = 0.31
    ramp.color_ramp.elements[1].position = 0.69
    for el, f in zip(ramp.color_ramp.elements, (0.63, 1.46)):
        el.color = (*[v * f for v in color], 1.0)
    if not woven:
        # Worn dye breaks up in small islands. The nap is lighter and less red.
        ramp.color_ramp.elements.new(0.745).color = (*(c * 1.48 + 0.056 for c in color), 1.0)
    feed(stain, ramp.inputs[0])
    feed(ramp.outputs[0], bs.inputs["Base Color"])
    variation = node("MapRange", -460, 104)
    variation.inputs["To Min"].default_value = rough - 0.18
    variation.inputs["To Max"].default_value = rough + 0.18
    feed(stain, variation.inputs[0])
    feed(variation.outputs[0], bs.inputs["Roughness"])
    grainout = grain(670, -26, 1)
    if woven:
        # Broad ribs show the bias of the weave. Break up subpixel repeats.
        wave = node("TexWave", -480, -240)
        wave.bands_direction = "DIAGONAL"
        wave.inputs["Scale"].default_value = 98.0
        wave.inputs["Distortion"].default_value = 1.45
        wave.inputs["Detail Scale"].default_value = 0.55
        feed(obj, wave.inputs["Vector"])
        mix = node("Math", -242, -297)
        mix.operation = "MULTIPLY_ADD"
        feed(wave.outputs["Fac"], mix.inputs[0])
        mix.inputs[1].default_value = 0.23
        feed(grainout, mix.inputs[2])
        grainout = mix.outputs[0]
    bump = node("Bump", -88, -35)
    bump.inputs["Distance"].default_value = 0.00022
    bump.inputs["Strength"].default_value = 0.39
    feed(grainout, bump.inputs["Height"])
    feed(bump.outputs[0], bs.inputs["Normal"])
    return mat


def palette():
    return {
        "hide": textile("weathered goatskin", (0.321, 0.165, 0.100), 0.59),
        "toe": textile("oiled russet tips", (0.180, 0.092, 0.059), 0.54),
        "umber": textile("walnut knuckle guard", (0.154, 0.081, 0.058), 0.59),
        "slate": textile("petrol blue twill", (0.058, 0.098, 0.120), 0.72, True),
        "carbon": textile("flex gussets", (0.031, 0.036, 0.041), 0.66, True),
        "binding": textile("folded hide binding", (0.081, 0.043, 0.028), 0.52),
        "strap": textile("hook and loop", (0.048, 0.034, 0.027), 0.74, True),
        "scuff": material("Grip • worn nap", (0.37, 0.239, 0.147), 0.63),
        "rime": material("Grip • retained ice", (0.57, 0.642, 0.68), 0.74),
        "welt": material("Grip • waxed seam", (0.026, 0.013, 0.009), 0.67),
        "buckle": material("Grip • black oxide loop", (0.025, 0.024, 0.025), 0.43, 0.41),
        "red": material("Grip • oxblood edge", (0.177, 0.039, 0.019), 0.62),
        "thread": material("Grip • saddle thread", (0.448, 0.278, 0.162), 0.69),
        "ink": material("Grip • blue thread", (0.141, 0.181, 0.194), 0.65),
    }


def quads(n, m, closed=False):
    cols = m if closed else m - 1
    i = np.arange(n - 1)[:, None] * m
    a = np.arange(cols)[None, :] + i
    b = ((np.arange(cols) + 1) % m)[None, :] + i
    return np.stack((a, a + m, b + m, b), -1).reshape(-1, 4)


class Tailor:
    def __init__(self, ctx):
        self.c = coll("06 • Right glove | alpine leather")
        self.root = attach(link(self.c, "Hand.R • glove last"), ctx.axe)
        self.root.empty_display_size = 0.013
        self.root.location = (0, 0, 0.62)
        self.mats = palette()
        self.piping = {}

    def add(self, name, v, f, mat):
        vv = np.asarray(v).reshape(-1, 3) * 0.001 - (0, 0, 0.62)
        return attach(mesh(self.c, "R • " + name, vv, f, self.mats[mat]), self.root)

    def cord(self, path, r, mat="welt", stitch=False):
        p = np.asarray(path)
        if stitch:
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=-1))]
            n = max(1, round(s[-1] / 3.8))
            u = (np.arange(n)[:, None] + [0.02, 0.16, 0.59, 0.75]) * s[-1] / n
            pts = np.stack([np.interp(u, s, q) for q in p.T], -1)
            radius = r * np.array([0.28, 1.0, 0.97, 0.27])[None, :, None, None]
        else:
            pts = p[None]
            radius = r
        tan = unit(np.gradient(pts, axis=1))
        # Parallel-enough reference direction for a small, circular seam cord.
        basis = np.eye(3)[np.argmin(np.max(np.abs(tan), axis=1), axis=-1)]
        b = unit(np.cross(tan, basis[:, None, :]))
        a = unit(np.cross(b, tan))
        angle = np.linspace(0, 2 * PI, 6 if stitch else 9)[:-1, None]
        v = pts[:, :, None, :] + radius * (
            np.cos(angle) * a[:, :, None, :] + np.sin(angle) * b[:, :, None, :]
        )
        n, l, k, _ = v.shape
        f = quads(l, k, True)[:, ::-1] + np.arange(n)[:, None, None] * (l * k)
        dest = self.piping.setdefault(mat, [[], [], 0])
        dest[0].append(v.reshape(-1, 3))
        dest[1].append(f.reshape(-1, 4) + dest[2])
        dest[2] += v.size // 3

    def finish(self):
        for mat, (v, f, _) in self.piping.items():
            self.add("Sewn detailing / " + mat, np.concatenate(v), np.concatenate(f), mat)


def pwr(x, n):
    return np.sign(x) * np.abs(x) ** n


class Last:
    def __init__(self, T, name, ctrl, mat, kind="finger", phase=0.0):
        self.T = T
        self.name = name
        self.ctrl = np.array(ctrl, float)
        self.kind = kind
        self.phase = phase
        self.end = len(ctrl) - 1
        n, m = 11 * self.end + 1, 92 if kind == "palm" else 56
        s, t = np.meshgrid(np.linspace(0, self.end, n), np.arange(m) * 2 * PI / m, indexing="ij")
        v = self.surface(s, t)
        f = quads(n, m, True).tolist()
        f.extend([list(range(m)), list(reversed(range((n - 1) * m, n * m)))])
        self.obj = T.add(name, v, f, mat)
        if self.kind == "palm" and mat == "hide":
            # The dark gusset continues into the web between fingers.
            self.obj.data.materials.append(T.mats["slate"])
            idx = np.zeros(len(f), dtype=np.int32)
            idx[:-2] = (
                ((s[:-1] > 5.85) | ((s[:-1] > 3.34) & (np.sin(t[:-1]) < -0.1)))
                & (np.cos(t[:-1]) > -0.05)
            ).ravel()
            idx[-1] = 1
            self.obj.data.polygons.foreach_set("material_index", idx)

    def surface(self, s, t, dh=0.0):
        s, t = np.broadcast_arrays(s, t)
        d = spline(self.ctrl, s)
        center = d[..., :3]
        w, r = d[..., 3], d[..., 4]
        a, b = np.cos(t), np.sin(t)
        if self.kind == "palm":
            angle, slope = np.radians(d[..., 5]), np.radians(d[..., 6])
            side = np.stack((np.sin(angle), -np.cos(angle), 0 * a), -1)
            top = np.stack(
                (-np.cos(angle) * np.sin(slope), -np.sin(angle) * np.sin(slope), np.cos(slope)), -1
            )
            exp = 0.78
        else:
            tang = unit(
                spline(self.ctrl, s + 0.045)[..., :3] - spline(self.ctrl, s - 0.045)[..., :3]
            )
            if self.kind == "thumb":
                side = unit(np.cross(np.array([0.91, -0.27, 0.54]), tang))
            else:
                side = unit(np.array([0, -1, 0]) - tang * (-tang[..., 1:2]))
            top = unit(np.cross(tang, side))
            exp = 0.78
        # Fold spacing and amplitude tighten on the inside of each joint.
        g = self.phase
        twist = 0.53 * np.sin(2 * t + s + g) + 0.28 * np.sin(3 * t - 0.4 * s)
        amp = np.clip(np.minimum(w, r) / 9.0, 0, 1)
        folds = 0.19 * np.sin(4 * s + twist + g) + 0.18 * np.sin(9 * t + 2 * s + g)
        folds += 0.27 * np.sin(7.7 * s + twist * 3) * (0.68 - 0.37 * a)
        for j in [1.25, 2.42, 3.22, 6.55] if self.kind == "palm" else [2.17, 3.65, 4.02, 5.7]:
            delta = s - j + 0.18 * np.sin(t * 3 + j + g) + 0.13 * np.sin(t + j)
            folds -= (0.33 + 0.41 * (1 - a)) * np.exp(-29 * delta**2)
        if self.kind == "palm":
            folds += 0.47 * np.sin(8.1 * s + 3.2 * np.cos(3 * t + 1.8 * s)) * np.sin(t) ** 2
            folds += (
                1.25 * np.cos(11 * t + 0.1 * s) * np.exp(-0.55 * (s - 5.8) ** 2) * np.maximum(0, a)
            )
            if self.end == 8:
                # Darts beside the thumb and the compressed cuff.
                for a0, s0, shear in (
                    (1.34, 2.1, 0.65),
                    (1.52, 2.43, 0.44),
                    (1.86, 3.08, -0.52),
                    (0.78, 1.92, 0.65),
                    (0.51, 2.57, -0.71),
                ):
                    delta = s - s0 + (t - a0) * shear
                    folds -= (
                        1.05 * np.exp(-51 * delta**2) - 0.52 * np.exp(-29 * (delta + 0.16) ** 2)
                    ) * np.exp(-4.2 * (t - a0) ** 2)
        h = dh + folds * amp
        out = (
            center
            + side * ((w + h) * pwr(b, exp))[..., None]
            + top * ((r + h) * pwr(a, exp))[..., None]
        )
        if self.name in ("Thumb", "Index"):
            # Flat contact patches on either cheek of the 6.44 mm forging.
            # Compress the inner pad only. The dorsal outline remains round.
            sign, depth = (-1, 8.7) if self.name == "Index" else (1, 3.7)
            z = out[..., 2]
            cushion = depth * np.maximum(0, -a) ** 1.6 * np.exp(-(((z - 618.0) / 10.8) ** 4))
            x = out[..., 0] * sign
            out[..., 0] -= sign * np.minimum(cushion, np.maximum(0, x - 3.13))
        if self.kind == "palm" and self.end == 8:
            # The little finger side follows the outside arc of the bent hand.
            # Fan out its sections independently of the pinched thumb side.
            pinky = spline(
                [(0, 0), (0, 0), (2, 1), (2, 4), (-7, 6), (-15, 3), (-15, -1), (-9, -2), (-1, 0)], s
            )
            out[..., :2] += pinky * np.maximum(0, -b[..., None]) ** 1.4
            # Draw the first web back from the pick. Leave a channel for
            # the index-finger facing to pass down beside the metal.
            web = np.exp(-(((s - 5.45) / 1.46) ** 2)) * np.maximum(0, b) ** 2
            out[..., 1] += 9.5 * web
            out[..., 0] += 3.1 * web
            # Full thenar pad under the leather, tapering back into the cuff.
            pad = np.exp(-(((s - 2.44) / 0.98) ** 2)) * np.maximum(0, b * 0.76 - a * 0.65) ** 2
            out[..., 0] += 3.7 * pad
            out[..., 2] -= 8.2 * pad
            # Padded knuckles separated by the valleys between fingers.
            ridge = np.exp(-(((s - 5.77) / 0.95) ** 2)) * np.maximum(0, a)
            out[..., 2] += ridge * (1.3 + 2.9 * np.cos((b - 0.26) * 12.55))
        return out

    def panel(self, name, start, end, lo, hi, mat, rise=0.86, stitch="thread", edge=True, cut=None):
        n = max(19, int((end - start) * 13))
        m = max(14, int((hi - lo) * 13))
        u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij")
        s = start + (end - start) * u
        t = lo + (hi - lo) * v
        if cut is not None:
            s, t = cut(s, t, u, v)
        w = np.minimum(np.minimum(u, 1 - u) * n, np.minimum(v, 1 - v) * m)
        h = rise * (0.34 + 0.66 * np.clip(w * 0.6, 0, 1))
        p = self.surface(s, t, h)
        self.T.add(self.name + " / " + name, p, quads(n, m), mat)
        # Welt rolls slightly under the edge, seam runs about 2mm inside.
        if edge:
            ring = np.concatenate([p[:, 0], p[-1, 1:], p[-2::-1, -1], p[0, -2::-1]])
            self.T.cord(ring, rise * 0.58)
        if stitch:
            for path in (p[2:-2, 2], p[2:-2, -3], p[2, 2:-2], p[-3, 2:-2]):
                self.T.cord(path, 0.435, stitch, True)


def hand(T):
    palm = Last(
        T,
        "Palm • thenar and metacarpals",
        [
            (-5, 90, 694, 35, 29, 91, 24),
            (-5, 78, 688, 36, 29, 90, 23),
            (-4, 57, 682, 39, 30, 81, 19),
            (-3, 34, 676, 42, 33, 64, 16),
            (-2, 11, 670, 45, 34, 41, 13),
            (-5, -4, 661, 49, 29, 20, 9),
            (-12, -6, 651, 49, 22, 8, 22),
            (-18, -6, 641, 41, 14, 1, 35),
            (-21, -7, 636, 25, 7, 0, 42),
        ],
        "hide",
        "palm",
    )
    # The canvas saddle continues across the back. The leather strip turns
    # at the crotch of the thumb and meets the narrow leather index gusset.
    palm.panel(
        "dorsal shield",
        0.87,
        5.14,
        -1.64,
        1.21,
        "umber",
        1.26,
        cut=lambda s, t, u, v: (s + 0.24 * np.cos(t * 2) * u, t + 0.12 * np.sin(5 * u)),
    )
    palm.panel(
        "knuckle canvas",
        1.36,
        6.90,
        -1.55,
        0.36,
        "slate",
        1.97,
        "ink",
        cut=lambda s, t, u, v: (
            s - 0.16 * u * np.cos(3 * t),
            t + v * (0.91 * np.clip((s - 4.23) * 1.43, 0, 1) - 0.10 * np.sin(s * 2)),
        ),
    )
    seam_s = np.linspace(1.46, 4.72, 54)
    seam_t = 0.36 + 0.91 * np.clip((seam_s - 4.23) * 1.43, 0, 1) - 0.1 * np.sin(seam_s * 2)
    T.cord(palm.surface(seam_s, seam_t, 1.98), 0.86, "binding")
    T.cord(palm.surface(seam_s, seam_t + 0.046, 1.49), 0.56, "thread", True)
    # Separate padded guards, each domed in both directions and inset at
    # the corners. The seam passes under the turned edge of the patch.
    u, v = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(-1, 1, 17), indexing="ij")
    for i, t0 in enumerate((-0.89, -0.32, 0.204)):
        s = 5.18 + i * 0.09 + (0.70 - 0.18 * v**6) * u
        t = t0 + (0.20 - 0.046 * u**6) * v + 0.081 * u
        d = np.clip(np.minimum(1 - abs(u), 1 - abs(v)) * 4, 0, 1)
        h = 2.22 + 1.63 * d + 1.46 * (1 - u * u) * (1 - v * v)
        p = palm.surface(s, t, h)
        T.add(f"Articulated knuckle {i + 1}", p, quads(*s.shape), "carbon")
        for seam in (p[:, 0], p[:, -1], p[0], p[-1]):
            T.cord(seam, 0.71, "welt")
        for seam in (p[3:-3, 2], p[3:-3, -3]):
            T.cord(seam, 0.45, "ink", True)
    # Leather piping along the thumb-index cleft, visible looking down the pick.
    s = np.linspace(4.28, 6.58, 58)
    t = 0.49 + 0.81 * np.clip((s - 4.28) / 0.58, 0, 1) + 0.035 * np.sin(5 * s)
    T.cord(palm.surface(s, t, 2.04), 1.65, "binding")
    T.cord(palm.surface(s, t - 0.047, 2.44), 0.59, "thread", True)
    palm.panel("heel", 1.22, 4.05, -3.61, -1.66, "toe", 0.83)
    palm.panel("wrist lining", 0.1, 1.64, -PI, PI, "carbon", 1.45, None, False)
    fingers = [
        [
            (5, -35, 650, 11, 13),
            (-8, -39, 648, 13, 17),
            (-20, -44, 636, 13.5, 16),
            (-24, -49, 621, 13.2, 14.4),
            (-23, -52, 606, 13, 13.3),
            (-16, -54, 596, 13, 12.9),
            (-6, -55, 590, 12.5, 12.4),
            (3, -52, 590, 11.7, 10),
            (8, -50, 591, 8, 7),
            (11, -49, 592, 2, 2),
        ],
        [
            (4, -13, 651, 11, 13),
            (-11, -14, 647, 14, 16),
            (-23, -16, 633, 13.4, 14),
            (-27, -19, 615, 13, 13.8),
            (-25, -22, 598, 12.9, 13.4),
            (-18, -25, 582, 13, 13.5),
            (-4, -27, 572, 13, 13),
            (6, -27, 572, 11.5, 12),
            (12, -27, 574, 8.5, 8.4),
            (15, -27, 576, 2, 2),
        ],
        [
            (-1, 11, 648, 11, 13),
            (-14, 11, 645, 13, 15),
            (-24, 12, 631, 13, 14),
            (-28, 14, 614, 12.5, 13.4),
            (-27, 18, 599, 12, 12.6),
            (-21, 22, 587, 12.1, 12.2),
            (-10, 25, 581, 11.7, 12),
            (0, 27, 581, 11, 11),
            (6, 28, 583, 7.6, 7.7),
            (9, 28, 584, 2, 2),
        ],
        [
            (-6, 33, 646, 9, 10),
            (-15, 34, 640, 11, 13),
            (-24, 36, 630, 11.4, 11.4),
            (-29, 36, 621, 11.2, 11.4),
            (-30, 37, 612, 10.8, 11.6),
            (-27, 38, 606, 10, 11),
            (-22, 39, 601, 10, 10),
            (-17, 40, 599, 8.5, 8.5),
            (-13, 40, 599, 6.1, 6),
            (-11, 40, 599, 2, 2),
        ],
    ]
    for i, c in enumerate(fingers):
        digit = Last(T, ("Index", "Middle", "Ring", "Little")[i], c, "toe", phase=i * 1.9)
        digit.panel(
            "knuckle",
            0.46,
            3.41,
            -1.29,
            1.3,
            "slate",
            1.13,
            "ink",
            cut=lambda s, t, u, v: (s + 0.18 * u * np.cos(3 * t), t),
        )
        digit.panel("joint", 3.32, 4.18, -1.35, 1.4, "carbon", 0.87, None)
        digit.panel("pad", 4.3, 8.81, -1.59, 1.55, "umber", 0.69, None, False)
        s = np.linspace(1.0, 8.80, 104)
        left = digit.surface(s, 1.58, 0.55)
        right = digit.surface(s, -1.59, 0.55)
        arc = digit.surface(s[-1], np.linspace(1.58, -1.59, 16), 0.55)
        T.cord(np.concatenate([left, arc[1:-1], right[::-1]]), 0.61, "binding")
        if i == 0:
            # Reinforced sidewall of the index alongside the steel. Offset
            # the topstitch from the dark rolled edge so both read in shade.
            digit.panel("pick saddle", 0.85, 5.59, 1.25, 2.93, "umber", 1.53, None)
            L = np.linspace(0.94, 4.86, 63)
            T.cord(digit.surface(L, 1.38, 1.68), 1.19, "binding")
            T.cord(digit.surface(L, 1.58, 1.75), 0.65, "thread", True)
            t = np.linspace(1.36, 2.79, 22)
            T.cord(digit.surface(4.24 + 0.22 * np.cos(t * 2), t, 1.56), 0.8, "binding")
        # Small darts across the textile stretch zone of the proximal joint.
        for a0 in (3.58, 3.92):
            t = np.linspace(-1.18, 1.18, 37)
            T.cord(digit.surface(a0 + 0.085 * np.cos(2 * t), t, 1.02), 0.33, "carbon")
    thumb = Last(
        T,
        "Thumb",
        [
            (13, 34, 669, 12, 10),
            (27, 18, 665, 20.5, 18),
            (34, 0, 659, 20.3, 17.8),
            (33, -15, 650, 18.5, 17.3),
            (28, -25, 634, 16.5, 16.3),
            (23, -30, 619, 16.3, 16.2),
            (20, -33, 605, 16, 15.1),
            (16, -35, 594, 14.1, 13.7),
            (11, -36, 587, 9.6, 9.5),
            (8, -37, 583, 2, 2),
        ],
        "hide",
        "thumb",
    )
    thumb.panel("boxed leather tip", 4.95, 8.93, -PI, PI, "toe", 0.7, None, False)

    # Bias cut. More leather on the working side of the thumb than on
    # the back, where the canvas extends over the tip of the nail.
    def thumb_cut(s, t, u, v):
        return (
            s
            + (1 - u) * (0.97 * np.abs(v - 0.39) + 0.31 * v)
            + u * (0.09 * np.cos(2 * t) - 0.87 * np.clip(-t, 0, 1)),
            t + 0.09 * np.sin(s),
        )

    thumb.panel("blue reinforcement", 1.32, 5.95, -1.42, 0.94, "slate", 1.40, "ink", cut=thumb_cut)
    thumb.panel(
        "hinge",
        3.66,
        5.07,
        -1.39,
        0.97,
        "carbon",
        2.12,
        None,
        cut=lambda s, t, u, v: (s - 0.47 * np.clip(-t, 0, 1), t),
    )
    thumb.panel("saddle gusset", 2.4, 6.58, -2.53, -1.43, "umber", 1.53, None)
    L = np.linspace(2.5, 6.28, 63)
    T.cord(thumb.surface(L, -1.42, 1.61), 1.15, "binding")
    T.cord(thumb.surface(L, -1.64, 1.71), 0.59, "thread", True)
    # Pale scratches from the pick edge in the flex reinforcement.
    for j, off in enumerate([0.25, 0.35, 0.40]):
        t = np.linspace(off, off + 0.11 + j * 0.009, 7)
        T.cord(thumb.surface(4.89 + 0.05 * np.sin(t * 24 + j), t, 2.21), 0.27, "ink")
    for j in (4.11, 4.56):
        t = np.linspace(-1.42, 0.87, 47)
        T.cord(
            thumb.surface(j + 0.08 * np.sin(2 * t) - 0.47 * np.clip(-t, 0, 1), t, 2.18),
            0.84,
            "carbon",
        )
    t = np.linspace(-1.39, 0.86, 44)
    T.cord(
        thumb.surface(6.01 + 0.09 * np.cos(2 * t) - 0.87 * np.clip(-t, 0, 1), t, 1.1),
        0.69,
        "binding",
    )
    # Turn the thumb welt over the nail to meet the inside seam.
    tail = np.linspace(5.04, 8.67, 49)
    tip = thumb.surface(tail[-1], np.linspace(-1.36, 0.83, 23), 0.76)
    T.cord(
        np.concatenate(
            [thumb.surface(tail, -1.36, 0.76), tip[1:-1], thumb.surface(tail[::-1], 0.83, 0.76)]
        ),
        0.53,
        "binding",
    )
    # Brief, broken abrasions across the twill, with ice only at the folds.
    # Keep their centres on the finished panel surface as the pattern changes.
    rng = np.random.default_rng(510)
    for last, level, angle, h, mat in (
        (palm, 3.54, -0.37, 2.02, "scuff"),
        (palm, 4.11, -0.73, 2.02, "rime"),
        (thumb, 5.39, 0.21, 1.48, "rime"),
        (thumb, 5.16, 0.15, 1.48, "ink"),
        (thumb, 2.72, 0.75, 1.42, "ink"),
        (palm, 3.38, 0.59, 1.28, "scuff"),
    ):
        for k in range(6):
            q = level + rng.normal(0, 0.08)
            a = angle + rng.normal(0, 0.064)
            d = np.linspace(-1, 1, 5) * rng.uniform(0.017, 0.082)
            T.cord(last.surface(q + d, a + d * 0.74, h), rng.uniform(0.25, 0.62), mat)
    return palm


def cuff(T):
    base = np.array(WRIST)
    axis = unit(np.array([0.028, 0.925, 0.38]))
    stations = []
    for d, w, h in [
        (27, 38, 34),
        (22, 41, 37),
        (17, 41, 36),
        (9, 40, 34),
        (-4, 39, 33),
        (-8, 38, 32),
        (-9, 37.5, 31),
    ]:
        stations.append([*(base + axis * d), w, h, 89.0, 22.1])
    band = Last(T, "Wrist • neoprene cuff", stations, "carbon", "palm", 1.55)
    band.panel("red facing", 1.93, 4.88, -PI, PI, "red", 0.97, None, False)
    band.panel("retaining band", 0.61, 4.35, -PI, PI, "strap", 1.78, None, False)
    t = np.linspace(-PI, PI, 170)
    for s in (0.69, 4.26):
        T.cord(band.surface(s, t, 1.2), 1.0, "binding")
        T.cord(band.surface(s + (0.39 if s < 1 else -0.24), t, 1.97), 0.32, "thread", True)
    # Free end of keeper rises above the cuff, with a rounded stitched lip.
    u, v = np.meshgrid(np.linspace(0, 1, 39), np.linspace(0, 1, 54), indexing="ij")
    t = 1.55 - 1.91 * v + 0.20 * (np.abs(2 * u - 1) ** 4) * v**5
    s = 0.53 + u * 3.73 + 0.31 * (1 - 2 * u) * v**6
    lift = 3.65 + 4.2 * v**6 - 0.63 * (2 * u - 1) ** 4
    top = band.surface(s, t, lift)
    bot = band.surface(s, t, lift - 2.8)
    n, m = u.shape
    f = quads(n, m)
    edges = np.arange(n * m).reshape(n, m)
    ring = np.r_[edges[:, 0], edges[-1, 1:], edges[-2::-1, -1], edges[0, -2:0:-1]]
    next_i = np.roll(ring, -1)
    walls = np.stack([ring, next_i, next_i + n * m, ring + n * m], -1)
    T.add(
        "Keeper / curled hook tab",
        np.vstack((top, bot)),
        np.vstack((f[:, ::-1], f + n * m, walls)),
        "strap",
    )
    for p in (top[4], top[-5], top[4:-4, -4]):
        T.cord(p, 0.34, "thread", True)
    for p in (top[0], top[-1], top[:, -1]):
        T.cord(p, 0.78, "binding")
    T.cord(top[:, -8], 0.81, "red")
    # Rigid strap slider on the underside, its centre bar buried in webbing.
    theta = np.linspace(0, 2 * PI, 127)
    anchor = base + axis * 8
    normal = unit(np.array([0.4, 0.34, -0.83]))
    edge = unit(np.cross(axis, normal))

    def frame(dx, dy, dz):
        return anchor + dx[..., None] * axis + dy[..., None] * edge + dz * normal

    T.cord(
        frame(15.7 * pwr(np.sin(theta), 0.27), 5.6 * pwr(np.cos(theta), 0.27), 39.2), 1.46, "buckle"
    )
    T.cord(frame(np.linspace(-15.7, 15.7, 37), np.zeros(37), 38.5), 1.25, "buckle")


def build(ctx):
    tailor = Tailor(ctx)
    hand(tailor)
    cuff(tailor)
    tailor.finish()
    ctx.wrist = attach(link(tailor.c, "Wrist.R • sleeve attachment"), ctx.axe)
    ctx.wrist.location = Vector(WRIST) * 0.001
    ctx.wrist.empty_display_size = 0.021
    return tailor.root
