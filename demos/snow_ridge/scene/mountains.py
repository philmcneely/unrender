"""Surveyed ridge lines, granite buttresses, névé and valley ice.

The control polylines are manually measured summit landmarks. Each range is a
double-sided watershed with a narrow back slope. On its exposed face, route
water and snow over the folded bedrock. No image input or camera constraint.
"""

import math

import bpy
import numpy as np

from . import erosion, geology
from .common import cam_pose, coll, link, material, ray

# Pixels in the 1920 × 1080 working coordinate system. Also used by the crest diagram.
WEST_TICK = 1351
WEST_RADIUS = 2110
WEST_CREST = [
    (346, 699),
    (398, 639),
    (494, 559),
    (572, 492),
    (619, 449),
    (658, 397),
    (702, 340),
    (714, 343),
    (751, 299),
    (778, 281),
    (809, 242),
    (825, 230),
    (849, 185),
    (865, 179),
    (887, 142),
    (902, 130),
    (907, 116),
    (928, 104),
    (951, 101),
    (972, 107),
    (990, 129),
    (1035, 163),
    (1063, 195),
    (1079, 203),
    (1138, 207),
    (1159, 205),
    (1181, 212),
    (1211, 231),
    (1268, 264),
    (1325, 286),
    (1361, 280),
    (1396, 310),
    (1413, 316),
    (1443, 314),
    (1515, 342),
    (1646, 528),
    (1697, 637),
]


def sat(x):
    return np.clip(x, 0.0, 1.0)


def smooth(x):
    x = sat(x)
    return x * x * (3.0 - 2.0 * x)


class Noise:
    def __init__(self, seed):
        self.table = np.random.default_rng(seed).uniform(-1, 1, (256, 256))

    def __call__(self, x, y):
        i = np.floor(x).astype(np.int32)
        j = np.floor(y).astype(np.int32)
        s, t = smooth(x - i), smooth(y - j)
        n = self.table
        a, b = i & 255, j & 255
        c, d = (i + 1) & 255, (j + 1) & 255
        return (n[a, b] * (1.0 - s) + n[c, b] * s) * (1.0 - t) + (
            n[a, d] * (1.0 - s) + n[c, d] * s
        ) * t

    def fbm(self, x, y, k, decay=0.51, cut=False):
        h = 0.0
        amp = 1.0
        for l in range(k):
            v = self(x + 15.28 * l, y - 31.48 * l)
            h += amp * ((0.365 - np.abs(v)) * 1.45 if cut else v)
            x, y = 1.82 * x - 0.865 * y, 0.865 * x + 1.82 * y
            amp *= decay
        return h


def mountain_shader():
    m = material("Massif  ·  schist, firn and air", (0.28, 0.24, 0.22), 0.82)
    tree = m.node_tree
    tree.nodes.clear()

    def node(kind, name, x, y, **kw):
        n = tree.nodes.new("ShaderNode" + kind)
        n.label = name
        n.location = x, y
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def put(n, i, v):
        if isinstance(v, bpy.types.NodeSocket):
            tree.links.new(v, n.inputs[i])
        else:
            n.inputs[i].default_value = v

    def combine(kind, a, b, x, y, name=""):
        n = node("Math", name, x, y, operation=kind)
        put(n, 0, a)
        put(n, 1, b)
        return n.outputs[0]

    def color(kind, t, a, b, x, y, name=""):
        n = node("MixRGB", name, x, y, blend_type=kind)
        for i, v in enumerate((t, a, b)):
            put(n, i, v)
        return n.outputs[0]

    def ramp(v, lo, hi, x, y, name):
        n = node("MapRange", name, x, y, clamp=True)
        for i, w in enumerate((v, lo, hi)):
            put(n, i, w)
        return n.outputs[0]

    def attr(name, x, y):
        return node("Attribute", name, x, y, attribute_name=name).outputs["Fac"]

    def granular(v, size, detail, x, y, name):
        n = node("TexNoise", name, x, y)
        for k, w in [("Vector", v), ("Scale", size), ("Detail", detail), ("Roughness", 0.64)]:
            put(n, k, w)
        return n.outputs[0]

    # In metres, tied to the local folds and joints of each outcrop.
    # The long and short axes swap between strata and cross-fractures.
    co = node("TexCoord", "Solid coordinates", -1530, 160).outputs["Object"]
    fabric = node("Attribute", "Folded rock", -1810, -420, attribute_name="Rock fabric").outputs[
        "Vector"
    ]

    def plane(scale, y, label):
        local = node("VectorMath", label, -1290, y, operation="MULTIPLY")
        put(local, 0, fabric)
        put(local, 1, scale)
        return local.outputs[0]

    vein = granular(
        plane((0.32, 0.13, 1.29), -315, "Dip"), 0.102, 4, -1020, -320, "Alternating beds"
    )
    rubble = granular(
        plane((1.2, 0.23, 0.28), -650, "Cleavage"), 0.146, 3, -1010, -680, "Joint sets"
    )
    # The simulation has already accounted for slope. Vary only the edges
    # of its snow patches. A second normal test would erase cliff ledges.
    edge = granular(co, 0.081, 4, -1270, 180, "Wind-frayed edges")
    flake = combine("ADD", edge, vein, -770, 300)
    bias = combine("MULTIPLY", flake, 0.50, -560, 270)
    dust = combine(
        "MAXIMUM",
        attr("Leeward snow", -1020, 590),
        attr("Snow in seams", -1020, 830),
        -770,
        630,
        "Ledge and channel snow",
    )
    snow = ramp(combine("ADD", dust, bias, -320, 580), 0.927, 1.066, -100, 630, "Snowline")
    grain = combine("ADD", rubble, vein, -760, -380)
    lod = ramp(grain, 0.795, 1.201, -520, -300, "Fissures")
    stone = color(
        "MIX", lod, (0.046, 0.046, 0.048, 1.0), (0.216, 0.225, 0.244, 1.0), -280, -230, "Granite"
    )
    firn = color(
        "MIX",
        attr("Glacial ice", -290, 940),
        (0.912, 0.945, 0.973, 1.0),
        (0.326, 0.527, 0.686, 1.0),
        -66,
        895,
        "Deep ice in openings",
    )
    frost = color("MIX", snow, stone, firn, 150, 410, "Firn")
    detail = color("MULTIPLY", 1.0, frost, attr("Relief", 100, 720), 400, 460, "Fissure occlusion")
    bump = node("Bump", "Fine jointing", 175, -165)
    put(bump, "Height", grain)
    put(bump, "Distance", 0.73)
    put(
        bump,
        "Strength",
        combine("MULTIPLY", combine("SUBTRACT", 1.07, snow, -300, 40), 0.59, -75, 20),
    )
    diffuse = node("BsdfDiffuse", "Granite and snow", 645, 438)
    put(diffuse, "Color", detail)
    put(diffuse, "Normal", bump.outputs[0])
    put(diffuse, "Roughness", 0.29)
    # Thin distant air approximated in the viewing ray only. No volume needed.
    air = node("Emission", "High altitude haze", 670, 80)
    # Aerosols over the distant pass catch the grazing light. Haze in
    # the shaded eastern basin takes its colour from the upper sky.
    veil = color(
        "MIX",
        attr("Sunlit mist", 155, 1050),
        (0.185, 0.248, 0.363, 1.0),
        (0.529, 0.487, 0.447, 1.0),
        430,
        1020,
        "Light scattered by mist",
    )
    put(air, "Color", veil)
    path = node("LightPath", "", 178, -455)
    factor = combine(
        "MULTIPLY", path.outputs["Is Camera Ray"], attr("Aerial depth", 415, -330), 650, -202
    )
    mix = node("MixShader", "Aerial perspective", 906, 425)
    for i, v in enumerate((factor, diffuse.outputs[0], air.outputs[0])):
        put(mix, i, v)
    out = node("OutputMaterial", "", 1660, 425)
    # Cold ambient fill below the neighbouring summits. The altitude of
    # the shaded boundary varies between valleys and follows local relief.
    shade = node("Emission", "Diffuse skylight in the trough", 920, -120)
    tinted = color("MULTIPLY", 1.0, detail, (0.076, 0.096, 0.141, 1.0), 585, -578, "Sky occlusion")
    put(shade, "Color", tinted)
    margin = combine(
        "MULTIPLY", path.outputs["Is Camera Ray"], attr("Cirque shadow", 910, -410), 1130, -225
    )
    valley = node("MixShader", "Valley floor", 1140, 250)
    for i, v in enumerate((margin, diffuse.outputs[0], shade.outputs[0])):
        put(valley, i, v)
    mix.location = (1400, 425)
    put(mix, 1, valley.outputs[0])
    put(out, "Surface", mix.outputs[0])
    return m


def grid(
    c,
    name,
    mat,
    x,
    y,
    z,
    snow,
    relief,
    haze,
    shadow=0.0,
    mist=0.0,
    rime=0.0,
    *,
    fabric=None,
    ice=None,
):
    x, y, z = np.broadcast_arrays(x, y, z)
    nr, nc = x.shape
    base = np.arange(nc * (nr - 1), dtype=np.int32).reshape(nr - 1, nc)[:, :-1].ravel()
    q = (base[:, None] + np.array([0, nc, nc + 1, 1], np.int32)).ravel()
    v = np.stack((x, y, z), axis=-1).astype(np.float32).ravel()
    m = bpy.data.meshes.new(name)
    m.vertices.add(nr * nc)
    m.vertices.foreach_set("co", v)
    m.loops.add(len(q))
    m.loops.foreach_set("vertex_index", q)
    m.polygons.add(len(base))
    m.polygons.foreach_set("loop_start", np.arange(len(base), dtype=np.int32) * 4)
    m.polygons.foreach_set("use_smooth", np.ones(len(base), np.bool_))
    m.update()
    for label, f in [
        ("Leeward snow", snow),
        ("Relief", relief),
        ("Aerial depth", haze),
        ("Cirque shadow", shadow),
        ("Sunlit mist", mist),
        ("Snow in seams", rime),
    ]:
        a = m.attributes.new(label, "FLOAT", "POINT")
        a.data.foreach_set("value", np.broadcast_to(f, (nr, nc)).flatten().astype(np.float32))
    if ice is not None:
        a = m.attributes.new("Glacial ice", "FLOAT", "POINT")
        a.data.foreach_set("value", ice.astype(np.float32).ravel())
    a = m.attributes.new("Rock fabric", "FLOAT_VECTOR", "POINT")
    coords = v if fabric is None else np.stack(fabric, axis=-1).astype(np.float32).ravel()
    a.data.foreach_set("vector", coords)
    m.materials.append(mat)
    return link(c, name, m)


def survey(f, points, distance):
    # Intersect the measured bearing and elevation with a survey distance in
    # metres. Keep the result independent of all subsequent camera animation.
    pos, _ = cam_pose(f)
    out = []
    for px, py in points:
        v = ray(f, px, py)
        p = pos + v * (distance / math.hypot(v.x, v.y))
        out.append((math.degrees(math.atan2(p.x, p.y)), p.z))
    return out


def range_mesh(
    c,
    mat,
    name,
    seed,
    crest,
    d,
    nx,
    ny,
    *,
    inset=0.5,
    rough=1.0,
    snow=0.0,
    foot=-490.0,
    kind="talus",
    taper=True,
    folds=(),
):
    field = Noise(seed)
    angles, zpts = np.array(sorted(crest)).T
    a = np.linspace(angles.min(), angles.max(), nx)[None, :]
    u = np.radians(a)
    h = np.interp(a, angles, zpts)
    # A shared crest descends in two directions. More vertices on the exposed face.
    t = np.r_[np.linspace(-1.0, 0.0, max(7, ny // 8), endpoint=False), np.linspace(0.0, 1.0, ny)][
        :, None
    ]
    g = np.abs(t)
    h0 = np.maximum(h - foot, 10.0)
    drop = g * h0
    s = field.fbm(74 * u + seed, 31 * u - 3.25, 5, 0.46)
    if seed in (11, 12, 19, 17):
        kernel = np.exp(-(np.linspace(-2.0, 2.0, 19) ** 2))
        h = np.convolve(np.pad(h[0], 9, mode="edge"), kernel / kernel.sum(), mode="valid")[None, :]
        h += d * 0.011 * field.fbm(78 * u, 33 * u, 4, 0.6)
        if seed == 11:
            h -= d * 0.041 * smooth((a - 47.0) / 5.0)
        if seed == 12:
            h -= d * 0.037 * smooth((a - 55.0) / 7.0)
        h0 = np.maximum(h - foot, 10.0)
        drop = g * h0
    crest_rough = (0.009 if d > 2800 else 0.0052) * rough * s
    z = h - drop + d * crest_rough * (1.0 - g)
    v = z / d
    # Faulted buttresses, large block fractures and inclined joints.
    large = field.fbm(5.1 * u + 1, 1.44 * v + 5, 3, 0.47)
    rock = u + 0.026 * v + 0.013 * large + 0.0043 * field(u * 22, v * 18)
    flank = v + 0.027 * large + 0.014 * field(10 * u + 7, 8 * v)
    ribs = field.fbm(rock * 14 + 13, flank * 3.8, 4, 0.47, True)
    seams = field.fbm(rock * 46, flank * 24, 4, 0.515, True)
    ledges = field.fbm(rock * 22, flank * 63 + rock * 13, 3, 0.46)
    depth = field.fbm(7 * rock + 3, 4 * u - 12 + 5 * v, 3, 0.53)
    split = field.fbm(93 * rock + 18 * flank, 84 * flank + 19 * rock, 3, 0.46, True)
    beds = field.fbm(13 * rock, 32 * flank + 11 * rock, 4, 0.54, True)
    # Passes, shoulders and talus aprons curve away from the main face.
    weight = smooth((drop / d) / 0.047)
    if kind == "west":
        rough = rough * (0.44 - 0.065 * smooth((v - 0.196) / 0.182))
    if kind == "spires":
        rough = rough * (0.71 if seed == 7 else 0.84)
    if kind == "flutes":
        rough = rough * (0.585 + 0.35 * smooth((a - 39.0) / 6.0))
    fall = np.where(t >= 0, inset, -0.59)
    # High spatial frequencies in the divides die away in talus. Smoothing
    # the relative drop preserves the measured skyline, and lets adjacent
    # gullies merge where they approach the valley.
    width = max(3, int(nx * 0.063))
    kernel = np.exp(-(np.linspace(-2.5, 2.5, width * 2 + 1) ** 2) * 0.5)
    bench_h = np.convolve(np.pad(h[0], width, mode="edge"), kernel / kernel.sum(), mode="valid")
    fade = smooth(drop / (0.125 * d))
    relative_drop = np.maximum(drop + fade * (bench_h - h), 0.0)
    base = d * (1.0 + 0.039 * rough * depth) - relative_drop * fall * (0.765 + 0.49 * g)
    relief = rough * (
        0.043 * large
        + 0.022 * ribs
        + 0.0115 * seams
        + 0.0058 * ledges
        + 0.0053 * split
        + 0.0095 * beds
    )
    if kind == "west":
        # Granite swept by the oblique west fault. Three subsidiary ribs
        # run down from the summit, diverging towards the moraine.
        fault = u + 0.77 - (v - 0.38) * 0.66 + 0.009 * large + 0.005 * ledges
        facets = field.fbm(fault * 21, v * 6.0, 5, 0.47, True)
        shoulder = smooth((-0.65 - u) / 0.16)
        relief = relief * (0.61 + 0.29 * shoulder) + shoulder * (0.018 * facets + 0.0031 * split)
        relief += 0.044 * np.exp(-(((fault + 0.016) / 0.04) ** 2) - ((v - 0.177) / 0.172) ** 2)
        relief += 0.036 * np.exp(-(((fault - 0.09) / 0.047) ** 2) - ((v - 0.156) / 0.196) ** 2)
    if kind == "east":
        relief += 0.018 * field.fbm((u + 0.39 * v) * 18, 7 * v, 4, 0.5, True)
    if kind == "spires" or seed == 19:
        relief += 0.015 * field.fbm(12 * (u + 0.39 * v), 7 * v, 4, 0.52, True)
        relief += 0.006 * field.fbm(44 * (u + 0.4 * v), 24 * v, 3, 0.48, True)
    crest_weight = 0.02 + 0.98 * weight
    r = base - d * crest_weight * relief
    # Long oblique faults on the eastern ridges. The ramparts dip down-valley
    # instead of following concentric contour lines.
    if kind == "spires" and seed != 5:
        oblique = u - np.radians(13.0 if seed == 7 else 28.0)
        r += d * ((0.64 if seed == 7 else 0.53) * oblique - 0.025) * smooth((drop / d) / 0.055)
    if kind == "flutes":
        r += d * (u - 0.678) * 0.36 * smooth((drop / d) / 0.046)
    if seed in (17, 19):
        r += d * (u - (1.085 if seed == 17 else 0.49)) * 0.38 * smooth((drop / d) / 0.071)
    if seed == 17:
        r -= (
            d
            * (
                0.049 * np.exp(-(((a - 62.0 - v * 4.0) / 1.82) ** 2))
                + 0.071 * np.exp(-(((a - 67.0) / 3.0) ** 2))
            )
            * weight
        )
        r += d * (u - 1.126) * 0.73 * smooth((drop / d) / 0.056)
    if seed == 1:
        r += d * (u + 2.16) * 0.17 * smooth((drop / d) / 0.085)
    for aa, vv, ww, hh, k, lean in folds:
        r -= (
            d
            * k
            * np.exp(-(((a - aa + (v - vv) * lean) / ww) ** 2) - ((v - vv) / hh) ** 2)
            * weight
        )
    # Reduce small cross-grain displacements in the old cliff model without
    # moving a single crest vertex. Expose continuous bedding and large ribs.
    r += d * weight * rough * (0.0061 * seams + 0.003 * ledges + 0.0037 * split + 0.0055 * beds)
    drift = field.fbm(u * 15, v * 23, 4, 0.55)
    density = sat(
        0.86
        + 0.063 * seams
        + 0.088 * ledges
        + 0.051 * split
        + 0.068 * beds
        + 0.06 * ribs
        + 0.061 * large
    )
    # Local ledge fraction on folded strata. Erodibility, snowfall and
    # weathering vary across the basin, but all peaks share one integrator.
    shelf = v + 0.018 * large + 0.007 * drift + 0.118 * u
    planes = field.fbm(22 * u, 65 * shelf, 3, 0.47)
    trap = smooth((planes - 0.19 + 0.17 * seams) / 0.52)
    climate = snow + 0.125 * drift + 0.055 * large
    cap = np.exp(-drop / (0.017 * d))
    climate += 0.19 * cap
    if kind == "west":
        edge = np.sqrt((u + 0.775) ** 2 + 0.00026)
        shear = v + 0.575 * edge - 0.116 * (u + 0.775) + 0.011 * drift + 0.004 * seams
        shelves = field.fbm(26 * u, 66 * shear, 4, 0.50)
        crown = smooth((v - 0.175 + 0.026 * drift) / 0.15)
        arch = v + 0.512 * edge - 0.09 * (u + 0.775) + 0.009 * drift + 0.002 * ledges
        benches = np.maximum.reduce(
            [
                np.exp(-(((arch - center) / width) ** 2))
                for center, width in (
                    (0.269, 0.008),
                    (0.314, 0.010),
                    (0.363, 0.013),
                    (0.401, 0.009),
                )
            ]
        )
        trap = sat(0.94 * smooth((shelves + 0.18 * ledges - 0.08) / 0.54) + 0.78 * benches * crown)
        # Resistant beds form short lips. The more continuous crown traps
        # snow high on the face, then splits around resistant rock spurs.
        r -= d * weight * (0.003 * benches + 0.0017 * shelves)
        climate += 0.215 * crown + 0.086 * smooth((v - 0.066) / 0.145)
        climate += 0.14 * benches * crown - 0.049 * smooth((u + 0.68) / 0.16)
        climate += 0.07 * np.exp(
            -(((v - 0.216 - 0.044 * np.sin(6.0 * u) - 0.019 * large) / 0.032) ** 2)
        )
    if kind == "east":
        # Two resistant horizons and a lower eroded terrace on the cold face.
        ledge = v - 0.036 * field(6 * u + 1, 5 * v) - 0.015 * drift
        bench = np.exp(-(((ledge - 0.205) / 0.026) ** 2)) + np.exp(
            -(((ledge - 0.068) / 0.028) ** 2)
        )
        terrace = v + 0.14 * (u - 0.785) + 0.012 * drift + 0.007 * seams
        snowfield = np.exp(-(((terrace - 0.102) / 0.045) ** 2)) + 0.81 * np.exp(
            -(((terrace + 0.047) / 0.029) ** 2)
        )
        trap = sat(0.48 * trap + 0.69 * bench + 0.42 * snowfield)
        climate += 0.18 * bench + 0.12 * snowfield + 0.16 * smooth((v - 0.34) / 0.086) - 0.067
        r -= d * (0.014 * snowfield + 0.018 * bench) * weight
    if kind == "spires" or seed in (17, 19):
        # Long joints down the needles, sheared with the same rake as the
        # main fracture. Broad cap, largely swept rock below the cornice.
        fault = u + (0.30 if seed != 17 else -0.14) * v + 0.006 * large + 0.002 * ledges
        joint = field.fbm(45 * fault, 5 * v, 3, 0.46, True)
        r -= d * weight * (0.006 if seed != 17 else 0.017) * joint
        climate += 0.23 * np.exp(-drop / (0.038 * d)) + 0.071 * drift - 0.016
        trap *= 0.75
        if seed == 19:
            r -= 0.037 * d * np.exp(-(((v + 0.19) / 0.063) ** 2))
        if seed == 17:
            climate += 0.087 + 0.22 * smooth((-v - 0.32) / 0.11)
            # Plunging dihedrals, presenting narrow facets to the low sun.
            spur = u - 0.17 * v + 0.004 * large + 0.0021 * drift
            r -= d * weight * 0.018 * field.fbm(spur * 57.0, v * 4.0, 2, 0.43, True)
            r += d * weight * 0.021 * np.tanh((u - 1.118 - 0.16 * v + 0.004 * large) / 0.047)
    if kind in ("flutes", "spur"):
        # Icefall converges above a bedrock step, fans out on the runout.
        # A slow cross-slope variation keeps adjacent chutes continuous.
        arc = a - (34 if kind == "flutes" else 62)
        w = (arc + 0.33 * large + v * (48.0 if kind == "flutes" else 9.0)) / (1.0 + 0.32 * drop / d)
        w = w + 0.29 * field.fbm(0.38 * w, v * 6.0, 3) + 0.064 * field(1.47 * w, v * 29.0)
        phase = field.fbm(w * 1.44 + 16.0, v * 2.2, 2, 0.33)
        rib = smooth((0.64 - np.abs(phase)) / 0.58)
        fan = smooth((0.66 - g) / 0.42)
        if kind == "flutes":
            fan = fan * (0.51 + 0.61 * np.exp(-(((a - 37.0) / 8.0) ** 2)))
            step = smooth((v + 0.326 - 0.008 * split) / 0.045)
            r -= d * 0.04 * (1.0 - step)
            climate += 0.012 - 0.045 * drift + 0.21 * (1.0 - step)
        r -= d * 0.013 * rib * weight * fan
        climate += 0.12 * large + 0.04 * drift + 0.11 * fan
        density = 0.79 + 0.147 * rib + 0.048 * seams
    if seed == 1:
        climate += 0.27 * smooth((drift - 0.14) / 0.36) * np.exp(-(((v + 0.049) / 0.105) ** 2))
        climate += 0.17 * np.exp(-(((v + 0.044 + 0.12 * (u + 2.0) - 0.018 * large) / 0.044) ** 2))
    if seed in (2, 3):
        climate += 0.019 + 0.086 * cap
    if seed in (14, 15):
        climate -= 0.11
    if seed == 12:
        climate += 0.11 + 0.14 * smooth((v + 0.54) / 0.15)
    # Subordinate tilted rock ledges carry thin snow even where a whole
    # grid cell cannot support a deep layer. Use the same fractured beds
    # in the capacity term and in the surface coverage estimate.
    bedding = shelf + 0.005 * seams
    if kind == "west":
        bedding = shear + 0.008 * large + 0.0045 * ledges + 0.005 * split
    if kind == "east":
        bedding = terrace + 0.013 * large + 0.003 * ledges
    fracture = field.fbm(46 * u + 2.0 * v, 132 * bedding, 4, 0.54)
    lip = smooth((fracture + 0.15 * split + 0.18 * planes - 0.08) / 0.59)
    trap = 0.74 * trap + 0.26 * lip
    # Keep an unwarped elevation chart for the transport, retaining the
    # fine rubble and lateral displacement on the final geometry only.
    chart_z = z.copy()
    # Snow and rubble spill over the ice margin, disrupting the line of
    # intersection between valley floor and rock.
    if d > 1050:
        toe = smooth((-v - 0.068) / 0.103)
        bank = field.fbm(17 * u, v * 8.0, 4, 0.46, True)
        talus = field.fbm(29.0 * u + 4.0, 2.6 * v, 3, 0.52)
        apron = smooth((-z - 183.0) / 170.0) * smooth(t / 0.09)
        r -= toe * d * (0.029 + 0.011 * bank + 0.0035 * seams + 0.0011 * split)
        r -= apron * (25.0 + 25.0 * talus + 4.7 * split + 7.0 * seams)
        z += apron * (7.0 * ribs + 4.0 * seams)
        climate += toe * (0.025 + 0.073 * bank + 0.072 * ribs)
    if taper:
        rim = sat(np.minimum(a - a.min(), a.max() - a) / min(3.1, (a.max() - a.min()) * 0.12))
        z -= h0 * (1.0 - smooth(rim)) * (1.0 - g)
    # Exposed face only. The back has a coarse falloff, not enough rows
    # to resolve individual tributaries. The two faces share their crest.
    front = slice(-ny, None)
    supply = 0.15 + 0.87 * smooth((climate + 0.24) / 0.57)
    strength = 0.54 if kind in ("flutes", "spur") else (1.08 if kind == "west" else 0.84)
    cut, depth_m, lee, budget = erosion.weather(
        r[front],
        chart_z[front],
        float(u[0, -1] - u[0, 0]) * d,
        d,
        supply[front],
        trap[front],
        strength=strength,
    )
    # Effective thickness controls coverage. Fade relief at the crest,
    # and keep the radial lift of the firn well below local cell size.
    r[front] += cut - np.minimum(depth_m, d * 0.0011) * weight[front]
    load = 0.22 + 0.67 * climate + 0.29 * trap
    rime = 0.18 + 0.34 * trap
    load[front] = (
        0.062
        + 0.62 * climate[front]
        + 0.49 * np.minimum(depth_m, 0.74)
        + 0.075 * lee
        + 0.042 * trap[front]
    )
    rime[front] = (
        0.163
        + 0.125 * np.minimum(depth_m, 0.72)
        + 0.136 * trap[front]
        + 0.32 * climate[front]
        + 0.045 * lee
        + 0.271 * lip[front]
    )
    if kind == "west":
        rime += 0.022 + 0.062 * crown + 0.035 * seams
        load -= 0.068 * cap + 0.012 * crown
        load += crown * (0.221 * shelves + 0.128 * fracture + 0.016)
        load -= 0.086 * smooth((u + 0.712) / 0.16) * (1.0 - crown)
        # Lower mineral band exposed on the downwind side of the saddle.
        bare = smooth((u + 0.885) / 0.23) * (1.0 - crown) * smooth((v - 0.03) / 0.11)
        rime -= 0.043 * bare
        density *= 1.0 - 0.09 * bare
    if kind == "east":
        rime += 0.036 + 0.139 * cap
    if kind == "spires" or seed in (17, 19):
        rime += 0.022 + 0.13 * np.exp(-drop / (0.058 * d))
    if seed in (14, 15):
        rime -= 0.046
    density[front] *= 1.0 - 0.34 * sat(cut / (0.014 * d))
    # Small fractures lose their snow first. Preserve a continuous névé
    # on the ice apron and a rock band at its stepped headwall.
    if kind == "flutes":
        load = np.maximum(load, 0.62 + 0.24 * drift + 0.09 * large - 0.18 * step)
        load += 0.046 * fan - 0.215 * smooth((0.44 - rib) / 0.41) * step
    if kind == "spur":
        load += 0.127
        load += 0.19 * smooth((-v - 0.458 + 0.032 * drift) / 0.071)
    if seed == 12:
        load += 0.024
    # Split blocks below the resolution of the drainage chart. Keep the
    # same conserved deposits, redistributing their *visible* coverage
    # towards the upper edges of ledges and away from open fractures.
    fabric = ice = None
    if seed in (1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 17, 19):
        fabric, offset, lip, splitline = geology.rock_fabric(field, seed, u, v, d, large, drift)
        exposure = weight * (1.0 - smooth((g - 0.68) / 0.31))
        exposed = exposure[front]
        scale = 0.76 if d > 2800 else 1.0
        r[front] += d * scale * offset[front] * exposed
        ledge = lip * (1.0 - splitline)
        lodged = ledge[front] * smooth((depth_m + 0.18 * lee) / 0.39)
        density[front] *= 1.0 - exposed * (0.21 * splitline[front] + 0.04)
        rime[front] += exposed * (0.197 * lodged - 0.073 * splitline[front] - 0.018)
        load[front] += exposed * (0.089 * lodged - 0.101 * splitline[front] - 0.018)
        if kind == "west":
            # Cornices cling to the down-dip limb. Interrupted chevrons
            # reveal dark rock even within the higher snowfield.
            hinge = u + 0.785
            high = smooth((v - 0.135) / 0.095)
            summit = np.exp(-(((hinge + 0.011) / 0.119) ** 2))
            offset = v + 0.49 * np.sqrt(hinge**2 + 0.00035) + 0.005 * large + 0.002 * drift
            snowbeds = np.maximum.reduce(
                [
                    np.exp(-(((offset - h) / w) ** 2))
                    for h, w in (
                        (0.219, 0.009),
                        (0.258, 0.012),
                        (0.289, 0.008),
                        (0.327, 0.011),
                        (0.369, 0.009),
                    )
                ]
            )
            scour = smooth((v - 0.247) / 0.09) * smooth((-0.008 - hinge) / 0.051)
            caprock = summit * high * (0.043 + 0.19 * snowbeds + 0.089 * ledge - 0.219 * splitline)
            caprock -= scour * (0.093 + 0.094 * smooth((0.36 - snowbeds) / 0.26))
            rime += caprock + 0.037 * high * ledge
            load += caprock - 0.134 * high * smooth((hinge - 0.037) / 0.13)
            # Thin snow strips sweep across the warmer lower limb.
            bench_snow = smooth((0.21 - v) / 0.092) * smooth((v + 0.128) / 0.125)
            rime += 0.083 * bench_snow * ledge
            density *= 1.0 + 0.077 * summit + 0.085 * bench_snow
        if kind == "east":
            # Broken hanging shelf above the steep dark wall. Along the
            # central arête the shelf pinches out and the gully widens.
            shelf_z = v + 0.15 * (u - 0.67) + 0.018 * large + 0.006 * seams + 0.004 * drift
            tongue = np.exp(-(((shelf_z - 0.208) / 0.021) ** 2)) * np.exp(
                -(((u - 0.62) / 0.212) ** 4)
            )
            tongue *= 1.0 - 0.73 * splitline
            load += 0.33 * tongue + 0.06 * ledge
            rime += 0.159 * tongue + 0.039 * ledge
            r -= d * 0.0075 * tongue * weight
            ice = sat(0.41 * tongue * (0.64 + 0.39 * seams))
        if seed in (7, 9, 17, 19):
            # Short cross-beds arrest snow on the top of each tooth.
            rime += 0.067 * ledge + 0.048 * smooth((v + 0.03) / 0.14)
            load += 0.052 * ledge - 0.042 * splitline
    if kind == "flutes":
        slit, active, open_ice, fin = geology.striated_fall(field, a, v)
        r += d * slit * weight
        ice = sat(0.82 * open_ice + 0.06 * active)
        density *= 1.0 + 0.29 * fin - 0.245 * open_ice
        load = np.maximum(load, 0.34 + active * 0.42 - 0.22 * open_ice + 0.13 * drift)
        # Patches of bedrock separate the fingers above the serac band.
        scour = smooth((v + 0.32) / 0.092) * smooth((0.39 - rib - 0.18 * ledges) / 0.41)
        load -= 0.38 * scour
        rime -= 0.17 * scour
    if seed in (1, 4, 14, 15):
        # Scour back the lower spurs into the broad trough. The ramp at
        # the foot joins each face to the ice along a curved trimline.
        xx, yy = r * np.sin(u), r * np.cos(u)
        section, rise = geology.trough(xx, yy)
        bed_z = -427.0 - 0.021 * xx + rise
        reach = smooth((-xx - 360.0) / 520.0) * smooth((1.35 - np.abs(section)) / 0.59)
        footwall = reach * smooth((bed_z + 187.0 - z) / 196.0) * weight * smooth(t / 0.13)
        r += footwall * (65.0 + 17.0 * ribs + 11.0 * seams)
        load += footwall * (0.19 + 0.087 * ledges)
    # Talus fans spread laterally, breaking vertical fracture lines.
    u = u + weight * (0.022 * rough * large + 0.003 * rough * drift)
    radial = np.maximum(r, d * 0.16)
    x = radial * np.sin(u)
    y = radial * np.cos(u)
    air = (1.0 - np.exp(-((radial / 6800.0) ** 1.14))) * (1.0 + 0.105 * drift)
    # Distant ridges lighten with depth, deep ravines stay cool.
    air = sat(air * (1.0 - 0.48 * smooth((z / radial + 0.03) / 0.17)))
    if kind == "west":
        air += 0.056 * (1.0 - smooth((0.06 - v) / 0.096))
    if d > 2800:
        air += 0.071
    if seed in (2, 3):
        density = 0.38 * density + 0.373
        # The distant col is separated by a veil of airborne spindrift.
        # Smooth sub-pixel contrasts on its highly inclined south face.
        air = sat(air + 0.095 * smooth((v + 0.048) / 0.08))
    if d < 1000:
        air *= 0.75
    mist = 0.12
    if seed in (1, 2, 3, 4, 14, 15):
        bank = smooth((-x - 1270.0) / 1820.0)
        sunward = smooth((y + 430.0) / 1780.0) * smooth((z + 320.0) / 290.0)
        mist = 0.12 + 0.46 * bank * sunward
        if seed == 4:
            mist = 0.121 + 0.17 * bank + 0.092 * sunward
            air *= 0.839
    if seed in (10, 11, 12, 17):
        air *= 0.76
    detail = 0.82 * density + 0.167
    shadow = 0.0
    if kind == "west" or d > 2800:
        skyline = np.interp(
            a,
            [
                -110,
                -85,
                -74,
                -69,
                -65,
                -62,
                -58,
                -53,
                -48,
                -46,
                -44,
                -40,
                -36,
                -31,
                -28,
                -22,
                -15,
                -10,
            ],
            [
                0.032,
                0.021,
                -0.018,
                -0.051,
                -0.123,
                -0.09,
                -0.078,
                -0.044,
                -0.018,
                0.059,
                0.073,
                0.011,
                -0.019,
                0.056,
                0.057,
                -0.008,
                -0.08,
                -0.03,
            ],
        )
        shadow = 0.978 * smooth(
            (skyline + 0.01 * large + 0.007 * drift + 0.017 - z / radial) / 0.041
        )
        if d > 2800:
            shadow += 0.183 * (1.0 - shadow)
        if d > 2800 and a.min() > -20:
            shadow = 0.0
    if seed == 1:
        shadow = 0.986 * smooth((0.058 - z / radial + 0.008 * drift) / 0.031)
        air += 0.058
    if kind == "east":
        # In the shadow of the opposing wall except for the exposed fin.
        # Keep the lower ice terraces cold, with a narrow sunlit top edge.
        shadow = (0.49 + 0.36 * smooth((0.21 - v) / 0.11)) * (
            1.0 - 0.68 * smooth((v - 0.32 + 0.021 * drift) / 0.106)
        )
        shadow *= 1.0 - 0.42 * smooth((a - 51.0) / 7.0)
        air = 0.87 * air + 0.032
        mist = 0.23 + 0.081 * smooth((v - 0.04) / 0.19)
    if seed in (7, 9, 19):
        air += 0.094 + 0.019 * smooth((v + 0.036) / 0.14)
        detail *= 0.95 + 0.074 * ledges
        mist = 0.36 + 0.43 * smooth((v + 0.036) / 0.14)
    if seed == 12:
        detail *= 0.78
    if seed == 17:
        detail *= 1.14
        air += 0.118
        mist = 0.21 + 0.13 * large
    if seed == 11:
        air += 0.071
        mist = 0.14
    if seed in (14, 15):
        shadow = 0.994
        mist *= 0.35
        air *= 0.84 if seed == 14 else 0.73
        if seed == 15:
            air += 0.059 * smooth((v + 0.16) / 0.071)
    if kind == "west":
        lit = smooth((z / radial + 0.008) / 0.08)
        cliff = smooth((-0.758 - u - 0.007 * seams) / 0.078)
        detail *= 1.0 - lit * (0.21 * cliff + 0.105)
        detail += 0.16 * smooth((load - 0.34) / 0.35) * crown
        air = air * (1.0 - 0.22 * lit) + 0.052 + 0.022 * lit
        air += 0.059 * smooth((-0.834 - u) / 0.104) * lit
        mist *= 0.53 + 0.24 * lit
        air += 0.018 * (1.0 - lit)
    if seed in (2, 3):
        # The distant pass looks into cold shade. The higher, adjacent
        # saddle catches the first light along the same line of sight.
        light = smooth((a + 88.0) / 12.0 + 0.83 * v + 0.06 * large)
        air = air * 0.50 + 0.081 + 0.065 * light
        mist = sat(0.056 + 0.77 * light)
        detail *= 0.87 + 0.095 * ledges
        shadow *= 0.85 - 0.32 * light
        shadow += 0.71 * (1.0 - shadow) * (1.0 - light)
        rime += 0.021 * light
        load += 0.036 * smooth((v - 0.015) / 0.045)
    if seed in (1, 2, 3, 4, 14, 15):
        zbed = np.minimum(-416.0 - 0.021 * x + 0.000042 * y * y, -301.0)
        apron = smooth((zbed + 58.0 + 9.0 * bank + 13.0 * ledges + 11.0 * seams - z) / 72.0)
        broken = smooth((0.63 * drift + 0.35 * ledges + 0.46 * split + 0.5) / 0.7)
        load = np.maximum(load, apron * (0.27 + 0.43 * broken))
        air = sat(air + 0.025 * apron)
    if seed == 10:
        shadow = 0.29 + 0.67 * smooth((a - 40.0) / 9.0 + (-v - 0.215) * 7.2 + 0.18 * drift)
        shadow = sat(shadow - 0.29 * fin + 0.084 * open_ice)
        air += 0.047 + 0.071 * fin
        mist = 0.34 + 0.44 * fin
    if seed in (1, 2, 3, 4, 14, 15):
        # Combine the background with a second, colder layer by multiplying
        # transmittances. Only primary rays use the resulting fields.
        pool = 1.0 - np.exp(-geology.valley_air(x, y, z))
        air = pool + (1.0 - pool) * air
        mist = mist + (0.142 - mist) * pool / np.maximum(air, 1.0e-6)
    obj = grid(
        c,
        name,
        mat,
        x,
        y,
        z,
        load,
        detail,
        sat(air),
        sat(shadow),
        sat(mist),
        rime,
        fabric=fabric,
        ice=ice,
    )
    obj["Terrain budget"] = budget
    return obj


def glacier(c, mat):
    f = Noise(121)
    # Nested valley floor, stretching out beneath both ranges. Most of the
    # grid is allocated to the visible part of the glacial tongue.
    p = np.linspace(-1.0, 1.0, 407)
    x = (p + 0.91 * p**3 + 3.7 * p**7) * 935.0
    # Resolve narrow cracks in the ablation zone. Subdivide only the
    # visible meander, retaining all the existing glacier columns.
    parts = np.where((x[:-1] > -1820.0) & (x[:-1] < -483.0), np.ceil(np.diff(x) / 5.0), 1)
    edges = np.r_[0, np.cumsum(parts)]
    x = np.interp(np.arange(edges[-1] + 1), edges, x)
    p = np.linspace(1.0, -1.0, 336)
    y = (p + 2.5 * p**5) * 735.0
    x, y = np.meshgrid(x, y)
    flow = y + 0.000045 * x**2 + 44 * np.sin(x / 431) + 12.0 * f.fbm(x / 440, y / 222, 3)
    stress = x + 0.00022 * flow**2 + 8 * f.fbm(x / 120, flow / 80, 3)
    surge = f.fbm(stress / 142, flow / 101, 5, 0.44)
    band = np.exp(-(((x + 849 + 0.00052 * flow**2) / 104) ** 2)) * sat(
        0.535 + f(x / 420, flow / 224)
    )
    shear = f.fbm(stress / 14, flow / 55, 4, 0.5, True)
    split = sat((0.24 - shear) * 1.55) * band
    cracks = (
        np.maximum(
            0.0, (0.16 - np.abs(np.sin(flow * 0.0204 + 2.44 * f(x / 390, flow / 320)))) * 6.0
        )
        ** 2
    )
    z = -416.0 - 0.021 * x + 0.000042 * flow**2 + surge * 6.8 - 6.4 * split - 0.82 * cracks
    # Keep the head of the glacier low behind the far saddle.
    # The lateral glacier pushes up against the western portal. Broken
    # compression ridges and exposed blue ice follow both moraine lines.
    pressure = np.exp(-(((x + 655.0) / 345.0) ** 2) - ((y + 352.0) / 237.0) ** 2)
    folds = flow - 0.36 * stress + 28.0 * f(x / 163.0, flow / 61.0)
    streak = f.fbm(stress / 21.0, folds / 54.0, 4, 0.5, True)
    notch = sat((0.08 - streak) * 2.0) * pressure
    z = np.minimum(z, -310.0) + pressure * (158.0 + 11.0 * surge) - 4.0 * notch
    lateral = np.exp(-(((x + 793 + 0.78 * (y + 128.0)) / 114.0) ** 2)) * np.exp(
        -(((y + 96.0) / 207.0) ** 2)
    )
    shoulder = np.exp(-(((x + 1320.0) / 560.0) ** 2) - ((y - 501.0) / 230.0) ** 2)
    icefall = sat((0.3 - shear) * 2.2) * sat(lateral + 0.86 * shoulder)
    z += 15.0 * lateral - 3.0 * icefall + shoulder * (12.0 + 4.0 * surge)
    # The ice stream rolls over an ancient step in the bedrock below the
    # eastern col. Lateral stretching opens irregular transverse cracks.
    creases = f.fbm(flow / 55.0, stress / 21.0, 4, 0.48, True)
    fall = smooth((x - 220.0) / 310.0) * np.exp(-(((y - 320.0) / 380.0) ** 2))
    slots = smooth((0.055 - creases) / 0.29)
    z += fall * (61.0 + 25.0 * surge - 16.0 * slots)
    mottle = f.fbm(x / 32.0, flow / 24.0, 4)
    lit = (
        0.853
        - 0.403 * split
        - 0.126 * notch
        - 0.165 * cracks * sat(0.39 + mottle)
        + 0.049 * surge
        + 0.041 * mottle
    )
    # Gouged crevasses, lateral moraines and small fan-shaped toes.
    margin = f.fbm((stress + 0.18 * flow) / 46.0, flow / 96.0, 4, 0.53)
    fissure = np.exp(-(((stress + 0.36 * flow + 620.0 + 6.0 * margin) / 36.0) ** 2))
    old_ice = smooth((f.fbm(stress / 28.0, (flow - 0.10 * stress) / 76.0, 4, 0.5) - 0.29) / 0.47)
    ridge = sat(pressure + lateral + shoulder)
    z += ridge * (4.0 * margin - 5.0 * old_ice) - 2.0 * fissure
    lit = sat(
        lit
        - 0.161 * icefall
        + fall * (0.102 * surge - 0.415 * slots)
        + 0.032 * streak
        - 0.117 * ridge * old_ice
        - 0.063 * fissure
    )
    # The medial moraine bends across the bow of the ice stream. These
    # are narrow extensional slits, often interrupted by windpacked snow.
    lateral_ice = np.exp(-(((x + 834.0) / 126.0) ** 2) - ((y + 56.0) / 93.0) ** 2)
    crossfade = np.exp(-(((x + 972.0) / 188.0) ** 2) - ((y - 442.0) / 113.0) ** 2)
    shearline = x + 942.0 + 0.262 * y + 3.7 * mottle + 17.0 * np.sin(y / 87.0)
    channels = np.exp(-((np.sin(0.103 * shearline) * 2.74) ** 2)) * sat(
        0.65 + streak + 0.34 * surge
    )
    moraines = np.exp(-(((y + 0.384 * (x + 575.0) + 76.0 + 6.0 * margin) / 9.0) ** 2))
    edge = sat(lateral_ice + crossfade)
    z -= 6.4 * channels * edge
    lateral_edge = np.exp(-(((y + 0.28 * (x + 644.0) + 49.0 + 9.0 * margin) / 8.0) ** 2))
    marginline = np.exp(-(((y + 0.4 * (x + 490.0) + 136.0 + 5.0 * margin) / 14.0) ** 2))
    # Staggered, elongated breaks around the bending lateral ice stream.
    # Limit mottling in the flat basin and open cracks in the shear zone.
    bend = flow + 0.35 * stress + 21.0 * margin
    fractures = f.fbm(bend / 21.0, (stress - 0.22 * flow) / 156.0, 3, 0.46)
    slits = smooth((0.245 - np.abs(fractures)) / 0.214) * sat(0.71 + 0.48 * surge)
    z -= 5.7 * slits * ridge
    # Long, buried seams carry over the step. Confine the stronger
    # ablation to the fractured side so the central firn stays smooth.
    lit = sat(
        0.902
        + 0.63 * (lit - 0.853)
        - 0.37 * channels * edge
        - 0.24 * slits * ridge
        - 0.115 * moraines
        - 0.10
        * (lateral_edge + marginline)
        * sat(0.56 + 0.45 * mottle)
        * np.exp(-(((x + 686.0) / 281.0) ** 2))
    )
    z, lit, ice = geology.valley_ice(f, x, y, z, lit)
    ice = sat(
        ice + 0.67 * notch + 0.61 * fall * slots + 0.34 * channels * edge + 0.46 * icefall * lateral
    )
    # Short lateral combs of deeply exposed ice, where the two flows
    # shear past one another. Follow the curvature of the medial band.
    shear_belt = np.exp(-(((x + 753.0 + 0.31 * y) / 146.0) ** 2)) * np.exp(
        -(((y - 26.0) / 215.0) ** 2)
    )
    comb = stress + 0.66 * flow + 6.1 * f(stress / 84.0, flow / 56.0)
    fissures = smooth((0.29 - np.abs(f(comb / 15.0, flow / 85.0))) / 0.25) * shear_belt
    z -= 7.4 * fissures
    lit = sat(lit - 0.38 * fissures)
    ice = sat(ice + 0.66 * fissures)
    distance = np.hypot(x, y)
    upstream = smooth((-x - 1700.0) / 2300.0)
    air = 0.004 + distance / 10600.0 + 0.075 * upstream
    air = 1.0 - (1.0 - air) * np.exp(-geology.valley_air(x, y, z))
    return grid(
        c,
        "Glacier  ·  arcuate crevasses",
        mat,
        x,
        y,
        z,
        1.55,
        lit,
        sat(air),
        0.998,
        0.031 * upstream,
        ice=ice,
    )


def south(c, mat):
    # Opposite divide. The serrated skyline casts the shadow over the cirque,
    # with a broad notch for sunlight reaching the ascent ridge.
    f = Noise(29)
    profile = np.array(
        [
            (-8650, -620),
            (-8010, -385),
            (-7180, 318),
            (-6610, 671),
            (-6320, 569),
            (-5900, 994),
            (-5300, 1530),
            (-4800, 1690),
            (-3020, 1575),
            (-2500, 1215),
            (-1870, 677),
            (-1680, 576),
            (-1440, 693),
            (-1290, 698),
            (-1170, 580),
            (-1120, 412),
            (-930, 409),
            (-847, 429),
            (-760, 409),
            (-692, 358),
            (-565, 182),
            (-414, 162),
            (-213, 203),
            (-28, 312),
            (111, 455),
            (188, 335),
            (362, 297),
            (443, 245),
            (594, 115),
            (764, 36),
            (1100, -280),
            (1630, -635),
        ]
    )
    u = np.linspace(1630.0, -8650.0, 522)[None, :]
    t = np.linspace(-0.51, 1.0, 46)[:, None]
    h = np.interp(u, *profile.T)
    z = h - np.abs(t) * (h + 580.0)
    y = u + 105.0 * t * f(u / 216.0, z / 432.0)
    x = 2270.0 - 367.0 * t + 54.0 * f.fbm(y / 340, z / 710, 4)
    z += 27.0 * f.fbm(y / 164.0, x / 205.0, 4)
    grid(c, "14   Far side of the pass", mat, x, y, z, 0.02, 0.85, 0.28)


def snow_spur(c, mat):
    # Sunward mantle over the local icefall. A rolling top and eroded
    # head scarp, with slightly diverging wind channels in the snow.
    f = Noise(17)
    a = np.linspace(111.0, 24.0, 280)[None, :]
    u = np.radians(a)
    r = np.r_[
        np.linspace(2.0, 44.0, 80, endpoint=False),
        np.linspace(44.0, 148.0, 27, endpoint=False),
        np.linspace(148.0, 389.0, 17),
    ][:, None]
    v = r - 44.0
    ztop = np.interp(
        a,
        [24.0, 32.0, 41.0, 48.0, 52.0, 56.0, 62.0, 67.0, 70.0, 75.0, 79.0, 84.0, 90.0, 111.0],
        [
            -95.0,
            -27.0,
            -16.0,
            -17.0,
            -16.8,
            -17.4,
            -18.4,
            -19.5,
            -20.0,
            -23.0,
            -28.0,
            -39.0,
            -53.0,
            -150.0,
        ],
    )
    field = f.fbm(0.162 * a, 0.041 * r, 4)
    warp = 0.154 * a + 0.095 * r + 0.12 * field + 0.105 * f.fbm(0.052 * a, 0.13 * r, 3)
    crest = np.abs(np.sin(2.6 * warp + f(warp, r / 25.0))) ** 1.35
    z = (
        ztop
        - 1.24 * np.maximum(v, 0.0)
        + 0.08 * np.minimum(0.0, v)
        + 0.39 * field
        - 0.317 * crest
        + 0.108 * f.fbm(0.88 * a, 0.08 * r, 4)
    )
    z -= 2.04 * smooth((a - 41.0) / 9.0) - 0.75 * np.exp(-(((a - 69.0) / 7.0) ** 2))
    z += 0.092 * f.fbm(0.83 * a, 0.92 * r, 4)
    z -= 0.025 * (r - 30.0) * np.sin(0.12 * a) + 1.33 + 0.31 * f.fbm(0.43 * a, 0.25 * r, 4)
    z -= 0.163 * np.maximum(0.0, v - 40.0)
    # The tongue rolls off a rounded crest. Shallow convex snow distributes
    # the fall over the last seven metres, above deeper wind incisions.
    z -= 2.41 * np.exp(-(((a - 43.0) / 7.0) ** 2)) + 0.34 * field
    z -= 0.67 * np.exp(-(((a - 55.0) / 7.0) ** 2))
    z -= 0.389 * np.maximum(0.0, 4.0 - np.abs(v))
    z += 0.34 * np.sin(0.34 * a + 0.152 * r) * smooth((a - 44.0) / 11.0)
    z -= 0.38 * smooth((a - 40.0) / 6.0)
    z -= 2.76 * np.exp(-(((a - 44.2) / 6.8) ** 2))
    z += 2.354 * smooth((a - 52.0) / 14.0) + 0.123 * f.fbm(0.42 * a, 0.22 * r, 4)
    z += 0.048 * f.fbm(1.2 * a, 0.82 * r, 4)
    grid(
        c,
        "15   Leeward snow tongue",
        mat,
        r * np.sin(u),
        r * np.cos(u),
        z,
        1.68,
        0.765 + 0.081 * field + 0.053 * crest,
        0.008,
    )


def build(ctx):
    c = coll("04  /  High country")
    mat = mountain_shader()

    def massif(name, seed, f, pts, d, nx, ny, **kw):
        return range_mesh(c, mat, name, seed, survey(f, pts, d), d, nx, ny, **kw)

    # Left-to-right skyline sweeps, from the western pass to the icefalls.
    massif(
        "01   Western portal",
        1,
        210,
        [
            (-600, 490),
            (-180, 0),
            (-61, -81),
            (21, 24),
            (66, 56),
            (108, 36),
            (152, -6),
            (200, -30),
            (235, -6),
            (271, 27),
            (290, 49),
            (338, 83),
            (361, 116),
            (408, 149),
            (448, 199),
            (532, 263),
            (550, 294),
            (600, 332),
            (649, 389),
            (745, 443),
            (854, 575),
            (902, 701),
        ],
        1190,
        392,
        162,
        inset=0.54,
        rough=0.685,
        snow=-0.129,
    )
    massif(
        "02   Head of the glacier",
        2,
        181,
        [
            (185, 400),
            (324, 303),
            (365, 281),
            (383, 294),
            (407, 267),
            (446, 285),
            (467, 273),
            (497, 260),
            (523, 281),
            (545, 277),
            (565, 261),
            (585, 253),
            (611, 265),
            (644, 253),
            (654, 256),
            (682, 232),
            (730, 238),
            (750, 214),
            (786, 199),
            (814, 172),
            (852, 173),
            (874, 159),
            (914, 175),
            (942, 159),
            (974, 173),
            (1021, 210),
            (1128, 316),
        ],
        4560,
        417,
        84,
        inset=0.57,
        rough=0.65,
        snow=-0.1,
        foot=-510,
    )
    massif(
        "03   High col",
        3,
        1351,
        [
            (150, 712),
            (248, 545),
            (321, 482),
            (419, 458),
            (490, 441),
            (526, 394),
            (560, 384),
            (579, 388),
            (616, 405),
            (683, 390),
            (760, 435),
            (831, 664),
        ],
        3180,
        259,
        86,
        rough=0.76,
        inset=0.59,
        snow=-0.053,
    )
    massif(
        "04   Great west face",
        4,
        WEST_TICK,
        WEST_CREST,
        WEST_RADIUS,
        815,
        277,
        rough=0.96,
        inset=0.523,
        snow=-0.15,
        kind="west",
        folds=[
            (-47, 0.094, 3.1, 0.217, 0.036, -23),
            (-33, 0.09, 3.6, 0.14, 0.027, 5),
            (-54, 0.1, 2, 0.17, 0.033, -39),
        ],
    )
    massif(
        "05   North ridge teeth",
        5,
        1121,
        [
            (391, 725),
            (435, 620),
            (467, 585),
            (510, 533),
            (529, 528),
            (555, 507),
            (569, 514),
            (584, 505),
            (608, 512),
            (621, 517),
            (632, 539),
            (648, 527),
            (658, 532),
            (681, 593),
            (717, 643),
            (760, 813),
        ],
        495,
        229,
        128,
        inset=0.352,
        rough=0.74,
        snow=-0.098,
        kind="spires",
    )
    massif(
        "06   Hanging cirque",
        6,
        1121,
        [
            (506, 756),
            (661, 585),
            (708, 571),
            (770, 588),
            (802, 551),
            (829, 558),
            (837, 550),
            (876, 572),
            (950, 573),
            (968, 558),
            (984, 523),
            (1009, 496),
            (1030, 500),
            (1048, 506),
            (1072, 496),
            (1092, 505),
            (1112, 541),
            (1177, 576),
            (1280, 780),
        ],
        2440,
        353,
        92,
        rough=0.73,
        snow=0.025,
    )
    massif(
        "07   North buttresses",
        7,
        1121,
        [
            (510, 865),
            (596, 655),
            (641, 609),
            (686, 575),
            (723, 576),
            (776, 590),
            (808, 596),
            (831, 609),
            (845, 569),
            (864, 556),
            (893, 565),
            (923, 586),
            (944, 614),
            (971, 606),
            (993, 574),
            (1003, 575),
            (1056, 594),
            (1069, 566),
            (1086, 544),
            (1108, 552),
            (1119, 599),
            (1188, 722),
            (1226, 994),
        ],
        605,
        435,
        187,
        inset=0.39,
        rough=0.72,
        snow=-0.067,
        kind="spires",
        folds=[(8, 0.03, 1.9, 0.157, 0.059, 9), (16, 0.03, 2.3, 0.157, 0.065, -15)],
    )
    massif(
        "08   Eastern pyramid",
        8,
        1121,
        [
            (910, 811),
            (996, 699),
            (1070, 574),
            (1106, 517),
            (1124, 486),
            (1161, 466),
            (1179, 447),
            (1200, 448),
            (1207, 423),
            (1253, 390),
            (1272, 361),
            (1309, 323),
            (1332, 317),
            (1340, 303),
            (1354, 299),
            (1383, 306),
            (1401, 322),
            (1418, 329),
            (1449, 363),
            (1470, 375),
            (1491, 400),
            (1520, 451),
            (1540, 453),
            (1558, 440),
            (1587, 436),
            (1614, 444),
            (1651, 467),
            (1697, 495),
            (1784, 563),
            (1823, 559),
            (1858, 588),
            (1920, 595),
            (2090, 665),
            (2235, 893),
        ],
        1770,
        629,
        245,
        kind="east",
        inset=0.49,
        rough=0.93,
        snow=-0.084,
        folds=[(37, 0.15, 4.1, 0.193, 0.074, -13), (51, 0.05, 2.87, 0.22, 0.081, 14)],
    )
    massif(
        "09   Needles above the icefall",
        9,
        1121,
        [
            (936, 1030),
            (996, 870),
            (1068, 700),
            (1106, 636),
            (1136, 609),
            (1148, 527),
            (1156, 512),
            (1165, 525),
            (1201, 549),
            (1211, 581),
            (1231, 568),
            (1258, 565),
            (1285, 622),
            (1305, 743),
            (1343, 824),
            (1380, 951),
            (1472, 1176),
        ],
        635,
        275,
        162,
        inset=0.382,
        snow=-0.125,
        rough=0.72,
        kind="spires",
    )
    massif(
        "09b   Eroded lower spur",
        19,
        901,
        [
            (1174, 943),
            (1245, 595),
            (1296, 456),
            (1325, 429),
            (1355, 438),
            (1393, 491),
            (1438, 344),
            (1469, 289),
            (1492, 333),
            (1510, 386),
            (1520, 438),
            (1526, 513),
            (1529, 549),
            (1547, 630),
            (1557, 728),
            (1560, 847),
        ],
        539,
        205,
        103,
        inset=0.429,
        rough=0.82,
        snow=0.087,
        foot=-416.0,
        kind="talus",
    )
    massif(
        "10   Fluted ice apron",
        10,
        901,
        [
            (1210, 774),
            (1318, 574),
            (1409, 449),
            (1451, 423),
            (1473, 403),
            (1520, 413),
            (1573, 459),
            (1647, 513),
            (1702, 482),
            (1728, 498),
            (1761, 542),
            (1840, 529),
            (1912, 560),
            (2009, 761),
        ],
        499,
        421,
        128,
        inset=0.65,
        rough=0.48,
        snow=0.201,
        kind="flutes",
    )
    massif(
        "11   Shoulder of the spur",
        11,
        901,
        [
            (1333, 970),
            (1437, 744),
            (1481, 750),
            (1530, 759),
            (1594, 787),
            (1668, 790),
            (1712, 824),
            (1745, 835),
            (1786, 774),
            (1816, 743),
            (1861, 731),
            (1876, 720),
            (1904, 750),
            (1938, 821),
            (1973, 863),
            (2060, 924),
            (2322, 1200),
        ],
        198,
        368,
        141,
        inset=0.51,
        rough=0.42,
        snow=0.08,
        foot=-224.0,
        kind="spur",
    )
    massif(
        "12   East gendarme",
        12,
        820,
        [
            (1224, 587),
            (1391, 195),
            (1463, 177),
            (1525, 230),
            (1580, 254),
            (1663, 305),
            (1758, 374),
            (1844, 410),
            (1875, 447),
            (1884, 491),
            (1854, 565),
            (1822, 603),
            (1875, 704),
            (1943, 855),
            (2286, 1071),
        ],
        146,
        326,
        118,
        inset=0.42,
        rough=0.59,
        snow=0.09,
        foot=-186.0,
    )
    massif(
        "12b   Far ice-stream divide",
        14,
        181,
        [
            (257, 440),
            (346, 348),
            (403, 312),
            (451, 292),
            (472, 302),
            (491, 284),
            (531, 307),
            (554, 313),
            (602, 334),
            (621, 347),
            (668, 333),
            (695, 322),
            (773, 309),
            (802, 335),
            (817, 350),
            (868, 359),
            (938, 486),
        ],
        3040,
        236,
        52,
        inset=0.76,
        rough=0.64,
        snow=-0.028,
    )
    massif(
        "12c   Western moraine",
        15,
        181,
        [
            (640, 445),
            (710, 399),
            (747, 337),
            (777, 311),
            (802, 297),
            (855, 295),
            (899, 338),
            (932, 359),
            (992, 401),
            (1048, 409),
            (1100, 485),
        ],
        2440,
        196,
        56,
        inset=0.7,
        rough=0.53,
        snow=-0.098,
    )
    massif(
        "12d   East spires",
        17,
        835,
        [
            (1494, 550),
            (1548, 377),
            (1601, 284),
            (1640, 221),
            (1674, 223),
            (1692, 174),
            (1712, 148),
            (1706, 139),
            (1722, 90),
            (1746, 89),
            (1770, 65),
            (1796, 72),
            (1817, 45),
            (1852, 14),
            (1868, -14),
            (1895, -53),
            (1914, -89),
            (1932, -71),
            (1962, 7),
            (1991, 39),
            (2016, 112),
            (2036, 185),
            (2140, 375),
            (2188, 587),
        ],
        647,
        224,
        124,
        inset=0.49,
        rough=0.81,
        snow=-0.15,
    )
    # Back of the basin is modelled too, including the saddle behind the climber.
    az = np.linspace(51.0, 242.0, 212)
    f = Noise(21)
    h = 66.0 + 121.0 * np.sin(np.radians(az * 4.2 - 16)) + 109.0 * f.fbm(az / 11.0, az / 19.0, 5)
    h[:23] -= 310.0 * smooth(np.linspace(1.0, 0.0, 23))
    h[-21:] -= 209.0 * smooth(np.linspace(0.0, 1.0, 21))
    range_mesh(
        c, mat, "13   Southern divide", 21, list(zip(az, h)), 1590, 358, 63, inset=0.54, snow=-0.05
    )
    glacier(c, mat)
    south(c, mat)
    snow_spur(c, mat)
    return c
