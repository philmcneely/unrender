"""Climber. Contact-defined gait, analytic limb IK, native keyed deform rig."""

import math
from math import atan2, cos, pi, sin, sqrt

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import balance
from .common import attach, coll, link, material, mesh

V = Vector
Z = V((0, 0, 1))
X = V((1, 0, 0))
Y = V((0, 1, 0))
S = 1.34
T = 0.488
C = 0.482
U = 0.375
A = 0.340
# Contact frames, in solved world coordinates. Positions are directly under ankle.
LANDINGS = [
    ("R", -130, 1.53, -4.31),
    ("L", -35, 1.045, -3.94),
    ("R", 36, 1.207, -3.49),
    ("L", 102, 0.695, -3.31),
    ("R", 167, 0.751, -2.93),
    ("L", 214, 0.300, -2.72),
    ("R", 269, 0.529, -2.24),
    ("L", 320, 0.087, -1.945),
    ("R", 397, 0.329, -1.441),
    ("L", 465, -0.086, -0.958),
    ("R", 547, -0.052, -0.580),
    ("L", 624, -0.482, -0.161),
    ("R", 706, -0.221, 0.412),
    ("L", 779, -0.572, 0.914),
    ("R", 854, -0.153, 1.602),
    ("L", 925, -0.502, 2.302),
    ("R", 991, -0.311, 2.921),
    ("L", 1056, -0.598, 3.515),
    ("R", 1117, -0.346, 4.108),
    ("L", 1206, -0.832, 4.923),
    ("R", 1283, -0.689, 5.484),
    ("L", 1354, -1.095, 5.893),
    ("R", 1425, -0.932, 6.367),
    ("L", 1495, -1.418, 7.103),
    ("R", 1571, -1.251, 7.767),
    ("L", 1648, -1.679, 8.254),
    ("R", 1727, -1.51, 8.86),
    ("L", 1804, -1.95, 9.53),
    ("R", 1873, -1.761, 10.05),
]


def ease(a):
    a = max(0, min(1, a))
    return a * a * (3 - 2 * a)


def tracks(ctx):
    ctx.steps = []
    if hasattr(ctx, "teeth"):
        ctx.teeth = [(x * S, y * S) for x, y in ctx.teeth]
    foot = {"R": [], "L": []}
    for i, (side, f, x, y) in enumerate(LANDINGS):
        h = 1 if side == "R" else -1
        xa, ya = LANDINGS[max(0, i - 1)][2:]
        xb, yb = LANDINGS[min(i + 1, len(LANDINGS) - 1)][2:]
        yaw = max(-0.36, min(0.59, -atan2(xb - xa, yb - ya) * 0.72)) - 0.122 * h
        if f in (547, 703):
            yaw = -0.042
        if f in (624, 779):
            yaw = 0.185
        rz = Quaternion(Z, yaw)
        probes = []
        for u in [-0.049, 0.049]:
            for v in [-0.09, -0.025, 0.05, 0.125, 0.186]:
                d = rz @ V((u * S, v * S, 0))
                probes.append((u * S, v * S, ctx.ground(x + d.x, y + d.y)))
        p = np.array(probes)
        a, b, _c = np.linalg.lstsq(
            np.column_stack((p[:, :2], np.ones(len(p)))), p[:, 2], rcond=None
        )[0]
        pitch = max(-0.22, min(0.43, math.atan(b)))
        bank = max(-0.20, min(0.20, -math.atan(a)))
        q = rz @ Quaternion(X, pitch) @ Quaternion(Y, bank)
        z = float(np.quantile([t - (q @ V((u, v, 0))).z for u, v, t in probes], 0.68)) - 0.020
        if f == 465:
            z += 0.006
        if 1 <= f <= 1800:
            ctx.steps.append((side, f, (x, y, z), yaw))
        foot[side].append((f, V((x, y, z)), q, LANDINGS[max(0, i - 1)][1] + 15))
    for side, o in ctx.boots.items():
        o.scale = (S,) * 3
    return foot


def plant(events, f, h):
    a = events[0][1]
    qa = events[0][2]
    for finish, b, qb, start in events[1:]:
        if f <= start:
            break
        if f < finish:
            u = (f - start) / (finish - start)
            p = a.lerp(b, ease(u))
            flight = sin(u * pi)
            # Unweight before lifting. The lateral sweep and toe rotation
            # have zero speed at both locks. Retain the incoming stroke
            # measured over the last four frames for the snow impulse.
            p.x += h * flight**2 * 0.075
            lift = (1.0 - (1.0 - u) ** 4) * (1.0 - 0.62 * max(0.0, 1.0 - (finish - f) / 4.0) ** 2)
            p.z += lift * (flight * (0.143 + 0.285 * max(0, b.z - a.z)) + 0.040 * sin(2 * pi * u))
            q = qa.slerp(qb, ease(u)) @ Quaternion(
                X, -0.246 * flight**2 - 0.146 * flight * sin(2 * pi * u)
            )
            return p, q
        a, qa = b, qb
    return a, qa


def clearance(ctx, events, h):
    """Smooth swing-height envelope above steps between load-bearing poses."""
    heights = np.zeros(1801)
    for finish, _, _, start in events[1:]:
        if finish <= 0 or start > 1800:
            continue
        samples = np.arange(max(1, start + 1), min(1801, finish))
        if not len(samples):
            continue
        w = np.minimum(1, np.maximum(0, np.minimum(samples - start, finish - samples) / 9))
        w = w * w * (3 - 2 * w)
        target = np.zeros(len(samples))
        for j, f in enumerate(samples):
            p, q = plant(events, int(f), h)
            for u in (-0.055, 0.0, 0.055):
                for v in (-0.097, 0.052, 0.194):
                    c = p + q @ V((S * u, S * v, 0.014))
                    target[j] = max(target[j], ctx.ground(c.x, c.y) - c.z + 0.014)
        # A broad elevation increase precedes an obstruction and tapers off
        # after it, so that the knees never snap on a single sharp feature.
        a = np.arange(len(samples))
        bump = np.exp(-(((a[:, None] - a[None, :]) / 11.0) ** 2))
        env = np.max(bump * target[None, :], axis=1)
        # Remove corners where different probes exchange priority.
        env = balance.smooth(env, 2.0) * 1.035
        heights[samples] = np.minimum(0.265, w * env)
    return heights


def bend(base, tip, pole, a, b, leg):
    d = tip - base
    l = max(0.035, d.length)
    d.normalize()
    # Circle of intersection of the two segment reach spheres.
    pole = (pole - d * d.dot(pole)).normalized()
    x = d.cross(pole) if leg else pole.cross(d)
    length = max(abs(a - b) + 0.002, min(l, a + b - 0.003))
    u = (a * a + length * length - b * b) / (2 * length)
    m = base + d * (u * l / length) + pole * sqrt(max(0, a * a - u * u))

    def orient(o, e, r):
        z = (o - e).normalized()
        return o, Matrix((x, z.cross(x), z)).transposed().to_quaternion(), (o - e).length / r

    return orient(base, m, a), orient(m, tip, b)


def pose(f, feet, drive):
    i = f - 1
    hips = V(drive["hips"][i])
    rq = drive["rotations"][i]
    torso = drive["shells"][i]
    x = V(drive["right"][i])
    y = V(drive["front"][i])
    wrist = V(drive["wrist"][i])
    down = drive["down"][i]
    neck = hips + torso @ V((0, 0.015, 0.654)) - V(drive["tuck"][i])
    hq = drive["heads"][i]
    poses = {"Pelvis": (hips, rq, 1.0), "Shell": (hips, torso, 1.0), "Head": (neck, hq, 1.0)}
    for side, h in [("L", -1), ("R", 1)]:
        sole, q = feet[side]
        ankle = sole + q @ (Z * (0.115 * S))
        hip = hips + rq @ (X * (h * 0.113))
        # Keep the knee following the toe while the stance leg takes load.
        pole = y * 0.59 + (q @ Y) * 0.41 + x * (h * 0.17)
        poses["Thigh." + side], poses["Shin." + side] = bend(hip, ankle, pole, T, C, True)
        poses["Ankle." + side] = (ankle, q, 1.0)
        if h > 0:
            start = V(drive["shoulder"][i])
            end = wrist
            pole = V(drive["elbow"][i])
        else:
            start = hips + torso @ V((-0.231, 0, 0.586))
            traverse = ease((f - 1080) / 123)
            swing = (
                0.132
                + drive["swing"][i] * (1.0 - 0.30 * traverse)
                - 0.215 * down**4
                - 0.191 * traverse
            )
            end = (
                start
                - x * (0.248 + 0.034 * cos(0.036 * f) + 0.042 * drive["load"][i])
                + y * swing
                - Z * (0.464 - 0.054 * sin(f * 0.037))
            )
            pole = -x * 0.86 - y * 0.84 - Z * 0.36
            poses["Glove.L"] = (
                end,
                rq @ Quaternion(X, 0.645 - 0.57 * traverse) @ Quaternion(Z, 0.18),
                1.0,
            )
        poses["Bicep." + side], poses["Forearm." + side] = bend(start, end, pole, U, A, False)
        if h > 0:
            # The hand pronates with the adze as the route turns to the east.
            turn = (
                0.34 * ease((602 - f) / 86)
                + 0.18 * ease((105 - f) / 64)
                + 0.18 * ease((17 - abs(f - 816)) / 12)
            )
            for n, k in [("Bicep.R", 0.54), ("Forearm.R", 1)]:
                pt, rot, scale = poses[n]
                poses[n] = pt, rot @ Quaternion(Z, k * turn), scale
    return poses


def motion(ctx):
    foot = tracks(ctx)
    height = {s: clearance(ctx, foot[s], 1 if s == "R" else -1) for s in foot}
    frames = []
    for f in range(1, 1801):
        feet = {}
        for side, h in [("L", -1), ("R", 1)]:
            pt, q = plant(foot[side], f, h)
            feet[side] = (pt + Z * height[side][f], q)
        frames.append(feet)
    drive = balance.plan(ctx, foot, frames, 0.115 * S, T + C)
    drive["tuck"] = np.zeros((len(frames), 3))

    def solve(final=False):
        balance.torso_motion(drive)
        drive["elbow"] = balance.elbow_path(drive, U, A)
        if final:
            balance.brace_right_arm(drive)
        return [pose(f, feet, drive) for f, feet in enumerate(frames, 1)]

    balance.refine(drive, solve())
    return frames, solve(final=True), drive


def create_rig(col):
    rig = link(col, "Alpinist  /  articulated body", bpy.data.armatures.new("Climber skeleton"))
    rig.data.display_type = "OCTAHEDRAL"
    rig.show_in_front = False
    definitions = {
        "Pelvis": (V((0, 0, 0)), 0.125, None),
        "Shell": (V((0, 0, 0)), 0.654, "Pelvis"),
        "Head": (Z * 0.654, 0.214, "Shell"),
    }
    for s, h in [("L", -1), ("R", 1)]:
        shoulder = V((h * 0.231, 0, 0.586))
        hip = X * (0.113 * h)
        definitions.update(
            {
                "Bicep." + s: (shoulder, -U, "Shell"),
                "Forearm." + s: (shoulder - U * Z, -A, "Bicep." + s),
                "Thigh." + s: (hip, -T, "Pelvis"),
                "Shin." + s: (hip - T * Z, -C, "Thigh." + s),
                "Ankle." + s: (hip - (T + C) * Z, 0.16, "Shin." + s),
            }
        )
        if s == "L":
            definitions["Glove.L"] = (shoulder - (U + A) * Z, -0.165, "Forearm.L")
    prev = bpy.context.view_layer.objects.active
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for n, (base, length, parent) in definitions.items():
        b = rig.data.edit_bones.new(n)
        b.head = base
        b.tail = base + (Y if n.startswith("Ankle") else Z) * length
        if parent:
            b.parent = rig.data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.objects.active = prev
    for b in rig.data.bones:
        b.inherit_scale = "NONE"
    return rig, definitions


def animate(ctx, rig, defs):
    take, poses, _ = motion(ctx)
    # Record the complete 60 Hz take. Bulk-write Blender 5 action slots to
    # preserve both ends of each IK solve on every frame, even on fast lifts.
    data = {}

    def record(target, f, loc, rot, scale=None):
        if target not in data:
            target.rotation_mode = "QUATERNION"
            data[target] = np.empty((1800, 10 if scale is not None else 7), np.float32)
        data[target][f - 1, :3] = loc
        data[target][f - 1, 3:7] = rot
        if scale is not None:
            data[target][f - 1, 7:] = scale

    prev = {}
    for f, (feet, targets) in enumerate(zip(take, poses), 1):
        for s, (pt, q) in feet.items():
            record(ctx.boots[s], f, pt, q)
        matrices = {}
        for n, (base, length, parent) in defs.items():
            p, q, k = targets[n]
            b = rig.data.bones[n]
            world = (
                Matrix.LocRotScale(p, q, V((1, 1, k))) @ Matrix.Translation(-base) @ b.matrix_local
            )
            matrices[n] = world
            kw = (
                {"parent_matrix": matrices[parent], "parent_matrix_local": b.parent.matrix_local}
                if parent
                else {}
            )
            loc, rot, scale = b.convert_local_to_pose(
                world, b.matrix_local, invert=True, **kw
            ).decompose()
            if n in prev and rot.dot(prev[n]) < 0:
                rot.negate()
            prev[n] = rot.copy()
            pb = rig.pose.bones[n]
            record(
                pb,
                f,
                loc,
                rot,
                scale if n.startswith(("Thigh", "Shin", "Bicep", "Forearm")) else None,
            )
    objects = [rig, *ctx.boots.values()]
    for ob in objects:
        ob.animation_data_create()
        ob.animation_data.action = bpy.data.actions.new("Ascent  /  " + ob.name)
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    frames = np.arange(1, 1801, dtype=np.float32)
    for target, values in data.items():
        ob = target.id_data
        action = ob.animation_data.action
        for field, lo, hi in [("location", 0, 3), ("rotation_quaternion", 3, 7), ("scale", 7, 10)]:
            if lo >= values.shape[1]:
                break
            path = target.path_from_id(field)
            for i in range(lo, hi):
                y = values[:, i]
                count = 1 if np.ptp(y) < 0.000002 else len(y)
                fc = action.fcurve_ensure_for_datablock(
                    ob, path, index=i - lo, group_name=target.name
                )
                fc.keyframe_points.add(count)
                fc.keyframe_points.foreach_set(
                    "co", np.column_stack((frames[:count], y[:count])).ravel()
                )
                fc.keyframe_points.foreach_set("interpolation", np.full(count, linear, np.int32))
                fc.update()


def cloth(name, color):
    mat = material(name, color, 0.873)
    nodes = mat.node_tree.nodes
    join = mat.node_tree.links.new
    bs = nodes.get("Principled BSDF")
    bs.inputs["Sheen Weight"].default_value = 0.052
    bs.inputs["Sheen Roughness"].default_value = 0.765
    bs.inputs["Specular IOR Level"].default_value = 0.123
    if bs.inputs.get("Diffuse Roughness"):
        bs.inputs["Diffuse Roughness"].default_value = 0.35
    uv = nodes.new("ShaderNodeAttribute")
    uv.attribute_name = "cut_pattern"
    uv.location = (-980, 50)
    tex = nodes.new("ShaderNodeTexNoise")
    tex.location = (-630, -130)
    join(uv.outputs["Vector"], tex.inputs["Vector"])
    tex.inputs["Scale"].default_value = 554
    tex.inputs["Detail"].default_value = 2.1
    bump = nodes.new("ShaderNodeBump")
    bump.location = (-340, -40)
    bump.inputs["Strength"].default_value = 0.255
    bump.inputs["Distance"].default_value = 0.00031
    join(tex.outputs["Fac"], bump.inputs["Height"])
    join(bump.outputs[0], bs.inputs["Normal"])
    cloth = nodes.new("ShaderNodeTexNoise")
    cloth.location = (-640, 260)
    cloth.inputs["Scale"].default_value = 29
    cloth.inputs["Detail"].default_value = 3.4
    cloth.inputs["Roughness"].default_value = 0.642
    join(uv.outputs["Vector"], cloth.inputs["Vector"])
    dye = nodes.new("ShaderNodeValToRGB")
    dye.location = (-345, 310)
    for e, mul, a in zip(dye.color_ramp.elements, (0.780, 1.192), (0.24, 0.76)):
        e.position = a
        e.color = (*[v * mul for v in color], 1.0)
    join(cloth.outputs["Fac"], dye.inputs[0])
    join(dye.outputs["Color"], bs.inputs["Base Color"])
    return mat


def tailor(col, rig, defs):
    saffron = cloth("Hardshell  /  marigold", (0.457, 0.224, 0.133))
    ruby = cloth("Hardshell  /  brick red", (0.328, 0.084, 0.081))
    thread = cloth("Hardshell  /  double seam", (0.207, 0.042, 0.041))
    black = cloth("Cordura  /  ink", (0.014, 0.017, 0.021))
    coal = cloth("Stretch trouser  /  basalt", (0.032, 0.036, 0.044))
    slate = cloth("Gaiter  /  blue-black", (0.033, 0.059, 0.071))
    strap = cloth("Nylon webbing", (0.011, 0.010, 0.012))
    leather = cloth("Glove  /  chestnut", (0.136, 0.056, 0.026))
    lens = material("Glacier goggles  /  mirrored blue", (0.016, 0.117, 0.193), 0.158, 0.88)
    steel = material("Hardware  /  gunmetal", (0.125, 0.152, 0.161), 0.27, 0.79)
    piping = cloth("Binding  /  turmeric", (0.276, 0.122, 0.052))
    wax = cloth("Stitch  /  waxed thread", (0.280, 0.092, 0.058))

    def drape_weight(bone, joint, z):
        # A loose sleeve bridges the crook over a larger area than the liner.
        # Keep identical armature weights on the folded edge and its thread.
        half = 0.151 if bone.startswith("Bicep.") else 0.083
        return ease((joint - z + half) / (2 * half))

    def skin(o, name, other=None, weight=None):
        coords = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", coords)
        pattern = o.data.attributes.new("cut_pattern", "FLOAT_VECTOR", "POINT")
        pattern.data.foreach_set("vector", coords)
        g = o.vertex_groups.new(name=name)
        if other:
            group = o.vertex_groups.new(name=other)
            for j, ids, w in weight:
                if w < 1:
                    g.add(ids, 1.0 - w, "REPLACE")
                if w > 0:
                    group.add(ids, w, "REPLACE")
        else:
            g.add(list(range(len(o.data.vertices))), 1, "REPLACE")
        mod = o.modifiers.new("Deform  /  climbing rig", "ARMATURE")
        mod.object = rig
        mod.use_deform_preserve_volume = True
        attach(o, rig)
        return o

    def braid(label, bone, path, rad, mat, other=None, joint=None):
        points = [V(p) for p in path]
        n = 8
        vs = []
        fs = []
        weights = []
        basis = None
        for j, p in enumerate(points):
            axis = (points[min(j + 1, len(points) - 1)] - points[max(0, j - 1)]).normalized()
            if basis is None:
                basis = axis.orthogonal().normalized()
            basis = (basis - axis * axis.dot(basis)).normalized()
            cross = axis.cross(basis)
            if other:
                weights.append((j, list(range(j * n, (j + 1) * n)), drape_weight(bone, joint, p.z)))
            for i in range(n):
                a = 2 * pi * i / n
                vs.append(defs[bone][0] + p + rad * (basis * cos(a) + cross * sin(a)))
                if j:
                    k = (j - 1) * n + i
                    b = (j - 1) * n + (i + 1) % n
                    fs.append((k, b, b + n, k + n))
        fs.extend([tuple(reversed(range(n))), tuple(range(len(vs) - n, len(vs)))])
        return skin(mesh(col, label, vs, fs, mat), bone, other, weights)

    def tube(
        label,
        bone,
        profile,
        mat,
        detail=0,
        shade=None,
        extra=(),
        other=None,
        joint=None,
        n=48,
        samples=0,
        offset=(0, 0, 0),
        twist=None,
    ):
        base = defs[bone][0] + V(offset)
        vs = []
        fs = []
        slots = []
        weights = []
        data = np.array(profile)
        zs = np.unique(np.concatenate([data[:, 0], np.linspace(data[0, 0], data[-1, 0], samples)]))
        for j, z in enumerate(zs):
            rx, ry = [np.interp(z, data[:, 0], data[:, k]) for k in (1, 2)]
            t = (z - data[0, 0]) / (data[-1, 0] - data[0, 0])
            if other:
                weights.append((j, list(range(j * n, (j + 1) * n)), drape_weight(bone, joint, z)))
            for i in range(n):
                u0 = 2 * pi * i / n
                a = twist(t, u0) if twist else u0
                fold = 0.0
                if detail:
                    u = z + 0.022 * cos(3 * a + 15 * z) + 0.008 * sin(a * 4 - 10 * z)
                    fold = detail * (
                        0.0035 * sin(u * 86 + sin(a * 3))
                        + 0.0028 * sin(u * 124 + 2.3 * sin(a * 2))
                        + 0.0024 * cos(6 * a + 20 * z)
                        + 0.0015 * sin(11 * a + 9 * z)
                        + 0.0013 * cos(215 * u + 4 * a)
                    )
                    if twist:
                        # Cuff gathers end at the dart. Two softer diagonal
                        # folds fade across the forearm instead of circling it.
                        theta = a if bone.endswith(".R") else pi - a + 0.28
                        px = z + 0.585 + 0.031 * sin(theta + 0.24) + 0.008 * sin(3 * theta)
                        py = z + 0.539 - 0.052 * cos(theta - 0.36)
                        pz = z + 0.398 + 0.046 * sin(theta + 0.95)
                        fold += math.exp(3.1 * (cos(theta - 0.14) - 1)) * (
                            0.0148 * math.exp(-((px / 0.0105) ** 2))
                            - 0.0064 * math.exp(-(((px - 0.015) / 0.011) ** 2))
                        )
                        # A small tuck rolls over the radial side of the wrist.
                        tuck = z + 0.591 - 0.022 * sin(theta + 0.59)
                        fold += math.exp(5.2 * (cos(theta + 0.58) - 1)) * (
                            0.0121 * math.exp(-((tuck / 0.015) ** 2))
                            - 0.0042 * math.exp(-(((tuck - 0.024) / 0.014) ** 2))
                        )
                        fold += math.exp(1.9 * (cos(theta - 1.64) - 1)) * (
                            0.0063 * math.exp(-((py / 0.022) ** 2))
                            - 0.0043 * math.exp(-(((py + 0.027) / 0.015) ** 2))
                        )
                        fold += math.exp(2.2 * (cos(theta - 1.42) - 1)) * (
                            0.0069 * math.exp(-((pz / 0.028) ** 2))
                            - 0.0052 * math.exp(-(((pz - 0.031) / 0.015) ** 2))
                        )
                        fold += (
                            0.0033
                            * sin(4 * theta + z * 9)
                            * math.exp(-(((z + 0.545) / 0.121) ** 2))
                        )
                    fold *= min(1, t * 30, (1 - t) * 26)
                cut = z
                if label == "Expedition parka":
                    # Cut a continuous yoke line across the chest and shoulders.
                    cut += 0.025 * cos(2 * a) * math.exp(-(((z - 0.49) / 0.111) ** 2))
                vs.append(base + V(((rx + fold) * cos(a), (ry + fold) * sin(a), cut)))
                if j:
                    k = (j - 1) * n + i
                    b = (j - 1) * n + (i + 1) % n
                    fs.append((k, b, b + n, k + n))
                    slots.append(shade(z, u0 + pi / n, t) if shade else 0)
        fs.extend([tuple(reversed(range(n))), tuple(range(len(vs) - n, len(vs)))])
        slots.extend((0, 0))
        o = mesh(col, label, vs, fs, mat)
        for m in extra:
            o.data.materials.append(m)
        if extra:
            o.data.polygons.foreach_set("material_index", np.array(slots, np.int32))
        if twist:
            # The seam follows the same cut and weights as both sewn panels.
            for idx, size, dye in [
                (0, 0.00089, thread),
                (2, 0.00034, wax),
                (142, 0.00029, wax),
                (86, 0.00085, thread),
            ]:
                line = []
                for i in range(6, len(zs) - 13):
                    p = vs[i * n + idx] - base
                    line.append(p + V((p.x, p.y, 0)).normalized() * 0.00032)
                braid("Sleeve welt  /  " + bone, bone, line, size, dye, other, joint)
        if label == "Expedition parka":
            for k, r, dye in [
                (-1, 0.0021, piping),
                (0, 0.0028, black),
                (1, 0.0021, piping),
                (-8, 0.0037, thread),
                (8, 0.0037, thread),
            ]:
                strip = [
                    vs[j * n + n // 4 + k] - base + Y * 0.001
                    for j, z in enumerate(zs)
                    if abs(k) < 2 or 0.278 < z < 0.456
                ]
                braid("Parka  /  sealed zip", bone, strip, r, dye)
                if abs(k) == 8:
                    end = strip[-1] + Y * 0.003
                    braid(
                        "Parka  /  zip pull",
                        bone,
                        [end, end + Y * 0.009 - Z * 0.014, end + Y * 0.010 - Z * 0.044],
                        0.0041,
                        black,
                    )
        return skin(o, bone, other, weights)

    def oval(label, bone, offset, r, mat, angle=0):
        c = defs[bone][0] + V(offset)
        q = Quaternion(X, angle)
        vs = []
        fs = []
        n = 32
        for i in range(17):
            a = pi * (i / 16 - 0.5)
            for j in range(n):
                b = j * 2 * pi / n
                vs.append(
                    c + q @ V((r[0] * cos(a) * cos(b), r[1] * cos(a) * sin(b), r[2] * sin(a)))
                )
                if i:
                    k = (i - 1) * n + j
                    l = (i - 1) * n + (j + 1) % n
                    fs.append((k, l, l + n, k + n))
        return skin(mesh(col, label, vs, fs, mat), bone)

    for s, h in [("L", -1), ("R", 1)]:
        arm = "Bicep." + s

        def twist(t, a, h=h):
            seam = (
                1.21
                - 0.887 * ease((t - 0.073) / 0.306)
                + 0.606 * ease((t - 0.48) / 0.365)
                + 0.045 * sin(t * 11)
            )
            return a + (seam if h > 0 else pi - seam + 2.5)

        def stripe(z, a, t):
            return 2 if a > 0.0 and a < 0.045 or 3.736 < a < 3.776 else int(a >= 3.776)

        tube(
            "Storm shell  /  shaped sleeve " + s,
            arm,
            [
                (-0.681, 0.045, 0.046),
                (-0.676, 0.049, 0.050),
                (-0.662, 0.058, 0.060),
                (-0.649, 0.064, 0.067),
                (-0.627, 0.069, 0.071),
                (-0.603, 0.071, 0.073),
                (-0.566, 0.074, 0.077),
                (-0.46, 0.083, 0.085),
                (-0.41, 0.086, 0.087),
                (-0.38, 0.087, 0.089),
                (-0.346, 0.089, 0.091),
                (-0.260, 0.095, 0.098),
                (-0.160, 0.103, 0.106),
                (-0.049, 0.108, 0.115),
                (0.012, 0.106, 0.112),
                (0.052, 0.091, 0.098),
                (0.080, 0.066, 0.07),
                (0.093, 0.032, 0.032),
                (0.097, 0.005, 0.005),
            ],
            saffron,
            0.487,
            stripe,
            (ruby, thread),
            "Forearm." + s,
            -U,
            144,
            272,
            twist=twist,
        )
        tube(
            "Storm cuff " + s,
            "Forearm." + s,
            [(-0.344, 0.043, 0.044), (-0.334, 0.047, 0.049), (-0.305, 0.053, 0.054)],
            black,
        )
        tube(
            "Alpine trousers  /  articulated " + s,
            "Thigh." + s,
            [
                (-0.914, 0.056, 0.059),
                (-0.875, 0.062, 0.065),
                (-0.847, 0.075, 0.078),
                (-0.836, 0.078, 0.082),
                (-0.805, 0.075, 0.077),
                (-0.775, 0.070, 0.074),
                (-0.668, 0.081, 0.087),
                (-0.594, 0.084, 0.084),
                (-0.54, 0.090, 0.087),
                (-0.486, 0.091, 0.094),
                (-0.415, 0.096, 0.102),
                (-0.309, 0.104, 0.112),
                (-0.202, 0.109, 0.118),
                (-0.074, 0.113, 0.134),
                (0.036, 0.108, 0.122),
                (0.076, 0.075, 0.075),
            ],
            coal,
            0.89,
            lambda z, a, t, h=h: (
                2
                if z < -0.782
                else 1
                if (z < -0.515 and cos(a) * h < -0.65 or -0.578 < z < -0.411 and sin(a) > 0.3)
                else 0
            ),
            (black, slate),
            "Shin." + s,
            -T,
            56,
            120,
        )
    oval("Seat", "Pelvis", (0, -0.012, 0.020), (0.229, 0.166, 0.156), black)
    tube(
        "Expedition parka",
        "Shell",
        [
            (-0.087, 0.205, 0.160),
            (-0.067, 0.24, 0.177),
            (0.025, 0.245, 0.181),
            (0.097, 0.226, 0.168),
            (0.164, 0.205, 0.146),
            (0.245, 0.218, 0.167),
            (0.344, 0.232, 0.171),
            (0.475, 0.242, 0.184),
            (0.566, 0.252, 0.175),
            (0.607, 0.238, 0.163),
            (0.653, 0.149, 0.134),
        ],
        saffron,
        0.55,
        lambda z, a, t: 1 if z > 0.495 else (2 if abs(a - pi / 2) < 0.052 else 0),
        (ruby, black),
        n=96,
        samples=104,
    )
    tube(
        "Waist harness",
        "Shell",
        [(0.094, 0.231, 0.175), (0.120, 0.231, 0.17), (0.169, 0.220, 0.161), (0.18, 0.218, 0.16)],
        strap,
    )
    # Padded waist belt, folded webbing, anodised buckle and paired gear loops.
    for z, rx, ry in [(0.108, 0.233, 0.176), (0.168, 0.222, 0.163)]:
        braid(
            "Harness  /  edge binding",
            "Shell",
            [(rx * cos(a), ry * sin(a), z) for a in np.linspace(0, 2 * pi, 81)],
            0.0028,
            coal,
        )
    buckle = [
        (-0.037, 0.178, 0.104),
        (-0.047, 0.178, 0.113),
        (-0.047, 0.178, 0.159),
        (-0.037, 0.178, 0.168),
        (0.038, 0.178, 0.168),
        (0.048, 0.178, 0.159),
        (0.048, 0.178, 0.113),
        (0.038, 0.178, 0.104),
        (-0.037, 0.178, 0.104),
    ]
    braid("Harness  /  gunmetal buckle", "Shell", buckle, 0.006, steel)
    braid(
        "Harness  /  crossbar",
        "Shell",
        [(0.012, 0.181, 0.104), (0.012, 0.181, 0.168)],
        0.005,
        steel,
    )
    for h in [-1, 1]:
        braid(
            "Harness  /  gear loop",
            "Shell",
            [
                (h * (0.220 + 0.026 * sin(a)), 0.082 * cos(a), 0.131 - 0.103 * sin(a))
                for a in np.linspace(0, pi, 37)
            ],
            0.007,
            black,
        )
        braid(
            "Hood  /  outer seam",
            "Head",
            [
                (0.063 * h, -0.021 + 0.148 * cos(a), 0.115 + 0.173 * sin(a))
                for a in np.linspace(-0.04, pi + 0.69, 51)
            ],
            0.0024,
            thread,
        )
        # Reinforced shin welt covers the boot gusset at full ankle flexion.
        tube(
            "Gaiter  /  storm skirt",
            "Ankle." + ("R" if h > 0 else "L"),
            [
                (0.061, 0.069, 0.078),
                (0.127, 0.075, 0.083),
                (0.159, 0.069, 0.077),
                (0.192, 0.059, 0.065),
            ],
            black,
            0.29,
            n=44,
            samples=27,
        )
    tube(
        "Parka  /  wind collar",
        "Shell",
        [(0.566, 0.134, 0.137), (0.68, 0.153, 0.145), (0.752, 0.141, 0.138)],
        ruby,
        0.48,
        samples=27,
    )
    oval("Insulated storm hood", "Head", (0, -0.021, 0.115), (0.156, 0.162, 0.188), ruby)
    oval("Balaclava", "Head", (0, 0.075, 0.105), (0.123, 0.103, 0.156), black)
    oval("Glacier goggles  /  frame", "Head", (0, 0.139, 0.130), (0.133, 0.062, 0.065), strap)
    oval("Glacier goggles  /  shield", "Head", (0, 0.147, 0.132), (0.126, 0.062, 0.054), lens)
    for h in [-1, 1]:
        braid(
            "Goggles  /  hinge",
            "Head",
            [(h * 0.119, 0.151, 0.131), (h * 0.137, 0.110, 0.134), (h * 0.143, 0.055, 0.14)],
            0.014,
            strap,
        )
        for z in [0.113, 0.154]:
            braid(
                "Goggles  /  webbing edge",
                "Head",
                [
                    (h * 0.159 * cos(a), -0.021 + 0.164 * sin(a), z)
                    for a in np.linspace(-pi / 2, 0.58, 50)
                ],
                0.0033,
                black,
            )
    tube(
        "Hood  /  elastic",
        "Head",
        [(0.114, 0.157, 0.163), (0.121, 0.161, 0.166), (0.15, 0.159, 0.165), (0.155, 0.156, 0.162)],
        strap,
        n=72,
        offset=(0, -0.021, 0),
    )
    braid(
        "Hood  /  brow piping",
        "Head",
        [
            (0.138 * sin(a), 0.054 + 0.106 * cos(a), 0.120 + 0.093 * cos(a))
            for a in np.linspace(-1.62, 1.62, 57)
        ],
        0.0065,
        thread,
    )
    oval("Respirator", "Head", (0, 0.161, 0.052), (0.067, 0.042, 0.062), slate)
    hand = "Glove.L"
    oval("Mitten  /  palm", hand, (0, 0, -0.048), (0.044, 0.068, 0.088), leather)
    oval("Knuckle pad", hand, (-0.021, 0, -0.062), (0.033, 0.069, 0.064), slate)
    for i in range(4):
        l = [0.059, 0.065, 0.061, 0.049][i]
        y = 0.044 - 0.03 * i
        oval("Finger " + str(i + 1), hand, (0.009, y, -0.105 - l * 0.39), (0.019, 0.02, l), leather)
        oval(
            "Finger pad " + str(i + 1),
            hand,
            (0.027, y, -0.131 - l * 0.45),
            (0.028, 0.020, 0.025),
            black,
        )
    oval("Thumb", hand, (0.04, 0.043, -0.071), (0.027, 0.027, 0.062), leather, -0.24)
    tube("Wrist strap", hand, [(-0.013, 0.057, 0.066), (0.024, 0.060, 0.064)], strap)


def build(ctx):
    col = coll("07    /    Climber     •     articulated")
    rig, defs = create_rig(col)
    ctx.climber = rig
    tailor(col, rig, defs)
    animate(ctx, rig, defs)
