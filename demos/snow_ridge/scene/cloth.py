"""Hardshell dynamics in the cut pattern, before the existing armature modifier.

Run after human.build. Only the bake needs Python. Six elastic modes and a
deep-flex correction share one Action per arm across all sewn components.
"""

import math

import bpy
import numpy as np

# Coordinates are flexion (fraction), slide and gather (m), transverse drape
# in both directions (m) and torsion (rad). The two longitudinal masses pull
# against the same strip of material, hence opposite responses to a tug.
MODES = (
    "Elbow tuck",
    "Lengthwise slip",
    "Wrist gathers",
    "Crosswise lag X",
    "Crosswise lag Y",
    "Bias twist",
    "Inside elbow relief",
)
HZ = np.array((5.6, 3.55, 5.1, 3.75, 3.75, 4.35, 11.0))
DAMPING = np.array((0.58, 0.35, 0.36, 0.41, 0.41, 0.36, 0.83))
LIMITS = np.array((1.0, 0.012, 0.012, 0.007, 0.007, 0.10, 0.0565))
BAKE_ERROR = 0.0025  # maximum error in a key weight at an input frame
OWNER = "ridge_sleeve"


def _sample(scene, rig, frames, sides):
    """Evaluate the actual keyed rig without stepping terrain or particles."""
    samples = {s: np.empty((len(frames), 5, 3)) for s in sides}
    rest = {s: rig.data.bones["Forearm." + s].matrix_local.inverted() for s in sides}
    probe = bpy.data.scenes.new("Sleeve motion sampling")
    try:
        probe.render.fps = scene.render.fps
        probe.render.fps_base = scene.render.fps_base
        probe.collection.objects.link(rig)
        with bpy.context.temp_override(scene=probe, view_layer=probe.view_layers[0]):
            graph = bpy.context.evaluated_depsgraph_get()
            for i, frame in enumerate(frames):
                probe.frame_set(int(frame))
                arm = rig.evaluated_get(graph)
                world = arm.matrix_world
                for s in sides:
                    upper = arm.pose.bones["Bicep." + s]
                    lower = arm.pose.bones["Forearm." + s]
                    # Rest-space X and Y perpendicular to the sleeve tube.
                    rot = (world @ lower.matrix @ rest[s]).to_quaternion().to_matrix()
                    samples[s][i] = (
                        world @ upper.head,
                        world @ lower.head,
                        world @ lower.tail,
                        rot.col[0],
                        rot.col[1],
                    )
    finally:
        bpy.data.scenes.remove(probe)
        # Blender also copies evaluated transforms back to the original ID.
        scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
    return samples


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _accel(p, fps):
    # Centred difference of centred velocities. Suppresses single-key noise.
    v = np.gradient(p, axis=0, edge_order=2) * fps
    return np.gradient(v, axis=0, edge_order=2) * fps


def _loads(samples, fps, length):
    shoulder, elbow, wrist, x, y = samples.transpose(1, 0, 2)
    upper, fore = shoulder - elbow, elbow - wrist
    upper /= np.linalg.norm(upper, axis=1)[:, None]
    span = np.linalg.norm(fore, axis=1)
    z = fore / span[:, None]
    # +Y is the inside of the crook on this pattern. Project the shortening
    # onto the sewn dart when the forearm pronates away from it.
    bend = np.arccos(np.clip(_dot(upper, z), -1.0, 1.0))
    direction = np.arctan2(_dot(upper, x), _dot(upper, y))
    tuck = np.tanh(bend / 1.45) * (0.78 + 0.22 * np.cos(direction))
    slack = 0.0046 + 0.0034 * tuck - 0.29 * np.clip(span - length, -0.012, 0.018)
    # Accelerations at the extra fabric near the wrist and the middle of
    # the sleeve, expressed in its moving material frame (SI units).
    a = _accel(wrist + 0.22 * fore, fps)
    b = _accel(wrist + 0.51 * fore, fps)
    g = np.array((0.0, 0.0, -9.81))
    # Skew part of the second derivative of the director frame cancels
    # centripetal terms and gives angular acceleration about the sleeve.
    roll = 0.5 * (_dot(_accel(x, fps), y) - _dot(_accel(y, fps), x))
    # Contact proxy at the two padded sections straddling the hinge. The
    # bisector permits a half-width d*cot(theta/2); skinning slightly
    # rounds the hinge. Compress only the inside, retaining the outer line.
    gap = 0.110 / np.tan(0.48 * np.maximum(bend, 0.01))
    pressure = np.clip(0.095 - gap, 0.0, LIMITS[-1])
    target = np.column_stack(
        (tuck, -0.0027 * tuck, slack, np.zeros((len(span), 2)), -0.09 * direction * tuck, pressure)
    )
    force = np.column_stack(
        (
            np.zeros(len(span)),
            _dot(0.26 * g - 0.53 * a, z),
            0.16 * _dot(a - 0.28 * g, z),
            _dot(0.21 * g - 0.39 * b, x),
            _dot(0.21 * g - 0.39 * b, y),
            -0.38 * roll,
            np.zeros(len(span)),
        )
    )
    # The lining slips under a sharp tug. Bound the transmitted load before
    # integration so a brief IK spike cannot store excessive spring energy.
    cap = np.array((1.0, 8.0, 5.0, 5.0, 5.0, 65.0, 1.0))
    return target, cap * np.tanh(force / cap)


def _integrate(target, force, fps):
    """Solve q'' + C q' + K q = load, with pre-tension in the cuff strip."""
    w = 2.0 * np.pi * HZ
    strip = np.array((0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0))
    coupling = (0.67 * w[1]) ** 2
    stiffness = np.diag(w * w) + coupling * np.outer(strip, strip)
    drag = 2.0 * DAMPING * w
    load = target * (w * w) + force + coupling * target[:, 2:3] * strip
    q = np.linalg.solve(stiffness, load[0])
    v = np.zeros_like(q)
    result = np.empty_like(load)
    result[0] = q
    steps = max(4, math.ceil(240 / fps))
    h = 1.0 / (steps * fps)
    for i in range(1, len(load)):
        delta = (load[i] - load[i - 1]) / steps
        for j in range(steps):
            # Mid-interval load, semi-implicit Euler at >=240 Hz.
            v += h * (load[i - 1] + (j + 0.5) * delta - drag * v - stiffness @ q)
            q += h * v
        result[i] = q
    # Soft travel stops represent the limited clearance above the liner.
    weights = np.tanh(result / LIMITS)
    weights[:, 0] = np.clip(result[:, 0], 0.0, 1.0)
    # Unilateral contact is fast on compression and damped on release.
    weights[:, -1] = np.clip(np.maximum(0.95 * target[:, -1], result[:, -1]) / LIMITS[-1], 0.0, 1.0)
    return weights


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _shape_fields(co, wrist, length, side, cuff=False):
    """Sleeve displacements. z runs from the glove up to the shoulder."""
    x, y, z = (co.astype(float) - wrist).T
    r = np.hypot(x, y)
    nx, ny = x / r, y / r
    a = np.arctan2(y, x)
    t = a if side == "R" else np.pi - a + 0.28
    delta = np.zeros((len(MODES), len(co), 3))

    def add(k, height=0.0, slide=0.0, turn=0.0, dx=0.0, dy=0.0):
        # Linearised small rotation about the local sleeve axis.
        delta[k, :, 0] = height * nx - turn * y + dx
        delta[k, :, 1] = height * ny + turn * x + dy
        delta[k, :, 2] = slide

    if cuff:
        # The neoprene insert has three rings. Keep both interfaces welded.
        band = np.sin(np.pi * (z - z.min()) / np.ptp(z))
        add(0, 0.0005 * band * ny)
        add(1, slide=0.0017 * band)
        add(2, 0.0021 * band * (1.0 + 0.23 * np.cos(3.0 * t)))
        add(3, dx=0.00085 * band)
        add(4, dy=0.00085 * band)
        add(5, turn=0.018 * band)
        delta[:, (z == z.min()) | (z == z.max())] = 0.0
        return delta

    def lobe(angle, focus):
        return np.exp(focus * (np.cos(t - angle) - 1.0))

    def ridge(d, w):
        # A raised fold returns material to two shallower valleys.
        u = d / w
        return (1.0 - u * u) * np.exp(-0.5 * u * u)

    # Pin the folded hem and shoulder yoke, with zero slope at each edge.
    s = z - z.min()
    e = z - length
    free = _smooth(s / 0.046) * _smooth((0.355 - e) / 0.146)
    fore = free * _smooth((0.096 - e) / 0.195)
    inside = lobe(1.53, 1.62)
    dart = e + 0.036 * np.cos(t - 0.24) - 0.009 * np.sin(3.0 * t)
    # The inside shortens into a valley, with ridges fanning into each
    # panel. Support the outer elbow instead of inflating the inner crease.
    crease = (
        -0.0088 * inside * np.exp(-((e / 0.066) ** 2))
        + 0.0078 * lobe(1.27, 1.35) * ridge(dart + 0.081, 0.022)
        + 0.0065 * lobe(1.91, 1.44) * ridge(e - 0.077 + 0.041 * np.cos(t + 0.2), 0.025)
        + 0.0048 * lobe(0.57, 1.8) * ridge(e + 0.131 - 0.046 * np.sin(2.0 * t), 0.020)
        + 0.0027 * lobe(-1.60, 1.32) * np.exp(-((e / 0.101) ** 2))
    )
    add(0, free * crease, -0.0041 * free * inside * np.tanh(e / 0.07) * np.exp(-((e / 0.18) ** 2)))
    # Two offset, oblique gathers. Their positions are tied to the cut,
    # so a change in slip carries the existing woven detail along with them.
    roll = ridge(s - 0.088 + 0.026 * np.sin(t + 0.32) + 0.009 * np.sin(3.0 * t), 0.014) * lobe(
        0.22, 1.38
    )
    fan = ridge(s - 0.139 - 0.033 * np.cos(t - 0.37), 0.020) * lobe(1.27, 1.75)
    hem = ridge(s - 0.042 - 0.021 * np.cos(2.0 * t + 0.4), 0.012) * lobe(2.28, 1.88)
    tuck = ridge(s - 0.146 + 0.032 * np.sin(t - 0.82), 0.016) * lobe(-0.37, 2.7)
    add(
        1,
        0.0032 * fore * (fan - roll + 0.75 * tuck),
        LIMITS[1] * fore * (0.92 + 0.08 * np.cos(2.0 * t)),
    )
    pinch = ridge(s - 0.043 - 0.016 * np.cos(3.0 * t - 0.13), 0.010) * lobe(0.57, 2.6)
    bias_fold = ridge(s - 0.172 + 0.054 * np.cos(t + 0.34), 0.013) * lobe(1.07, 4.1)
    bundle = 1.65 * roll + 0.94 * fan + 0.84 * hem + 1.40 * tuck + 0.67 * pinch + 0.86 * bias_fold
    add(2, LIMITS[2] * fore * bundle, -0.0026 * fore * roll)
    # The loose tube can lag across the arm. Reduce inward motion over
    # the liner and let the loaded side feed a shallow diagonal wrinkle.
    drape = free * (0.24 + 0.76 * _smooth((0.069 - e) / 0.164))
    press = 0.27 * ridge(s - 0.182 + 0.041 * np.sin(t + 0.36), 0.030) - 0.15
    add(3, LIMITS[3] * drape * nx * press, dx=LIMITS[3] * drape)
    add(4, LIMITS[4] * drape * ny * press, dy=LIMITS[4] * drape)
    bias = fore * np.exp(-(((s - 0.118) / 0.163) ** 2))
    add(5, 0.0037 * bias * (fan + roll) * np.sin(2.0 * t - 0.9), turn=LIMITS[5] * bias)
    # Flatten the lining facing the opposite arm segment. Restrict the
    # correction to the crook, supporting the ends and the exterior panels.
    pad = (np.maximum(np.sin(a + 0.13) + 0.12, 0.0) / 1.12) ** 1.3
    # Maximum pressure lies just beyond the bend, where the two layers
    # first touch. The hinge and the narrow distal sleeve need less relief.
    pad *= _smooth((e + 0.270) / 0.133) * _smooth((0.325 - e) / 0.133)
    pad *= 1.0 - 0.54 * np.exp(-((e / 0.059) ** 2))
    relief = -LIMITS[6] * pad
    add(6, dx=0.13 * relief, dy=relief)
    return delta


def _vertices(ob):
    co = np.empty((len(ob.data.vertices), 3), dtype=np.float32)
    ob.data.vertices.foreach_get("co", co.ravel())
    return co


def _anchors(shell, cord):
    """Find the sewn vertex for every 8-sided cross-section in the trim."""
    n = int(np.count_nonzero(shell[:, 2] == shell[0, 2]))
    rings = shell.reshape(-1, n, 3)
    mid = cord.reshape(-1, 8, 3).mean(1)
    rows = np.abs(mid[:, None, 2] - rings[None, :, 0, 2]).argmin(1)
    cols = np.linalg.norm(mid[:, None, :] - rings[rows], axis=2).argmin(1)
    ids = rows * n + cols
    if np.max(np.linalg.norm(mid - shell[ids], axis=1)) > 0.0005:
        raise ValueError("Sleeve welt has left its sewn edge")
    return np.repeat(ids, 8)


def _simplify(values):
    """Piecewise linear keys, preserving sharp loads at full frame rate."""
    keep = {0, len(values) - 1}
    todo = [(0, len(values) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i <= 1:
            continue
        u = np.arange(1, j - i) / (j - i)
        err = np.abs(values[i + 1 : j] - values[i] - u * (values[j] - values[i]))
        k = int(err.argmax())
        if err[k] > BAKE_ERROR:
            m = i + 1 + k
            keep.add(m)
            todo.extend(((i, m), (m, j)))
    return sorted(keep)


def _bake(parts, frames, weights, side):
    action = bpy.data.actions.new("Hardshell  /  spring response " + side)
    action[OWNER] = side
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    slot = None
    old = set()
    for ob, co, fields in parts:
        if ob.data.shape_keys is None:
            ob.shape_key_add(name="Basis", from_mix=False)
        keys = ob.data.shape_keys
        data = keys.animation_data_create()
        if data.action:
            old.add(data.action)
        data.action = action
        if slot is not None:
            data.action_slot = slot
        for j, name in enumerate(MODES):
            block = keys.key_blocks.get(name) or ob.shape_key_add(name=name, from_mix=False)
            block.slider_min = -1.0
            block.slider_max = 1.0
            block.data.foreach_set("co", (co + fields[j]).astype(np.float32).ravel())
            if slot is None:
                fc = action.fcurve_ensure_for_datablock(
                    keys, block.path_from_id("value"), group_name="Sleeve " + side
                )
                ids = _simplify(weights[:, j])
                fc.keyframe_points.add(len(ids))
                pts = np.column_stack((frames[ids], weights[ids, j])).astype(np.float32)
                fc.keyframe_points.foreach_set("co", pts.ravel())
                fc.keyframe_points.foreach_set("interpolation", np.full(len(ids), linear, np.int32))
                fc.update()
        if slot is None:
            slot = data.action_slot
        keys.update_tag()
    for previous in old:
        if previous.users == 0:
            bpy.data.actions.remove(previous)


def _panels(shell):
    """Sleeve-only dyed nylon. All texture coordinates follow the sewn cut."""
    for index, (name, color) in enumerate(
        (("Saffron ripstop", (0.857, 0.390, 0.171)), ("Vermilion ripstop", (0.636, 0.147, 0.096)))
    ):
        key = "Hardshell  /  " + name
        mat = bpy.data.materials.get(key)
        reuse = mat and mat.get(OWNER) == "fabric"
        # The original dyes are also used by the hood and the torso.
        if not reuse:
            mat = shell.data.materials[index].copy()
            mat.name = key
            mat[OWNER] = "fabric"
        shell.data.materials[index] = mat
        mat.diffuse_color = (*color, 1.0)
        tree = mat.node_tree
        bs = tree.nodes.get("Principled BSDF")
        bs.inputs["Roughness"].default_value = 0.51
        bs.inputs["Specular IOR Level"].default_value = 0.29
        bs.inputs["Sheen Weight"].default_value = 0.094
        bs.inputs["Sheen Roughness"].default_value = 0.49
        bs.inputs["Sheen Tint"].default_value = (*color, 1.0)
        bs.inputs["Diffuse Roughness"].default_value = 0.14
        bs.inputs["Coat Weight"].default_value = 0.055
        bs.inputs["Coat Roughness"].default_value = 0.32
        dye = bs.inputs["Base Color"].links[0].from_node
        dye.label = "Yarn dye"
        for stop, k, pos in zip(dye.color_ramp.elements, (0.66, 1.26), (0.26, 0.74)):
            stop.position = pos
            stop.color = (*[v * k for v in color], 1.0)
        if reuse:
            continue
        base = bs.inputs["Normal"].links[0].from_node
        base.inputs["Strength"].default_value = 0.39
        base.inputs["Distance"].default_value = 0.00048
        uv = next(n for n in tree.nodes if n.type == "ATTRIBUTE").outputs["Vector"]
        link = tree.links.new

        def node(kind, label, x, y, tree=tree):
            n = tree.nodes.new("ShaderNode" + kind)
            n.label, n.location = label, (x, y)
            return n

        # A broken, bias-cut reinforcing grid over fine yarn and crinkled
        # coating. Use the same rest-space coordinates as the original dye.
        cross = node("VectorRotate", "Bias of the weave", -1660, -800)
        cross.rotation_type = "AXIS_ANGLE"
        cross.inputs["Axis"].default_value = (0.13, 0.84, 0.43)
        cross.inputs["Angle"].default_value = 0.32
        link(uv, cross.inputs["Vector"])
        ribs = []
        for j, axis in enumerate(("Z", "X")):
            w = node("TexWave", "Reinforcement " + axis, -1420, -620 - j * 410)
            w.bands_direction = axis
            w.inputs["Scale"].default_value = 123.0 if j == 0 else 146.0
            w.inputs["Distortion"].default_value = 0.63
            w.inputs["Detail"].default_value = 2.0
            w.inputs["Detail Scale"].default_value = 0.43
            link(cross.outputs[0], w.inputs["Vector"])
            ribs.append(w.outputs["Fac"])
        grid = node("Math", "Ripstop crossings", -1160, -750)
        grid.operation = "MAXIMUM"
        for j, v in enumerate(ribs):
            link(v, grid.inputs[j])
        thread = node("Math", "Reinforcing yarn", -945, -750)
        thread.operation = "POWER"
        link(grid.outputs[0], thread.inputs[0])
        thread.inputs[1].default_value = 7.0
        crinkle = node("TexNoise", "Crinkled coating", -930, -430)
        crinkle.inputs["Scale"].default_value = 72.0
        crinkle.inputs["Detail"].default_value = 2.3
        crinkle.inputs["Distortion"].default_value = 0.51
        link(uv, crinkle.inputs["Vector"])
        for j, (height, depth, strength) in enumerate(
            ((crinkle.outputs["Fac"], 0.0018, 0.47), (thread.outputs[0], 0.00017, 0.24))
        ):
            bump = node("Bump", ("Shell crinkle", "Ripstop relief")[j], -590 + j * 230, -520)
            bump.inputs["Distance"].default_value = depth
            bump.inputs["Strength"].default_value = strength
            link(height, bump.inputs["Height"])
            link(base.outputs["Normal"], bump.inputs["Normal"])
            base = bump
        link(base.outputs["Normal"], bs.inputs["Normal"])


def build(ctx):
    """Bake the clothed arms. Re-running replaces only this module's actions."""
    scene, rig = ctx.scene, ctx.climber
    frames = np.arange(scene.frame_start, scene.frame_end + 1)
    fps = 60.0  # motion data have two samples per output frame
    sides = ("R", "L")
    samples = _sample(scene, rig, frames, sides)
    for side in sides:
        bone = rig.data.bones["Forearm." + side]
        shell = scene.objects["Storm shell  /  shaped sleeve " + side]
        cuff = scene.objects["Storm cuff " + side]
        trims = [o for o in rig.children if o.name.startswith("Sleeve welt  /  Bicep." + side)]
        if len(trims) != 4:
            raise ValueError("Expected four sleeve welts on " + side)
        for ob in (shell, cuff, *trims):
            keys = ob.data.shape_keys
            if keys and (
                not keys.animation_data
                or not keys.animation_data.action
                or keys.animation_data.action.get(OWNER) != side
            ):
                raise ValueError("Unrelated shape keys on " + ob.name)
        target, force = _loads(samples[side], fps, bone.length)
        weights = _integrate(target, force, fps)
        params = np.array(bone.tail_local), bone.length, side
        co, band = _vertices(shell), _vertices(cuff)
        fields = _shape_fields(co, *params)
        parts = [(shell, co, fields), (cuff, band, _shape_fields(band, *params, cuff=True))]
        for trim in trims:
            cord = _vertices(trim)
            # The whole cross-section inherits the displacement of its
            # stitch. No independent simulation or time offset on threads.
            parts.append((trim, cord, fields[:, _anchors(co, cord)]))
        _bake(parts, frames, weights, side)
        _panels(shell)
    scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
