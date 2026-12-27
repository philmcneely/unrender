"""Offline balance pass for the 60 Hz climbing rig. SI units.

The soles and grip are boundary conditions. Compute load and inertia in
world space *before* solving the limbs, never filter a planted end effector.
Only native armature and boot animation is needed for playback.
"""

import itertools
import math

import numpy as np
from mathutils import Quaternion, Vector

from .common import ANCHORS, cam_pose

X, Y, Z = (Vector(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
MOTION_HZ = 60
SIDES = (("L", -1), ("R", 1))


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth(a, width):
    """Zero-phase Gaussian in frames, extending both end values."""
    n = math.ceil(3.5 * width)
    w = np.exp(-0.5 * (np.arange(-n, n + 1) / width) ** 2)
    w /= w.sum()
    if a.ndim > 1:
        return np.column_stack([smooth(col, width) for col in a.T])
    return np.convolve(np.pad(a, n, mode="edge"), w, "valid")


def positive(x, radius):
    """C1 positive part with a finite transition band."""
    return np.maximum(x, 0.0) + np.maximum(radius - np.abs(x), 0.0) ** 2 / (4 * radius)


def pendulum(pressure):
    # Bounded solution of x'' = g/h (x-CoP). Filter both directions,
    # so lateral acceleration starts before the next boot bears weight.
    decay = math.exp(-math.sqrt(9.81 / 0.92) / MOTION_HZ)
    path = pressure.copy()
    for i in range(1, len(path)):
        path[i] += decay * (path[i - 1] - path[i])
    for i in range(len(path) - 2, -1, -1):
        path[i] += decay * (path[i + 1] - path[i])
    return path


def response(force, omega, damping):
    """Causal damped unit-gain oscillator. Semi-implicit Euler, 240 Hz."""
    x = v = 0.0
    out = np.empty(len(force))
    dt = 1.0 / (4 * MOTION_HZ)
    for i, target in enumerate(force):
        for _ in range(4):
            v += dt * (omega * omega * (target - x) - 2 * damping * omega * v)
            x += dt * v
        out[i] = x
    return out


def supports(ctx, foot, frames):
    # Extend the schedule through the first and last swing. During the
    # 15 frames of double support the pressure transfers between soles.
    count = len(frames)
    t = np.arange(-95, count + 65)
    pressure = np.zeros((len(t), 3))
    bias = np.zeros(len(t))
    brake = np.zeros(len(t))
    for side, sign in SIDES:
        events = foot[side]
        for j, (land, p, q, _) in enumerate(events):
            release = events[j + 1][3] if j + 1 < len(events) else t[-1] + 32
            if release < t[0] or land > t[-1]:
                continue
            dt = t - land
            load = ease(dt / 15.0) * ease((release - t) / 15.0)
            roll = ease(dt / (release - land))
            # Centre of pressure progresses across the rigid crampon.
            sole = np.array(p) + np.outer(0.008 + 0.138 * roll, np.array(q @ Y))
            pressure += load[:, None] * sole
            bias += sign * load
            if 1 <= land <= count:
                v, _ = frames[land - 5][side]
                speed = max(0.0, (v - p).dot(q @ Z) * MOTION_HZ / 4.0)
                brake += (0.55 + min(0.8, speed)) * np.exp(-0.5 * ((dt - 2.0) / 4.3) ** 2)

    take = slice(96, 96 + count)
    axe = np.zeros(count)
    if hasattr(ctx, "spike_at"):
        tip = np.array([ctx.spike_at(f + 1) for f in range(count)])
        for anchor in ANCHORS:
            # Only a buried spike near its own lock may carry body weight.
            # Use the contact normal, not the height of the moving wrist.
            offset = tip - np.array(anchor["location"])
            depth = -np.sum(offset * np.array(anchor["normal"]), axis=1)
            engaged = ease(depth / 0.021) * ease((0.064 - np.linalg.norm(offset, axis=1)) / 0.026)
            engaged[: anchor["frame"] - 1] = 0.0
            pressure[take] += (0.115 * engaged[:, None]) * (
                np.array(anchor["location"]) - pressure[take]
            )
            axe += engaged
    load = response(axe, 23.0, 0.73)
    strike = response(np.maximum(0.0, np.diff(axe, prepend=0.0)), 32.0, 0.54)
    return (
        pendulum(pressure)[take],
        pendulum(bias)[take],
        response(brake[take], 21.0, 0.72),
        load,
        strike,
    )


def pelvis_height(upper, target):
    # Smooth the reach ceiling ahead of the rear foot releasing. A
    # parabolic lower envelope limits upward acceleration at toe-off.
    n = 28
    cap = np.minimum(upper, target)
    window = np.lib.stride_tricks.sliding_window_view(np.pad(cap, n, mode="edge"), 2 * n + 1)
    cost = 0.5 * 4.2 * (np.arange(-n, n + 1) / MOTION_HZ) ** 2
    # Smoothing this envelope raises any one parabola by at most
    # 0.5*a*sigma^2. Reserve this much room for the knee.
    z = smooth((window + cost).min(axis=1), 5.0) - 0.5 * 4.2 * (5.0 / MOTION_HZ) ** 2
    return z


def plan(ctx, foot, frames, ankle_height, leg_length):
    """Predict support and prepare the pelvis, shoulder girdle and free arm."""
    n = len(frames)
    t = np.arange(1, n + 1)
    camera = [cam_pose(f) for f in range(1, n + 1)]
    # Fisheye half-height increases from .552 rad on axis to .6243
    # at a corner. This plane contains the whole lower image boundary.
    floor = np.array([q @ Vector((0, math.cos(0.63), -math.sin(0.63))) for p, q in camera])
    eye = np.array([p for p, q in camera])
    view = np.array([q @ (-Z) for p, q in camera])
    wrist = np.array([ctx.wrist_at(f) for f in range(1, n + 1)])
    down = smooth(np.maximum(-view[:, 2], 0.0), 4.0)
    gaze = np.unwrap(np.arctan2(-view[:, 0], view[:, 1]))
    route = eye[np.minimum(t + 77, n - 1)] - eye[np.maximum(t - 79, 0)]
    track = np.clip(np.arctan2(-route[:, 0], route[:, 1]), -0.25, 0.81)
    yaw = smooth(0.74 * track + 0.26 * gaze, 8.0)
    right = np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros(n)])
    front = np.column_stack([-right[:, 1], right[:, 0], np.zeros(n)])
    ankles = {
        s: np.array([v[s][0] + v[s][1] @ (Z * ankle_height) for v in frames]) for s, h in SIDES
    }
    lead = smooth(((ankles["R"] - ankles["L"]) * front).sum(axis=1), 4.0)
    com, bias, brake, load, strike = supports(ctx, foot, frames)
    grade = smooth(np.gradient(com[:, 2]) * MOTION_HZ, 14.0)
    lean = 0.164 + 0.145 * down + 0.092 * np.clip(grade, 0.0, 0.65) + 0.036 * load + 0.033 * brake
    hip_yaw = yaw + 0.110 * lead
    bank = 0.044 * bias - 0.053 * smooth(ankles["R"][:, 2] - ankles["L"][:, 2], 6.0)
    rotations = [Quaternion(Z, a) @ Quaternion(Y, b) for a, b in zip(hip_yaw, bank)]
    hip_axis = np.array([q @ X for q in rotations])
    # The camera is a loose guide to framing. Do not copy camera bob or
    # a downward head turn into both hips and the supporting leg.
    lens = smooth(eye, 5.0)
    guide = lens - front * (0.270 + 0.218 * down**6 + 0.654 * np.sin(lean))[:, None]
    hips = 0.79 * (com - 0.118 * front) + 0.21 * guide

    # Keep the brow behind the lens in the deep downward looks.
    def clear_lens(p):
        extra = 0.064 - 0.089 * down**3
        excess = ((p - guide) * front).sum(axis=1) - extra
        return p - front * positive(excess, 0.040)[:, None]

    hips = clear_lens(hips)

    def solve(p):
        ceiling = []
        for side, h in SIDES:
            a = ankles[side] - 0.113 * h * hip_axis
            reach = (leg_length - 0.010) ** 2 - ((p[:, :2] - a[:, :2]) ** 2).sum(axis=1)
            ceiling.append(a[:, 2] + np.sqrt(np.maximum(0.01, reach)))
        top = np.minimum(*ceiling)
        target = np.minimum(
            com[:, 2] + ankle_height + 0.912 - 0.020 * brake - 0.012 * load, lens[:, 2] - 0.675
        )
        # Body settles under the new load, with the knee still free to bend.
        p[:, 2] = pelvis_height(top, target) - 0.014 * brake - 0.008 * load - 0.026 * strike
        return p

    solve(hips)
    # Estimate trunk and leg mass offsets in a first IK pass, then correct
    # the horizontal root below. A small camera term preserves POV framing.
    heads = [
        Quaternion(Z, a) @ Quaternion(X, max(-1.15, math.asin(z) * 0.86))
        for a, z in zip(gaze, view[:, 2])
    ]
    return {
        "hips": hips,
        "rotations": rotations,
        "solve": solve,
        "clear_lens": clear_lens,
        "heads": heads,
        "eye": eye,
        "floor": floor,
        "com": com,
        "yaw": yaw,
        "gaze": gaze,
        "view": view,
        "down": down,
        "lean": lean,
        "lead": lead,
        "bias": bias,
        "wrist": wrist,
        "load": load,
        "strike": strike,
        "right": right,
        "front": front,
        "lens": lens,
        "grade": grade,
        "brake": brake,
    }


def centre(p, wrist):
    """Approximate mass fractions with boots and jacket. Sum = 1."""
    root, head = p["Pelvis"][0], p["Head"][0]
    c = root.lerp(head, 0.46) * 0.47 + (head + p["Head"][1] @ (Z * 0.105)) * 0.08
    for s, h in SIDES:
        hip, knee, ankle = [p[k + s][0] for k in ("Thigh.", "Shin.", "Ankle.")]
        arm, elbow = p["Bicep." + s][0], p["Forearm." + s][0]
        end = wrist if h > 0 else p["Glove.L"][0]
        c += hip.lerp(knee, 0.44) * 0.10 + knee.lerp(ankle, 0.44) * 0.05
        c += (ankle + p["Ankle." + s][1] @ Vector((0, 0.07, -0.05))) * 0.02
        c += arm.lerp(elbow, 0.44) * 0.03 + elbow.lerp(end, 0.44) * 0.0175 + end * 0.0075
    return c


def refine(plan, poses):
    measured = np.array([centre(p, Vector(w)) for p, w in zip(poses, plan["wrist"])])
    shift = smooth(plan["com"] - measured, 5.0)
    shift[:, 2] = 0.0
    hips = plan["clear_lens"](plan["hips"] + 0.65 * shift)
    plan["hips"] = plan["solve"](hips)
    # A distant hand needs the whole trunk to follow. Move the pelvis
    # first, keeping the same boot locks. Re-test both reach ceilings.
    for _ in range(3):
        torso_motion(plan)
        stretch = plan["wrist"] - plan["rest"]
        length = np.linalg.norm(stretch, axis=1)
        travel = smooth(positive(length - 0.735, 0.045), 4.0)
        towards = stretch[:, :2] / np.maximum(np.linalg.norm(stretch[:, :2], axis=1), 0.08)[:, None]
        hips[:, :2] += 0.90 * smooth(towards * travel[:, None], 3.0)
        hips = plan["clear_lens"](hips)
        plan["hips"] = plan["solve"](hips)
    avoid_lens(plan)


def avoid_lens(plan):
    """Keep the intact hood, visor and brow welt outside every camera ray."""
    n = plan["floor"]
    a = np.array([q.inverted() @ Vector(v) for q, v in zip(plan["heads"], n)])
    # Support functions of the hood, face, goggles and respirator. Include
    # the actual raised piping along the brow, not just the head centre.
    extent = np.zeros(len(n))
    for y, z, rx, ry, rz in [
        (-0.021, 0.115, 0.160, 0.169, 0.191),
        (0.075, 0.105, 0.123, 0.103, 0.156),
        (0.147, 0.132, 0.134, 0.063, 0.066),
        (0.161, 0.052, 0.067, 0.042, 0.062),
    ]:
        extent = np.maximum(
            extent, a[:, 1] * y + a[:, 2] * z + np.linalg.norm(a * (rx, ry, rz), axis=1)
        )
    extent = np.maximum(
        extent,
        0.054 * a[:, 1]
        + 0.120 * a[:, 2]
        + 0.007
        + np.hypot(0.138 * a[:, 0], 0.106 * a[:, 1] + 0.093 * a[:, 2]),
    )

    def encroachment():
        neck = plan["hips"] + np.array([q @ Vector((0, 0.015, 0.654)) for q in plan["shells"]])
        return np.sum((neck - plan["eye"]) * n, axis=1) + extent

    def envelope(depth):
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(depth, 12, mode="edge"), 25)
        return (
            smooth(np.max(windows * np.exp(-0.5 * (np.arange(-12, 13) / 8.0) ** 2), axis=1), 2.0)
            * 1.045
        )

    # Move the pelvis back first, bending at both knees without changing
    # a planted foot. The remainder is a small tuck within the collar.
    torso_motion(plan)
    need = envelope(positive(encroachment() + 0.024, 0.016))
    hips = plan["hips"]
    hips[:, :2] -= n[:, :2] * positive(need - 0.029, 0.014)[:, None]
    plan["hips"] = plan["solve"](hips)
    torso_motion(plan)
    plan["tuck"] = n * envelope(positive(encroachment() + 0.020, 0.012))[:, None]


def torso_motion(plan):
    """Counter-rotation, clavicle travel, and damped response to axial load."""
    hip, yaw, lead = plan["hips"], plan["yaw"], plan["lead"]
    right, front = plan["right"], plan["front"]
    lean = plan["lean"]
    load, strike, bias = plan["load"], plan["strike"], plan["bias"]
    shoulder = hip + 0.231 * right + (0.586 * np.sin(lean))[:, None] * front
    shoulder[:, 2] += 0.586 * np.cos(lean)
    reach = smooth(ease((np.linalg.norm(plan["wrist"] - shoulder, axis=1) - 0.59) / 0.39), 3.0)
    # Opposite shoulder comes through with the swinging foot. Axial
    # loading lifts the right clavicle relative to the sinking trunk.
    twist = yaw - 0.125 * lead + 0.328 * reach + 0.048 * load
    bend = lean + 0.093 * reach + 0.060 * strike
    roll = 0.042 * bias + 0.024 * reach - 0.032 * load - 0.075 * strike
    shells = [
        Quaternion(Z, a) @ Quaternion(X, -b) @ Quaternion(Y, c)
        for a, b, c in zip(twist, bend, roll)
    ]
    rest = hip + np.array([q @ Vector((0.231, 0, 0.586)) for q in shells])
    arm = plan["wrist"] - rest
    span = np.linalg.norm(arm, axis=1)
    # Move the shoulder before the elbow reaches the flat IK singularity.
    protract = 0.024 + positive(span - 0.708, 0.045) - positive(0.303 - span, 0.10) * 0.46
    clavicle = smooth(arm * (protract / np.maximum(span, 0.05))[:, None], 2.0)
    shoulder = rest + clavicle
    shoulder[:, 2] += 0.010 * load + 0.052 * strike
    delta = plan["wrist"] - shoulder
    dist = np.linalg.norm(delta, axis=1)
    shoulder += delta * (positive(dist - 0.698, 0.014) / np.maximum(dist, 0.05))[:, None]
    # Left hand counterbalances with a short inertial lag.
    swing = response(0.196 * lead - 0.045 * load, 16.0, 0.84)
    plan.update(shells=shells, shoulder=shoulder, swing=swing, rest=rest)


def elbow_path(plan, upper, lower):
    """Select a continuous swivel around the moving shoulder-to-wrist axis.

    Work in a parallel-transported frame so the cost of changing swivel
    does not penalise the wrist trajectory itself. The discrete solve
    anticipates a retraction instead of flipping on a pole singularity.
    """
    arm = plan["wrist"] - plan["shoulder"]
    length = np.linalg.norm(arm, axis=1)
    d = arm / length[:, None]
    u = Vector(d[0]).orthogonal().normalized()
    basis = [u]
    for a, b in itertools.pairwise(d):
        u = Vector(a).rotation_difference(Vector(b)) @ u
        u = (u - Vector(b) * u.dot(Vector(b))).normalized()
        basis.append(u)
    basis = np.array(basis)
    across = np.cross(d, basis)
    along = (upper**2 + length**2 - lower**2) / (2 * length)
    radius = np.sqrt(np.maximum(0.0, upper**2 - along**2))
    center = plan["shoulder"] + d * along[:, None]
    step = math.pi / 60
    angle = np.arange(120) * step
    pole = (
        basis[:, None, :] * np.cos(angle)[None, :, None]
        + across[:, None, :] * np.sin(angle)[None, :, None]
    )
    elbows = center[:, None, :] + radius[:, None, None] * pole
    shell = np.array([q.to_matrix() for q in plan["shells"]])
    local = np.einsum("fij,fik->fjk", shell, (elbows - plan["hips"][:, None, :]).transpose(0, 2, 1))
    x, y, z = local.transpose(1, 0, 2)
    # Rounded cross-section of parka plus an elbow's radius. Encourage
    # a lower elbow when carrying, and raise it for the overhead plant.
    side = np.sqrt((x / 0.330) ** 2 + (y / 0.265) ** 2)
    carry = ease((0.44 - (arm * plan["front"]).sum(axis=1)) / 0.34)[:, None]
    cost = -x + 0.64 * y + (0.17 + 0.77 * carry) * z
    cost += 12 * np.maximum(0, 1 - side) ** 2 + 7 * np.maximum(0, 0.33 - x) ** 2
    cost += 1.5 * np.maximum(0, z - 0.55) ** 2 * carry
    # Shortest path on a circular grid of swivel angles, 3 degrees per
    # cell. The last convolution removes angular quantisation only.
    indices = (np.arange(120)[None, :] + np.arange(-2, 3)[:, None]) % 120
    penalty = (0.019 * np.arange(-2, 3) ** 2)[:, None]
    score = cost[0]
    back = np.empty(cost.shape, dtype=np.int16)
    columns = np.arange(120)
    for i in range(1, len(cost)):
        trial = score[indices] + penalty
        chosen = np.argmin(trial, axis=0)
        score = cost[i] + trial[chosen, columns]
        back[i] = indices[chosen, columns]
    path = np.empty(len(cost), dtype=np.int16)
    path[-1] = np.argmin(score)
    for i in range(len(path) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    swivel = smooth(np.unwrap(step * path), 4.0)
    return basis * np.cos(swivel)[:, None] + across * np.sin(swivel)[:, None]


def brace_right_arm(plan):
    """Open the elbow across the second plant, then relax into the pull.

    Apply only to the final arm solve so the support and lens constraints
    are identical on the rest of the rig. The wrist stays on the axe.
    """
    plant = ANCHORS[1]["frame"]
    t = np.arange(1, len(plan["wrist"]) + 1) - plant
    weight = ease((t + 18) / 18.0) * ease((31 - t) / 31.0)
    for i in np.flatnonzero(weight):
        axis = Vector(plan["wrist"][i] - plan["shoulder"][i]).normalized()
        plan["elbow"][i] = Quaternion(axis, -0.49 * weight[i]) @ Vector(plan["elbow"][i])
        plan["shoulder"][i] += weight[i] * (0.048 * plan["right"][i] + np.array((0.0, 0.0, 0.037)))
