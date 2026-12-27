"""Fit inverse lens polynomial in millimetres. Cycles evaluates the camera rays natively."""

import math

import bpy
import numpy as np
from mathutils import Quaternion, Vector

from .common import GUIDE, body_track, cam_pose, coll, key, link


def lens(c):
    F, cx, cy, a, b = GUIDE["original"]
    r = np.linspace(0, np.hypot(cx, cy), 2000)
    rad = r * 36 / (2 * cx)
    s = r / F
    t = s.copy()
    for i in range(12):
        t -= (t * (1 + a * t * t + b * t**4) - s) / (1 + 3 * a * t * t + 5 * b * t**4)
    M = np.array([rad**p for p in range(1, 5)]).T
    co = np.linalg.lstsq(M, -t, rcond=None)[0]
    print("Optics: maximum angle residual", float(np.rad2deg(np.max(abs(M @ co + t)))), "degrees")
    c.type = "PANO"
    c.panorama_type = "FISHEYE_LENS_POLYNOMIAL"
    c.sensor_fit = "HORIZONTAL"
    c.sensor_width = 36
    c.sensor_height = 20.25
    c.lens = 14.76
    c.fisheye_fov = math.radians(145)
    for i, k in enumerate([0, *co]):
        setattr(c, "fisheye_polynomial_k" + str(i), float(k))
    c["ray_model"] = "COLMAP RADIAL_FISHEYE • inverse angular fit / 36 mm"
    c["horizontal_fov"] = 101.282


def create(ctx):
    c = coll("00  ·  Cameras   /   30 fps")
    dat = bpy.data.cameras.new("A  |  Calibrated lens")
    a = link(c, "A  |  Ascent   •   POV", dat)
    lens(dat)
    dat.display_size = 0.115
    dat.clip_start = 0.052
    dat.clip_end = 16000.0
    scene = bpy.context.scene
    scene.camera = ctx.pov = a
    previous = None
    for j, p in enumerate(GUIDE["poses"]):
        q = Quaternion(p[3:]).normalized()
        if previous is not None and q.dot(previous) < 0:
            q.negate()
        key(a, j + 1, p[:3], q)
        previous = q
    a.animation_data.action.name = "POV / 1800 solved views"
    dat2 = bpy.data.cameras.new("B  |  Traverse")
    b = link(c, "B  |  Traverse   •   observer", dat2)
    ctx.observer = b
    dat2.display_size = 0.16
    dat2.clip_start = 0.034
    dat2.clip_end = 16000
    dat2.lens = 28.0
    dat3 = bpy.data.cameras.new("C  |  High traverse")
    side = link(c, "C  |  East face   •   crest detail", dat3)
    ctx.third = side
    dat3.display_size = 0.15
    dat3.clip_start = 0.028
    dat3.clip_end = 16000
    dat3.lens = 30.0
    prev = [None, None]
    for f in [*range(1, 1801, 6), 1800]:
        p = sum((cam_pose(i)[0] for i in range(f - 25, f + 26, 5)), Vector((0, 0, 0))) / 11
        ph = f / 1800
        x = math.cos(ph * math.pi * 2)
        target = p + Vector((0.035, -0.345, 0))
        target.z = body_track(f) + 0.052
        eye = target + Vector(
            (-3.22 - 0.55 * x, 1.57 + 1.25 * math.sin(ph * 5.6), 1.59 + 0.43 * math.sin(ph * 6.28))
        )
        # The East Face camera stays uphill of the rock spur. The crest
        # and the last plant (frames 748 onward) are its subject.
        goal = target.copy()
        goal.y += 0.14
        goal.x += 0.085
        goal.z += 0.055
        eye2 = goal + Vector(
            (3.29 + 0.37 * math.cos(ph * 6.28), 1.70 + 0.61 * math.sin(ph * 6.28), 1.12)
        )
        eye2.y = max(eye2.y, 2.31)
        eye2.z = max(eye2.z, 2.82)
        for k, (ob, pos, aim) in enumerate([(b, eye, target), (side, eye2, goal)]):
            quat = (aim - pos).to_track_quat("-Z", "Y")
            if prev[k] is not None and quat.dot(prev[k]) < 0:
                quat.negate()
            key(ob, f, pos, quat)
            prev[k] = quat
    side.animation_data.action.name = "East face / upper ridge"
    b.animation_data.action.name = "Observer / arc"
    for n, t in [
        (1, "01 • Start"),
        (8, "T1"),
        (181, "Valley"),
        (241, "02 • Wall"),
        (481, "03 • Steps"),
        (507, "T2"),
        (601, "Crampons"),
        (674, "T3"),
        (721, "04 • Out of shade"),
        (820, "T4"),
        (835, "Load"),
        (901, "Crest"),
        (961, "05 • Traverse"),
        (1121, "Right peak"),
        (1201, "06 • Look down"),
        (1351, "Main summit"),
        (1441, "07 • Walk"),
        (1561, "Footprints"),
        (1799, "End"),
    ]:
        scene.timeline_markers.new(t, frame=n)
    scene.frame_set(820)
