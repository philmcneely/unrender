"""Shared image I/O, projection onto the calibrated camera and wipe timing."""

from math import atan2, hypot
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from scene.common import cam_pose

W, H = 1280, 720
MESH_RANGES = ((207, 331, "Equipment geometry"), (616, 790, "Mountain geometry"))
NOTE_RANGES = (
    (26, 162, "Long shadows"),
    (174, 343, "Crampon tracks"),
    (351, 476, "The crust breaks"),
    (485, 615, "Sound from motion"),
    (625, 811, "A ridge from 37 points"),
)


def coefficients(scene):
    return [getattr(scene.camera.data, f"fisheye_polynomial_k{i}") for i in range(5)]


def sat(x):
    return np.clip(x, 0.0, 1.0)


def ease(x):
    u = min(1.0, max(0.0, x))
    return u * u * u * (10 + u * (6 * u - 15))


def fade(f, lo, hi, span):
    return ease((f - lo) / span) * ease((hi - f) / span)


def project(f, point, params):
    p, q = cam_pose(2 * f - 1)
    q.normalize()
    v = q.inverted() @ (Vector(point) - p)
    l = hypot(v.x, v.y)
    angle = atan2(l, -v.z)
    t = angle * 17
    for _ in range(4):
        t -= (angle + sum(c * t**j for j, c in enumerate(params))) / sum(
            (j + 1) * c * t**j for j, c in enumerate(params[1:])
        )
    g = t * W / 36 / max(l, 1e-8)
    return W / 2 + v.x * g, H / 2 - v.y * g


def read(p):
    a = bpy.data.images.load(str(p), check_existing=False)
    if p.suffix.lower() == ".png":
        a.colorspace_settings.name = "Non-Color"
    w, h = a.size
    rgb = np.empty((h, w, 4), "f")
    a.pixels.foreach_get(rgb.ravel())
    bpy.data.images.remove(a)
    return rgb[::-1]


def save(p, rgb, alpha=None):
    p = Path(p)
    h, w = rgb.shape[:2]
    page = bpy.data.images.new(
        "Frame", width=w, height=h, alpha=alpha is not None, float_buffer=False
    )
    page.colorspace_settings.name = "Non-Color"
    page.alpha_mode = "STRAIGHT"
    v = np.ones((h, w, 4), "f")
    v[:, :, :3] = np.clip(rgb[::-1] / 255.0, 0, 1)
    if alpha is not None:
        v[:, :, 3] = sat(alpha[::-1])
    page.pixels.foreach_set(v.ravel())
    page.filepath_raw = str(p)
    page.file_format = "PNG"
    page.save()
    bpy.data.images.remove(page)


def over(img, c, a):
    img += (np.asarray(c, dtype="f") - img) * np.asarray(a, dtype="f")[..., None]


def split(f):
    # A floating edge travels only when the camera has room for the reveal.
    if 207 <= f <= 331:
        return W + 4 - (0.521 * W + 5) * ease((f - 207) / 45) + 0.160 * W * ease((f - 251) / 38) + (
            0.361 * W + 5
        ) * ease((f - 299) / 32), 1
    if 616 <= f <= 790:
        return -4 + (0.444 * W + 4) * ease((f - 616) / 57) + 0.159 * W * ease((f - 663) / 73) - (
            0.603 * W + 4
        ) * ease((f - 733) / 57), -1
    return -4, -1
