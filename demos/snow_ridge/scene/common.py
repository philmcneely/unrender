"""Shared coordinates and helpers, Blender 5.1 Python only."""

import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parent.parent
GUIDE = json.loads((ROOT / "data" / "guide.json").read_text())
ANCHORS = GUIDE["anchors"]


def cam_pose(f):
    p = GUIDE["poses"][min(1799, max(0, int(f) - 1))]
    return Vector(p[:3]), Quaternion(p[3:])


def ray(f, x, y):
    F, cx, cy, k1, k2 = GUIDE["original"]
    a, b = (x * 0.6 - cx) / F, (cy - y * 0.6) / F
    rho = math.hypot(a, b)
    t = rho
    for i in range(8):
        t -= (t * (1 + k1 * t * t + k2 * t**4) - rho) / (1 + 3 * k1 * t * t + 5 * k2 * t**4)
    r = math.sin(t) / rho if rho else 1.0
    return cam_pose(f)[1] @ Vector((a * r, b * r, -math.cos(t)))


def project(f, point):
    c, q = cam_pose(f)
    v = q.inverted() @ (Vector(point) - c)
    if v.z >= 0:
        return None
    F, cx, cy, k1, k2 = GUIDE["original"]
    d = math.hypot(v.x, v.y)
    t = math.atan2(d, -v.z)
    s = F * t * (1 + k1 * t * t + k2 * t**4) / d if d else 0
    return ((cx + v.x * s) / 0.6, (cy - v.y * s) / 0.6)


def coll(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def link(collection, name, datablock=None):
    o = bpy.data.objects.new(name, datablock)
    collection.objects.link(o)
    return o


def mesh(collection, name, verts, faces, mat=None, smooth=True):
    m = bpy.data.meshes.new(name)
    m.from_pydata(
        verts.tolist() if isinstance(verts, np.ndarray) else verts,
        [],
        faces.tolist() if isinstance(faces, np.ndarray) else faces,
    )
    m.update()
    if mat is not None:
        m.materials.append(mat)
    if smooth:
        m.polygons.foreach_set("use_smooth", np.ones(len(m.polygons), dtype=np.bool_))
    return link(collection, name, m)


def material(name, color, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    rgba = (*color[:3], 1.0)
    m.diffuse_color = rgba
    bs.inputs["Base Color"].default_value = rgba
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    return m


def attach(obj, parent):
    obj.parent = parent
    obj.matrix_parent_inverse = Matrix.Identity(4)
    return obj


def key(obj, f, loc=None, quat=None):
    if loc is not None:
        obj.location = loc
        obj.keyframe_insert(data_path="location", frame=f)
    if quat is not None:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = quat
        obj.keyframe_insert(data_path="rotation_quaternion", frame=f)
    return obj


def body_track(f):
    # Approximate centre of mass along the trail from a first pass of the rig.
    # Gives a smooth path for the observer dolly and for relaxed pole carrying.
    heights = (
        -1.64,
        -1.44,
        -1.26,
        -1.11,
        -0.73,
        -0.62,
        -0.3,
        -0.01,
        0.1,
        0.48,
        0.74,
        1.03,
        1.14,
        1.60,
        1.99,
        2.39,
        2.79,
        3.01,
        3.26,
        3.42,
        3.4,
        3.7,
        3.76,
        3.81,
        3.83,
        3.85,
        4.04,
        4.1,
        4.19,
        4.13,
        4.23,
    )
    return float(np.interp(f, np.arange(len(heights)) * 60 + 1, heights))
