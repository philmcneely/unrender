"""Rasterize selected edge loops in Eevee, with a surface group in the blue channel."""

import bpy
import numpy as np
from mathutils import Vector

from .drawing import coefficients

WIDTH = 2304
LENS = 13.0


def ticks(axis, delta):
    # All integer isolines coincide with original edge loops, even where the sampling changes.
    picks = [0]
    for i in range(1, len(axis)):
        if abs(axis[i] - axis[picks[-1]]) > delta:
            picks.append(i)
    if picks[-1] != len(axis) - 1:
        picks.append(len(axis) - 1)
    return np.interp(np.arange(len(axis)), picks, np.arange(len(picks)))


def classify(o):
    group = o.users_collection[0].name[:2]
    idx = {"02": 1, "04": 2, "05": 4, "06": 5, "07": 6, "08": 7, "CO": 8}.get(group, 9)
    if "Great west face" in o.name:
        idx = 3
    if "Glacier" in o.name:
        idx = 11
    if group == "02" and "Firn" not in o.name:
        idx = 12 if o.name.startswith("05") else 10
    return idx


def prepare():
    s = bpy.context.scene
    r = s.render
    c = s.camera.data
    params = coefficients(s)
    c.type = "PERSP"
    c.lens = LENS
    c.sensor_fit = "HORIZONTAL"
    c.sensor_width = 36.0
    r.engine = "BLENDER_EEVEE"
    s.eevee.taa_render_samples = 1
    r.use_compositing = False
    r.use_sequencer = False
    r.use_motion_blur = False
    r.film_transparent = True
    r.resolution_x = WIDTH
    r.resolution_y = r.resolution_x * 9 // 16
    r.resolution_percentage = 100
    r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    r.image_settings.color_mode = "RGB"
    r.image_settings.exr_codec = "ZIP"
    s.world = bpy.data.worlds.new("Void")
    s.world.color = (0, 0, 0)
    mat = bpy.data.materials.new("Projection | wire coordinates")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    def N(a):
        return nt.nodes.new("ShaderNode" + a)

    def link(a, b):
        nt.links.new(a, b)

    at = N("Attribute")
    at.attribute_name = "FlowUV"
    sep = N("SeparateXYZ")
    link(at.outputs["Vector"], sep.inputs[0])
    norm = N("NewGeometry")
    h = N("VectorMath")
    h.operation = "DOT_PRODUCT"
    h.inputs[1].default_value = Vector((0.80, -0.29, 0.64)).normalized()
    link(norm.outputs["Normal"], h.inputs[0])
    level = N("Math")
    level.operation = "MULTIPLY_ADD"
    link(h.outputs[1], level.inputs[0])
    level.inputs[1].default_value = 0.42
    level.inputs[2].default_value = 0.5
    pool = N("Math")
    pool.operation = "ADD"
    link(sep.outputs[2], pool.inputs[0])
    link(level.outputs[0], pool.inputs[1])
    rgb = N("CombineXYZ")
    link(pool.outputs[0], rgb.inputs[2])
    for j in (0, 1):
        wrap = N("Math")
        wrap.operation = "FLOORED_MODULO"
        wrap.inputs[1].default_value = 8.0
        link(sep.outputs[j], wrap.inputs[0])
        link(wrap.outputs[0], rgb.inputs[j])
    sh = N("Emission")
    link(rgb.outputs[0], sh.inputs[0])
    link(sh.outputs[0], N("OutputMaterial").inputs[0])
    s.view_layers[0].material_override = mat
    for o in s.objects:
        if o.type == "LIGHT":
            o.hide_render = True
        if o.type != "MESH":
            continue
        m = o.data
        for slot in o.material_slots:
            slot.material = mat
        if not len(o.material_slots):
            m.materials.append(mat)
        if "FlowUV" in m.attributes:
            continue
        idx = classify(o)
        n = len(m.vertices)
        if not len(m.polygons):
            continue
        cmax = max(m.polygons[0].vertices) - 1
        has_grid = idx in [1, 2, 3, 11] or (
            idx in [4, 5, 6, 7]
            and cmax >= 5
            and min(m.polygons[0].vertices) == 0
            and n >= cmax * 3
            and len(m.polygons[0].vertices) == 4
            and n % cmax <= 2
        )
        if has_grid:
            w = cmax
            ny = (n + w - 1) // w
            u = np.arange(w, dtype="f")
            v = np.arange(ny, dtype="f")
            if idx == 1:
                pos = np.empty((n, 3), "f")
                m.vertices.foreach_get("co", pos.ravel())
                u = ticks(pos[:w, 0], 0.057)
                v = ticks(pos[::w, 1], 0.058)
            elif idx in [2, 3, 11]:
                # Real ranges use different numbers of columns and rows.
                u /= 9 if idx == 3 else 7
                v /= 7 if idx == 3 else 6
            else:
                u /= max(1, w // 15)
                v /= max(1, ny // 24)
            a = np.empty((ny, w, 3), "f")
            a[:, :, 0] = u
            a[:, :, 1] = v[:, None]
            a = a.reshape(-1, 3)[:n]
            domain = "POINT"
        else:
            nl = len(m.loops)
            a = np.zeros((nl, 3), "f")
            starts = np.empty(len(m.polygons), "i")
            m.polygons.foreach_get("loop_start", starts)
            lengths = np.diff(np.r_[starts, nl])
            q = starts[lengths == 4]
            a[:, 0:2] = 0.5
            for j, uv in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                a[q + j, :2] = uv
            domain = "CORNER"
        a[:, 2] = idx
        m.attributes.new("FlowUV", "FLOAT_VECTOR", domain).data.foreach_set("vector", a.ravel())
        m.update()
    return params
