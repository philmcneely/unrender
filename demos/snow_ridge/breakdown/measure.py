"""Measure the animated meshes before replacing their materials for the profile pass."""

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from scene.common import ANCHORS, cam_pose, ray
from scene.mountains import WEST_CREST, WEST_RADIUS, WEST_TICK

from .drawing import coefficients, read


def fragments(s, o):
    """Project baked fragment centres into the contact plane near the last strike."""
    vs = o.data.vertices
    groups = np.arange(len(vs))
    for i, j in [e.vertices for e in o.data.edges]:
        if groups[i] != groups[j]:
            groups[groups == groups[i]] = groups[j]
    tags = np.unique(groups)
    assert len(tags) == o["Fragments"]
    starts = np.sort([np.where(groups == i)[0][0] for i in tags])
    count = np.diff(np.append(starts, len(vs)))
    assert (np.repeat(groups[starts], count) == groups).all()
    normal = np.array(ANCHORS[3]["normal"])
    right = np.cross([0, 1, 0], normal)
    right = right / np.linalg.norm(right)
    uv = []
    for t in range(410, 458):
        s.frame_set(t)
        obj = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        a = np.empty((len(vs), 3), "f")
        obj.data.vertices.foreach_get("co", a.ravel())
        p = np.add.reduceat(a, starts, axis=0) / count[:, None]
        plane = p @ np.array(obj.matrix_world)[:3, :3].T @ np.array([right, normal]).T
        uv.append(plane)
    return np.array(uv, dtype="f")


def boot_profile(s, out):
    """Ray cast eight snow cross sections and isolate the boot using its own side plane."""
    boot = bpy.data.objects["Boot • L"]
    firn = next(o for o in s.objects if "survey & boot channel" in o.name)
    s.frame_set(315)
    bpy.context.view_layer.update()
    M = boot.matrix_world.copy()
    L = M.to_scale().x
    U = M.to_quaternion().to_matrix()
    width = 0.484
    centre = Vector((0, 0.072, 0.122))
    h, w = 1170, 1440
    table = {}
    for t in [309, 311, 312, 313, 314, 315, 317, 319]:
        s.frame_set(t)
        bpy.context.view_layer.update()
        obj = firn.evaluated_get(bpy.context.evaluated_depsgraph_get())
        local = obj.matrix_world.inverted() @ M
        back = local.inverted()
        dr = (local.to_3x3() @ Vector((0, 0, -1))).normalized()
        ys = (np.arange(w) + 0.5 - w * 0.5) * width / w + centre.y
        rows = []
        for y in ys:
            hit, p, _, _ = obj.ray_cast(local @ Vector((0.043, y, 0.50)), dr, distance=2.0)
            if not hit:
                raise RuntimeError("off terrain")
            rows.append(h / 2 - ((back @ p).z - centre.z) * w / width)
        table[str(t)] = rows
    profile = {"profile": table, "scale_m": L * width / w}
    cam = bpy.data.cameras.new("Inspect • orthographic")
    cam.type = "ORTHO"
    cam.ortho_scale = width * L
    cam.clip_start = 0.01
    ob = bpy.data.objects.new("Left side", cam)
    s.collection.objects.link(ob)
    ob.matrix_world = (U @ Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0)))).to_4x4()
    ob.location = M @ (centre + Vector((0.75, 0, 0)))
    s.camera = ob
    for o in s.objects:
        if o.type in ("MESH", "LIGHT", "CURVE", "SURFACE", "CURVES"):
            o.hide_render = o.parent != boot
            if not o.hide_render:
                o.color = (
                    1 if any(q in o.name for q in ["Forged", "chassis", "wire", "fittings"]) else 0,
                    0,
                    0,
                    1,
                )

    r = s.render
    r.engine = "BLENDER_EEVEE"
    s.eevee.taa_render_samples = 1
    r.use_compositing = False
    r.use_sequencer = False
    r.use_motion_blur = False
    r.film_transparent = True
    r.resolution_percentage = 100
    r.resolution_x = w
    r.resolution_y = h
    r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    r.image_settings.color_mode = "RGBA"
    mat = bpy.data.materials.new("Boot | Local profile")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    def N(n):
        return nt.nodes.new("ShaderNode" + n)

    def link(a, b):
        nt.links.new(a, b)

    info = N("ObjectInfo")
    geom = N("NewGeometry")
    p = N("VectorMath")
    p.operation = "DOT_PRODUCT"
    link(geom.outputs["Normal"], p.inputs[0])
    p.inputs[1].default_value = U @ Vector((0.35, 0.4, 0.7)).normalized()
    m = N("Math")
    m.operation = "MULTIPLY_ADD"
    link(p.outputs[1], m.inputs[0])
    m.inputs[1].default_value = 0.5
    m.inputs[2].default_value = 0.5
    sep = N("SeparateXYZ")
    link(info.outputs["Color"], sep.inputs[0])
    c = N("CombineXYZ")
    link(m.outputs[0], c.inputs[0])
    link(N("CameraData").outputs["View Distance"], c.inputs[1])
    link(sep.outputs[0], c.inputs[2])
    sh = N("Emission")
    link(c.outputs[0], sh.inputs[0])
    link(sh.outputs[0], N("OutputMaterial").inputs[0])
    s.view_layers[0].material_override = mat
    for o in s.objects:
        if o.type == "MESH" and not o.hide_render:
            for slot in o.material_slots:
                slot.material = mat
    r.filepath = str(out / "P315.exr")
    bpy.ops.render.render(write_still=True)
    # Center of the skyline, as it is encoded in the original mesh.
    ob = next(o for o in s.objects if "Great west face" in o.name)
    me = ob.data
    pts = np.empty((len(me.vertices), 3), "f")
    me.vertices.foreach_get("co", pts.ravel())
    w = max(me.polygons[0].vertices) - 1
    verts = pts.reshape(-1, w, 3)
    start = verts.shape[0] - 277
    return profile, read(out / "P315.exr"), verts[start::8, ::7, :].copy()


def measure(scene, temp):
    sun = next(o for o in scene.objects if o.type == "LIGHT" and o.data.type == "SUN")
    alt = math.degrees(math.asin((sun.matrix_world.to_quaternion() @ Vector((0, 0, 1))).z))
    event = next(o for o in scene.objects if o.get("Primary frame") == 820)
    peaks = []
    origin = cam_pose(WEST_TICK)[0]
    for u, v in WEST_CREST:
        direction = ray(WEST_TICK, u, v)
        peaks.append(origin + direction * (WEST_RADIUS / math.hypot(direction.x, direction.y)))
    metrics = {
        "angle": alt,
        "peak": peaks,
        "hz": event["Solver (Hz)"],
        "broken": event["Broken bonds"],
        "bonds": event["Cohesive bonds"],
        "params": coefficients(scene),
    }
    grains = fragments(scene, event)
    profile, boot, face = boot_profile(scene, temp)
    return metrics, grains, profile, boot, face
