"""Bake dense motion into subframe keys on a true 30 fps, 900-frame timeline."""

import math

import bpy
import numpy as np

FPS = 30
COUNT = 900


def conform(s):
    if s.render.fps == FPS and s.frame_end == COUNT:
        return
    assert s.frame_start == 1 and s.frame_end == 1800
    # All action slots, including shared cuff and cloth actions, exactly once.
    count = points = 0
    for action in bpy.data.actions:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for fc in bag.fcurves:
                        p = fc.keyframe_points
                        if not len(p):
                            continue
                        assert not len(fc.modifiers)
                        a = np.empty((len(p), 2), np.float32)
                        fields = {}
                        for prop in ["co", "handle_left", "handle_right"]:
                            p.foreach_get(prop, a.ravel())
                            a[:, 0] = 0.5 * (a[:, 0] + 1)
                            fields[prop] = a.copy()
                        for prop, q in fields.items():
                            p.foreach_set(prop, q.ravel())
                        fc.update()
                        count += 1
                        points += len(p)
    # The pressure attributes are stored in input sample units.
    groups = [g for g in bpy.data.node_groups if g.bl_idname == "GeometryNodeTree"]
    for g in groups:
        for n in list(g.nodes):
            if n.bl_idname != "GeometryNodeInputSceneTime":
                continue
            links = list(n.outputs["Frame"].links)
            if not links:
                continue
            n.location.x -= 260
            m = g.nodes.new("ShaderNodeMath")
            m.operation = "MULTIPLY_ADD"
            m.label = "Contact sample from scene time"
            m.location = (n.location.x + 214, n.location.y)
            m.inputs[1].default_value = 2.0
            m.inputs[2].default_value = -1.0
            for l in links:
                dest = l.to_socket
                g.links.remove(l)
                g.links.new(m.outputs[0], dest)
            g.links.new(n.outputs["Frame"], m.inputs[0])
    for marker in s.timeline_markers:
        marker.frame = math.ceil((marker.frame + 1) / 2)
    s.render.fps = FPS
    s.render.fps_base = 1.0
    s.frame_end = COUNT
    s.frame_step = 1
    s.render.motion_blur_shutter = 0.10
    s["rendering"] = f"Cycles / F12 / 1280 x 720 / {s.cycles.samples} spp / 30 fps / fisheye"
    s["timing"] = (
        "30 fps / 900 frames. Source survey uses two motion samples per picture. Contact tick = 2 * frame - 1."
    )
    s.frame_set(418)
    bpy.context.view_layer.update()
    print("Conform", count, "curves", points, "keys", s.frame_end, s.render.fps, flush=True)
