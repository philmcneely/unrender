"""Static, low camera on the last plant. It never drives the dynamics."""

import bpy
from mathutils import Vector

from .common import ANCHORS, link


def build(ctx):
    col = ctx.pov.users_collection[0]
    cam = bpy.data.cameras.new("D  |  Last impact")
    o = link(col, "D  |  Spike   •   snow detail", cam)
    cam.display_size = 0.036
    cam.lens = 68.0
    cam.clip_start = 0.015
    cam.clip_end = 16000.0
    p = Vector(ANCHORS[-1]["location"])
    o.location = p + Vector((0.232, -0.41, 0.244))
    direction = p + Vector((-0.016, 0.021, 0.018)) - o.location
    o.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    ctx.detail = o
