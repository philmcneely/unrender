"""Assemble and bake the editable scene without rendering a frame."""

from time import perf_counter
from types import SimpleNamespace

import bpy
from mathutils import Vector

from . import (
    acoustics,
    axe,
    boots,
    clock30,
    cloth,
    daylight,
    detail,
    finish,
    glove,
    grade,
    human,
    impacts,
    mountains,
    movement,
    optics,
    photography,
    quality,
    ridge,
    snowshader,
    soundtrack,
)


def camera_view(camera):
    bpy.context.view_layer.objects.active = camera
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            view = area.spaces.active
            view.overlay.show_overlays = False
            view.clip_start = 0.012
            view.clip_end = 16000
            view.shading.type = "SOLID"
            view.shading.color_type = "MATERIAL"
            view.camera = camera
            view.region_3d.view_perspective = "CAMERA"
            view.region_3d.view_camera_zoom = 8
            view.region_3d.view_location = Vector((0, 1.65, 2.1))
            view.region_3d.view_distance = 3.0


def build(output, mute=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.name = "Snow Ridge"
    scene.render.engine = "CYCLES"
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.fps, scene.render.fps_base = clock30.FPS, 1.0
    # Build in observation ticks, then move the keys onto the output timeline.
    scene.frame_start, scene.frame_end = 1, 2 * clock30.COUNT
    scene.render.filepath = "//frames/POV_"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    ctx = SimpleNamespace(scene=scene)
    optics.create(ctx)
    for module in (
        detail,
        daylight,
        snowshader,
        ridge,
        mountains,
        axe,
        glove,
        boots,
        movement,
        human,
        cloth,
        impacts,
    ):
        start = perf_counter()
        module.build(ctx)
        print(f"{module.__name__} built in {perf_counter() - start:.1f}s", flush=True)

    finish.calibrate(scene)
    grade.apply(scene)
    photography.build(scene)
    quality.configure(scene)
    scene.camera = ctx.pov
    camera_view(ctx.pov)
    clock30.conform(scene)
    if not mute:
        acoustics.render(output / "audio")
        soundtrack.pack_scene(scene, output / "audio")
    output.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "Snow_Ridge.blend"), compress=True)
