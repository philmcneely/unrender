"""Render an inclusive range from one of the four baked cameras."""

import bpy

from . import quality


def open_scene(output):
    path = output / "Snow_Ridge.blend"
    if not path.is_file():
        raise FileNotFoundError(f"Run the build stage first. Missing {path}")
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    if (scene.frame_start, scene.frame_end, scene.render.fps, scene.render.fps_base) != (
        1,
        900,
        30,
        1,
    ):
        raise ValueError("Expected the 900-frame Snow Ridge scene at 30 fps")
    return scene


def use_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
        except (TypeError, RuntimeError):
            continue
        if any(d.type == backend for d in prefs.devices):
            for device in prefs.devices:
                device.use = device.type == backend
            return True
    return False


def render(output, first, last, *, camera, samples, cpu, overwrite):
    scene = open_scene(output)
    quality.configure(scene, samples=samples)
    gpu = not cpu and use_gpu()
    scene.cycles.device = "GPU" if gpu else "CPU"
    scene.cycles.denoising_use_gpu = gpu
    scene.camera = next(
        o for o in scene.objects if o.type == "CAMERA" and o.name.startswith(camera + " ")
    )
    scene.frame_start, scene.frame_end = first, last
    folder = output / "frames"
    folder.mkdir(exist_ok=True)
    scene.render.filepath = str(folder / (camera + "####"))
    scene.render.use_overwrite = overwrite
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    bpy.ops.render.render(animation=True)
