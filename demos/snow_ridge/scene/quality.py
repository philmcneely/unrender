"""One shared Cycles configuration for F12 and for the review movie."""

import bpy

WIDTH = 1280
SAMPLES = 12
BOUNCES = 4
SHUTTER = 0.10


def configure(scene, width=WIDTH, samples=SAMPLES, bounces=BOUNCES, shutter=SHUTTER, preview=True):
    scene.render.fps = 30
    scene.render.fps_base = 1.0
    c = scene.cycles
    c.samples = samples
    c.max_bounces = bounces
    c.diffuse_bounces = min(bounces, 3)
    c.transmission_bounces = min(bounces, 4)
    c.filter_width = 1.22
    c.glossy_bounces = min(bounces, 2)
    c.use_adaptive_sampling = samples > 24
    c.adaptive_threshold = 0.025
    c.adaptive_min_samples = min(16, samples)
    c.use_animated_seed = False
    c.seed = 0
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.blur_glossy = 0.75
    c.sample_clamp_indirect = 2.35
    c.sample_clamp_direct = 10.0
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_quality = "HIGH"
    c.denoising_prefilter = "ACCURATE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_use_gpu = True
    c.use_light_tree = False
    scene.world.cycles.sampling_method = "NONE"
    for m in bpy.data.materials:
        if getattr(m, "displacement_method", None) == "DISPLACEMENT" and preview:
            m["review_displacement"] = "DISPLACEMENT"
            m.displacement_method = "BUMP"
        elif not preview and m.get("review_displacement"):
            m.displacement_method = m["review_displacement"]
    r = scene.render
    r.use_persistent_data = True
    r.resolution_percentage = 100
    r.resolution_x = width
    r.resolution_y = round(width * 9 / 16)
    r.use_motion_blur = bool(shutter)
    r.motion_blur_position = "CENTER"
    r.motion_blur_shutter = shutter if shutter else 0.32
    r.image_settings.compression = 24
