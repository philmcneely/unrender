"""Encode one continuous POV shot and optional overlays using the Blender sequencer."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy

from scene.clock30 import COUNT, FPS
from scene.soundtrack import movie_sound

from .drawing import MESH_RANGES, NOTE_RANGES, H, W
from .duration import align_shot


def sequence(editor, folder, prefix, channel, start, end, title):
    paths = [folder / f"{prefix}{frame:04}.png" for frame in range(start, end + 1)]
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Incomplete sequence. Missing {path}")
    layer = editor.strips.new_image(title, str(paths[0]), channel, start)
    for path in paths[1:]:
        layer.elements.append(path.name)
    layer.duration = len(paths)
    if channel > 2:
        layer.blend_type = "ALPHA_OVER"
        layer.alpha_mode = "STRAIGHT"
    assert layer.left_handle == start and layer.right_handle == end + 1


def encode(output, annotated=False, mute=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, COUNT
    r = scene.render
    r.fps, r.fps_base = FPS, 1.0
    r.resolution_x, r.resolution_y = W, H
    r.resolution_percentage = 100
    r.use_sequencer = True
    r.use_compositing = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    editor = scene.sequence_editor_create()
    r.image_settings.media_type = "VIDEO"
    r.image_settings.file_format = "FFMPEG"
    r.image_settings.color_mode = "RGB"
    r.ffmpeg.format = "MPEG4"
    r.ffmpeg.codec = "H264"
    r.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
    r.ffmpeg.ffmpeg_preset = "GOOD"
    r.ffmpeg.gopsize = FPS
    r.ffmpeg.use_max_b_frames = False
    r.ffmpeg.audio_codec = "NONE"
    if not mute:
        movie_sound(scene, output / "audio", channel=1)
    sequence(editor, output / "frames", "A", 2, 1, COUNT, "POV")
    if annotated:
        for start, end, title in MESH_RANGES:
            sequence(editor, output / "mesh", "m", 3, start, end, title)
        for start, end, title in NOTE_RANGES:
            sequence(editor, output / "notes", "en", 4, start, end, title)
    dest = output / ("Snow_Ridge_EN.mp4" if annotated else "Ascent.mp4")
    with TemporaryDirectory(dir=output) as tmp:
        r.filepath = str(Path(tmp) / "film_")
        bpy.ops.render.render(animation=True)
        (movie,) = Path(tmp).glob("*.mp4")
        if not mute:
            align_shot(movie)
        movie.replace(dest)
    print(f"Saved {dest}")
