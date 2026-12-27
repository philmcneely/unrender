"""48 kHz production sound. Render VSE only in the delivery scene."""

import wave

import numpy as np

LENGTH = 30
RATE = 48_000


def waveform(path):
    with wave.open(str(path), "rb") as src:
        assert src.getnchannels() == 2 and src.getsampwidth() == 2
        assert src.getframerate() == RATE and src.getnframes() == LENGTH * RATE, path
        return (
            np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
            .reshape(-1, 2)
            .astype(np.float32)
            / 32768.0
        )


STEMS = [
    ("Breath.wav", "01  ·  Breath   /   glottis + airway"),
    ("Wind.wav", "02  ·  Wind   /   head and gusts"),
    ("Contacts.wav", "03  ·  Ice axe, boots and clothes"),
]


def insert(scene, audio, entries, pack=False, first=1, channel=1):
    sound_strips = []
    strips = scene.sequence_editor_create().strips
    for i, (file, label) in enumerate(entries):
        path = audio / file
        if not path.is_file():
            raise FileNotFoundError(path)
        strip = strips.new_sound(
            name=label, filepath=str(path), channel=channel + i, frame_start=first
        )
        strip.show_waveform = True
        assert int(strip.content_duration) == LENGTH * scene.render.fps, (
            strip.content_duration,
            file,
        )
        if pack:
            strip.sound.pack()
            assert strip.sound.packed_file and strip.sound.packed_file.size == path.stat().st_size
            strip.sound.filepath = "//audio/" + path.name
        sound_strips.append(strip.name)
    return sound_strips


def pack_scene(scene, audio):
    # Only sound strips. Never let the VSE replace the camera render.
    mix = sum(waveform(audio / file) for file, _ in STEMS)
    master = waveform(audio / "Ascent.wav")
    peak = float(np.max(abs(mix)))
    mae = float(np.mean(abs(master - mix)))
    if peak > 1.001 or mae > 0.0005:
        raise ValueError(f"Check gains or sum of stems ({peak}, {mae})")
    names = insert(scene, audio, STEMS, pack=True)
    scene.render.use_sequencer = False
    scene.sync_mode = "AUDIO_SYNC"
    scene.render.ffmpeg.audio_mixrate = RATE
    scene.render.ffmpeg.audio_channels = "STEREO"
    return {"names": names, "samples": len(mix), "peak": peak, "error_from_master": mae}


def movie_sound(scene, audio, first=1, channel=10):
    settings = scene.render.ffmpeg
    settings.audio_codec = "AAC"
    settings.audio_bitrate = 256
    settings.audio_mixrate = RATE
    settings.audio_channels = "STEREO"
    return insert(scene, audio, [("Ascent.wav", "Ascent  /  Mix")], first=first, channel=channel)
