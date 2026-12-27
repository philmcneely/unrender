"""Produce transparent layers on the same timeline as the rendered POV frames."""

from pathlib import Path
from tempfile import TemporaryDirectory

from scene.render import open_scene

from .drawing import MESH_RANGES, NOTE_RANGES


def missing(folder, prefix, ranges, first, last, overwrite):
    folder.mkdir(exist_ok=True, parents=True)
    return [
        frame
        for start, end, _ in ranges
        for frame in range(max(start, first), min(last, end) + 1)
        if overwrite or not (folder / f"{prefix}{frame:04}.png").is_file()
    ]


def overlays(output, first, last, *, overwrite):
    from . import measure, notes, weave

    panels = missing(output / "notes", "en", NOTE_RANGES, first, last, overwrite)
    wires = missing(output / "mesh", "m", MESH_RANGES, first, last, overwrite)
    with TemporaryDirectory(dir=output) as folder:
        temp = Path(folder)
        if panels:
            if not (output / "audio" / "Contacts.wav").exists():
                raise FileNotFoundError(
                    "The sound diagram needs the audio stems. Build without --mute."
                )
            data = measure.measure(open_scene(output), temp)
            notes.render(panels, output / "notes", temp, output / "audio", data)
        if wires:
            # Reset every override from the boot profile, leaving the saved scene intact.
            open_scene(output)
            weave.render(wires, output / "mesh", temp)
