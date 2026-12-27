"""Match the edit duration to the animated shot, retaining entire AAC packets.

Blender's ISO BMFF export can include 768 padding samples in the
sound track presentation time. Preserve mdat and the media timelines exactly.
Only handles this encoder's v0 movie with one simple edit per track.
"""

import os
from pathlib import Path
from struct import pack_into, unpack_from


def align_shot(path):
    path = Path(path)
    raw = bytearray(path.read_bytes())

    def u32(pos):
        return unpack_from(">I", raw, pos)[0]

    def children(bounds, kind):
        pos, end = bounds
        boxes = []
        while pos + 8 <= end:
            size = u32(pos)
            if size < 8 or size > end - pos:
                return []
            if raw[pos + 4 : pos + 8] == kind:
                boxes.append((pos + 8, pos + size))
            pos += size
        return boxes

    def one(bounds, kind):
        values = children(bounds, kind)
        if len(values) != 1:
            raise ValueError(kind)
        return values[0]

    try:
        movie = one((0, len(raw)), b"moov")
        hdr = one(movie, b"mvhd")[0]
        if raw[hdr] or u32(hdr + 12) != 1000 or u32(hdr + 16) != 30016:
            return
        tracks = children(movie, b"trak")
        if len(tracks) != 2:
            return
        durations = {}
        for track in tracks:
            media = one(track, b"mdia")
            handler = one(media, b"hdlr")[0] + 8
            kind = bytes(raw[handler : handler + 4])
            th = one(track, b"tkhd")[0]
            edit = one(one(track, b"edts"), b"elst")[0]
            if raw[th] or raw[edit] or u32(edit + 4) != 1 or u32(edit + 16) != 65536:
                return
            durations[kind] = (th + 20, edit + 8)
        if set(durations) != {b"vide", b"soun"}:
            return
        if any(u32(p) != 30000 for p in durations[b"vide"]):
            return
        if any(u32(p) != 30016 for p in durations[b"soun"]):
            return
        if u32(durations[b"soun"][1] + 4) != 1024:
            return
    except ValueError:
        return
    for p in (hdr + 16, *durations[b"soun"]):
        pack_into(">I", raw, p, 30000)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    print("30 s presentation. Retained the AAC tail inside the last packet.", flush=True)
