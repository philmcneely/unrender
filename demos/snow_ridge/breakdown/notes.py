"""Draw five animated English diagrams on transparent plates using Blender's text API."""

import itertools
import math
import wave
from math import cos, pi, sin
from pathlib import Path

import blf
import bpy
import imbuf
import numpy as np

from .drawing import NOTE_RANGES, H, W, ease, fade, over, project, read, sat, save


def font(system_name, fallback):
    system = Path("/System/Library/Fonts") / system_name
    bundled = Path(bpy.utils.system_resource("DATAFILES", path="fonts")) / fallback
    for path in (system, bundled):
        if path.is_file():
            face = blf.load(str(path))
            if face >= 0:
                return face
    return 0


def render(frames, notes, temp, audio_dir, measurements):
    metrics, grains, profile, boot, face = measurements
    shadow = 1 / math.tan(math.radians(metrics["angle"]))
    S = 2
    PW, PH = 384, 291
    L = 1280 - 40 - PW
    T = 720 - 42 - PH
    assert L > W * 0.66
    regular = font("SFNS.ttf", "Inter.woff2")
    strong = font("Supplemental/Arial Bold.ttf", "Inter.woff2")
    mono = font("Menlo.ttc", "DejaVuSansMono.woff2")
    wht = (248, 251, 254)
    paper = (225, 236, 241)
    sun = (255, 197, 110)
    gold = (255, 221, 153)
    blue = (123, 210, 233)
    mist = (158, 184, 199)
    dark = (8, 23, 37)
    edge = (110, 151, 174)
    yy, xx = np.ogrid[: PH * S, : PW * S]
    yy = yy.astype("f") / S
    xx = xx.astype("f") / S
    bg = np.empty((PH * S, PW * S, 3), "f")
    bg[:] = (9, 22, 34)
    bg += np.exp(-(((xx - 30.0) / 287) ** 2 + ((yy - 3.0) / 211) ** 2))[:, :, None] * np.array(
        [10, 16, 22], "f"
    )
    canvas = bg.copy()

    def pen(x, y, c, opacity):
        h, w = opacity.shape
        u = max(0, x)
        v = max(0, y)
        u1 = min(PW * S, x + w)
        v1 = min(PH * S, y + h)
        if u >= u1 or v >= v1:
            return
        dst = canvas[v:v1, u:u1]
        over(dst, c, opacity[v - y : v1 - y, u - x : u1 - x])

    def line(p, q, c=wht, w=1, op=1):
        if op < 0.0001:
            return
        x, y = p[0] * S, p[1] * S
        u, v = q[0] * S, q[1] * S
        b = w * S / 2 + 0.54
        l = math.floor(min(x, u) - b)
        t = math.floor(min(y, v) - b)
        xs = np.arange(l, math.ceil(max(x, u) + b) + 1, dtype="f")[None, :] - x
        ys = np.arange(t, math.ceil(max(y, v) + b) + 1, dtype="f")[:, None] - y
        e = sat((xs * (u - x) + ys * (v - y)) / max(0.001, (u - x) ** 2 + (v - y) ** 2))
        pen(l, t, c, sat(b - np.sqrt((xs - e * (u - x)) ** 2 + (ys - e * (v - y)) ** 2)) * op)

    def stroke(points, c=wht, w=1, op=1):
        for a, b in itertools.pairwise(points):
            line(a, b, c, w, op)

    def dot(x, y, r, c, op=1):
        line((x, y), (x, y), c, r * 2, op)

    def ring(x, y, r, c, w=0.9, op=1):
        x *= S
        y *= S
        r *= S
        a = math.floor(x - r - 4)
        b = math.floor(y - r - 4)
        Y, X = np.ogrid[b : int(y + r + 5), a : int(x + r + 5)]
        pen(a, b, c, sat(w * S * 0.5 + 0.5 - np.abs(np.hypot(X - x, Y - y) - r)) * op)

    def glow(x, y, r, c, op):
        a = int((x - r) * S)
        b = int((y - r) * S)
        Y, X = np.ogrid[b : int((y + r) * S) + 1, a : int((x + r) * S) + 1]
        pen(a, b, c, sat(1 - ((X / S - x) ** 2 + (Y / S - y) ** 2) / r**2) ** 3 * op)

    cache = {}

    def typography(msg, size, face, track):
        k = (msg, size, face, track)
        if k in cache:
            return cache[k]
        # Render each distinct line into an ImBuf once, retaining the exact glyph metrics.
        scale = S * 2
        blf.size(face, round(size * scale))
        dxs = [blf.dimensions(face, z)[0] + track * scale for z in msg]
        width = sum(dxs) - track * scale if track else blf.dimensions(face, msg)[0]
        tf = temp / "text.png"
        a = math.ceil(size * 1.23) * scale
        b = math.ceil(size * 0.44) * scale
        save(tf, np.zeros((a + b, (math.ceil(width / scale) + 6) * scale, 3), "f"))
        img = imbuf.load(str(tf))
        with blf.bind_imbuf(face, img):
            blf.size(face, round(size * scale))
            blf.color(face, 1, 1, 1, 1)
            tx = 2 * scale
            if track:
                for char, d in zip(msg, dxs):
                    blf.position(face, tx, b, 0)
                    blf.draw_buffer(face, char)
                    tx += d
            else:
                blf.position(face, tx, b, 0)
                blf.draw_buffer(face, msg)
        imbuf.write(img, filepath=str(tf))
        img.free()
        m = read(tf)[:, :, 0]
        tf.unlink()
        h, w = m.shape
        cache[k] = (m.reshape(h // 2, 2, w // 2, 2).mean((1, 3)), width / scale, a // 2)
        return cache[k]

    def label(x, y, msg, size=18, c=wht, font=regular, track=0, align="left", op=1):
        m, sw, ascent = typography(msg, size, font, track)
        if align == "center":
            x -= sw * 0.5
        elif align == "right":
            x -= sw
        if x < 0 or x + sw > PW - 10:
            raise ValueError((x, msg, sw))
        pen(round((x - 2) * S), round(y * S - ascent), c, m * op)

    def dotted(p, q, c=mist, op=0.62, dash=3):
        a, b = np.array(p), np.array(q)
        n = max(1, round(np.linalg.norm(b - a) / (dash * 2)))
        for i in range(n):
            line(a + (b - a) * i / n, a + (b - a) * (i + 0.46) / n, c, 0.92, op)

    def field(px, py, xend, yend, cols, rows):
        for i in range(1, cols):
            x = px + (xend - px) * i / cols
            line((x, py), (x, yend), edge, 0.6, 0.21)
        for i in range(1, rows):
            y = py + (yend - py) * i / rows
            line((px, y), (xend, y), edge, 0.6, 0.21)

    def stat(x, y, value, desc):
        label(x, y, value, 20.5, gold, strong)
        label(x, y + 17, desc, 13.5, mist)

    def terrain_fill(xs, ys, bottom, c, op):
        # Evenly sampled polygonal height plot with a soft fade at the lower edge.
        x0 = round(xs[0] * S)
        x1 = round(xs[-1] * S)
        t = math.floor(min(ys) * S)
        b = round(bottom * S)
        X = np.arange(x0, x1) / S
        Y = np.arange(t, b)[:, None]
        z = np.interp(X, xs, ys)[None, :] * S
        pen(x0, t, c, sat(Y - z + 0.5) * sat((b - Y) / (b - z + 0.1)) * op)

    def sunlight(frame, factor):
        theta = math.radians(metrics["angle"])
        h = 39.0
        d = h / math.tan(theta)
        x0 = 147.0
        ground = 166.0
        tip = (x0, ground - h)
        toe = (x0 + d, ground)
        field(24, 89, 360, ground, 11, 4)
        xx1 = [
            24,
            59,
            76,
            85,
            94,
            102,
            106,
            112,
            119,
            127,
            133,
            139,
            147,
            155,
            162,
            176,
            193,
            233,
            361,
        ]
        heights = ground - np.array(
            [0, 0, 3, 3, 8, 12, 13, 18, 20, 28, 32, 34, h, 22, 14, 4, 0, 0, 0]
        )
        terrain_fill(xx1, heights, 211, blue, 0.43)
        stroke(list(zip(xx1, heights)), ice, 1.5)
        line((x0 + 11, ground), (toe[0], ground), blue, 2.7, 0.76)
        dotted((x0, ground), tip, wht, 0.91)
        q = (52.0, tip[1] - (x0 - 52.0) * math.tan(theta))
        glow(*q, 33, sun, 0.39)
        dot(*q, 7.2, gold)
        for j in range(12):
            z = j * pi / 6
            line(
                (q[0] + 11 * cos(z), q[1] + 11 * sin(z)),
                (q[0] + 15 * cos(z), q[1] + 15 * sin(z)),
                sun,
                1.35,
                0.99,
            )
        p0 = (q[0] + 19 * cos(theta), q[1] + 19 * sin(theta))
        line(p0, tip, gold, 1.5, 1)
        line(tip, toe, sun, 1.25, 0.87)
        for m in range(3):
            k = ((frame - 28) * 0.012 + m / 3) % 1
            dp = (p0[0] * (1 - k) + toe[0] * k, p0[1] * (1 - k) + toe[1] * k)
            glow(*dp, 8, gold, 0.42)
            dot(*dp, 1.75, wht, min(1, 10 * k, 10 * (1 - k)))
        for xp, tx in [(x0, 0), (toe[0], 1)]:
            line((xp, ground + 7), (xp, ground + 24), mist, 0.8, 0.9)
        line((x0, ground + 17), (196, ground + 17), mist, 0.9)
        line((282, ground + 17), (toe[0], ground + 17), mist, 0.9)
        label(239, ground + 22, f"{shadow:.1f} cm", 16.25, ice, regular, align="center")
        label(158, 124, "1 cm", 15.25, wht, regular)
        path = [
            (toe[0] - 78 * math.cos(t), toe[1] - 78 * math.sin(t)) for t in np.linspace(0, theta, 8)
        ]
        stroke(path, sun, 1.25)
        label(207, 159, f"{metrics['angle']:.0f}°", 16, gold, strong)

    ice = (169, 222, 244)

    def boot_data():
        p = profile
        a = boot
        lum, depth, metal, mask = a.transpose(2, 0, 1)
        edge = np.zeros_like(lum)
        for i in (0, 1):
            for j in (-4, 4):
                edge = np.maximum(
                    edge,
                    sat(145 * abs(depth - np.roll(depth, j, axis=i)))
                    + 0.63 * abs(lum - np.roll(lum, j, axis=i)),
                )
        c = np.zeros((*depth.shape, 3), "f")
        c[:] = (20, 40, 59)
        over(c, (106, 168, 194), sat(0.58 * lum))
        over(c, (222, 238, 244), sat(0.86 * edge))
        over(c, (245, 150, 46), sat(metal) * 0.9)
        over(c, (255, 236, 183), sat(metal) * sat(edge))
        # Reduce with coverage in premultiplied space. Largest point remains fully legible.
        c = c * mask[:, :, None]
        color = c.reshape(390, 3, 480, 3, 3).mean((1, 3))
        weight = mask.reshape(390, 3, 480, 3).mean((1, 3))
        before = np.array(p["profile"]["309"]) / 3
        after = np.array(p["profile"]["315"]) / 3
        val = float(np.max(after - before) * 3 * p["scale_m"] * 1000)
        return color, weight, before, val

    sole, sil, top0, sink = boot_data()

    def crampon(frame, factor):
        # The side diagram is an enlarged view of the sole. The snow curves use the same scale.
        x0 = 23
        y0 = 88
        field(x0, y0, 241, 208, 8, 4)
        values = profile["profile"]
        n = max(a for a in map(int, values) if a <= max(309, frame))
        new = np.array(values[str(n)]) / 3
        lift = (13 + 6 * (1 - ease((frame - 203) / 82))) * (1 - ease((frame - 293) / 20))
        shift = -44.0
        # Crop the shaft into a short vertical fade, leaving the steel outline visible.
        xx1 = np.arange(18, 461)
        ys = (new[xx1] - shift) / 2
        ys0 = (top0[xx1] - shift) / 2
        x = xx1 / 2 + 12.0
        terrain_fill(x, ys, 209, blue, 0.43)
        stroke(list(zip(x[::5], ys[::5])), ice, 1.55, 0.95)
        for i in range(0, len(x) - 7, 13):
            line((x[i], ys0[i]), (x[i + 6], ys0[i + 6]), wht, 0.94, 0.77)
        dst = canvas[y0 * S : 208 * S, 12 * S : 252 * S]
        coord = np.arange(y0 * S, 208 * S) + shift + lift * S
        floors = coord.astype("i").clip(0, 388)
        fract = sat(coord - floors)[:, None]
        weight = (1 - fract) * sil[floors] + fract * sil[floors + 1]
        image = sole[floors] * (1 - fract[:, :, None]) + sole[floors + 1] * fract[:, :, None]
        mod = sat((np.arange(y0 * S, 208 * S) - y0 * S)[:, None] / 33)
        dst += ((image - dst * weight[:, :, None]) * mod[:, :, None]).astype("f")
        # A single pass highlights the near row of steel points before the step.
        for j, (x1, y1) in enumerate(
            ((55, 179), (90, 179), (136, 179), (166, 179), (192, 179), (227, 176))
        ):
            hot = fade(frame, 190 + j * 13, 220 + j * 13, 14)
            if hot:
                glow(x1, y1 - lift, 16, sun, 0.50 * hot)
                dot(x1, y1 - lift, 1.9, wht, 0.96 * hot)
        line((251, 98), (251, 200), edge, 0.8, 0.45)
        stat(268, 119, "12", "steel points")
        stat(268, 177, f"{sink:.1f} mm", "max. depth")

    def fracture(frame, factor):
        x = 147.0
        ground = 168.0
        k = min(len(grains) - 1, max(0, frame - 410))
        timing = ease((frame - 398) / 13)
        field(23, 90, 237, 207, 9, 5)
        xx1 = np.linspace(24, 236, 130)
        profile = ground + np.sin(xx1 * 0.118) * 1.3 + 0.59 * np.sin(xx1 * 0.46)
        profile += timing * (
            14 * np.exp(-(((xx1 - x) / 6.0) ** 2))
            - 3.4 * np.exp(-(((np.abs(xx1 - x) - 16.0) / 4.0) ** 2))
        )
        terrain_fill(xx1, profile, 207, blue, 0.47)
        stroke(list(zip(xx1, profile)), ice, 1.2, 0.8)
        for z in (8, 15, 22):
            stroke(list(zip(xx1[::3], (profile + z)[::3])), ice, 0.65, 0.24)
        # The profile axes are right and normal vectors of the actual snow contact.
        al = 0.24 + 0.76 * ease((frame - 409) / 3)
        now = grains[k]
        prev = grains[max(k - 1, 0)]
        for i, ((u, v), (u0, v0)) in enumerate(zip(now, prev)):
            px = x + u * 648
            py = ground - v * 830
            if py > 204 or py < 91 or px < 24 or px > 238:
                continue
            weight = al * sat((205 - py) / 13)
            if abs(u - u0) + abs(v - v0) > 0.003:
                line((px, py), (x + u0 * 648, ground - v0 * 830), blue, 1.02, 0.76 * weight)
            dot(px, py, 1.10 + (i % 5) * 0.20, white if i % 3 else ice, weight)
        # Technical drawing of the pick and spike over the moving snow section.
        y = ground - 20 + 28 * timing
        p = (x, y)
        q = (x + 14, y - 55)
        line(p, q, ink, 7)
        line(p, q, sun, 4.35)
        line(p, (x + 2.5, y - 9.5), white, 3.4)
        line((x + 10, y - 37), q, gold, 6)
        hx, hy = q
        stroke(
            [(hx - 31, hy + 2), (hx - 18, hy - 4), (hx - 8, hy - 3), (hx, hy), (hx + 13, hy + 9)],
            gold,
            3.1,
        )
        line((hx + 10, hy + 9), (hx + 17, hy + 7), gold, 3.6)
        dot(hx, hy, 3.65, ink)
        ring(hx, hy, 3.45, gold, 1.25)
        if 410 <= frame < 431:
            phase = (frame - 410) / 21
            glow(x, ground, 22, wht, 0.43 * (1 - phase))
            ring(x, ground, 8 + 33 * phase, gold, 1.05, 0.68 * (1 - phase))
        line((251, 98), (251, 200), edge, 0.8, 0.45)
        stat(268, 119, str(len(grains[0])), "fragments")
        stat(268, 177, f"{metrics['hz']} Hz", "solver rate")

    def make_channels():
        tracks = []
        for stem in ("Breath", "Wind", "Contacts"):
            with wave.open(str(audio_dir / f"{stem}.wav")) as audio:
                assert audio.getframerate() == 48000 and audio.getsampwidth() == 2
                arr = (
                    np.frombuffer(audio.readframes(audio.getnframes()), "<i2").astype("f") / 32768.0
                )
                envelope = np.sqrt(np.mean(arr.reshape(-1, 400, 2) ** 2, axis=(1, 2)))
                tracks.append(np.minimum(1.0, (envelope / np.percentile(envelope, 99.35)) ** 0.74))
        return tracks

    signals = make_channels()

    def audio(frame, factor):
        # A 3.0 second moving window, anchored to the audio mix at frame start.
        ix = (frame - 1) * 4
        center = 275
        for j, (txt, tone) in enumerate(zip(("Breath", "Wind", "Contact"), (ice, blue, sun))):
            y = 108 + 40 * j
            label(24, y + 5, txt, 15, paper)
            t = signals[j][ix - 240 : ix + 120].reshape(120, 3).max(axis=1)
            line((107, y), (360, y), mist, 0.8, 0.4)
            for index, level in enumerate(t):
                dx = 107 + index * 2.1
                h = 0.42 + 13.2 * level
                line((dx, y - h), (dx, y + h), tone, 1.42, 1.0 if index < 80 else 0.44)
        line((center, 90), (center, 207), wht, 1.05, 0.92)
        dot(center, 89, 2.1, wht)

    def relief():
        vertices = face
        # Actual front slope projected with the calibrated lens.
        vertices = vertices[:20, :]
        points = np.array([[project(676, p, metrics["params"]) for p in row] for row in vertices])
        stations = np.array([project(676, p, metrics["params"]) for p in metrics["peak"]])
        xmin, ymin = np.min(stations, axis=0)
        xmax, ymax = np.max(stations, axis=0)

        def plot(a):
            a[..., 0] = 29 + (a[..., 0] - xmin) * 325 / (xmax - xmin)
            a[..., 1] = 95 + (a[..., 1] - ymin) * 99 / (ymax - ymin)
            return a

        return plot(points), plot(stations)

    surface, crest = relief()

    def ridge(frame, factor):
        # Map the interpolated rows of the saved surface to a diagram. Keep only the upper face.
        q = ease((frame - 642) / 62)
        shown = ease((frame - 628) / 49)
        field(22, 89, 361, 208, 10, 4)
        X1 = crest[:, 0]
        Y1 = crest[:, 1]
        terrain_fill(X1, Y1, 208, blue, 0.27)
        canvas[89 * S : 207 * S, 22 * S : 362 * S] += grid * float(q)
        for i, (x, y) in enumerate(crest):
            a = ease((shown * 44 - i) / 5)
            if i > 0:
                line(crest[i - 1], (x, y), gold, 1.3, max(0.12, a))
            if a:
                dot(x, y, 3.24, ink, a)
                dot(x, y, 1.94, sun, a)
        x, y = crest[18]
        glow(x, y, 18, sun, 0.26)
        ring(x, y, 5.1, gold, 1.15, shown)

    def grid_layer():
        canvas.fill(0)
        for rows, opacity in [
            (surface[::2, ::2], 0.55),
            (surface[:, ::5].transpose(1, 0, 2), 0.51),
        ]:
            for row in rows:
                stroke(row, blue, 0.94, opacity)
        region = canvas[89 * S : 207 * S, 22 * S : 362 * S].copy()
        region *= sat((207 - np.arange(89 * S, 207 * S) / S) / 23)[:, None, None]
        return region

    grid = grid_layer()
    white = wht
    ink = dark
    panels = [
        (
            *NOTE_RANGES[0],
            "LIGHTING",
            "daylight.py",
            sunlight,
            f"At {metrics['angle']:.0f}°, a 1 cm rise casts a {shadow:.1f} cm",
            "shadow across level snow.",
        ),
        (
            *NOTE_RANGES[1],
            "FOOT CONTACT",
            "impacts.py",
            crampon,
            "The sole compresses the snow.",
            "Steel teeth cut deeper pockets.",
        ),
        (
            *NOTE_RANGES[2],
            "SNOW PHYSICS",
            "granular.py",
            fracture,
            f"The spike snaps {metrics['broken']} of the {metrics['bonds']} bonds",
            "holding these fragments together.",
        ),
        (
            *NOTE_RANGES[3],
            "SOUND DESIGN",
            "acoustics.py",
            audio,
            "Airflow shapes each breath. Steps",
            "trigger the sound of crushing snow.",
        ),
        (
            *NOTE_RANGES[4],
            "TERRAIN",
            "mountains.py",
            ridge,
            "A Python script traces the crest and",
            "routes runoff to carve the gullies.",
        ),
    ]

    def plate(num, f):
        lo, hi, title, head, source_file, visual, t1, t2 = panels[num]
        a = fade(f, lo, hi, 13)
        canvas[:] = bg
        # One typographic hierarchy and a common baseline across every chapter.
        label(24, 32, f"{num + 1:02d}", 13.5, sun, mono, 1.1)
        line((52, 21), (52, 32), sun, 1, 0.68)
        label(64, 32, head, 12.5, gold, strong, 1.65)
        label(PW - 24, 32, source_file, 13.5, mist, mono, 0, "right")
        label(23, 70, title, 28.5, wht, strong)
        visual(f, a)
        line((24, 218), (PW - 24, 218), mist, 0.75, 0.37)
        label(23.5, 246, t1, 18.0, paper)
        label(23.5, 270, t2, 18.0, paper)
        return a

    def edge_mask():
        x = np.abs(xx - PW * 0.5) - (PW * 0.5 - 14)
        y = np.abs(yy - PH * 0.5) - (PH * 0.5 - 14)
        d = np.hypot(np.maximum(x, 0), np.maximum(y, 0)) + np.minimum(np.maximum(x, y), 0) - 14
        return sat(0.5 - d * S), sat(1.5 - np.abs(d + 0.65) * S)

    mask, border = edge_mask()

    def make(f):
        num = next(i for i, p in enumerate(panels) if p[0] <= f <= p[1])
        a = plate(num, f)
        over(canvas, (160, 193, 209), border * 0.28)
        local = canvas.reshape(PH, S, PW, S, 3).mean(axis=(1, 3))
        opacity = (
            (mask * (0.90 + 0.10 * sat(canvas.mean(axis=2) / 130)))
            .reshape(PH, S, PW, S)
            .mean(axis=(1, 3))
        )
        # The plate stays entirely within the rightmost third.
        rgb = np.zeros((H, W, 3), "f")
        alpha = np.zeros((H, W), "f")
        rgb[T : T + PH, L : L + PW] = local
        alpha[T : T + PH, L : L + PW] = opacity * a
        path = notes / f"en{f:04}.png"
        save(path, rgb, alpha)

    for f in frames:
        make(f)
