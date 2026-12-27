"""Recover the original camera rays and draw selected edge loops in one animated wipe.
X,Y fields wrap every eight edge intervals. Blend around the nearest surface only.
"""

import bpy
import numpy as np

from .drawing import H, W, over, read, sat, save, split
from .surface import LENS, WIDTH, prepare


def delta(q):
    return q - 8.0 * np.rint(q * 0.125)


def wire(q):
    dx = delta(np.roll(q, 1, axis=1) - np.roll(q, -1, axis=1)) * 0.5
    dy = delta(np.roll(q, 1, axis=0) - np.roll(q, -1, axis=0)) * 0.5
    g = np.sqrt(dx * dx + dy * dy) + 1e-6
    d = np.abs(q - np.rint(q)) / g
    wt = sat(1.03 - d) * sat((0.29 - g) * 5.6) * sat(g * 700)
    return wt


def render(frames, folder, temp):
    """Reuse one temporary float buffer for all requested mesh overlays."""
    params = prepare()
    file = temp / "wire.exr"
    scene = bpy.context.scene
    scene.render.filepath = str(file)
    w = WIDTH
    h = w * 9 // 16
    Y, X = np.ogrid[:H, :W]
    X = X.astype("f") + 0.5
    Y = Y.astype("f") + 0.5
    u = (X - 0.5 * W) * 36 / W
    v = (Y - 0.5 * H) * 36 / W
    rad = np.hypot(u, v)
    t = -sum(k * rad**j for j, k in enumerate(params))
    g = np.tan(t) * w * LENS / 36 / rad
    xx = (w - 1) * 0.5 + u * g
    yy = (h - 1) * 0.5 + v * g
    assert xx.min() > 2 and yy.min() > 2
    idx = np.rint(yy).astype("i") * w + np.rint(xx).astype("i")
    fx = xx - np.rint(xx)
    fy = yy - np.rint(yy)
    stepx = np.where(fx < 0, -1, 1).astype("i")
    stepy = np.where(fy < 0, -w, w).astype("i")
    fx = np.abs(fx)
    fy = np.abs(fy)

    def draw(f):
        pos, sign = split(f)
        left, right = (max(0, int(pos) - 7), W) if sign == 1 else (0, min(W, int(pos) + 8))
        frame = np.zeros((H, W, 3), "f")
        alpha = np.zeros((H, W), "f")
        if right - left < 10:
            return frame, alpha
        sl = slice(left, right)
        scene.frame_set(f)
        bpy.ops.render.render(write_still=True)
        src = read(file)[::-1].reshape((-1, 4))
        index = (h - 1) * w - idx[:, sl] + 2 * (idx[:, sl] % w)
        ax = stepx[:, sl]
        ay = -stepy[:, sl]
        a = src[index, :3]
        ix = a[:, :, 2].astype("i")
        light = a[:, :, 2] - ix.astype("f")
        center = a[:, :, :2]
        uv = center.copy()
        for ofs, amt in (
            (ax, fx[:, sl] * (1 - fy[:, sl])),
            (ay, fy[:, sl] * (1 - fx[:, sl])),
            (ax + ay, fx[:, sl] * fy[:, sl]),
        ):
            b = src[index + ofs, :3]
            valid = ix == b[:, :, 2].astype("i")
            wt = valid * amt
            dist = delta(b[:, :, :2] - center)
            uv += dist * wt[:, :, None]
            light += wt * (b[:, :, 2] - a[:, :, 2])
        water = (ix == 1) | (ix == 12)
        peak = ix == 3
        far = (ix == 2) | (ix == 11) | (ix == 10)
        hand = (ix >= 4) & (ix <= 7)
        sky = ix == 0
        edges = np.zeros(ix.shape, "f")
        fold = edges.copy()
        for ax in [0, 1]:
            for roll in [-1, 1]:
                edges = np.maximum(edges, ix != np.roll(ix, roll, axis=ax))
                fold = np.maximum(fold, np.abs(light - np.roll(light, roll, axis=ax)))
        edges[:1] = 0
        edges[-1:] = 0
        edges[:, :1] = 0
        edges[:, -1:] = 0
        xw = wire(uv[:, :, 0])
        yw = wire(uv[:, :, 1])
        grid = 1.0 - (1 - xw) * (1 - yw)
        grid[[0, -1], :] = 0
        grid[:, [0, -1]] = 0
        lum = sat((light - 0.12) * 1.15)
        im = frame[:, sl]
        im[:] = (10, 24, 38)
        im += Y[..., None] * np.array([0.023, 0.034, 0.044], "f")
        over(im, (11, 32, 53), ~sky)
        over(im, (68, 113, 141), lum * 0.82 * peak)
        over(im, (68, 98, 123), lum * 0.76 * far)
        over(im, (51, 112, 133), lum * 0.96 * water)
        over(im, (18, 38, 58), sat((fold - 0.09) * 2.3) * 0.38)
        over(im, (167, 221, 237), grid * (0.47 * water + 0.31 * far + 0.50 * peak))
        over(im, (151, 213, 230), edges * (0.6 * water + 0.57 * peak + 0.37 * far + 0.15 * sky))
        over(im, (78, 47, 32), hand)
        over(im, (216, 151, 69), hand * lum * 0.57)
        over(im, (242, 159, 68), (ix == 4) * 0.22)
        over(im, (255, 210, 131), (grid * 0.66 + sat((fold - 0.15) * 2) * 0.17) * hand)
        over(im, (255, 226, 173), edges * hand * 0.95)
        over(im, (218, 245, 251), ix == 8)
        im *= 1 - 0.24 * ((Y / H - 0.5) ** 2 + (X[:, sl] / W - 0.5) ** 2)[:, :, None]
        # Fractional edge, a quiet hairline and a soft shadow into the film.
        d = (X[:, sl] - pos) * sign
        fillet = sat(1.10 - np.abs(d))
        over(im, (4, 21, 33), sat(0.35 - d * 0.15))
        over(im, (224, 238, 240), fillet * 0.98)
        alpha[:, sl] = np.maximum(np.maximum(fillet, sat(d + 0.56)), sat(0.20 + d * 0.045))
        alpha[:, sl] *= 1 - 0.095 * ((~sky) & (~hand)) - 0.040 * hand
        alpha[:, sl] *= min(1, max(0, (W - pos if sign > 0 else pos) / 9))
        return frame, alpha

    for f in frames:
        rgb, alpha = draw(f)
        save(folder / f"m{f:04}.png", rgb, alpha)
