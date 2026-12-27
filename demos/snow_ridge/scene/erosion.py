"""Finite, downhill transport on the exposed face of a radial mountain mesh.

All distances are metres. Work in a temporary (arc length, altitude) chart,
then interpolate offsets back to the original vertices. Positive radius points
*into* the cliff. The chart can represent vertical faces and undercuts, unlike
an XY height map. The drainage and snow budgets are separate.
"""

import numpy as np


def unit(t):
    return np.clip(t, 0.0, 1.0)


def ease(t):
    t = unit(t)
    return t * t * (3.0 - 2.0 * t)


def blur(a, n=1):
    """Separable binomial kernel, no periodic connection across ridges."""
    for _ in range(n):
        b = np.pad(a, 1, mode="edge")
        b = (b[:-2] + 2.0 * b[1:-1] + b[2:]) * 0.25
        a = (b[:, :-2] + 2.0 * b[:, 1:-1] + b[:, 2:]) * 0.25
    return a


def transfer(q, displacement, active, capacity=None):
    """Split to three cells on the next contour, close the sides, drain toe.

    q is water catchment area or snow volume, never a pointwise depth.
    Inactive neighbours reflect their share to the straight path.
    """
    dx = np.clip(displacement[:-1], -0.89, 0.89)
    left = 0.045 + np.maximum(-dx, 0.0)
    right = 0.045 + np.maximum(dx, 0.0)
    left[:, 0] = right[:, -1] = 0.0
    left[:, 1:] *= active[1:, :-1]
    right[:, :-1] *= active[1:, 1:]
    through = 1.0 - left - right
    store = q.copy()
    for j in range(len(q) - 1):
        flow = store[j]
        if capacity is not None:
            flow = np.maximum(flow - capacity[j], 0.0)
            store[j] -= flow
        dest = store[j + 1]
        dest += flow * through[j]
        dest[1:] += flow[:-1] * right[j, :-1]
        dest[:-1] += flow[1:] * left[j, 1:]
    if capacity is None:
        return store, store[-1].sum()
    out = np.maximum(store[-1] - capacity[-1], 0.0)
    store[-1] -= out
    return store, out.sum()


def _lookup(v, n):
    v = np.clip(v, 0, n - 1)
    i = np.minimum(v.astype(np.int32), n - 2)
    cols = np.arange(v.shape[1])
    frac = v - i
    return lambda a: a[i, cols] * (1.0 - frac) + a[i + 1, cols] * frac


def weather(radius, altitude, arc, d, supply, trap, *, strength=1.0, wind=1):
    """Return radial incision, snow thickness, shelter and a scalar audit.

    The input altitude columns are linear from crest to base, before the
    small moraine displacements. Work in equal elevation slices so tributaries
    can cross the sheared mesh rows without ever flowing uphill.
    """
    n, m = radius.shape
    top, foot = altitude[0], altitude[-1]
    z = np.linspace(top.max(), foot.min(), n)[:, None]
    dz = float(z[0, 0] - z[1, 0])
    ds = float(arc / (m - 1))
    extent = np.maximum(top - foot, 1.0e-5)
    to_chart = _lookup((top - z) * (n - 1) / extent, n)
    to_mesh = _lookup((z[0] - altitude) / dz, n)
    live = z <= top
    rock = to_chart(radius)
    bed = blur(rock, 3)

    # Tangential gravity on p(s,h)=(s,r,-h). Steepest descent has
    # ds/dh = -r_s*r_h/(1+r_s^2). Limit wildly folded walls and include
    # a weak bias towards incipient troughs on nearly vertical terrain.
    def gradient(r):
        rh, rs = np.gradient(r, dz, ds)
        run = np.clip(-rh, 0.12, 2.7)
        drift = (run + 0.16) * rs / (1.0 + rs * rs) * dz / ds
        slope = np.hypot(1.0, rs) / run
        return drift, slope, run

    drift, slope, run = gradient(bed)
    area = ds * dz * run * live
    input_area = area.sum()
    drainage, runoff = transfer(area, drift, live)
    # Integrated stream-power proxy, m=.5, n=1. Isolate the channel
    # component from sheet wash, then diffuse the incision laterally.
    power = np.sqrt(drainage) / d * np.minimum(slope, 2.4)
    energy = np.maximum(power - 0.52 * blur(power, 7), 0.0)
    core = blur(1.0 - np.exp(-7.2 * energy))
    banks = blur(core, 5)
    lock = ease((top - z) / (0.040 * d)) * ease((z - foot) / (0.038 * d))
    cut = d * 0.020 * strength * (0.64 * core + 0.36 * banks) * lock
    eroded = rock + cut
    face = blur(eroded)
    drift, slope, run = gradient(face)
    # Crosswind tangent to the cliff. Project the upwind skyline onto
    # the face normal at three fetches, ignoring neighbours above air.
    horizon = np.full_like(face, -0.9)
    x = np.arange(m)
    for k in (2, 6, 15):
        up = np.clip(x - wind * k, 0, m - 1)
        rise = (face - face[:, up]) / (ds * k)
        horizon = np.maximum(horizon, np.where(live[:, up], rise, -0.9))
    lee = ease((horizon + 0.26) / 0.94)
    hollow = ease(0.31 + (face - blur(face, 7)) / (1.15 * ds))
    ledge = unit(to_chart(trap))
    # Snowfall per horizontal area. Redistribute wind-stripped snow
    # along each contour before releasing excess into the gullies.
    area = live * ds * dz * run
    snowfall = area * to_chart(supply)
    blown = snowfall * (1.0 - lee) * 0.56
    drifted = snowfall.copy()
    moved = 0.0
    for k, weight in ((3, 0.58), (9, 0.42)):
        src = slice(None, -k) if wind > 0 else slice(k, None)
        dst = slice(k, None) if wind > 0 else slice(None, -k)
        share = blown[:, src] * weight * live[:, dst]
        moved += share.sum()
        drifted[:, dst] += share
        drifted[:, src] -= share
    # SnowSlide-inspired holding depth. Exponential loss with slope,
    # increased by broken ledges and the concave beds of ravines.
    angle = np.rad2deg(np.arctan(slope))
    hold = np.exp(-0.068 * (angle - 40.0)) * (0.75 + 0.43 * lee)
    hold += 0.64 * ledge + 0.26 * hollow + 0.19 * banks
    kept, export = transfer(drifted, drift, live, area * hold)
    depth = kept / np.maximum(area, 1.0e-8)
    # Above the very first occupied contour, extend its attributes back
    # up to the exact surveyed peak. Incision itself is zero there.
    first = np.argmax(live, axis=0)
    depth = np.where(live, depth, depth[first, x])
    cut = to_mesh(cut)
    cut[0] = cut[-1] = 0.0
    depth = to_mesh(depth)
    stats = {
        "water_in_m2": float(input_area),
        "water_out_m2": float(runoff),
        "snow_in_m3": float(snowfall.sum()),
        "snow_kept_m3": float(kept.sum()),
        "snow_export_m3": float(export),
        "wind_m3": float(moved),
        "cut_mean_m": float(cut.mean()),
        "cut_max_m": float(cut.max()),
        "firn_mean_m": float(depth.mean()),
        "firn_max_m": float(depth.max()),
    }
    return cut, depth, to_mesh(lee), stats
