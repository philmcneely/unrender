"""Differential weathering and glacial relief, in the terrain's own coordinates.

The transport grid resolves catchments. The smaller offsets below break the
exposed blocks *after* that solve. They do not change its snow or water budget.
"""

import numpy as np

from .erosion import ease, unit


def rock_fabric(f, seed, u, v, d, large, drift):
    """Return the dipping bed and the two joint families in a cliff chart.

    u is arc length divided by survey radius, v is altitude over that radius.
    Use low-frequency bends so a seam can continue through several spurs.
    The same coordinates are interpolated into the material for finer splits.
    """
    bend = 0.008 * large + 0.0026 * drift
    if seed == 4:
        # Raking western cleavage fans out either side of the high fold.
        hinge = u + 0.775 - 0.14 * (v - 0.31)
        bed = v + 0.45 * np.sqrt(hinge**2 + 0.0006) - 0.075 * hinge
        # Pivot the change of dip at mid-height to avoid a stretched core.
        joint = u - (0.47 - 0.75 * ease((u + 0.83) / 0.155)) * 0.108 * np.tanh((v - 0.19) / 0.108)
    elif seed == 8:
        bed = v + 0.13 * (u - 0.79) + 0.015 * f(9.0 * u, 4.0 * v)
        joint = u + 0.24 * v
    elif seed in (5, 7, 9, 17, 19):
        bed = v - 0.35 * u
        joint = u + (-0.18 if seed == 17 else 0.34) * v
    else:
        bed = v + 0.21 * u
        joint = u - 0.29 * v
    joint = joint + 0.47 * bend
    bed = bed + bend + 0.002 * f(54.0 * u, 34.0 * v)
    # Irregularly spaced dihedrals die out on crossing a resistant bed.
    main = f(42.0 * joint + 7.3, 5.5 * bed)
    minor = f(88.0 * (u - 0.54 * v + 0.35 * bend), 13.0 * bed - 4.0)
    strength = ease(0.68 + 0.54 * f(14.0 * u, 22.0 * bed))
    split = ease((0.23 - np.abs(main)) / 0.216) * strength
    split = np.maximum(split, 0.59 * ease((0.22 - np.abs(minor)) / 0.21))
    # A hard lip above a recessed band. Displace the geometry and put the
    # fine snow on the upper ledge, leaving the vertical fracture exposed.
    seam = f(8.0 * joint + 11.0, 53.0 * bed)
    lip = ease((0.33 - np.abs(seam)) / 0.30) * ease(0.74 + 0.56 * f(22.0 * joint, 31.0 * bed))
    block = np.tanh(4.0 * seam)
    fabric = (joint * d, v * d, bed * d)
    offset = 0.0046 * split - 0.00125 * block - 0.0014 * lip
    return fabric, offset, lip, split


def striated_fall(f, a, v):
    """Extensional slots interrupt diverging, fluted seracs over two steps."""
    # Earlier, fast ice at the top spreads over the lower fan. Bend the
    # flowlines towards the spillway as they pass the first step.
    t = -v
    lateral = (a - 38.0 - 31.0 * (t - 0.19)) / (1.0 + 1.1 * (t - 0.18))
    lateral += 0.49 * f(0.19 * a, 6.0 * v) + 0.107 * f(0.96 * a, 17.0 * v)
    active = ease((t - 0.065) / 0.074) * ease((0.48 - t) / 0.13)
    spread = np.exp(-(((lateral - 1.6) / 11.0) ** 4))
    active *= spread
    step = t + 0.017 * f(lateral * 0.18, 7.0 * v) + 0.00030 * (lateral - 1.0) ** 2
    stress = np.exp(-(((step - 0.207) / 0.048) ** 2)) + 0.74 * np.exp(
        -(((step - 0.321) / 0.042) ** 2)
    )
    ribs = f(1.06 * lateral, 4.2 * v) + 0.24 * f(2.41 * lateral, 12.0 * v)
    grooves = ease((0.32 - np.abs(ribs)) / 0.301)
    cross = f(0.33 * lateral, 54.0 * step) + 0.23 * f(1.25 * lateral, 96.0 * step)
    slots = ease((0.29 - np.abs(cross)) / 0.27) * stress
    flank = ease(0.44 + 1.64 * ribs)
    opening = unit(0.72 * grooves + 0.91 * slots)
    incision = active * (0.011 * opening - 0.0049 * flank - 0.0038 * np.tanh(3.1 * cross) * stress)
    # Only the broken heads of the fins catch the low cross-light.
    lip = ease((0.58 - np.abs(cross - 0.29)) / 0.51) * stress
    facet = active * unit(0.78 * flank + 0.65 * lip - 0.53 * opening)
    return incision, active, active * opening, facet


def trough(x, y):
    """Asymmetric U section. Arc coordinate x runs from the pass to the outlet."""
    axis = 92.0 + 128.0 * np.sin((x + 1580.0) / 680.0) + 0.000058 * (x + 1200.0) ** 2
    breadth = 650.0 + 105.0 * np.sin((x + 1690.0) / 616.0)
    across = (y - axis) / breadth
    # A broad, gently hollowed floor steepens into the lower sidewalls.
    # Roll off the profile outside the valley to meet the hidden apron.
    wall = np.minimum(np.abs(across), 1.04)
    rise = (7.0 * wall**2 + 19.0 * wall**4) * (1.0 - 0.105 * across.clip(-1.0, 1.0))
    return across, rise


def valley_ice(f, x, y, z, lit):
    """Longitudinal ribbons in the ablation zone, shear fractures along banks."""
    across, rise = trough(x, y)
    reach = ease((-x - 165.0) / 527.0) * ease((x + 3550.0) / 700.0)
    # Blend the lips into rock, leaving the distant saddle and pressure
    # bulge intact. The lateral ramps cut a U in the adjoining rock wall.
    section = reach * ease((1.59 - np.abs(across)) / 0.44)
    z += section * (rise - 8.0)
    stream = across * 668.0 + 9.0 * f(x / 210.0, y / 155.0) + 2.4 * f(x / 45.0, y / 53.0)
    bands = f(x / 258.0, stream / 19.0) + 0.36 * f(x / 97.0, stream / 8.0)
    # The central ice is comparatively undisturbed. Open short cross
    # fractures at the margins, where the ice passes the bedrock spurs.
    stress = ease((np.abs(across) - 0.57) / 0.39)
    margin = np.exp(-(((stream - 458.0) / 134.0) ** 2)) + np.exp(-(((stream + 395.0) / 152.0) ** 2))
    bend = x + 0.00069 * stream**2 + 12.0 * f(x / 171.0, stream / 66.0)
    fractures = f(bend / 31.0, stream / 84.0) + 0.19 * f(bend / 17.0, stream / 27.0)
    fissure = ease((0.285 - np.abs(fractures)) / 0.24) * unit(
        0.6 + 0.67 * f(x / 84.0, stream / 142.0)
    )
    slit = unit(0.56 * stress + 0.47 * margin) * fissure
    moraine = np.exp(-(((stream + 240.0 + 31.0 * f(x / 284.0, 4.0)) / 11.0) ** 2))
    moraine += 0.68 * np.exp(-(((stream - 366.0 - 28.0 * f(x / 257.0, 1.0)) / 14.0) ** 2))
    debris = moraine * ease(0.6 + 0.6 * bands)
    z += section * (1.26 * bands - 5.6 * slit + 1.12 * debris)
    lit = unit(lit + section * (0.041 * bands - 0.28 * slit - 0.12 * debris + 0.024))
    # Drift bridges the upper stream, leaving only the meander and the
    # outer margin with strongly exposed ice. Keep the incisions below.
    buried = ease((-x - 770.0) / 390.0) * ease((y + 95.0) / 318.0)
    lit += buried * 0.73 * (0.927 - lit)
    return z, lit, section * unit(0.85 * slit + 0.09 * stress) * (1.0 - 0.75 * buried)


def valley_air(x, y, z):
    """Optical thickness from the ascent area to a point in the western valley.

    Integrate only the portion west of the portal. The reference origin is
    fixed to the ridge, a few metres from the walking track. Making the
    calculation once per vertex avoids volume noise and changing ray samples.
    """
    tau = np.zeros_like(z)
    valid = x < -930.0
    x, y, z = x[valid], y[valid], z[valid]
    start = -930.0 / x
    length = np.sqrt(x * x + y * y + z * z) * (1.0 - start)
    column = 0.0
    for i in range(8):
        t = start + (1.0 - start) * ((i + 0.5) / 8.0)
        X, Y, Z = t * x, t * y, t * z
        # A low pool of cold air and thinner wind-sheared veils at the lip.
        center = -159.0 + 0.042 * (X + 2250.0) + 19.0 * np.sin(0.0047 * Y + 0.002 * X)
        bank = np.exp(-(((X + 2250.0) / 927.0) ** 2) - ((Y - 4.0) / 970.0) ** 2)
        wisps = np.sin(0.007 * Y - 0.0026 * X) + 0.46 * np.sin(0.019 * Y + 0.004 * X)
        pool = np.exp(-(((Z - center) / 117.0) ** 2))
        streamer = np.exp(-(((Z - center - 86.0 - 13.0 * wisps) / 32.0) ** 2))
        column += bank * (0.00027 * pool + 0.00021 * streamer * (0.8 + 0.33 * wisps))
    tau[valid] = length * column / 8.0
    return tau
