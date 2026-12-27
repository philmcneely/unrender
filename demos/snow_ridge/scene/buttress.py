"""Layered spur above the approach, editable rock and snow geometry."""

import numpy as np

from .common import mesh
from .ridge import _block_grid, noise


def _stratum(rock):
    """Align the rock fabric with the actual bedding of the near outcrop."""
    mat = rock.copy()
    mat.name = "Buttress • exposed gneiss"
    nodes = mat.node_tree.nodes
    if dip := nodes.get("Dip of the bands"):
        dip.inputs["Axis"].default_value = (0.917, 0.4, 0.0)
        dip.inputs["Angle"].default_value = 0.433
    if mica := nodes.get("Bed texture"):
        mica.inputs[0].default_value = 0.486
    if vein := nodes.get("Quartz ribbons"):
        vein.inputs["Distortion"].default_value = 0.125
    if color := nodes.get("Mineral palette"):
        for el in color.color_ramp.elements:
            r, g, b, a = el.color
            el.color = (0.021 + r * 0.92, 0.020 + g * 0.93, 0.019 + b * 0.93, a)
    return mat


def _masonry(ctx, collection):
    rng = np.random.default_rng(4582)
    grids = {}
    gneiss = _stratum(ctx.rock)

    def pieces(spec, mat, label, res):
        blocks = []
        polys = []
        offset = 0
        for i, (cx, cy, cz, sx, sy, sz) in enumerate(spec):
            # Keep the upper skyline at its surveyed tessellation. Fine
            # sculpting is limited to the near face and lower joint.
            n = res
            if mat == ctx.rock:
                if i in (2, 3, 4, 5, 6, 7, 10, 16, 40, 41):
                    n = 29
                if i in (25, 28, 29, 30, 31):
                    n = 19
                if 32 <= i < 40:
                    n = 6
            if n not in grids:
                grids[n] = _block_grid(n)
            q, f = grids[n]
            e = rng.uniform(4.5, 9.0) if mat == ctx.rock else 3.2
            # Round the arrises. Subsequent oblique plane cuts expose less
            # weathered planar joints between the softened outer faces.
            v = q / np.sum(abs(q) ** e, axis=1, keepdims=True) ** (1.0 / e)
            if mat == ctx.rock:
                planes = rng.normal(size=(7, 3))
                planes /= np.linalg.norm(planes, axis=1)[:, None]
                p = np.max(v @ planes.T / rng.uniform(1.03, 1.29, size=7), axis=1)
                v /= np.maximum(1.0, p[:, None])
            a, b, h = v.T
            rough = noise(a * 2 + b, h * 2 - b, i + 8) + 0.54 * noise(
                a * 5 - b * 3, h * 6 + b, i + 32
            )
            v *= 1.0 + rough[:, None] * 0.068
            x = cx + sx * a + 0.07 * sy * b - 0.043 * sz * h
            y = cy + sy * b - 0.074 * sx * a + 0.044 * sz * h
            dip = (
                -0.417 if (mat == ctx.rock and 1 <= i <= 7) or (mat == ctx.snow and i < 2) else 0.27
            )
            z = (
                cz
                + sz * h
                + 0.185 * (x - cx)
                + dip * (y - cy)
                + 0.015 * noise(x * 3, y * 4, i + 15)
            )
            if mat == ctx.rock:
                if i == 0:
                    x += 0.31 * np.clip((-y - 0.65) * 1.65, 0, 1)
                if i in (2, 3, 4, 5, 6, 7, 10, 16, 40, 41):
                    # Parallel mineral bands pinch and open where the wall
                    # is broken along vertical joints.
                    contact = np.clip((1.77 - x) / 0.33, 0, 1)
                    bed = z + 0.417 * y - 0.12 * x
                    lamina = noise(y / 0.24, bed / 0.038, i + 91)
                    spall = noise(y / 0.096, z / 0.142, i + 29)
                    x += contact * (
                        0.031
                        + 0.018 * lamina
                        + 0.011 * spall
                        + 0.018 * np.maximum(0.0, abs(h) - 0.68)
                    )
                if i == 31:
                    x += 0.12 * np.maximum(0.0, h)
            blocks.append(np.stack([x, y, z], axis=1))
            polys.append(f + offset)
            offset += len(q)
        ob = mesh(
            collection,
            label,
            np.vstack(blocks),
            np.vstack(polys),
            gneiss if mat == ctx.rock else mat,
        )
        if mat == ctx.rock:
            ob.data.set_sharp_from_angle(angle=0.52)
        return ob

    # The profile of the inside edge follows the points of the measured wall.
    blocks = [
        (2.54, -0.43, -1.84, 1.21, 1.13, 1.73),
        (2.26, -0.791, -0.675, 0.607, 0.603, 0.422),
        (1.94, -0.30, -0.18, 0.68, 0.78, 0.28),
        (2.14, -0.31, 0.14, 0.84, 0.80, 0.245),
        (2.12, -0.28, 0.48, 0.81, 0.77, 0.189),
        (2.13, -0.255, 0.776, 0.804, 0.72, 0.216),
        (2.234, -0.018, 1.115, 0.877, 0.67, 0.236),
        (2.423, -0.065, 1.484, 1.006, 0.747, 0.266),
        (2.72, -0.185, 1.79, 1.18, 0.677, 0.224),
        (2.99, -0.16, 2.105, 1.25, 0.59, 0.258),
        (2.11, -0.83, 0.49, 0.76, 0.33, 0.429),
        (2.46, -1.18, 0.15, 0.97, 0.48, 0.406),
        (2.68, -1.23, 0.813, 0.924, 0.48, 0.361),
        (2.98, -1.16, 1.384, 0.97, 0.56, 0.37),
        (3.26, -1.06, 1.921, 1.09, 0.66, 0.368),
        (2.44, 0.499, -0.991, 1.16, 0.835, 0.885),
        (2.093, 0.315, 0.057, 0.661, 0.47, 0.435),
        (2.53, 0.51, 0.243, 0.752, 0.447, 0.205),
        (2.23, 0.912, -0.555, 0.885, 0.46, 0.389),
        (1.871, 1.468, -0.89, 0.638, 0.334, 0.315),
        (2.18, 1.431, -1.761, 0.972, 0.61, 0.768),
        (3.41, -0.665, -0.067, 1.03, 1.445, 2.32),
        (3.73, -0.505, 2.216, 1.182, 1.025, 0.477),
        (4.12, -0.438, 2.733, 0.875, 0.849, 0.364),
        (4.203, -0.573, 3.106, 0.61, 0.894, 0.39),
        (3.155, -1.693, -0.867, 0.74, 0.519, 1.062),
        (3.195, -1.768, 0.373, 0.833, 0.548, 0.43),
        (3.66, -2.035, 1.025, 0.751, 0.44, 0.515),
        (3.72, -1.767, -1.65, 0.645, 0.487, 0.714),
        (2.238, -1.866, -0.352, 0.42, 0.541, 0.587),
        (2.467, -2.061, -0.529, 0.416, 0.373, 0.362),
        (2.653, -2.029, -1.334, 0.452, 0.377, 0.355),
    ]
    splinters = [
        (1.998, -2.382, -1.484, 0.082, 0.063, 0.059),
        (2.195, -2.335, -1.449, 0.121, 0.117, 0.103),
        (2.213, -2.204, -1.363, 0.114, 0.103, 0.139),
        (1.933, -2.247, -1.405, 0.031, 0.027, 0.031),
        (1.924, -2.159, -1.324, 0.023, 0.034, 0.026),
        (1.658, -1.416, -0.731, 0.083, 0.085, 0.064),
        (1.546, -1.153, -0.575, 0.065, 0.071, 0.047),
        (1.461, -1.076, -0.538, 0.083, 0.044, 0.034),
    ]
    blocks.extend(splinters)
    # Two slivers held between the dipping beds and the vertical joint.
    blocks.extend(
        [(1.682, 0.43, 0.919, 0.275, 0.208, 0.456), (1.683, 0.415, 0.497, 0.248, 0.236, 0.188)]
    )
    pieces(blocks, ctx.rock, "02   •   Buttress   |   interlocking strata", 13)
    pockets = [
        (1.364, -0.46, 0.384, 0.122, 0.369, 0.046),
        (1.422, -0.858, 0.529, 0.087, 0.142, 0.036),
        (1.403, 0.152, 0.178, 0.064, 0.208, 0.032),
        (1.765, -0.145, 1.831, 0.215, 0.377, 0.072),
        (2.104, -1.421, 1.039, 0.154, 0.17, 0.051),
        (3.938, -0.288, 3.47, 0.318, 0.506, 0.102),
        (1.475, 0.506, 0.581, 0.044, 0.086, 0.017),
        # Wind-packed apron under the two exposed toe stones.
        (2.037, -2.141, -1.441, 0.166, 0.186, 0.101),
        (2.123, -2.01, -1.354, 0.195, 0.19, 0.095),
    ]
    pieces(pockets, ctx.snow, "03   •   Snow in the joints", 10)
    _return_bank(collection, ctx.snow)

    # Talus at the foot of the apron. Sample the final terrain under each
    # fragment, so the lower half stays bedded in the snow as the path changes.
    if hasattr(ctx, "ground"):
        q, f = _block_grid(2)
        pieces_at = []
        for cx, cy, count in [(2.05, -2.528, 79), (1.967, -2.279, 25), (1.508, -1.302, 33)]:
            for _ in range(count):
                x, y = rng.normal((cx, cy), (0.083, 0.092))
                z = ctx.ground(x, y)
                radius = 0.0025 + 0.012 * rng.random() ** 3
                stones = q * rng.uniform(0.48, 1.13, q.shape) * radius
                stones[:, 2] = stones[:, 2] * 0.68 + 0.51 * stones[:, 1]
                pieces_at.append(stones + np.array([x, y, z - radius * 0.19]))
        fs = (f + np.arange(len(pieces_at))[:, None, None] * len(q)).reshape(-1, 4)
        mesh(
            collection,
            "03b  •   Gneiss scree in the wind crust",
            np.vstack(pieces_at),
            fs,
            gneiss,
            False,
        )


def _return_bank(collection, snow):
    """Snow on the downhill flank returns light into the approach."""
    q, faces = _block_grid(74)
    u, v, h = (q / np.sum(abs(q) ** 3.6, axis=1, keepdims=True) ** (1 / 3.6)).T
    z = -3.12 + 3.33 * h + 0.16 * v + 0.115 * noise(u * 3, v * 3, 859)
    y = -5.64 + 1.63 * v + 0.04 * noise(h * 5, u * 3, 860)
    x = (
        -0.34
        + (0.66 - 0.29 * v) * u
        - 0.14 * (z + 1.45)
        - 0.235 * (y + 4.0)
        + 0.044 * noise(v * 4, h * 6, 861)
    )
    # Fan into a full buttress below the crest. Retain the forward wall
    # next to the saddle and break up the cornice in the side view.
    slope = np.clip((0.84 - v) * 0.84, 0.0, 1.0)
    depth = np.clip(1.0 - h, 0, 1)
    edge = noise(3.9 * u + h, v * 3.2 + 0.7 * h, 875)
    facet = noise(12.3 * u - 1.4 * v + 3 * h, v * 9.0 + 2.0 * h, 879)
    face = np.clip((0.45 + 0.46 * h), 0.0, 1.0)
    lip = (
        0.13 * noise(u * 5.0, v * 6.0, 878) + 0.051 * facet + 0.023 * noise(u * 34.0, v * 27.0, 882)
    )
    fan = (1.15 + 0.78 * depth) * np.clip(0.56 - v, 0.0, 1.5)
    y -= fan * (0.85 + 0.46 * depth)
    x += u * (1.23 * slope + 0.98 * depth) + fan * 0.32
    x += slope * (0.17 * edge + 0.075 * facet)
    y += slope * (0.28 * edge + 0.12 * facet)
    z += face * (0.16 * edge + lip - 0.19 * u - 0.34 * u * u - 0.88 * slope)
    z -= 0.21 * slope * np.sin(3.8 * v + 1.2 * u) * face
    # Firn tails accumulate on the leeward sides of the projecting ribs.
    for a, b, r, k in (
        (-0.72, -0.33, 0.24, 0.13),
        (-0.32, 0.12, 0.15, 0.28),
        (0.38, 0.41, 0.28, 0.17),
        (0.04, -0.33, 0.27, 0.31),
        (0.65, -0.61, 0.21, 0.21),
    ):
        z += (
            k
            * face
            * np.exp(-(((u - a + 0.38 * (v - b) + 0.04 * facet) / r) ** 2) - ((v - b) / 0.43) ** 2)
        )
    # Roll down toward the valley. Tie the underside of the cornice
    # into the bed and let the soft cover collect in the larger gullies.
    z -= 1.52 * face * (0.91 - 0.11 * v + 0.21 * slope)
    x += u * (0.46 + 1.83 * depth) * (0.88 + 0.14 * slope)
    w = np.clip((1.0 - u) * 0.57, 0.0, 1.0)
    gully = noise(6.5 * v + 0.72 * u - 0.64 * h, 2.1 * h - 1.35 * u, 885)
    layer = noise(6.0 * h - 2.8 * u + 1.4 * v, 3 * v + 0.7 * u, 886)
    z += w * (0.144 * layer + 0.13 * gully + 0.19 * edge + 0.073 * facet)
    x -= w * (0.22 * layer + 0.14 * edge + 0.37 * gully + 0.083 * facet)
    bank = mesh(
        collection,
        "03c  •   Return bank   |   lower saddle",
        np.column_stack((x, y, z)),
        faces,
        snow,
    )
    # Compressed inner wall, fresher cap. Use the same snow response as the
    # ascent. This is a closed, non-emissive surface exposed to the low sun.
    ice = bank.data.attributes.new("ice", "FLOAT", "POINT")
    pack = 0.38 + 0.15 * u - 0.25 * np.clip((h - 0.63) / 0.37, 0.0, 1.0)
    ice.data.foreach_set("value", np.clip(pack, 0.08, 0.55).astype("f"))
