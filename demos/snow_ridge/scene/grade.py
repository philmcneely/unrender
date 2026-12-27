"""Compensate for the revised snow banks, snow diffusion and new distant terrain.
Only edit the same exposure F-curve, leaving all four cameras and the light alone.
"""

import numpy as np

from .exposure import set_exposure

# A few broad lighting regions. Exposure is evaluated between the original
# handles with clamped Beziers, never applied to a portion of the image.
OFFSETS = [
    (1, 0.059),
    (40, 0.102),
    (90, 0.051),
    (128, -0.038),
    (181, 0.15),
    (221, 0.23),
    (274, 0.105),
    (315, 0.074),
    (390, 0.015),
    (435, -0.12),
    (491, -0.126),
    (560, -0.076),
    (609, -0.038),
    (650, -0.102),
    (675, -0.15),
    (751, -0.096),
    (820, 0.147),
    (901, 0.023),
    (1017, 0.018),
    (1121, -0.04),
    (1175, -0.075),
    (1261, -0.068),
    (1321, 0.038),
    (1385, -0.001),
    (1491, -0.056),
    (1561, 0.001),
    (1630, -0.126),
    (1701, -0.112),
    (1800, -0.083),
]


def apply(scene):
    set_exposure(scene)
    data = scene.animation_data
    bag = data.action.layers[0].strips[0].channelbag(data.action_slot)
    curve = bag.fcurves.find("view_settings.exposure")
    times, values = zip(*OFFSETS)
    for point in curve.keyframe_points:
        point.co.y += float(np.interp(point.co.x, times, values))
    curve.update()
    scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
