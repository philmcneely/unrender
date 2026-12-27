"""One continuous, scene-wide exposure pull in stops, independent of resolution."""

BASE = -0.08
# Compensate for the rock shadow, then the changing proportion of bright
# snow and sky. Wide anchors on the open ridge avoid chasing individual steps.
STOPS = [
    (1, 0.54),
    (40, 0.55),
    (90, 0.67),
    (128, 0.55),
    (175, 0.15),
    (210, 0.0),
    (229, 0.0),
    (274, 0.23),
    (315, 0.345),
    (390, 0.40),
    (435, 0.45),
    (491, 0.495),
    (560, 0.495),
    (609, 0.41),
    (650, 0.32),
    (675, 0.19),
    (721, 0.025),
    (751, 0.024),
    (820, 0.15),
    (835, 0.11),
    (901, -0.055),
    (960, -0.045),
    (1017, -0.10),
    (1062, -0.235),
    (1121, -0.41),
    (1175, -0.465),
    (1220, -0.30),
    (1261, -0.175),
    (1321, 0.01),
    (1385, 0.04),
    (1491, 0.065),
    (1561, 0.08),
    (1630, -0.07),
    (1701, -0.255),
    (1770, -0.19),
    (1800, -0.17),
]


def set_exposure(scene):
    """Replace only the exposure channel."""
    data = scene.animation_data
    if data and data.action and data.action_slot:
        for layer in data.action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(data.action_slot)
                if bag:
                    for curve in list(bag.fcurves):
                        if curve.data_path == "view_settings.exposure":
                            bag.fcurves.remove(curve)
    for frame, stop in STOPS:
        scene.view_settings.exposure = BASE + stop
        scene.view_settings.keyframe_insert(data_path="exposure", frame=frame)
    data = scene.animation_data
    if data.action.users == 1:
        data.action.name = "Exposure / wall to sunlight"
    bag = data.action.layers[0].strips[0].channelbag(data.action_slot)
    curve = bag.fcurves.find("view_settings.exposure")
    for pt in curve.keyframe_points:
        pt.interpolation = "BEZIER"
        pt.handle_left_type = pt.handle_right_type = "AUTO_CLAMPED"
    curve.update()
    scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
