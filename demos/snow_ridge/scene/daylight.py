"""The key direction is fitted against the long axe shadows. No background plate."""

import bpy
import numpy as np
from mathutils import Vector

from .common import coll, link
from .exposure import BASE

LIGHT = (1.0, -0.471, 0.234)


def trim_spur():
    # The upper edge casting the shadow at the last plant lies on the far
    # side of the buttress. Refit its profile as the inferred key is lowered.
    from_slope = np.array((-0.301 / 0.927, 0.321 / 0.927))
    shift = np.array(LIGHT[1:]) - from_slope
    for o in bpy.context.scene.objects:
        if not o.name.startswith(("02   •   Buttress", "03   •   Snow in the joints")):
            continue
        xyz = np.empty(3 * len(o.data.vertices), dtype="f")
        o.data.vertices.foreach_get("co", xyz)
        v = xyz.reshape(-1, 3)
        t = np.clip((v[:, 0] - 1.62) / 1.46, 0.0, 1.0)
        w = (v[:, 0] - 0.32) * t * t * (3.0 - 2.0 * t)
        v[:, 1:] += w[:, None] * shift
        o.data.vertices.foreach_set("co", xyz)
        o.data.update()


# Scene-linear RGB at successive sines of sky elevation, with a short
# continuation through the horizon for reflections off the valley floor.
SKY = (
    (0.0, (0.68, 0.56, 0.41)),
    (0.068, (0.533, 0.512, 0.426)),
    (0.155, (0.231, 0.367, 0.523)),
    (0.262, (0.136, 0.192, 0.31)),
    (0.45, (0.091, 0.114, 0.183)),
    (0.665, (0.048, 0.067, 0.121)),
    (1.0, (0.024, 0.04, 0.074)),
)


def build(ctx):
    scene = getattr(ctx, "scene", bpy.context.scene)
    sun = link(
        coll("01  ·  Daylight"),
        "Sun  |  first light",
        bpy.data.lights.new("Icefield  •  key", "SUN"),
    )
    sun.data.energy = 9.14
    # Effective source size includes a narrow aureole. The centre of the
    # disc stays exactly on the direction used when shaping the spur.
    sun.data.angle = 0.041
    sun.data.color = (1.0, 0.77, 0.445)
    sun.rotation_euler = Vector(LIGHT).to_track_quat("Z", "Y").to_euler()
    # Retain the amber key on the exposed crust. Attenuate its long-wave
    # return once, only for paths that already scattered off a diffuse face.
    sun.data.use_nodes = True
    lamp = sun.data.node_tree
    source = next(n for n in lamp.nodes if n.type == "EMISSION")
    depth = lamp.nodes.new("ShaderNodeLightPath")
    depth.location = (source.location.x - 530, source.location.y)
    bounce = lamp.nodes.new("ShaderNodeMixRGB")
    bounce.location = (source.location.x - 260, source.location.y)
    bounce.label = "Indirect sun • cool return"
    bounce.inputs[1].default_value = (1.0, 1.0, 1.0, 1.0)
    bounce.inputs[2].default_value = (0.80, 0.82, 1.0, 1.0)
    lamp.links.new(depth.outputs["Diffuse Depth"], bounce.inputs[0])
    lamp.links.new(bounce.outputs[0], source.inputs["Color"])
    world = scene.world = bpy.data.worlds.new("High pass  /  cirrus")
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    world.cycles.sampling_method = "NONE"

    def node(kind, label, x, y, values=(), **settings):
        n = tree.nodes.new("ShaderNode" + kind)
        n.label = label
        n.location = (x, y)
        for key, val in settings.items():
            setattr(n, key, val)
        for k, val in values.items() if isinstance(values, dict) else enumerate(values):
            if isinstance(val, bpy.types.NodeSocket):
                tree.links.new(val, n.inputs[k])
            else:
                n.inputs[k].default_value = val
        return n

    def curve(label, x, y, t, a, b, lo=0.0, hi=1.0):
        return node(
            "MapRange",
            label,
            x,
            y,
            (t, a, b, lo, hi),
            interpolation_type="SMOOTHERSTEP",
            clamp=True,
        ).outputs[0]

    def mix(label, x, y, t, a, b, mode="MIX"):
        return node("MixRGB", label, x, y, (t, a, b), blend_type=mode).outputs[0]

    def product(label, x, y, a, b):
        return node("Math", label, x, y, (a, b), operation="MULTIPLY").outputs[0]

    # The world normal points back along the outward ray. No window or
    # screen coordinates are used, including in the cloud field.
    normal = node("TexCoord", "Incoming direction", -2470, 420).outputs["Normal"]
    xyz = node("SeparateXYZ", "World axes", -2230, 990, (normal,)).outputs
    altitude = node(
        "Math", "Elevation", -2010, 1120, (xyz[2], -1.08, 0.05), operation="MULTIPLY_ADD"
    ).outputs[0]
    ramp = node("ValToRGB", "Air at the pass", -1740, 1180, (altitude,), width=245)
    ramp.color_ramp.interpolation = "B_SPLINE"
    elements = ramp.color_ramp.elements
    elements.remove(elements[1])
    for i, (height, color) in enumerate(SKY):
        stop = elements.new(height) if i else elements[0]
        stop.position = height
        stop.color = (*color, 1.0)
    west = curve("Westward view", -1740, 770, xyz[0], -0.24, 0.96)
    clear = curve("Above the valley haze", -1460, 710, altitude, 0.045, 0.43)
    tint = mix("Clear air", -1160, 850, clear, (1.06, 1.24, 1.31, 1.0), (1.18, 1.32, 1.45, 1.0))
    sky = mix("Western horizon", -900, 1040, west, ramp.outputs[0], tint, "MULTIPLY")

    # Twisted high cloud: the low-frequency envelope interrupts long filaments.
    centre = node(
        "VectorMath",
        "Cirrus bank",
        -2170,
        300,
        (normal, (0.092, -0.851, -0.46)),
        operation="SUBTRACT",
    ).outputs[0]
    extent = node(
        "VectorMath", "Angular extent", -1950, 300, (centre, (1.45, 3.7, 5.6)), operation="MULTIPLY"
    ).outputs[0]
    radius = node(
        "VectorMath", "Feather radius", -1700, 300, (extent,), operation="LENGTH"
    ).outputs[1]
    veil = curve("Outer wisps", -1440, 300, radius, 0.19, 1.26, 0.70, 0.003)
    wind = node(
        "VectorRotate", "Shear", -2140, -92, {0: normal, "Angle": 0.086}, rotation_type="Y_AXIS"
    ).outputs[0]
    stretched = node(
        "VectorMath", "Wind direction", -1890, -92, (wind, (3.1, 9.4, 31.0)), operation="MULTIPLY"
    ).outputs[0]
    threads = node(
        "TexNoise",
        "Ice filaments",
        -1640,
        -92,
        {"Vector": stretched, "Scale": 2.16, "Detail": 5.0, "Roughness": 0.565, "Distortion": 0.54},
    ).outputs[0]
    density = curve("Thin threads", -1390, -92, threads, 0.43, 0.734, 0.0, 0.82)
    patches = node(
        "TexNoise",
        "Gaps between streamers",
        -1640,
        -640,
        {"Vector": extent, "Scale": 2.42, "Detail": 2.4, "Roughness": 0.54},
    ).outputs[0]
    bank = curve("Variable coverage", -1380, -640, patches, 0.31, 0.63, 0.052, 1.0)
    broken = product("Broken veil", -1100, -55, bank, density)
    cover = product("Cirrus optical cover", -855, 210, veil, broken)
    visible = mix("High cirrus", -530, 580, cover, sky, (0.495, 0.53, 0.61, 1.0))

    # A broad angular approximation to the incident sky for diffuse
    # paths. A warmer sector faces the grazing sun, cooler skylight fills
    # reverse slopes. Indirect rays still obey the actual terrain occlusion.
    height = curve("Snow to zenith", -1050, -641, xyz[2], -0.79, 0.55)
    diffuse = mix(
        "Skylight and snow return",
        -794,
        -620,
        height,
        (0.105, 0.133, 0.23, 1.0),
        (0.147, 0.152, 0.19, 1.0),
    )
    cosine = node(
        "VectorMath",
        "Cosine to sun",
        -1060,
        -1080,
        (normal, -Vector(LIGHT).normalized()),
        operation="DOT_PRODUCT",
    ).outputs[1]
    halo = curve("Light near the sun", -790, -1030, cosine, 0.875, 1.0)
    fill = mix("Low sun through air", -534, -615, halo, diffuse, (0.78, 0.68, 0.58, 1.0))
    path = node("LightPath", "Ray type", -510, -1040).outputs
    specular = product("Glossy sky", -240, -633, path["Is Glossy Ray"], 0.34)
    weight = node(
        "Math", "Visible sky", 18, -280, (path["Is Camera Ray"], specular), operation="MAXIMUM"
    ).outputs[0]
    illumination = mix("Diffuse and reflected sky", 265, 170, weight, fill, visible)
    background = node("Background", "Pass", 501, 170, (illumination,))
    node("OutputWorld", "Daylight", 732, 170, (background.outputs[0],))
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = BASE
