"""Final colour timing of direct and reflected light, set once for all views."""

import bpy


def calibrate(scene):
    sun = next(o.data for o in scene.objects if o.type == "LIGHT" and o.data.type == "SUN")
    # Low elevation, amber direct beam and cool fill from open sky.
    sun.color = (1.0, 0.755, 0.366)
    bounce = next(n for n in sun.node_tree.nodes if n.label == "Indirect sun • cool return")
    bounce.inputs[2].default_value = (0.64, 0.79, 0.98, 1.0)
    diffuse = next(n for n in scene.world.node_tree.nodes if n.label == "Skylight and snow return")
    diffuse.inputs[1].default_value = (0.113, 0.144, 0.219, 1.0)
    diffuse.inputs[2].default_value = (0.146, 0.153, 0.187, 1.0)
    # On exposed ice an optically longer path absorbs more red. The tuning
    # is shared across the whole climb and uses only the two mesh fields.
    nodes = bpy.data.materials["Snow • wind slab & firn"].node_tree.nodes
    stops = nodes["Snow • firn • refrozen ice"].color_ramp.elements
    stops[1].color = (0.872, 0.935, 0.987, 1.0)
    stops[2].color = (0.681, 0.817, 0.921, 1.0)
    stops[3].color = (0.451, 0.623, 0.787, 1.0)
    nodes["Deepening ice • b"].inputs[3].default_value = 0.36
    nodes["Frost over ice"].inputs[3].default_value = 0.728
    _shelter(scene)
    granular(scene)


def _shelter(scene):
    """Lengthen the downhill end of the actual outcrop. The cliff casts
    a wider penumbra across the traverse. Frost persists on the shaded ice."""
    import numpy as np

    def smooth(t):
        q = np.clip(t, 0.0, 1.0)
        return q * q * (3.0 - 2.0 * q)

    for o in scene.objects:
        if not o.name.startswith(
            ("02   •   Buttress", "03   •   Snow in the joints", "01   •   Firn   |   survey")
        ):
            continue
        m = o.data
        xyz = np.empty((len(m.vertices), 3), "f")
        m.vertices.foreach_get("co", xyz.ravel())
        x, y, z = xyz.T
        if "survey" in o.name:
            ice = m.attributes["ice"]
            p = np.empty(len(x), "f")
            ice.data.foreach_get("value", p)
            shelter = smooth((y + 1.52) / 1.21) * smooth((1.81 - y) / 0.64)
            p *= 1.0 - 0.324 * shelter
            ice.data.foreach_set("value", p)
        else:
            # Only the back edge, away from the route and talus.
            y -= (
                0.30
                * smooth((-y - 1.33) / 0.94)
                * smooth((x - 2.13) / 0.69)
                * smooth((z + 1.42) / 1.7)
            )
            m.vertices.foreach_set("co", xyz.ravel())
        m.update()


def granular(scene):
    """Preserve the angular collision mesh while rounding the snow between fractures."""
    import numpy as np

    shards = [ob for ob in scene.objects if "Fragments" in ob]
    if not shards:
        return
    for ob in shards:
        m = ob.data
        m.polygons.foreach_set("use_smooth", np.ones(len(m.polygons), dtype=np.bool_))
        m.update()
    tree = shards[0].data.materials[0].node_tree
    relief = tree.nodes["Powder relief"]
    tree.nodes["Sugar grains"].inputs["Scale"].default_value = 1036.0
    tree.nodes["Sugar grains"].inputs["Detail"].default_value = 1.45
    relief.inputs["Distance"].default_value = 0.00064
    relief.inputs["Filter Width"].default_value = 0.66
    # Keep some of the broken outer planes under the finer sugar snow.
    frame = tree.nodes.new("ShaderNodeNewGeometry")
    frame.name = frame.label = "Chip surface"
    frame.location = (-1090, -640)
    planes = tree.nodes.new("ShaderNodeVectorMath")
    planes.operation = "MULTIPLY_ADD"
    planes.name = planes.label = "Exposed fractures"
    planes.location = (-830, -672)
    tree.links.new(frame.outputs["True Normal"], planes.inputs[0])
    planes.inputs[1].default_value = (0.26, 0.26, 0.26)
    tree.links.new(frame.outputs["Normal"], planes.inputs[2])
    axis = tree.nodes.new("ShaderNodeVectorMath")
    axis.operation = "NORMALIZE"
    axis.location = (-560, -655)
    tree.links.new(planes.outputs[0], axis.inputs[0])
    tree.links.new(axis.outputs[0], relief.inputs["Normal"])
