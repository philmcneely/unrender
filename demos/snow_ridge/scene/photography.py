"""Optical finishing in linear scene RGB for Blender 5.1.
All spatial operations use either the renderer output or sensor coordinates.
No displacement, plate, offsets or tracked screen mask.
"""

import bpy


def build(scene):
    tree = bpy.data.node_groups.new("Ascent  /  Lens and sensor", "CompositorNodeTree")
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = tree
    scene.render.use_compositing = True
    scene.render.compositor_device = "CPU"

    def make(kind, label, x, y):
        k = tree.nodes.new(kind)
        k.location = (x, y)
        k.label = k.name = label
        k.width = 186
        return k

    def feed(node, socket, value):
        dst = node.inputs[socket]
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, dst)
        else:
            dst.default_value = value

    def combine(label, x, y, op, image, light, amount):
        k = make("ShaderNodeMix", label, x, y)
        k.data_type = "RGBA"
        k.blend_type = op
        k.clamp_result = False
        feed(k, 0, amount)
        feed(k, 6, image)
        feed(k, 7, light)
        return k.outputs[2]

    def blur(label, x, y, im, r):
        k = make("CompositorNodeBlur", label, x, y)
        feed(k, "Size", (r, r))
        feed(k, "Image", im)
        return k.outputs[0]

    def math(label, x, y, op, a, b):
        k = make("ShaderNodeMath", label, x, y)
        k.operation = op
        feed(k, 0, a)
        feed(k, 1, b)
        return k.outputs[0]

    r = make("CompositorNodeRLayers", "Cycles  ·  radiance", -1430, 490)
    raw = r.outputs["Image"]
    # Gentle, small-scale detail transfer on the denoised signal. The residual
    # vanishes on uniform surfaces. No stochastic film grain or time-varying filter.
    low = blur("Emulsion  ·  detail scale", -1200, 172, raw, 2.4)
    band = combine("Fine detail", -973, 194, "SUBTRACT", raw, low, 1.0)
    detail = combine("Acutance", -734, 460, "ADD", raw, band, 0.19)
    # Diameter relative to the sensor diagonal. Keep the scene centre sharp.
    pos = make("CompositorNodeImageCoordinates", "Sensor coordinates", -1410, -330)
    feed(pos, "Image", raw)
    delta = make("ShaderNodeVectorMath", "Lens centre", -1170, -330)
    delta.operation = "SUBTRACT"
    feed(delta, 0, pos.outputs["Normalized"])
    feed(delta, 1, (0.5, 0.5, 0))
    scale = make("ShaderNodeVectorMath", "16 : 9  ·  sensor pitch", -942, -330)
    scale.operation = "MULTIPLY"
    feed(scale, 0, delta.outputs[0])
    feed(scale, 1, (1.0, 0.5625, 0))
    rs = make("ShaderNodeVectorMath", "Squared ray radius", -708, -330)
    rs.operation = "DOT_PRODUCT"
    feed(rs, 0, scale.outputs[0])
    feed(rs, 1, scale.outputs[0])
    r2 = rs.outputs["Value"]
    blend = math("Peripheral response", -468, -110, "MULTIPLY", r2, 0.52)
    fall = math("Light loss  ·  EV", -205, -306, "MULTIPLY", r2, -0.53)
    soft = blur("Edge spread", -480, 125, detail, 1.65)
    field = combine("Peripheral resolution", -211, 485, "MIX", detail, soft, blend)
    # A soft highlight halo and broad veil from the brightest snow only.
    bloom = make("CompositorNodeGlare", "Highlight diffusion", 44, 490)
    feed(bloom, "Image", field)
    feed(bloom, "Type", "Bloom")
    feed(bloom, "Quality", "Medium")
    feed(bloom, "Threshold", 1.10)
    feed(bloom, "Smoothness", 0.68)
    feed(bloom, "Strength", 0.052)
    feed(bloom, "Size", 0.22)
    feed(bloom, "Saturation", 0.8)
    e = make("CompositorNodeExposure", "Lens transmission", 313, 474)
    feed(e, "Image", bloom.outputs["Image"])
    feed(e, "Exposure", fall)
    final = make("NodeGroupOutput", "Scene-linear  →  AgX", 573, 475)
    tree.links.new(e.outputs["Image"], final.inputs[0])
    return tree
