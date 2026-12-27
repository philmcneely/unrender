"""Editable Cycles surfaces for the near ridge. Object coordinates in metres.

The terrain's point attribute "ice" runs from new snow (0) through firn to
exposed pressure ice (1). "cavity" is the local depth of eroded channels
normalised by 10 cm. Missing attributes give undisturbed snow.
"""

import bpy


class _Surface:
    """Node layout in columns. Helpers accept either values or node sockets."""

    def __init__(self, name, preview, roughness, ior):
        self.mat = bpy.data.materials.new(name)
        self.mat.diffuse_color = (*preview, 1)
        self.mat.roughness = roughness
        self.tree = self.mat.node_tree
        self.tree.nodes.clear()
        self.output = self.node("OutputMaterial", "Surface", 1, 100)
        self.bsdf = self.node(
            "BsdfPrincipled", "Optical properties", 0, 100, {"Roughness": roughness, "IOR": ior}
        )
        self.put(self.output, "Surface", self.bsdf.outputs[0])
        self.coord = self.node("TexCoord", "Local metres", -7, 320).outputs["Object"]

    def put(self, node, key, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, node.inputs[key])
        else:
            node.inputs[key].default_value = value

    def node(self, kind, label, x, y, inputs=None, **properties):
        node = self.tree.nodes.new("ShaderNode" + kind)
        node.name = node.label = label
        node.location = 265 * x, y
        node.width = 211 if kind != "BsdfPrincipled" else 236
        for key, value in properties.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.put(node, key, value)
        return node

    def noise(self, label, x, y, freq, detail, rough, coord=None, warp=0.0):
        return self.node(
            "TexNoise",
            label,
            x,
            y,
            {
                "Vector": self.coord if coord is None else coord,
                "Scale": freq,
                "Detail": detail,
                "Roughness": rough,
                "Distortion": warp,
            },
        ).outputs[0]

    def math(self, label, x, y, operation, *values, clamp=False):
        return self.node(
            "Math", label, x, y, dict(enumerate(values)), operation=operation, use_clamp=clamp
        ).outputs[0]

    def map(self, label, x, y, value, lo, hi, start, end):
        return self.node(
            "MapRange",
            label,
            x,
            y,
            {0: value, 1: lo, 2: hi, 3: start, 4: end},
            interpolation_type="SMOOTHSTEP",
            clamp=True,
        ).outputs[0]

    def vector(self, label, x, y, operation, *values):
        return self.node(
            "VectorMath", label, x, y, dict(enumerate(values)), operation=operation
        ).outputs[0]

    def mix(self, label, x, y, factor, a, b, color=False):
        i = 6 if color else 2
        return self.node(
            "Mix", label, x, y, {0: factor, i: a, i + 1: b}, data_type="RGBA" if color else "FLOAT"
        ).outputs[int(color) * 2]

    def ramp(self, label, x, y, value, stops):
        n = self.node("ValToRGB", label, x, y, {0: value})
        colors = n.color_ramp.elements
        colors.remove(colors[1])
        for i, (position, rgb) in enumerate(stops):
            el = colors.new(position) if i else colors[0]
            el.position = position
            el.color = (*rgb, 1.0)
        return n.outputs[0]

    def bump(self, label, x, y, height, depth, normal=None, width=0.85):
        n = self.node(
            "Bump",
            label,
            x,
            y,
            {"Height": height, "Distance": depth, "Strength": 1.0, "Filter Width": width},
        )
        if normal is not None:
            self.put(n, "Normal", normal)
        return n.outputs[0]

    def finish(self, **settings):
        for key, value in settings.items():
            self.put(self.bsdf, key.replace("_", " "), value)
        for node in self.tree.nodes:
            node.select = node == self.bsdf
        self.tree.nodes.active = self.bsdf
        return self.mat


def _footprint(s):
    # Equivalent distance at the review width for the 101° POV. Keep actual
    # texture frequencies in metres. Only the filters vary with projection.
    pitch = s.node("Value", "512 / output width", -10, -530).outputs[0]
    pitch.default_value = 1.0
    driver = pitch.driver_add("default_value").driver
    for name, prop in (("width", "resolution_x"), ("pct", "resolution_percentage")):
        var = driver.variables.new()
        var.name = name
        var.type = "CONTEXT_PROP"
        var.targets[0].context_property = "ACTIVE_SCENE"
        var.targets[0].data_path = "render." + prop
    driver.expression = "51200 / max(1, width * pct)"
    distance = s.node("CameraData", "Viewing distance", -10, -195).outputs["View Distance"]
    grazing = s.node("LayerWeight", "Grazing angle", -10, -800, {"Blend": 0.5}).outputs["Facing"]
    stretch = s.map("Foreshortening", -9, -720, grazing, 0.32, 1.0, 1.0, 2.2)
    scale = s.math("Projected width", -8, -525, "MULTIPLY", pitch, stretch)
    return s.math("Filter distance • m", -7, -415, "MULTIPLY", distance, scale)


def _facets(s, distance, pack):
    # One finite spread of normals per cluster. The direct-light evaluation
    # of Cycles' GGX coat supplies the highlight, Fresnel term and shadows.
    # Never re-seed or magnify the cells with camera motion.
    fine = s.node(
        "TexVoronoi",
        "Rime clusters • 7.6 mm",
        -9,
        -1190,
        {"Vector": s.coord, "Scale": 132.0, "Detail": 0.0},
    )
    slab = s.node(
        "TexVoronoi",
        "Crust patches • 36 mm",
        -9,
        -1810,
        {"Vector": s.coord, "Scale": 28.0, "Detail": 0.0},
    )
    # A patch stands for correlated orientations across a crust, not a
    # single 36 mm grain. Choose the family in object space so an observer
    # crossing an LOD threshold never rotates the reflecting normal.
    patch = s.math("Crust islands", -8, -1620, "LESS_THAN", slab.outputs["Distance"], 0.43)
    axes = s.node(
        "Mix",
        "Local axes",
        -7,
        -1610,
        {0: patch, 4: fine.outputs["Color"], 5: slab.outputs["Color"]},
        data_type="VECTOR",
    ).outputs[1]
    jitter = s.vector("Facet orientations", -6, -1610, "SUBTRACT", axes, (0.5, 0.5, 0.5))
    # A tangent slope cannot flip a facet into the surface. Use the geometric
    # frame before the powder bump so all grains in a patch catch light together.
    orient = s.node(
        "VectorTransform",
        "Local to world",
        -5,
        -1610,
        {0: jitter},
        vector_type="VECTOR",
        convert_from="OBJECT",
        convert_to="WORLD",
    ).outputs[0]
    normal = s.node("NewGeometry", "Surface frame", -5, -1880).outputs["Normal"]
    tangent = s.vector("Crystal slopes", -4, -1610, "CROSS_PRODUCT", normal, orient)
    direction = s.vector(
        "Crystal axes", -3, -1610, "MULTIPLY_ADD", tangent, (1.28, 1.28, 1.28), normal
    )
    unit = s.vector("Facet normals", -2, -1610, "NORMALIZE", direction)
    fade = s.map("Unresolved facets", -6, -760, distance, 1.55, 4.4, 1.0, 0.0)
    edge = s.map("Filter crystal edges", -7, -1010, distance, 0.23, 1.85, 0.45, 0.64)
    mask = s.map("Finite crystal faces", -6, -1130, fine.outputs["Distance"], 0.19, edge, 1.0, 0.0)
    near = s.math("Rime area", -5, -860, "MULTIPLY", fade, mask)
    radius = s.map("Projected patch", -7, -2020, distance, 0.32, 3.9, 0.119, 0.425)
    core = s.map("Crust coverage", -6, -2030, slab.outputs["Distance"], 0.058, radius, 1.0, 0.0)
    resolve = s.map("Unresolved crust", -6, -2400, distance, 4.6, 11.0, 1.0, 0.0)
    far = s.math("Glazed area", -4, -2010, "MULTIPLY", core, resolve)
    area = s.mix("Resolved fraction", -3, -840, patch, near, far)
    lobe = s.mix("Rime to refrozen glaze", -2, -1110, pack, 0.182, 0.158)
    s.put(s.bsdf, "Coat Weight", area)
    s.put(s.bsdf, "Coat Normal", unit)
    s.put(s.bsdf, "Coat Roughness", lobe)
    # Effective lobe for a cluster of aligned interfaces. At normal incidence
    # F0 ~= .069 (about four times a single ice surface). Cycles attenuates the
    # underlying material by the coat. Individual ice still has IOR 1.31.
    s.put(s.bsdf, "Coat IOR", 1.71)


def _layer_return(s, pack, depth, pores):
    # Diffuse adding: a frosty scattering skin of reflectance r, transmittance
    # 1-r, above a substrate b. Sum the inter-layer returns:
    # r + (1-r)^2 b / (1-r b). The return stays <= 1 even in deep hollows.
    # r and b are effective art-directed reflectances, not measured coefficients.
    frost = s.map("Air at grain boundaries", -5, 2380, pores, 0.348, 0.648, 0.0, 1.0)
    fresh = s.mix("Wind-packed powder", -4, 2600, frost, 0.58, 0.93)
    frozen = s.mix("Frost over ice", -4, 2280, frost, 0.12, 0.806)
    skin = s.mix("Skin return • r", -3, 2540, pack, fresh, frozen)
    through = s.math("Through the skin", -2, 2580, "SUBTRACT", 1.0, skin)
    twice = s.math("Round trip", -1, 2580, "MULTIPLY", through, through)
    core = s.mix("Deepening ice • b", -3, 2140, depth, 0.67, 0.496)
    cycle = s.math("Internal reflection", -2, 2140, "MULTIPLY", core, skin)
    loss = s.math("Escape + absorption", -1, 2140, "SUBTRACT", 1.0, cycle)
    first = s.math("First bulk return", 0, 2580, "MULTIPLY", core, twice)
    multiple = s.math("Repeated bulk return", 1, 2310, "DIVIDE", first, loss)
    total = s.math("Diffuse return", 2, 2310, "ADD", skin, multiple)
    # Keep centimetre-scale air pockets achromatic. Absorption follows only
    # the slower pressure and cut fields, so the crust stays clean in shade.
    cut = s.math("Exposed ice", 0, 1760, "MULTIPLY", depth, 0.69)
    path = s.math("Packed path length", 1, 1760, "MAXIMUM", pack, cut)
    tint = s.ramp(
        "Snow • firn • refrozen ice",
        2,
        1760,
        path,
        [
            (0.0, (0.994, 0.989, 0.965)),
            (0.36, (0.938, 0.960, 1.0)),
            (0.72, (0.824, 0.889, 1.0)),
            (1.0, (0.724, 0.812, 1.0)),
        ],
    )
    color = s.vector("Snow tint", 3, 2310, "MULTIPLY", total, tint)
    return color, through


def _snow(solid_ice=False):
    s = _Surface(
        "Ice • fractured blue core" if solid_ice else "Snow • wind slab & firn",
        (0.53, 0.70, 0.79) if solid_ice else (0.914, 0.929, 0.909),
        0.265 if solid_ice else 0.505,
        1.31,
    )
    s.coord.node.location = -2650, 710
    s.bsdf.location.x = 4 * 265
    s.output.location.x = 5 * 265
    lenses = s.noise("Pressure bands", -9, 1180, 6.8, 1.0, 0.5)
    drift = s.vector(
        "Drift around hummocks", -8, 750, "MULTIPLY_ADD", lenses, (0.006, 0.044, 0.023), s.coord
    )
    cross = s.vector("Across the ridge", -7, 650, "MULTIPLY", drift, (0.147, 1.0, 0.79))
    ripple = s.noise("Scoured flutes", -6, 650, 15.0, 1.6, 0.46, cross)
    crest = s.map("Wind crust lip", -5, 690, ripple, 0.32, 0.71, 0.0, 1.0)
    crust = s.noise("Refrozen clusters", -6, 150, 31.0, 1.6, 0.51)
    distance = _footprint(s)
    fine = s.map("Resolved grains", -6, -405, distance, 0.26, 1.19, 0.218, 0.004)
    grains = s.noise("Granular breakup", -7, 130, 312.0, 0.85, 0.49)
    relief = s.mix("Wind crust", -4, 585, 0.34, crest, crust)
    grain_height = s.mix("Sintered grains", -5, 255, fine, crust, grains)
    height = s.mix("Relief in the crust", -3, 560, 0.53, relief, grain_height)
    amp = s.map("Filter small relief • m", -3, 125, distance, 0.46, 1.72, 0.0096, 0.0038)
    normal = s.bump("Grain relief", -1, 560, height, amp, width=1.13)
    displacement = s.node(
        "Displacement",
        "Snow skin • metres",
        4,
        560,
        {"Height": relief, "Scale": 0.0032, "Midlevel": 0.5},
        space="OBJECT",
    )
    s.mat.displacement_method = "DISPLACEMENT"
    s.mat.max_vertex_displacement = 0.0016
    s.put(s.output, "Displacement", displacement.outputs[0])

    # Vary optical paths with compression. A cavity changes the buried
    # layer only. Direct and indirect occlusion come from the geometry.
    if solid_ice:
        pack, depth = 1.0, 0.0
    else:
        attr = s.node("Attribute", "Packed path • ice", -8, 1510, attribute_name="ice")
        cut = s.node("Attribute", "Erosion • cavity", -7, 1880, attribute_name="cavity")
        scale = s.math("Patchy compression", -7, 1230, "MULTIPLY_ADD", lenses, -0.40, 1.20)
        pack = s.math(
            "Pressure ice fraction", -6, 1490, "MULTIPLY", attr.outputs["Fac"], scale, clamp=True
        )
        depth = cut.outputs["Fac"]
    pores = s.mix("Trapped air", -4, 190, 0.09, grain_height, crest)
    color, through = _layer_return(s, pack, depth, pores)
    # On this open height field spatial transport is a diffuse / Burley
    # partition of the same return. No additive pass or ground transmission.
    rough = s.mix("Densification", -2, -160, through, 0.57, 0.237)
    scatter = s.mix("Scattering fraction", -2, -475, through, 0.035, 0.18)
    length = s.mix("Diffusion scale • m", -2, -790, through, 0.006, 0.038)
    s.bsdf.subsurface_method = "BURLEY"
    _facets(s, distance, pack)
    return s.finish(
        Base_Color=color,
        Normal=normal,
        Roughness=rough,
        Subsurface_Weight=scatter,
        Subsurface_Radius=(0.68, 0.88, 1.0),
        Subsurface_Scale=length,
        Diffuse_Roughness=0.19,
        Transmission_Weight=0.045 if solid_ice else 0.0,
    )


def _powder():
    # The impact debris is often only a few pixels across.
    s = _Surface("Snow • loose impact powder", (0.928, 0.923, 0.904), 0.49, 1.31)
    s.coord.node.location.x = -815
    sugar = s.noise("Sugar grains", -2, 120, 172.0, 0.6, 0.47)
    color = s.ramp(
        "Frost", -1, 120, sugar, [(0.24, (0.78, 0.825, 0.837)), (0.62, (0.971, 0.960, 0.929))]
    )
    normal = s.bump("Powder relief", -1, -235, sugar, 0.00048)
    return s.finish(
        Base_Color=color,
        Normal=normal,
        Diffuse_Roughness=0.32,
        Coat_Weight=0.30,
        Coat_Roughness=0.30,
        Coat_IOR=1.31,
    )


def _rock():
    s = _Surface("Rock • banded alpine gneiss", (0.178, 0.14, 0.116), 0.69, 1.52)
    s.coord.node.location.x = -1620
    # Inclined foliation, pale quartzo-feldspathic ribbons, dark mica.
    rotate = s.node(
        "VectorRotate",
        "Dip of the bands",
        -5,
        355,
        {"Vector": s.coord, "Axis": (0.71, -0.62, 0.26), "Angle": -0.56},
    ).outputs[0]
    stretched = s.vector("Foliation", -4, 355, "MULTIPLY", rotate, (0.32, 0.54, 2.9))
    veins = s.noise("Quartz ribbons", -3, 355, 9.5, 4.0, 0.63, stretched, 0.28)
    chips = s.noise("Shard edges", -3, -155, 64.0, 3.0, 0.61)
    grain = s.noise("Mica", -3, -660, 422.0, 1.0, 0.58)
    base = s.mix("Bed texture", -2, 320, 0.28, veins, chips)
    mineral = s.mix("Mineral deposits", -2, 30, 0.19, base, grain)
    color = s.ramp(
        "Mineral palette",
        -1,
        240,
        mineral,
        [
            (0.28, (0.023, 0.022, 0.025)),
            (0.422, (0.062, 0.056, 0.054)),
            (0.49, (0.142, 0.114, 0.094)),
            (0.54, (0.226, 0.182, 0.137)),
            (0.603, (0.30, 0.265, 0.227)),
            (0.63, (0.535, 0.486, 0.429)),
        ],
    )
    rough = s.mix("Exposed minerals", -1, -88, grain, 0.91, 0.4)
    layered = s.bump("Fractures", -1, -390, base, 0.018)
    normal = s.bump("Crystalline grain", -1, -704, grain, 0.00072, layered)
    return s.finish(Base_Color=color, Normal=normal, Roughness=rough, Diffuse_Roughness=0.42)


def build(ctx):
    """Provide all four native, editable materials without scene-side effects."""
    ctx.snow = _snow()
    ctx.ice = _snow(True)
    # Stay available for editing even when every cut is part of the firn mesh.
    ctx.ice.use_fake_user = True
    ctx.powder = _powder()
    ctx.rock = _rock()
