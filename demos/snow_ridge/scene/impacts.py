"""Crampon and axe strikes. SI units, 60 Hz motion data. Everything bakes into the .blend.

The snow stores two float fields per vertex, never a terrain-sized key per
contact. Each ejecta mesh contains its own absolute, linearly sampled shape
keys. Scrubbing or rendering frames in any order requires no simulation cache.
"""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

from . import granular, mpm
from .common import ANCHORS, coll, mesh
from .granular import MOTION_HZ, SUBSTEPS

UP = Vector((0, 0, 1))
ZATTR = "Pressure • displacement (m)"
TATTR = "Pressure • onset (f)"


def _curves(owner):
    ad = owner.animation_data
    if ad and ad.action and ad.action_slot:
        for layer in ad.action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(ad.action_slot)
                if bag:
                    yield from bag.fcurves


def _sample(owner, frame, name):
    values = list(getattr(owner, name))
    for fc in _curves(owner):
        if fc.data_path == name:
            values[fc.array_index] = fc.evaluate(frame)
    return values


def _rotation(owner, frame, yaw):
    if owner and owner.rotation_mode == "QUATERNION":
        return Quaternion(_sample(owner, frame, "rotation_quaternion")).normalized()
    return Quaternion(UP, yaw)


def _impulses(ctx):
    for a in ANCHORS:
        f, p, n = a["frame"], Vector(a["location"]), Vector(a["normal"]).normalized()
        approach = [ctx.spike_at(i) for i in range(f - 3, f + 1)]
        tip = min((ctx.spike_at(i) for i in range(f - 1, f + 5)), key=lambda v: (v - p).dot(n))
        depth = max(0.0, (p - tip).dot(n))
        # Velocity immediately before braking against the crust. Including
        # the slower follow-through would underestimate the ejection impulse.
        vn = max(0.0, max((a - b).dot(n) * MOTION_HZ for a, b in itertools.pairwise(approach)))
        fraction = min(0.5, max(0.0, (p - approach[-1]).dot(n) / max(depth, 0.001)))
        # Inverse smoothstep. The floor of the puncture must remain in
        # contact with the steel point during the first loaded frame.
        advance = 3.0 * (0.5 - math.sin(math.asin(1.0 - 2.0 * fraction * 0.86) / 3.0))
        if (p - approach[-2]).dot(n) <= 0.00001:
            advance = min(1.0, advance)
        # The axe displaces the snow with the shaft at its intersection with
        # the crust, even when the steel point is already buried.
        shaft = _rotation(getattr(ctx, "axe", None), f + 2, 0) @ UP
        crossing = tip + shaft * (depth / max(0.32, shaft.dot(n)))
        if (crossing - p).length < 0.022:
            p = crossing
        yield SimpleNamespace(
            label="Axe",
            ax=True,
            f=f,
            p=p,
            n=n,
            speed=vn,
            depth=depth,
            radius=0.103,
            orient=None,
            advance=advance,
        )
    for side, f, pos, yaw in ctx.steps:
        obj = ctx.boots[side]
        q = _rotation(obj, f, yaw)
        p = Vector(pos)
        n = q @ UP
        old = Vector(_sample(obj, max(1, f - 4), "location"))
        vn = max(0.0, (old - p).dot(n) * MOTION_HZ / 4)
        scale = float(obj.scale.x)
        supports = [p + q @ Vector((x, y, 0.0)) for x, y in ctx.teeth]
        load = np.array([max(0.0, ctx.ground(c.x, c.y) - c.z) for c in supports])
        yield SimpleNamespace(
            label="Crampon " + side,
            ax=False,
            f=f,
            p=p,
            n=n,
            speed=vn,
            depth=float(load.mean()),
            radius=0.34 * scale,
            orient=q,
            scale=scale,
            loads=load,
        )


def _smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _bell(x):
    return np.exp(-x * x)


def _axe_cut(event, rel, tile=None):
    # Distinct narrow puncture, skirt of compacted grains, and outward-turned
    # broken crust. Distance is measured in the local tangent plane.
    n = event.n
    tx = Vector((1.0, 0.0, -n.x / n.z)).normalized()
    ty = n.cross(tx)
    u, v = rel @ np.asarray(tx), rel @ np.asarray(ty)
    # Advect the brittle surface detail with the tangential displacement of
    # the uppermost MPM layer. Keep the bore centred on the steel.
    if tile is not None:
        loose = _smooth((np.hypot(u, v) - 0.010) / 0.012)
        du, dv = tile.drift(rel).T
        u -= loose * du
        v -= loose * dv
    theta = np.arctan2(v, u)
    phase = 0.23 * event.f
    r = np.hypot(u * 0.98, v * 1.02)
    rough = (
        0.0016 * np.sin(5 * theta + phase)
        + 0.0012 * np.cos(9 * theta + phase)
        + 0.0008 * np.sin(523 * u + 201 * v)
    )
    # Each radial shear plane has a narrow groove and a raised, tapering bank.
    angle = theta + 0.076 * np.sin(4 * theta + phase) + 0.055 * np.sin(3 * theta)
    split = np.sin(3 * angle + phase + r * 12.0)
    band = r + rough
    bore = 1 - _smooth((band - 0.008) / 0.011)
    depth = min(0.056, max(0.026, event.depth / max(n.z, 0.5)))
    crown = _bell((band - 0.031) / 0.012)
    edge = 0.53 + 0.25 * np.sin(3 * theta + phase) + 0.21 * np.sin(7 * theta)
    cracks = _bell(split / 0.245) * _bell((r - 0.032) / 0.018)
    shed = _bell((u - 0.023) / 0.024) * _bell((v + 0.020) / 0.016)
    dz = (
        -depth * bore
        - 0.005 * _bell((r - 0.016) / 0.013)
        + crown * (0.009 * edge + 0.006 * shed)
        - cracks * 0.0075
    )
    # The crust folds along the shaft's broad face. The free edge rises,
    # leaving a shallow shadow under the overhanging lip. Keep the plate
    # connected to the surrounding slab, distinct from the expelled chips.
    along = 0.865 * (u - 0.008) + 0.502 * (v + 0.029)
    across = 0.502 * (u - 0.008) - 0.865 * (v + 0.029)
    plate = (np.abs(along / 0.033) ** 4 + np.abs(across / 0.014) ** 4) ** 0.25 + 0.042 * np.sin(
        421 * u + phase
    )
    intact = 1.0 - _smooth((plate - 0.77) / 0.32)
    outer = _bell((plate - 1.16) / 0.16)
    uplift = np.clip(0.012 + 0.32 * across + 0.00042 * np.sin(318 * v), 0.006, 0.018)
    dz += (intact * (uplift - dz) - outer * 0.0026) * (1.0 - bore)
    if tile is not None:
        # The steel fixes the floor at full penetration. The surrounding
        # crust follows the residual column thickness of the continuum.
        dz += (1.0 - bore) * tile.sample(rel)
    delay = 0.29 * _smooth((r - 0.012) / 0.033) + (1.0 - event.advance) * bore
    return dz, np.maximum(0.0, delay)


def _boot_cut(ctx, event, rel, tile=None):
    # Inverse of the actual landed foot rotation. A point above the support
    # plane compacts only until the binding sits on the crust.
    q = event.orient
    axes = np.asarray(q.to_matrix())
    u, v, h = (rel @ axes).T
    # Surface vertices can move only vertically. Project onto the pitched
    # sole along world Z so deep uphill sockets still line up with the teeth.
    u -= h * axes[2, 0] / axes[2, 2]
    v -= h * axes[2, 1] / axes[2, 2]
    scale = event.scale
    x0, y0 = u / scale, v / scale
    x0 = x0 * (0.055 * scale / max(abs(x) for x, _ in ctx.teeth))
    width = (
        0.064
        + 0.008 * np.tanh(12 * y0)
        - 0.009 * _bell((y0 - 0.02) / 0.041)
        + 0.003 * np.sin(80 * y0 + event.f)
    )
    end = np.maximum(-0.055 - y0, y0 - 0.152)
    sd = scale * (
        np.hypot(np.maximum(0.0, np.abs(x0) - width + 0.052), np.maximum(0.0, end)) - 0.052
    )
    sole = 1.0 - _smooth((sd + 0.014) / 0.031)
    # Each point has its own elliptical socket and small heaved edges.
    tooth = np.zeros_like(h)
    picks = np.zeros_like(h)
    for x, y in ctx.teeth:
        front = y > 0.22 * scale
        if front:
            dy = np.clip(v - y, -0.059 * scale, 0.0)
            d = np.hypot((u - x) / 0.016, (v - y - dy) / 0.020)
            picks = np.maximum(picks, 1.0 - _smooth((d - 0.52) / 1.17))
        else:
            d = ((u - x) / 0.013) ** 2 + ((v - y) / 0.018) ** 2
            tooth = np.maximum(tooth, np.exp(-d))
    load = np.clip(h - 0.009, 0.0, 0.076)
    tooth_load = np.clip(h + 0.003, 0.0, 0.083)
    compress = np.maximum(sole * load, tooth * tooth_load)
    compress = np.maximum(compress, picks * np.clip(h + 0.004, 0.0, 0.124))
    rim = _bell((sd - 0.014) / 0.012) * (0.005 + 0.002 * np.sin(92 * v + 67 * u)) * (1.0 - picks)
    compression = np.clip((h + 0.006) / 0.025, 0.0, 1.0)
    uplift = rim * compression
    if tile is not None:
        # Keep narrow sub-grid sockets as unilateral clearance constraints.
        # The same pores cannot collapse twice under both the MPM and sole.
        motion = tile.sample(rel) * event.n.z
        # Fade out sub-resolution ripples from the coarser boot grid. They
        # otherwise remobilise distant, resting chips between unloaded teeth.
        motion *= _smooth((np.abs(motion) / tile.dx - 0.02) / 0.02)
        uplift += np.maximum(0.0, motion) * (1.0 - _smooth(compress / 0.002))
        compress = np.maximum(compress, -motion)
    dz = (uplift - compress) / max(0.65, event.n.z)
    delay = 0.8 * _smooth((0.165 - v) / 0.256)
    return dz, delay


def _continuum(ctx, event, **options):
    spike = None
    if event.ax:
        frames = range(event.f - 1, event.f + 5)
        f = min(frames, key=lambda t: (ctx.spike_at(t) - event.p).dot(event.n))
        spike = (
            np.asarray(ctx.spike_at(f)),
            np.asarray(_rotation(ctx.axe, f, 0.0).to_matrix()),
            float(ctx.axe.scale.x),
        )
    return mpm.solve(event, ctx.ground, ctx.teeth, spike, **options)


def _fields(ctx, events):
    geom = ctx.surface.data
    co = np.empty((len(geom.vertices), 3), np.float32)
    geom.vertices.foreach_get("co", co.ravel())
    dz = np.zeros(len(co), np.float32)
    onset = np.zeros_like(dz)
    for event in events:
        x, y, _ = event.p
        radius = event.radius
        sel = np.flatnonzero((abs(co[:, 0] - x) < radius) & (abs(co[:, 1] - y) < radius))
        rel = co[sel] - np.asarray(event.p)
        tile = _continuum(ctx, event) if getattr(ctx, "use_mpm", True) else None
        event.tile = tile
        change, delay = _axe_cut(event, rel, tile) if event.ax else _boot_cut(ctx, event, rel, tile)
        valid = (np.abs(change) > 0.000035) & (np.abs(rel[:, 2]) < radius * 1.65)
        # Avoid scooping out the same snow twice where loaded footprints overlap.
        valid &= (onset[sel] == 0.0) | ((dz[sel] >= 0.0) & (change < -0.004))
        ids = sel[valid]
        dz[ids] = change[valid]
        start = event.f - (1.0 if event.ax else 2.2)
        if event.f <= 1:
            start = -4.0
        onset[ids] = start + delay[valid]
        event.vertices = len(ids)
    for name, values in ((ZATTR, dz), (TATTR, onset)):
        attr = geom.attributes.get(name) or geom.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", values)
    geom.update()
    # Shared source arrays. Extract just one patch at a time during baking.
    tris = np.empty((len(geom.loop_triangles), 3), np.int32)
    geom.loop_triangles.foreach_get("vertices", tris.ravel())
    centres = co[tris, :2].mean(axis=1)
    poly = np.empty(len(tris), np.int32)
    geom.loop_triangles.foreach_get("polygon_index", poly)
    for event in events:
        event.patch = co, dz, onset, tris, centres, poly
    return int(np.count_nonzero(dz))


class _ContactSurface:
    """Static XY acceleration, animated planes using the exact GN time field."""

    def __init__(self, ctx, event):
        self.base = ctx.ground
        self.event = event
        self.start = event.f - (1 if event.ax else 2)
        co, dz, onset, tris, centres, poly = event.patch
        r = event.radius + (0.44 if event.ax else 0.16)
        sel = (abs(centres[:, 0] - event.p.x) < r) & (abs(centres[:, 1] - event.p.y) < r)
        ids, inv = np.unique(tris[sel], return_inverse=True)
        self.faces = inv.reshape(-1, 3)
        self.verts = co[ids].astype(float)
        self.dz, self.onset = dz[ids], onset[ids]
        v = self.verts
        self.top = float(v[:, 2].max() + 0.25)
        self.tree = BVHTree.FromPolygons(v.tolist(), self.faces.tolist(), all_triangles=True)
        # XY and triangle membership are invariant under vertical compaction.
        # For a hit on a moving triangle, add the displacement plane at (x,y).
        active = np.flatnonzero((self.dz != 0.0)[self.faces].any(axis=1))
        self.active = np.full(len(self.faces), -1, np.int32)
        self.active[active] = np.arange(len(active))
        self.motion = self.faces[active]
        # At output frames Blender may split a non-planar quad along the
        # other diagonal. Re-tessellate the changing faces for hull seating.
        which = np.unique(poly[sel][active])
        self.polys = [tuple(ctx.surface.data.polygons[int(i)].vertices) for i in which]
        self.skin = None
        self.skin_stamp = None
        tri = v[self.motion]
        self.origin = tri[:, 0]
        ab, ac = tri[:, 1] - self.origin, tri[:, 2] - self.origin
        det = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]
        self.grad = np.column_stack((ac[:, 1], -ab[:, 1], -ac[:, 0], ab[:, 0])) / det[:, None]
        self.end = event.f + 3
        self.stamp = None
        self.outside = 0
        if event.ax:
            # Use the actual scaled steel profile and the keyed spike pivot.
            self.scale = float(ctx.axe.scale.x)
            self.tool = [
                (ctx.spike_at(f), _rotation(ctx.axe, f, 0.0))
                for f in range(self.start, self.end + 1)
            ]
        self.advance(self.start)

    def output_skin(self, frame):
        if self.skin_stamp == frame or not self.polys:
            return
        self.skin_stamp = frame
        co, dz, onset = self.event.patch[:3]
        if not hasattr(self, "skin_ids"):
            self.skin_ids = np.unique([i for face in self.polys for i in face])
            remap = {int(i): j for j, i in enumerate(self.skin_ids)}
            self.skin_faces = [tuple(remap[i] for i in face) for face in self.polys]
        ids = self.skin_ids
        xyz = co[ids].copy()
        xyz[:, 2] += dz[ids] * _smooth((frame - onset[ids]) / 3.0)
        m = bpy.data.meshes.new("Transient • compacted patch")
        try:
            m.from_pydata(xyz.tolist(), [], self.skin_faces)
            tri = np.empty((len(m.loop_triangles), 3), np.int32)
            m.loop_triangles.foreach_get("vertices", tri.ravel())
            self.skin = BVHTree.FromPolygons(xyz.tolist(), tri.tolist(), all_triangles=True)
        finally:
            bpy.data.meshes.remove(m)

    def height(self, x, y):
        if self.skin:
            hit = self.skin.ray_cast((x, y, self.top), (0.0, 0.0, -1.0))[0]
            if hit is not None:
                return hit.z
        return self.sample(x, y)[0]

    def advance(self, frame):
        self.still = frame >= self.end
        t = min(self.end, frame)
        if self.stamp == t:
            return
        self.stamp = t
        dz = (self.dz * _smooth((t - self.onset) / 3.0))[self.motion]
        # Store as tuples once per time step for the many scalar ray tests.
        base = self.verts[self.motion, 2] + dz
        u = base[:, 1] - base[:, 0]
        v = base[:, 2] - base[:, 0]
        a, b, c, d = self.grad.T
        self.planes = np.column_stack(
            (self.origin[:, :2], base[:, 0], a * u + b * v, c * u + d * v)
        ).tolist()
        if self.event.ax:
            index = min(len(self.tool) - 2, max(0, int(t - self.start)))
            w = t - self.start - index
            (p, q), (p1, q1) = self.tool[index : index + 2]
            self.tip = p.lerp(p1, w)
            self.rot = q.slerp(q1, w)
            self.invrot = self.rot.inverted()

    def sample(self, x, y):
        hit, n, i, _ = self.tree.ray_cast((x, y, self.top), (0.0, 0.0, -1.0))
        if hit is None:
            self.outside += 1
            return self.base(x, y), _normal(self.base, x, y)
        j = self.active[i]
        if j < 0:
            return hit.z, n
        ox, oy, h, a, b = self.planes[j]
        return h + (x - ox) * a + (y - oy) * b, Vector((-a, -b, 1.0)).normalized()

    def tool_contact(self, g):
        if not self.event.ax:
            return False
        p = self.invrot @ (g.p - self.tip)
        if p.z < 0.0 or p.z > 0.14:
            return False
        # Tapered elliptical cross-section in the shaft frame, metres.
        a = min(0.0106 * self.scale, 0.0003 + 0.38 * p.z) + g.r
        b = min(0.01525 * self.scale, 0.0004 + 0.61 * p.z) + g.r
        d = math.hypot(p.x / a, p.y / b)
        if d >= 1.0 or d < 1.0e-8:
            return False
        n = self.rot @ Vector((p.x / (a * a), p.y / (b * b), 0.0)).normalized()
        g.p += self.rot @ Vector((p.x, p.y, 0.0)) * (1.0 / d - 1.0)
        g.v -= n * min(0.0, g.v.dot(n))
        return True


def _modifier(surface):
    group = bpy.data.node_groups.new("Plastic compaction • snow crust", "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    group.is_modifier = True

    def node(kind, x, y, label):
        n = group.nodes.new(kind)
        n.location = (x, y)
        n.label = label
        return n

    wire = group.links.new
    gi = node("NodeGroupInput", 375, 345, "Snow")
    go = node("NodeGroupOutput", 915, 345, "Impressions")
    frame = node("GeometryNodeInputSceneTime", -800, 90, "Playback")

    def field(name, y):
        attr = node("GeometryNodeInputNamedAttribute", -800, y, name)
        attr.data_type = "FLOAT"
        attr.inputs["Name"].default_value = name
        return attr.outputs["Attribute"]

    t0 = field(TATTR, -60)
    depth = field(ZATTR, -290)
    elapsed = node("ShaderNodeMath", -525, 90, "Time under load")
    elapsed.operation = "SUBTRACT"
    wire(frame.outputs["Frame"], elapsed.inputs[0])
    wire(t0, elapsed.inputs[1])
    progress = node("ShaderNodeMapRange", -300, 90, "Crush • 50 ms")
    progress.interpolation_type = "SMOOTHSTEP"
    progress.inputs["From Max"].default_value = 3.0
    wire(elapsed.outputs[0], progress.inputs["Value"])
    push = node("ShaderNodeMath", -65, 90, "Retain plastic strain")
    push.operation = "MULTIPLY"
    wire(progress.outputs[0], push.inputs[0])
    wire(depth, push.inputs[1])
    xyz = node("ShaderNodeCombineXYZ", 165, 90, "Depth along Z")
    wire(push.outputs[0], xyz.inputs["Z"])
    deform = node("GeometryNodeSetPosition", 615, 345, "Compress snow")
    wire(gi.outputs[0], deform.inputs["Geometry"])
    wire(xyz.outputs[0], deform.inputs["Offset"])
    wire(deform.outputs[0], go.inputs[0])
    mod = surface.modifiers.new("Ice axe & crampon impressions", "NODES")
    mod.node_group = group


def _normal(ground, x, y):
    h = 0.003
    return Vector(
        (ground(x - h, y) - ground(x + h, y), ground(x, y - h) - ground(x, y + h), 2 * h)
    ).normalized()


def _seeds(ctx, event, surface, rng):
    """Discretize small connected lobes of the loaded shell before yield."""
    grains = []
    rand = rng.uniform
    if event.ax:
        count = 14 if event.f == 820 else 9
        n = event.n
        right = Vector((1.0, 0.0, -n.x / n.z)).normalized()
        uphill = n.cross(right)
        # Oblique insertion. More work goes into the uphill fan, while
        # larger, slow pieces remain around the broken lip.
        sectors = []
        for i in range(count):
            a = math.tau * (i + rand(-0.31, 0.31)) / count
            out = right * math.cos(a) + uphill * math.sin(a)
            centre = event.p + out * rand(0.019, 0.041)
            focus = max(0.0, out.dot((uphill * 0.87 - right * 0.49).normalized()))
            load = min(1.0, event.depth / 0.035) * rand(0.72, 1.0)
            sectors.append((centre, out, load, 0.27 + 0.73 * focus**2, rand(0.06, 0.48)))
    else:
        # Sample distinct loaded teeth without replacement. The front pair
        # displaces snow forward. Side points drive grains off the sole.
        weights = np.minimum(event.loads, 0.045) + 1.0e-6
        indices = rng.choice(
            len(weights), size=min(5, len(weights)), replace=False, p=weights / weights.sum()
        )
        sectors = []
        for i in indices:
            x, y = ctx.teeth[i]
            front = y > 0.22 * event.scale
            local = Vector(
                (math.copysign(0.35 if front else 1.0, x), 1.0 if front else rand(-0.28, 0.28), 0.0)
            ).normalized()
            out = event.orient @ local
            centre = event.p + event.orient @ Vector((x, y, 0.0)) + 0.025 * out
            load = min(1.0, float(event.loads[i]) / 0.032)
            delay = 0.16 + 0.79 * max(0.0, (0.22 - y) / 0.38)
            sectors.append((centre, out, load, 0.64 + 0.36 * load, delay))
    for centre, out, load, focus, delay in sectors:
        h, n = surface.sample(centre.x, centre.y)
        centre.z = h
        out = (out - n * out.dot(n)).normalized()
        side = n.cross(out)
        core = rand(0.00225, 0.00585) if event.ax else rand(0.0033, 0.0061)
        phase = rand(0.0, math.tau)
        # A larger matrix chip, six angular neighbours, and a finer
        # upper grain. Contact and cohesion determine which move together.
        for j in range(8):
            radius = core if j == 0 else rand(0.00145, 0.00315)
            theta = phase + math.tau * (j - 1 + rand(-0.09, 0.09)) / 6.0
            radial = out * math.cos(theta) + side * math.sin(theta)
            offset = (core + radius) * rand(0.91, 1.06) if 0 < j < 7 else 0.0
            p = centre + radial * offset
            z, normal = surface.sample(p.x, p.y)
            p.z = z + radius / max(normal.z, 0.62)
            if j == 7:
                p = grains[-7].p + (n + radial * 0.25).normalized() * (radius + core)
                p.z = max(p.z, surface.sample(p.x, p.y)[0] + radius)
            # Response integrated over a finite pressure pulse in solve().
            # Heavier aggregates retain more of the work as local crushing.
            speed = min(2.3, event.speed) * focus * (0.42 + 0.58 * load)
            speed *= (0.14 if j == 0 else rand(0.35, 1.12)) * (0.0024 / radius) ** 0.48
            direction = (out + side * rand(-0.45, 0.45)).normalized()
            v = speed * (direction * rand(0.51, 0.97) + n * rand(0.26, 0.68))
            if v.length_squared > 1.95**2:
                v.length = 1.95
            g = granular.Grain(
                p,
                radius,
                v,
                float(load) * rand(0.58, 1.04),
                delay + rand(0.0, 0.36),
                rand(-38.0, 38.0) * (0.28 if j == 0 else 1.0),
            )
            grains.append(g)
    # The local upper layer also imparts its non-inward velocity to the
    # fractured aggregates. Their original pulse, bonds and support solver
    # remain live. No new fragments or random draws are introduced.
    if getattr(event, "tile", None) is not None:
        rel = np.array([tuple(g.p - event.p) for g in grains])
        launch = event.tile.launch(rel)
        delta = []
        for g, velocity in zip(grains, launch):
            before = g.kick.copy()
            g.kick += Vector(velocity)
            if g.kick.length_squared > 1.95**2:
                g.kick.length = 1.95
            delta.append((g.kick - before).length)
        event.tile.stats["MPM max kick change (m/s)"] = max(delta)
    return grains


def _shard(rng, large):
    # Tilted cleavages and irregular thickness break up the flat layers.
    count = 8 if large else 5
    r = rng.uniform
    vertices, faces = [], []
    width = r(0.64, 0.98)
    thickness = r(0.41, 0.79) if large else r(0.62, 0.99)
    slope = r(-0.28, 0.28)
    for layer in (0, 1):
        for j in range(count):
            theta = math.tau * (j + r(-0.16, 0.16)) / count
            dist = r(0.68, 1.21)
            x = math.cos(theta) * dist
            vertices.append(
                (
                    x,
                    math.sin(theta) * dist * width,
                    thickness * ((0.53 if layer else -0.53) + r(-0.22, 0.22)) + slope * x,
                )
            )
    vertices.extend(
        [
            (r(-0.28, 0.28), r(-0.21, 0.21), -0.81 * thickness),
            (r(-0.28, 0.28), r(-0.21, 0.21), 0.84 * thickness),
        ]
    )
    for j in range(count):
        k = (j + 1) % count
        faces.extend(
            (
                (j, k, k + count),
                (j, k + count, j + count),
                (j, 2 * count, k),
                (j + count, k + count, 2 * count + 1),
            )
        )
    return np.asarray(vertices), faces


def _simulate(ctx, event, *, pairs=True, cohesion=True):
    rng = np.random.default_rng(17833 + event.f * 7 + int(event.ax))
    surface = _ContactSurface(ctx, event)
    grains = _seeds(ctx, event, surface, rng)
    frames, stats = granular.solve(
        grains, surface, rng, surface.start, pairs=pairs, cohesion=cohesion
    )
    return surface, grains, frames, stats


def _stack_offset(upper, lower, upper_faces, lower_faces):
    # Vertices against opposing triangles, tested both ways. The original
    # supporting sphere can be wider or taller than the chipped mesh.
    def gaps(first, second, faces, sign):
        tree = BVHTree.FromPolygons(second.tolist(), faces)
        for x, y, z in first:
            hit = tree.ray_cast((x, y, z + 0.04 * sign), (0.0, 0.0, -sign), 0.08)[0]
            if hit is not None:
                yield sign * (hit.z - z)

    return max(
        [*gaps(upper, lower, lower_faces, 1), *gaps(lower, upper, upper_faces, -1)],
        default=-math.inf,
    )


def _geometry(event, surface, grains, frames):
    rng = np.random.default_rng(73511 + event.f)
    pieces, faces = [], []
    vertices = 0
    surface.advance(surface.start)
    for g, (p, _, _, _) in zip(grains, frames[0]):
        local, polys = _shard(rng, g.r0 > 0.0032)
        axis = Vector(rng.normal(size=3)).normalized()
        normal = surface.sample(p.x, p.y)[1]
        base = UP.rotation_difference(normal) @ Quaternion(UP, rng.uniform(-math.pi, math.pi))
        edges = sorted(
            {tuple(sorted((u, v))) for face in polys for u, v in zip(face, face[1:] + face[:1])}
        )
        pieces.append((local, axis, base, polys, np.asarray(edges)))
        faces.extend(tuple(vertices + k for k in face) for face in polys)
        vertices += len(local)
    # Translate the actual angular hull onto the animated triangles. Testing
    # only the centre of a contact sphere leaves floating caps on steep lips.
    keys = []
    stationary = {}
    indices = {g: i for i, g in enumerate(grains)}
    # A later boot may land on an earlier deposit. Follow the underlying
    # triangles through that load as well. Only add keys around each change.
    future = surface.onset > surface.end
    xy = surface.verts[future, :2]
    onset = surface.onset[future]
    changes = set()
    for g in grains:
        near = onset[(abs(xy[:, 0] - g.p.x) < 0.035) & (abs(xy[:, 1] - g.p.y) < 0.035)]
        for t in np.unique(near.astype(int)):
            changes.update(range(int(t), int(t) + 5))
    last = surface.start + len(frames) - 1
    times = list(range(surface.start, last + 1)) + sorted(t for t in changes if t > last)
    for frame in times:
        states = frames[min(frame, last) - surface.start]
        surface.advance(frame)
        if frame in changes:
            stationary.clear()
        surface.output_skin(frame if frame in changes else surface.stamp)
        batch = [None] * len(grains)
        # A support is always below the newly sleeping particle.
        for j in sorted(range(len(states)), key=lambda i: states[i][0].z):
            p, r, angle, fixed = states[j]
            if j in stationary:
                batch[j] = stationary[j]
                continue
            local, axis, base, polys, edges = pieces[j]
            rotation = Quaternion(axis, angle) @ base
            xyz = r * (local @ np.asarray(rotation.to_matrix()).T) + np.asarray(p)
            floor, _ = granular.support_height(p, r, surface)
            if p.z - floor < 7.0 * r or fixed:
                probes = np.concatenate((xyz, xyz[edges].mean(axis=1)))
                gap = min(z - surface.height(x, y) for x, y, z in probes)
                # Preserve airborne motion and the height of stacked grains.
                if fixed and grains[j].support is not None:
                    k = indices[grains[j].support]
                    rise = _stack_offset(xyz, batch[k], polys, pieces[k][3])
                    xyz[:, 2] += max(-gap, rise)
                elif fixed or gap < 0.0 or p.z <= floor + 0.00009:
                    xyz[:, 2] -= gap
            if fixed:
                stationary[j] = xyz
            batch[j] = xyz
        keys.append((np.concatenate(batch) - np.asarray(event.p)).astype(np.float32))
    # Ignore sub-micron ray rounding when a later footprint misses the pile.
    if len(times) > len(frames):
        keep = set(range(len(frames)))
        for i in range(len(frames), len(times)):
            if np.max(np.abs(keys[i] - keys[i - 1])) > 1.0e-6:
                keep.update((i - 1, i))
        indices = sorted(keep)
        keys, times = [keys[i] for i in indices], [times[i] for i in indices]
    return keys, faces, times


def _ejecta(ctx, collection, event):
    surface, grains, frames, stats = _simulate(ctx, event)
    coords, faces, times = _geometry(event, surface, grains, frames)
    start = surface.start
    # The shell is intact before the load. Expand each piece at its own
    # centre over one frame, then retain the settled state indefinitely.
    intact = coords[0].copy()
    offset = 0
    for g in grains:
        count = 18 if g.r0 > 0.0032 else 12
        part = intact[offset : offset + count]
        part[:] = part.mean(axis=0)
        offset += count
    # At the initial boundary the impulse has not acted yet.  For an axe,
    # keep the bonded crust continuous until the first loaded time step.
    # Subframe interpolation then exposes the fractured pieces at contact.
    if event.ax:
        coords[0] = intact.copy()
    obj = mesh(
        collection,
        f"{event.f:04d} • {event.label} • fractured crust",
        intact,
        faces,
        ctx.powder,
        False,
    )
    obj.location = event.p
    obj["Primary frame"] = event.f
    obj["Speed into snow (m/s)"] = event.speed
    obj["Penetration (m)"] = event.depth
    obj["Fragments"] = len(grains)
    obj["Collision events"] = stats.ground_hits + stats.pair_hits
    obj["Terrain contacts"] = stats.ground_hits
    obj["Grain contacts"] = stats.pair_hits
    obj["Distinct grain pairs"] = stats.unique
    obj["Grain impacts > 0.08 m/s"] = stats.energetic
    obj["Cohesive bonds"] = stats.bonds
    obj["Broken bonds"] = stats.broken
    obj["Mean compaction"] = stats.mean_strain
    obj["Stacked grains"] = stats.stacked
    obj["Settled grains"] = stats.stopped
    obj["Peak speed (m/s)"] = stats.peak_speed
    obj["Solver (Hz)"] = MOTION_HZ * SUBSTEPS
    obj["Snow vertices"] = event.vertices
    if event.tile is not None:
        for key, value in event.tile.stats.items():
            obj[key] = value
    obj.shape_key_add(name="Intact", from_mix=False)
    keys = obj.data.shape_keys
    keys.use_relative = False
    keys.key_blocks[0].interpolation = "KEY_LINEAR"
    for frame, xyz in zip(times, coords):
        block = obj.shape_key_add(name=f"F{frame:04d}", from_mix=False)
        block.interpolation = "KEY_LINEAR"
        block.data.foreach_set("co", xyz.ravel())
    mapping = [start - 1, *times]
    for i, frame in enumerate(mapping):
        if 0 < i < len(coords) and frame - mapping[i - 1] == mapping[i + 1] - frame == 1:
            continue
        keys.eval_time = keys.key_blocks[i].frame
        keys.keyframe_insert(data_path="eval_time", frame=frame)
    for fc in _curves(keys):
        for point in fc.keyframe_points:
            point.interpolation = "LINEAR"
    return obj


def build(ctx):
    events = sorted(_impulses(ctx), key=lambda e: e.f)
    count = _fields(ctx, events)
    _modifier(ctx.surface)
    group = coll(f"CONTACT • Bonded snow | {MOTION_HZ * SUBSTEPS:.0f} Hz")
    ctx.debris = [_ejecta(ctx, group, event) for event in events]

    def total(key):
        return sum(o[key] for o in ctx.debris)

    if getattr(ctx, "use_mpm", True):
        print(
            f"3D snow MPM • {total('MPM particles'):,} material points, "
            f"{total('MPM yielded'):,} yielded, {total('MPM steps'):,} local steps"
        )
    print(
        f"Compacted snow • {count:,} vertices, {len(events)} contacts, "
        f"{total('Fragments')} chips, {total('Grain contacts')} grain contacts, "
        f"{total('Terrain contacts')} ground contacts, {total('Broken bonds')} broken bonds"
    )
