"""Small bonded-grain patches, SI, deterministic. No Blender simulation cache.

The pressure pulse is prescribed by the moving tool. Semi-implicit velocities
carry momentum; inverse-mass position corrections only remove penetration
(split impulses). Each grain represents a porous aggregate, not an ice crystal.
"""

from __future__ import annotations

import math
from itertools import product
from types import SimpleNamespace

from mathutils import Vector

MOTION_HZ = 60
SUBSTEPS = 8
DT = 1.0 / (MOTION_HZ * SUBSTEPS)
G = Vector((0.0, 0.0, -9.81))
_OFFSETS = tuple(product((-1, 0, 1), repeat=3))


class Grain:
    def __init__(self, position, radius, kick, load, delay, spin=0.0):
        self.p = position.copy()
        self.v = Vector((0.0, 0.0, 0.0))
        self.r0 = self.r = radius
        # Equal initial bulk density. Crushing voids leaves the mass intact.
        self.inv_mass = (0.003 / radius) ** 3
        self.kick = kick
        self.load = load
        self.delay = delay
        self.spin = spin
        self.angle = 0.0
        self.strain = 0.0
        self.floor = False
        self.fixed = False
        self.support = None
        self.quiet = 0

    def crush(self, pressure):
        # Return to an expanding yield threshold (hardening), no elastic
        # recovery of collapsed pores. Strain is a linear size reduction.
        excess = pressure - (0.13 + 5.8 * self.strain)
        if excess > 0.0:
            self.strain = min(0.126, self.strain + 0.105 * excess)
            self.r = self.r0 * (1.0 - self.strain)


def neighbours(grains, reach=1.0):
    """Visit each nearby i < j once. Cell side >= largest pair cutoff."""
    inv = 1.0 / (2 * reach * max(g.r0 for g in grains))
    buckets = {}
    floor = math.floor
    for j, b in enumerate(grains):
        x, y, z = (floor(v * inv) for v in b.p)
        for u, v, w in _OFFSETS:
            for i in buckets.get((x + u, y + v, z + w), ()):
                a = grains[i]
                if a.fixed and b.fixed:
                    continue
                if (b.p - a.p).length_squared <= (reach * (a.r + b.r)) ** 2:
                    yield i, j
        buckets.setdefault((x, y, z), []).append(j)


def make_bonds(grains, rng):
    # The initial crust has tensile links. There is no instantaneous
    # re-sintering of loose fragments on the short impact time scale.
    bonds = {}
    for i, j in neighbours(grains, 1.21):
        a, b = grains[i], grains[j]
        distance = max((b.p - a.p).length, a.r + b.r)
        bonds[i, j] = [distance, float(rng.uniform(0.065, 0.215)), 0.0]
    return bonds


def tension(a, b, bond):
    """A unilateral cohesive neck. Its rest length follows pore collapse."""
    rest, limit, damage = bond
    packing = 0.5 * (a.strain + b.strain)
    rest *= 1.0 - packing
    delta = b.p - a.p
    d = delta.length
    stretch = max(0.0, d / rest - 1.0) / (limit * (1.0 + 1.8 * packing))
    # Accumulated damage from persistent tensile loading. Without this a
    # loose grain can oscillate indefinitely from a tiny stretched neck.
    bond[2] = damage + stretch * DT / 0.060
    if stretch + damage > 1.0:
        return False
    if d > rest and not (a.fixed and b.fixed):
        n = delta / d
        ia = 0.0 if a.fixed else a.inv_mass
        ib = 0.0 if b.fixed else b.inv_mass
        opening = (b.v - a.v).dot(n)
        pull = min(0.115, max(0.0, 0.20 * opening + 0.13 * (d - rest) / DT))
        impulse = n * (pull / (ia + ib))
        a.v += impulse * ia
        b.v -= impulse * ib
    return True


def collide(a, b, friction=0.53, restitution=0.095):
    """Resolve a sphere pair. Return incoming normal speed or None on a miss."""
    delta = b.p - a.p
    d = delta.length
    depth = a.r + b.r - d
    if depth <= 0.0 or (a.fixed and b.fixed):
        return None
    n = delta / d if d > 1.0e-9 else Vector((1.0, 0.0, 0.0))
    ia = 0.0 if a.fixed else a.inv_mass
    ib = 0.0 if b.fixed else b.inv_mass
    wa = ia / (ia + ib)
    wb = ib / (ia + ib)
    shift = n * (0.91 * depth)
    a.p -= shift * wa
    b.p += shift * wb
    rel = b.v - a.v
    vn = rel.dot(n)
    if vn < 0.0:
        vt = rel - vn * n
        normal = -(1.0 + restitution) * vn
        impulse = n * normal - vt * min(1.0, friction * normal / max(1.0e-9, vt.length))
        a.v -= impulse * wa
        b.v += impulse * wb
        if not a.fixed:
            a.crush(-vn * wa)
            a.spin *= 0.83
        if not b.fixed:
            b.crush(-vn * wb)
            b.spin *= 0.83
    return max(0.0, -vn)


def support_height(p, r, surface):
    # A five-point sphere footprint keeps height continuous when crossing
    # triangle boundaries. Direct r/n.z offsets jump at sharp slope changes.
    x, y = p.x, p.y
    h, n = surface.sample(x, y)
    floor = h + r
    if p.z - floor < 3.0 * r:
        d = 0.72 * r
        for u, v in ((d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)):
            z, normal = surface.sample(x + u, y + v)
            if z + 0.694 * r > floor:
                floor, n = z + 0.694 * r, normal
    return floor, n


def floor_contact(g, surface):
    floor, n = support_height(g.p, g.r, surface)
    if g.p.z > floor + 0.000006:
        return False
    g.p.z = floor
    vn = g.v.dot(n)
    if vn < 0.0:
        vt = g.v - n * vn
        # Coulomb stick/slip and loss into the soft substrate. Slow grains
        # lodge in the rough crust even on the steep edges of the imprint.
        slip = max(0.0, 1.0 - (0.68 * (-vn) + 0.007) / max(vt.length, 1.0e-8))
        g.v = vt * (0.88 * slip) - n * (0.12 * vn if vn < -0.20 else 0.0)
        g.crush(-vn * 0.52)
        g.spin *= 0.53
    return True


def _pulse(t):
    u = max(0.0, min(1.0, t))
    return u * u * (3.0 - 2.0 * u)


def solve(grains, surface, rng, start, *, pairs=True, cohesion=True, limit=60):
    """Bake at frame boundaries; only count contact onsets, never iterations."""
    links = make_bonds(grains, rng) if cohesion else {}
    stats = SimpleNamespace(
        bonds=len(links),
        broken=0,
        pair_hits=0,
        ground_hits=0,
        pairs=set(),
        energetic=0,
        peak_speed=0.0,
        substeps=0,
        stacked=0,
        stopped=0,
        tool_hits=0,
    )
    history = []

    def record():
        history.append([(g.p.copy(), g.r, g.angle, g.fixed) for g in grains])

    record()
    previous = set()
    for step in range(1, limit * SUBSTEPS + 1):
        t = step / SUBSTEPS
        surface.advance(start + t)
        moving = [g for g in grains if not g.fixed]
        for g in moving:
            # Integrate the finite impulse over the arrival of the load
            # front. The work varies with penetration and grain size.
            u = (t - g.delay) / 1.32
            weight = _pulse(u) - _pulse(u - 1.0 / (1.32 * SUBSTEPS))
            if weight > 0.0:
                g.crush(g.load * math.sin(math.pi * min(u, 1.0)))
                g.v += g.kick * weight
            g.v += DT * (G - g.v * (0.0011 / g.r * g.v.length))
            g.p += g.v * DT
            g.angle += g.spin * DT
            if surface.tool_contact(g):
                stats.tool_hits += 1
        for key, bond in list(links.items()):
            i, j = key
            if not tension(grains[i], grains[j], bond):
                del links[key]
                stats.broken += 1
        contacts = list(neighbours(grains, 1.09)) if pairs else []
        touching = set()
        supported = {}
        landed = set()
        # Sequential impulses. Alternate the order to reduce packing bias.
        for iteration in range(3):
            for i, j in reversed(contacts) if iteration == 1 else contacts:
                a, b = grains[i], grains[j]
                speed = collide(a, b)
                if speed is None:
                    continue
                if (i, j) not in previous and (i, j) not in touching:
                    stats.pair_hits += 1
                    stats.energetic += int(speed > 0.08)
                    stats.pairs.add((i, j))
                touching.add((i, j))
                if a.fixed and b.p.z - a.p.z > 0.22 * (a.r + b.r):
                    supported[b] = a
                if b.fixed and a.p.z - b.p.z > 0.22 * (a.r + b.r):
                    supported[a] = b
            for g in moving:
                if floor_contact(g, surface):
                    landed.add(g)
        for g in moving:
            if g in landed and not g.floor:
                stats.ground_hits += 1
            g.floor = g in landed
            stats.peak_speed = max(stats.peak_speed, g.v.length)
            # Sleep only on the stationary crust or a lower, already
            # supported grain. A falling grain cannot freeze in mid-air.
            if surface.still and (g.floor or g in supported) and g.v.length < 0.052:
                g.quiet += 1
                if g.quiet >= 5:
                    g.fixed = True
                    g.support = None if g.floor else supported[g]
                    g.v.zero()
                    g.spin = 0.0
                    stats.stacked += int(not g.floor)
            else:
                g.quiet = 0
        # Treat microscopic opening and closing as one contact interval.
        previous = touching | previous.intersection(contacts)
        stats.substeps = step
        if step % SUBSTEPS == 0:
            record()
            if all(g.fixed for g in grains):
                break
    stats.stopped = sum(g.fixed for g in grains)
    stats.unique = len(stats.pairs)
    stats.mean_strain = sum(g.strain for g in grains) / len(grains)
    return history, stats
