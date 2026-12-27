"""Transient 3-D snow tiles, SI units. NumPy only, no frame handlers or cache.

Quadratic MLS-MPM, APIC velocities, fixed-corotated elasticity and principal
stretch plasticity. The plastic determinant stores packing history. The top is
free, the sides and base are embedded in the resting, pre-stressed snowpack.
We solve the *increment* from that equilibrium, with no extra gravity load.
"""

from __future__ import annotations

import math
from itertools import product

import numpy as np

_RHO = 310.0  # kg/m^3, effective density of the initially porous crust
_YOUNG = 18000.0  # Pa, deliberately soft on the short explicit time step
_NU = 0.25
_MU = _YOUNG / (2.0 * (1.0 + _NU))
_LAMBDA = 2.0 * _MU * _NU / (1.0 - 2.0 * _NU)
_HARD_LIMIT = 3.0
_WAVE = math.sqrt((_LAMBDA + 2.0 * _MU) * _HARD_LIMIT / _RHO)
_I = np.eye(3)
_NEIGHBOURS = np.array(list(product((-1, 0, 1), repeat=3)), dtype=np.intp)
_OFF = _NEIGHBOURS.astype(float)
_PLANAR = np.array(list(product((-1, 0, 1), repeat=2)), dtype=np.intp)


def _weights(f):
    """Quadratic B-spline on nearest nodes minus one, centre, plus one."""
    return np.stack((0.5 * (0.5 - f) ** 2, 0.75 - f * f, 0.5 * (0.5 + f) ** 2), axis=-1)


def _project(trial, jp):
    """Project elastic stretches, storing det(Fp) without losing total volume."""
    u, s, vt = np.linalg.svd(trial, full_matrices=False)
    elastic = np.clip(s, 0.965, 1.009)
    je = elastic.prod(axis=1)
    jp *= s.prod(axis=1) / je
    fe = (u * elastic[:, None, :]) @ vt
    # tau = 2 mu (Fe-R) Fe^T + lambda Je (Je-1) I, in principal axes.
    hard = np.clip(np.exp(4.0 * (1.0 - jp)), 0.32, _HARD_LIMIT)
    principal = 2.0 * _MU * elastic * (elastic - 1.0) + (_LAMBDA * je * (je - 1.0))[:, None]
    tau = (u * (hard[:, None] * principal)[:, None, :]) @ u.transpose(0, 2, 1)
    return fe, tau, je, (s != elastic).any(axis=1)


def _return_map(trial, jp):
    # Bound every eigenvalue of B-I by its Frobenius norm. Below .018 the
    # principal stretches are strictly inside [.965,1.009]. In that small
    # neighbourhood evaluate B-sqrt(B) to fifth order without a per-point SVD.
    a, b, c = trial.transpose(1, 2, 0)
    je = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    if not (je > 0.0).all():
        raise ArithmeticError("Inverted snow deformation gradient")
    d = trial @ trial.transpose(0, 2, 1) - _I
    active = np.einsum("pij,pij->p", d, d) >= 0.018**2
    d2 = d @ d
    diff = 0.5 * d + 0.125 * d2 - 0.0625 * (d2 @ d) + (d2 @ d2) @ (0.0390625 * _I - 0.02734375 * d)
    hard = np.clip(np.exp(4.0 * (1.0 - jp)), 0.32, _HARD_LIMIT)
    tau = hard[:, None, None] * (2.0 * _MU * diff + (_LAMBDA * je * (je - 1.0))[:, None, None] * _I)
    flow = np.zeros(len(trial), bool)
    if active.any():
        plastic = jp[active]
        trial[active], tau[active], je[active], flow[active] = _project(trial[active], plastic)
        jp[active] = plastic
    return trial, tau, je, flow


class Snow:
    """Equal-mass material points and a reusable, padded Cartesian grid."""

    def __init__(self, x, dx, origin, shape):
        self.dx = dx
        self.origin = np.asarray(origin)
        self.shape = np.asarray(shape, dtype=np.intp)
        self.stride = np.array((shape[1] * shape[2], shape[2], 1), dtype=np.intp)
        self.offsets = _NEIGHBOURS @ self.stride
        self.size = int(self.shape.prod())
        self.x0 = np.array(x, dtype=float)
        self.x = self.x0.copy()
        self.mass = _RHO * dx**3
        self.v = np.zeros_like(self.x)
        self.C = np.zeros((len(x), 3, 3))
        self.fe = self.C + _I
        self.tau = np.zeros_like(self.C)
        self.jp = np.ones(len(x))
        self.je = np.ones(len(x))
        self.yielded = np.zeros(len(x), bool)
        self.mass_error = self.peak = self.peak_stress = self.cfl = 0.0

    def p2g(self, dt):
        h = self.dx
        cell = (self.x - self.origin) / h
        centre = np.floor(cell + 0.5).astype(np.intp)
        if (centre < 1).any() or (centre >= self.shape - 1).any():
            raise ArithmeticError("MPM particle left padded grid")
        f = cell - centre
        ids = (centre @ self.stride)[:, None] + self.offsets
        a, b, c = _weights(f).transpose(1, 0, 2)
        w = (a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]).reshape(-1, 27)
        # The quadratic stencil has moment matrix D = h^2/4 I. Scatter
        # m v + (m C - dt V0 tau D^-1) (x_i-x_p) to each grid node.
        affine = h * self.C - (4.0 * dt / (_RHO * h)) * self.tau
        intercept = self.v - np.einsum("pij,pj->pi", affine, f)
        indices = ids.ravel()
        masses = self.mass * w
        mass = np.bincount(indices, masses.ravel(), minlength=self.size)
        momentum = np.empty((3, self.size))
        for k in range(3):
            velocity = (affine[:, k] @ _OFF.T) + intercept[:, k, None]
            momentum[k] = np.bincount(indices, (masses * velocity).ravel(), minlength=self.size)
        self.mass_error = max(self.mass_error, abs(mass.sum() / (self.mass * len(self.x)) - 1.0))
        return (ids, w, f), mass, momentum.T

    def g2p(self, stencil, grid):
        ids, w, f = stencil
        for k in range(3):
            weighted = w * grid[:, k][ids]
            self.v[:, k] = weighted.sum(axis=1)
            self.C[:, k] = (4.0 / self.dx) * (weighted @ _OFF - self.v[:, k, None] * f)

    def step(self, dt, boundary=None):
        stencil, mass, momentum = self.p2g(dt)
        # Unpopulated nodes have zero momentum. Do not divide by zero.
        grid = momentum / np.where(mass > 0.0, mass, 1.0)[:, None]
        if boundary is not None:
            boundary(grid, mass)
        self.g2p(stencil, grid)
        speed = math.sqrt(np.einsum("pi,pi->p", self.v, self.v).max())
        self.peak = max(self.peak, speed)
        self.cfl = max(self.cfl, (_WAVE + speed) * dt / self.dx)
        self.x += dt * self.v
        trial = (_I + dt * self.C) @ self.fe
        self.fe, self.tau, self.je, flow = _return_map(trial, self.jp)
        self.yielded |= flow
        self.peak_stress = max(self.peak_stress, float(np.abs(self.tau).max()))

    def thickness(self, x, volume):
        """Conservatively splat volumes to columns, in the local normal frame."""
        cell = (x[:, :2] - self.origin[:2]) / self.dx
        centre = np.floor(cell + 0.5).astype(np.intp)
        a, b = _weights(cell - centre).transpose(1, 0, 2)
        w = (a[:, :, None] * b[:, None, :]).reshape(-1, 9)
        nx, ny = self.shape[:2]
        ids = (centre @ (ny, 1))[:, None] + _PLANAR @ (ny, 1)
        return (
            np.bincount(ids.ravel(), (w * volume[:, None]).ravel(), minlength=nx * ny).reshape(
                nx, ny
            )
            / self.dx**2
        )

    def residual(self):
        # Remove the recoverable volume strain. The transport term remains
        # even for an isochoric material, and integrates to zero over the tile.
        vol = np.full(len(self.x), self.dx**3)
        rest = self.thickness(self.x0, vol)
        moved = self.thickness(self.x, vol)
        packed = self.thickness(self.x, vol * self.jp)
        return packed - rest, moved - rest, packed - moved


def _boot_profile(u, v, teeth, scale):
    """Lower envelope of the sole, ten down points and two forward picks."""
    # A small round-over of the contact patch accounts for sub-cell teeth.
    half = max(abs(x) for x, _ in teeth) + 0.006 * scale
    end = np.maximum(-0.055 * scale - v, v - 0.152 * scale)
    radius = 0.052 * scale
    edge = np.hypot(np.maximum(0.0, np.abs(u) - half + radius), np.maximum(0.0, end)) - radius
    z = 0.010 + 1.75 * np.maximum(0.0, edge)
    for x, y in teeth:
        t = v - y
        if y > 0.22 * scale:
            t -= np.clip(t, -0.059 * scale, 0.0)
        d = np.sqrt(((u - x) / 0.013) ** 2 + (t / 0.018) ** 2 + 0.12)
        z = np.minimum(z, -0.003 + 0.016 * (d - 0.35))
    return z


def _contact(velocity, normal, tool, friction):
    """Apply a unilateral, maximum-dissipation Coulomb impulse per unit mass."""
    relative = velocity - tool
    approach = np.minimum(0.0, np.einsum("pi,pi->p", relative, normal))
    tangent = relative - approach[:, None] * normal
    length = np.sqrt(np.einsum("pi,pi->p", tangent, tangent))
    loss = np.minimum(1.0, -friction * approach / np.maximum(length, 1.0e-12))
    return -approach[:, None] * normal - loss[:, None] * tangent


class Indenter:
    """Grid-node contact against a rigid tool in a fixed, landed orientation.

    Each node stores the axial tip clearance at which the tool reaches it.
    A cosine ramp approaches the measured deepest pose, then holds briefly.
    """

    def __init__(self, points, fixed, event, axes, teeth, dx, top, spike=None):
        if event.ax:
            tip, orientation, scale = spike
            shaft = axes.T @ orientation
            local = (points - (tip - np.asarray(event.p)) @ axes) @ shaft
            x, y, z = local.T
            a, b, length = np.array([0.0106, 0.01525, 0.027]) * scale
            r = np.hypot(x / a, y / b)
            # Elliptical grind and shoulder. Translation is along the shaft.
            self.axis = shaft[:, 2]
            self.lift = (event.depth + 0.75 * dx) / max(0.45, self.axis[2])
            self.mu = 0.27
            gap = z - r * length
            eligible = (r <= 1.0) & (gap >= 0.0)
            slope = length / np.maximum(1.0e-9, r)
            normal = (
                np.column_stack((slope * x / a**2, slope * y / b**2, -np.ones_like(x))) @ shaft.T
            )
        else:
            x, y, z = points.T
            self.axis = np.array([0.0, 0.0, 1.0])
            self.mu = 0.46

            def profile(u, v):
                return _boot_profile(u, v, teeth, event.scale)

            # Truncate the swept lower envelope at the binding. Extending
            # the tapered teeth to infinity would plough an adjacent wall.
            binding = 0.018 * event.scale
            bottom = profile(x, y)
            gap = z - bottom
            eligible = (gap >= 0.0) & (bottom <= binding)
            d = 0.001
            normal = np.column_stack(
                (
                    profile(x + d, y) - profile(x - d, y),
                    profile(x, y + d) - profile(x, y - d),
                    np.full_like(x, -2 * d),
                )
            )
            # The highest terrain point in the swept footprint sets the stroke.
            u, v, h = top
            sole = profile(u, v)
            self.lift = max(dx, float(np.max((h - sole)[sole <= binding])) + 0.5 * dx)
        self.ids = np.flatnonzero(eligible & ~fixed)
        self.gap = gap[self.ids]
        n = normal[self.ids]
        self.normal = n / np.linalg.norm(n, axis=1)[:, None]
        self.time = np.clip(1.35 * self.lift / max(event.speed, 0.35), 0.028, 0.048)
        self.peak = 0.5 * math.pi * self.lift / self.time
        self.contacts = 0
        self.impulse = np.zeros(3)
        self.work = 0.0
        self.current = self.lift

    def apply(self, v, mass, t, dt):
        lift = 0.5 * self.lift * (1.0 + math.cos(math.pi * min(t / self.time, 1.0)))
        tool = self.axis * ((lift - self.current) / dt)
        self.current = lift
        mask = (self.gap >= lift) & (mass[self.ids] > 0.0)
        idx = self.ids[mask]
        if not len(idx):
            return
        dv = _contact(v[idx], self.normal[mask], tool, self.mu)
        v[idx] += dv
        self.contacts += int(np.count_nonzero(np.any(dv != 0.0, axis=1)))
        impulse = mass[idx] @ dv
        self.impulse += impulse
        self.work += float(impulse @ tool)


def _surface(event, axes, u, v, ground):
    """Sample the undeformed height field along the patch's local normal."""
    base = np.asarray(event.p) + u[..., None] * axes[:, 0] + v[..., None] * axes[:, 1]
    n = axes[:, 2]
    # Bracket steep channel walls as well as the flat seat. A fixed-point
    # slope iteration alone can oscillate across the edge of an old step.
    lo = np.full_like(u, -0.65)
    hi = np.full_like(u, 0.65)
    for _ in range(17):
        z = 0.5 * (lo + hi)
        pos = base + z[..., None] * n
        height = np.fromiter(
            (ground(x, y) for x, y in pos[..., :2].reshape(-1, 2)), float, u.size
        ).reshape(u.shape)
        below = height > pos[..., 2]
        lo = np.where(below, z, lo)
        hi = np.where(below, hi, z)
    return 0.5 * (lo + hi)


class Tile:
    """A small projected field retained only while baking one contact."""

    def __init__(self, snow, axes, tool, steps, flow, nz, pad):
        self.axes = axes
        self.dx = snow.dx
        self.origin = snow.origin[:2]
        self.dz, transport, packing = snow.residual()
        nx, ny = np.array(self.dz.shape) - 2 * pad
        # The top layer is the interface with the bonded DEM crust. Retain
        # tangential slip and the velocity at the strongest outward motion.
        slip = snow.x[::nz, :2] - snow.x0[::nz, :2]
        self.slip = np.pad(slip.reshape(nx, ny, 2), ((pad, pad), (pad, pad), (0, 0)))
        self.flow = np.pad(flow.reshape(nx, ny, 3), ((pad, pad), (pad, pad), (0, 0)))
        if not all(
            np.isfinite(a).all() for a in (snow.x, snow.v, snow.fe, snow.jp, snow.tau, self.dz)
        ):
            raise ArithmeticError("Non-finite MPM result")
        self.stats = {
            "MPM particles": len(snow.x),
            "MPM dx (m)": snow.dx,
            "MPM top slip (m)": float(np.linalg.norm(slip, axis=1).max()),
            "MPM stroke (m)": float(tool.lift),
            "MPM stroke time (s)": float(tool.time),
            "MPM surface speed (m/s)": float(np.linalg.norm(flow, axis=1).max()),
            "MPM nodes": snow.size,
            "MPM steps": steps,
            "MPM CFL": float(snow.cfl),
            "MPM yielded": int(snow.yielded.sum()),
            "MPM min Jp": float(snow.jp.min()),
            "MPM max Jp": float(snow.jp.max()),
            "MPM peak stress (Pa)": snow.peak_stress,
            "MPM peak speed (m/s)": snow.peak,
            "MPM mass error": float(snow.mass_error),
            "MPM node contacts": tool.contacts,
            "MPM work (J)": tool.work,
            "MPM impulse (Ns)": float(np.linalg.norm(tool.impulse)),
            "MPM plastic volume loss (m3)": float(-packing.sum() * self.dx**2),
            "MPM lateral volume (m3)": float(transport.clip(min=0.0).sum() * self.dx**2),
            "MPM balance error (m3)": float(abs(transport.sum()) * self.dx**2),
            "MPM raw trough (m)": float(self.dz.min()),
            "MPM raw crest (m)": float(self.dz.max()),
        }

    def _lookup(self, rel, a):
        uv = rel @ self.axes[:, :2]
        q = (uv - self.origin) / self.dx
        end = np.array(self.dz.shape) - 1
        # Taper the final embedded cell into the unchanged terrain.
        edge = np.minimum(q, end - q).min(axis=1)
        t = np.clip((edge - 3.0) / 1.5, 0.0, 1.0)
        q = np.clip(q, 0.0, end - 0.0001)
        i, j = q.astype(np.intp).T
        s, r = q.T - (i, j)
        if a.ndim == 3:
            s, r, t = s[:, None], r[:, None], t[:, None]
        value = (1.0 - s) * ((1.0 - r) * a[i, j] + r * a[i, j + 1]) + s * (
            (1.0 - r) * a[i + 1, j] + r * a[i + 1, j + 1]
        )
        return value * t * t * (3.0 - 2.0 * t)

    def sample(self, rel):
        """Height correction at existing terrain vertices, world Z only."""
        return self._lookup(rel, self.dz) / self.axes[2, 2]

    def drift(self, rel):
        return self._lookup(rel, self.slip)

    def launch(self, rel):
        return self._lookup(rel, self.flow) @ self.axes.T


def solve(event, ground, teeth=(), spike=None, *, refine=1, load=True):
    """Build and discard a point cloud for one real impact, returning its skin."""
    if event.ax:
        dx, nx, ny, nz = 0.00625, 21, 21, 12
        n = np.asarray(event.n)
        tx = np.array([1.0, 0.0, -n[0] / n[2]])
        tx /= np.linalg.norm(tx)
        axes = np.column_stack((tx, np.cross(n, tx), n))
        y0 = 0.0
    else:
        dx, nx, ny, nz = 0.0175, 19, 35, 7
        axes = np.asarray(event.orient.to_matrix())
        y0 = 0.5 * (min(y for x, y in teeth) + max(y for x, y in teeth))
    u, v = np.meshgrid(
        (np.arange(nx) - nx // 2) * dx, y0 + (np.arange(ny) - ny // 2) * dx, indexing="ij"
    )
    top = _surface(event, axes, u, v, ground)
    # One equal-volume point per cell, with layers following the snow surface.
    x = np.empty((nx, ny, nz, 3))
    x[..., 0] = u[..., None]
    x[..., 1] = v[..., None]
    x[..., 2] = top[..., None] - (np.arange(nz) + 0.5) * dx
    pad = 3
    origin = np.array((u.min(), v.min(), top.min() - nz * dx)) - pad * dx
    shape = (nx + 2 * pad, ny + 2 * pad, nz + 2 * pad + 6 + math.ceil(np.ptp(top) / dx))
    snow = Snow(x.reshape(-1, 3), dx, origin, shape)
    nodes = np.indices(shape, dtype=float).reshape(3, -1).T
    points = origin + dx * nodes
    floor = np.pad(top, pad, mode="edge") - (nz - 0.5) * dx
    fixed = (
        (points[:, 2] <= np.repeat(floor.ravel(), shape[2]))
        | (nodes[:, :2] <= pad).any(axis=1)
        | (nodes[:, :2] >= np.array((nx, ny)) + pad - 1).any(axis=1)
    )
    tool = Indenter(points, fixed, event, axes, teeth, dx, (u, v, top), spike)
    duration = tool.time + 0.006
    steps = math.ceil(duration * (_WAVE + tool.peak) / (0.54 * dx)) * refine
    dt = duration / steps

    def contact(grid, mass):
        if load:
            tool.apply(grid, mass, (step + 1) * dt, dt)
        grid[fixed] = 0.0

    flow = np.zeros((nx * ny, 3))
    peak = np.zeros(len(flow))
    for step in range(steps):
        snow.step(dt, contact)
        speed = snow.v[::nz].copy()
        speed[:, 2] = np.maximum(0.0, speed[:, 2])
        mag = np.einsum("ij,ij->i", speed, speed)
        take = mag > peak
        flow[take] = speed[take]
        peak[take] = mag[take]
    return Tile(snow, axes, tool, steps, flow, nz, pad)
