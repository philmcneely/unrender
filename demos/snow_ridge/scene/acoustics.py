"""Synthesize wind, breathing and contact sounds from motion and seeded noise."""

import math
import time
import wave

import numpy as np
from mathutils import Quaternion, Vector

from .airway import SR, band, breathing, drift, shaped, smooth, unit
from .common import ANCHORS, GUIDE
from .human import LANDINGS
from .movement import direction, nominal

MOTION_HZ = 60
SPF = SR // MOTION_HZ
N = 30 * SR

RADIUS = 0.0875
C = 335.0
POSES = np.asarray(GUIDE["poses"])
POS = POSES[:, :3]
RIGHT = np.array([Quaternion(v[3:]).normalized() @ Vector((1, 0, 0)) for v in POSES])
AHEAD = np.array([Quaternion(v[3:]).normalized() @ Vector((0, 0, -1)) for v in POSES])
assert len(POSES) * SPF == N


def itd(s):
    """Right-hand incidence s > 0, left ear lags. Seconds, spherical head."""
    return RADIUS / C * (np.arcsin(np.clip(s, -1, 1)) + s)


def moving_mean(x, length):
    win = np.hanning(length)
    return np.convolve(np.pad(x, length // 2, mode="edge"), win / win.sum(), "valid")


def weather(rng):
    # Authored sheltered / exposed transitions (speed in m/s is a design
    # variable, not a wind measurement or a sampled audio envelope).
    keys = np.array(
        [
            (0, 7.2),
            (1.2, 7.4),
            (2.5, 6.6),
            (4, 7.2),
            (4.9, 6.6),
            (6.15, 6.2),
            (7.35, 7.3),
            (8.4, 6.9),
            (8.79, 6.25),
            (9.8, 7.9),
            (10.91, 7.5),
            (11.61, 11.47),
            (12.39, 10.1),
            (13.05, 8.42),
            (14.15, 10.1),
            (15.4, 9.1),
            (16.7, 9.15),
            (17.8, 8.2),
            (18.9, 8.0),
            (19.49, 9.95),
            (20.11, 11.3),
            (20.55, 9.05),
            (21.63, 8.75),
            (22.97, 6.0),
            (23.47, 6.55),
            (25, 7.65),
            (25.8, 6.9),
            (26.65, 8.1),
            (27.5, 8.76),
            (28.34, 10.55),
            (29.21, 10.2),
            (30, 9.0),
        ]
    )
    n = len(POS)
    t = np.arange(n) / MOTION_HZ
    speed = moving_mean(np.interp(t, *keys.T), 21)
    speed *= 1 + 0.064 * drift(rng, n, 1.46, MOTION_HZ) + 0.020 * drift(rng, n, 4.9, MOTION_HZ)
    # Relative incoming flow in world space, including observer velocity.
    bearing = -0.45 + 0.29 * drift(rng, n, 0.46, MOTION_HZ) + 0.09 * drift(rng, n, 1.32, MOTION_HZ)
    incoming = (
        np.stack(
            (np.cos(bearing), np.sin(bearing), 0.11 + 0.09 * drift(rng, n, 0.5, MOTION_HZ)), axis=1
        )
        * speed[:, None]
    )
    vel = np.stack([moving_mean(np.gradient(col) * MOTION_HZ, 17) for col in POS.T], axis=1)
    incoming += vel
    v = np.linalg.norm(incoming, axis=1)
    unit_wind = incoming / v[:, None]
    side = np.clip(np.sum(unit_wind * RIGHT, axis=1), -1, 1)
    facing = np.sum(unit_wind * AHEAD, axis=1)
    turn = np.linalg.norm(np.gradient(AHEAD, axis=0) * MOTION_HZ, axis=1)
    # Direct sound, ear-level pressure and windborne ice dust don't all
    # follow the same envelope. Local buffet has short independent bursts.
    buffet = np.stack(
        [
            np.exp(0.23 * drift(rng, n, 4.3, MOTION_HZ) + 0.11 * drift(rng, n, 12.7, MOTION_HZ))
            for _ in range(2)
        ],
        1,
    )
    sheet = 0.89 + 0.39 * drift(rng, n, 1.4, MOTION_HZ) + 0.17 * drift(rng, n, 4.7, MOTION_HZ)
    return v, side, facing, turn, buffet, sheet


def wind(seed):
    rng = np.random.default_rng(seed)
    v, s, front, turn, buffet, sheet = weather(rng)
    # Independent random spectral blocks, sqrt Hann with constant overlap
    # power. A block sees a locally frozen flow and head, updated every 21 ms.
    size, hop = 8192, 1024
    f = np.fft.rfftfreq(size, 1 / SR)
    w = 2 * np.pi * f
    win = np.sqrt(np.hanning(size + 1)[:-1] * 2 * hop / size)
    directivity = f / (f + 1150.0)

    def curve(lo, hi, a=2, b=2):
        return unit(band(f, lo, hi, a, b)) * np.sqrt(size * 0.5)

    # A continuous spectral slope across several octaves. Avoid a sliding
    # low-pass peak which can give the gust the character of a revving fan.
    rolloff = 1 / np.sqrt(1 + (f / 9600) ** 4)
    diffuse = (0.037 * curve(60, 228, 3, 1.01) + 0.004 * curve(550, 3300, 1, 2)) * rolloff
    spatial = np.sinc(4 * RADIUS * f / C)
    diffuse_rest = np.sqrt(1 - spatial**2)
    distant = 0.018 * curve(95, 455, 2, 1.13) * rolloff
    spindrift = 0.008 * curve(1260, 5850, 1, 2) + 0.0012 * curve(5200, 10600, 2, 4)
    rumble = 0.023 * curve(68, 199, 2.5, 1.45)
    jet = 0.011 * curve(210, 1040, 1, 1.6)
    # Layered windscreen / hood approximation. Leave the low pressure
    # fluctuations audible but cut the steady wash competing with the airway.
    # Shelter changes over seconds, independently of individual sound events.
    shelter = np.interp(
        np.arange(len(v)) / MOTION_HZ,
        [0, 5.9, 7.6, 10.7, 11.6, 12.9, 15.6, 17.3, 20, 22.2, 25.8, 28, 30],
        [0.30, 0.36, 0.89, 1, 0.69, 0.92, 0.85, 0.53, 0.29, 0.64, 0.70, 0.42, 0.50],
    )
    low = 1 / (1 + (f / 259) ** 2.7)
    air_low = 1 / (1 + (f / 334) ** 2.3)
    # On leaving the sheltered side of the ridge the exposed ear takes
    # more of the low-frequency buffet. This need not brighten the hiss.
    exposure = smooth((np.arange(len(v)) / MOTION_HZ - 9.6) / 2.3)
    pressure = 0.011 * curve(107, 242, 3, 2.5)
    out = np.zeros((N + size * 2, 2))
    for begin in range(-size + hop, N, hop):
        i = min(len(v) - 1, max(0, (begin + size // 2 + SPF // 2) // SPF))
        x = s[i]
        rel = v[i] / 8
        cover = shelter[i]
        screen = 1 - (0.21 + 0.36 * cover) * (1 - low)
        lee = 1 - (0.17 + 0.35 * cover) * (1 - air_low)
        a, b, c, d, e, g = rng.standard_normal((6, len(f))) + 1j * rng.standard_normal((6, len(f)))
        # Corcos coherence of pressure fluctuations convected across the
        # ears. This is a free-field extrapolation to a head-sized baseline.
        q = w * 2 * RADIUS / (0.8 * v[i])
        decay = 0.12 * abs(x) + 0.72 * np.sqrt(max(0, 1 - x * x))
        coherence = np.exp(q * (-decay + 1j * x))
        local = (a, coherence * a + np.sqrt(1 - abs(coherence) ** 2) * b)
        air = (c, spatial * c + diffuse_rest * d)
        # Locally generated pressure scales with dynamic pressure. A
        # diffuse field and an incident wave travel at the speed of sound.
        buff = rel**2 * (1 + 0.09 * front[i] + 0.066 * min(1.8, turn[i]))
        for ch, h in enumerate((-1, 1)):
            near = h * x
            shadow = 1 + 0.22 * near * directivity
            phase = np.exp(0.5j * h * w * itd(x))
            ear = rumble + exposure[i] * pressure + jet * sheet[i]
            p = screen * ear * local[ch] * buffet[i, ch] * buff * (1 + 0.27 * near)
            p += lee * diffuse * air[ch] * rel**1.49 * (1 + 0.072 * near)
            p += (
                phase
                * shadow
                * (lee * distant * e * rel**1.48 + screen * spindrift * g * sheet[i] * rel**2.25)
                * (1 + 0.13 * near)
            )
            j = begin + size
            out[j : j + size, ch] += win * np.fft.irfft(p)
    return out[size : size + N]


def fracture(rng, n, lo, hi, density):
    """Random signed micro-impacts with two timescales of clustering.

    Densely overlapping cracks under load, a few loose grains on release.
    Frequency and density are material controls, not a measured snow model.
    """
    count = int(n * density / SR)
    p = np.zeros(n)
    k = rng.integers(0, n, count)
    np.add.at(p, k, rng.uniform(-1, 1, count) * rng.uniform(0.25, 1, count) ** 2)
    f = np.fft.rfftfreq(n, 1 / SR)
    grains = np.fft.irfft(np.fft.rfft(p) * band(f, lo, hi, 2, 3), n)
    return unit(grains * (1 + 0.46 * drift(rng, n, 76) + 0.32 * drift(rng, n, 201)))


def modes(rng, t, frequencies, life, detune):
    y = np.zeros_like(t)
    for frequency in frequencies:
        tau = life * rng.uniform(0.55, 1.35)
        phase = 2 * np.pi * frequency * detune * rng.uniform(0.978, 1.022) * t
        y += np.exp(-t / tau) * np.sin(phase)
    return y * smooth(t / 0.00038) / np.sqrt(len(frequencies))


def yielding_snow(rng, axe, hardness):
    """Shear under a planted point or sole, followed by granular settling.

    Integrate a proxy for work, not clock time, to decide when patches fail.
    Each patch produces several short correlated cracks, then finer grains
    settle. All times here are relative to the *same* initial contact.
    """
    if axe:
        # Short penetration, then the shaft levers against the hole rim.
        centre = rng.uniform(0.072, 0.146)
        width = rng.uniform(0.035, 0.067)
        shift = rng.uniform(0.051, 0.142)
        end = rng.uniform(0.32, 0.49)
    else:
        # The other foot leaves after 15 frames. The pressure front does
        # not pass under every tooth when the very first one touches.
        centre = (15 / MOTION_HZ) * rng.uniform(0.61, 0.94)
        width = rng.uniform(0.048, 0.098)
        shift = rng.uniform(0.082, 0.204)
        end = rng.uniform(0.50, 0.75)
    n = round(end * SR)
    t = np.arange(n) / SR

    def pocket(c, w):
        return np.exp(-(((t - c) / w) ** 2))

    load = 0.34 * pocket(0.054, 0.036) + pocket(centre, width)
    load += rng.uniform(0.37, 0.94) * pocket(centre + shift, width * rng.uniform(0.74, 1.67))
    load += rng.uniform(0.12, 0.41) * pocket(end - 0.122, 0.080)
    load *= smooth((t - 0.010) / 0.042) * smooth((end - t) / 0.081)
    # Arrest and restart. Short slowdowns break up a long, smooth brush.
    slip = load * np.exp(0.50 * drift(rng, n, 31) + 0.24 * drift(rng, n, 82))
    work = np.cumsum(slip) / SR
    # Variable fracture thresholds are expressed in equivalent seconds
    # under unit slip. A single failure may unload several adjacent bonds.
    cracks = np.zeros(n)
    dust = np.zeros(n)
    limit = 0.0
    while True:
        limit += rng.uniform(0.002, 0.010) / hardness
        if limit >= work[-1]:
            break
        at = np.searchsorted(work, limit)
        mass = rng.uniform(0.46, 1.14)
        for j in range(rng.integers(2, 6)):
            after = int(SR * rng.exponential(0.0024)) if j else 0
            a = at + after
            tau = rng.uniform(0.0013, 0.0051)
            b = min(n, a + int(5 * tau * SR))
            if b <= a:
                continue
            dt = t[a:b] - t[a]
            impulse = smooth(dt / 0.00042) * np.exp(-dt / tau)
            cracks[a:b] += (mass * rng.uniform(0.37, 1.11) * impulse) ** 2
        # The smaller grains go on sliding after a brittle neck gives way.
        b = min(n, at + round(0.09 * SR))
        dt = t[at:b] - t[at]
        dust[at:b] += (mass * smooth(dt / 0.003) * np.exp(-dt / rng.uniform(0.009, 0.024))) ** 2
    # Independent excitation for larger pieces, the new edges, and the
    # fine powder. Overlapping bursts add in power, not in amplitude.
    h = hardness
    splinter = np.sqrt(cracks)
    grains = np.sqrt(dust)
    bed = shaped(rng, n, 285 * h, 1230 * h, 2, 3)
    crunch = fracture(rng, n, 789 * h, 4320 * h, 11300)
    grit = fracture(rng, n, 2100 * h, 8070 * h, 7860)
    rub = shaped(rng, n, 1140 * h, 5480 * h, 2, 3)
    body = (0.49 * slip + 0.19 * grains) * bed
    body += (0.21 * slip + 0.71 * splinter + 0.20 * grains) * crunch
    scatter = 0.42 * splinter * grit + 0.31 * grains * rub
    # Let the first teeth sound through, then expose the granular load.
    fade = smooth((t[-1] - t) / 0.033)
    if not axe:
        fade *= 0.50 + 0.50 * smooth((t - 0.092) / 0.079)
    return body * fade, scatter * fade


def crusher(rng, axe, hardness, closing):
    """Onset at local t=0. Body load, shear, individual points, afterfall."""
    n = round(SR * (0.48 if axe else 0.57))
    t = np.arange(n) / SR
    h = hardness

    def strike(start, rise, tail):
        dt = np.maximum(0, t - start)
        return smooth(dt / rise) * np.exp(-dt / tail)

    # Initial brittle cut, compaction peak ~1-5 frames later, sliding release.
    tip = strike(0, 0.0009 if axe else 0.0022, 0.018 if axe else 0.021)
    drag = strike(0.006, 0.014 if axe else 0.031, 0.043 if axe else 0.071)
    delayed = strike(rng.uniform(0.036, 0.097), 0.012, rng.uniform(0.024, 0.045))
    press = strike(0.001, 0.006 if axe else 0.012, 0.034 if axe else 0.048)
    load = 0.77 * press + 0.34 * drag
    # Powder damps the step. Only a small part of the load reaches the
    # listener through the body. No low-frequency ringing mode.
    thud = shaped(rng, n, 125, 390 * closing, 2, 2)
    body = (0.034 if axe else 0.026) * load * thud
    # Uneven loading of the points. A single cut has fewer, earlier cracks.
    teeth = np.zeros(n)
    for k in range(4 if axe else 10):
        a = rng.uniform(0.001, 0.033 if axe else 0.091)
        teeth += rng.uniform(0.23, 0.74) * strike(a, 0.0007, rng.uniform(0.002, 0.009))
    edge = 0.92 * tip + 0.39 * teeth + 0.39 * drag + 0.14 * delayed
    crust = 0.62 * tip + 0.69 * drag + 0.31 * teeth + 0.32 * delayed
    core = shaped(rng, n, 560 * h, 2230 * h, 2, 3) * (1 + 0.34 * drift(rng, n, 46))
    body += (0.067 if axe else 0.036) * core * crust
    ice = fracture(rng, n, 1220 * h, 7810 * h, 13300 if axe else 17200)
    body += (0.056 if axe else 0.021) * ice * edge
    # Steel modes are short, inharmonic and quickly damped by snow.
    steel = modes(
        rng,
        t,
        (1335, 2321, 3952, 6337) if axe else (1563, 2136, 3196, 5210),
        0.005 if axe else 0.003,
        1,
    )
    body += (0.069 if axe else 0.024) * steel
    body += (0.049 if axe else 0.015) * tip * shaped(rng, n, 2000, 10600, 2, 4)
    # Fine crystals hiss briefly above the compacted layer as they spill.
    grit = shaped(rng, n, 3700, 11400, 2, 4)
    body += (0.019 if axe else 0.011) * grit * (0.58 * teeth + 0.54 * drag + 0.39 * delayed)
    # Sparse crumbling after the point is already under load.
    tail = fracture(rng, n, 650, 3900, 3400)
    body += (0.009 if axe else 0.007) * tail * (delayed + 0.52 * drag)
    return body * smooth((t[-1] - t) / 0.045)


def brush(rng, duration, lo, hi, grain, peak=0.48):
    n = round(SR * duration)
    u = np.arange(n) / (n - 1)
    env = smooth(u / peak) * smooth((1 - u) / (1 - peak))
    env *= 1 + 0.42 * drift(rng, n, 28) + 0.26 * drift(rng, n, 87)
    soft = shaped(rng, n, lo, hi, 2, 3)
    hard = fracture(rng, n, lo * 2.2, hi * 1.56, 8500)
    return env * ((1 - grain) * soft + grain * hard)


def axe_events():
    for a in ANCHORS:
        f = a["frame"]
        pivot, normal = Vector(a["location"]), Vector(a["normal"]).normalized()

        def distance(j, pivot=pivot, normal=normal):
            return (nominal(j) - pivot).dot(normal)

        # Nominal contact plane, before any mesh-specific clearance correction.
        out = next(j for j in range(f + 5, 1801) if distance(j) > 0)
        speed = max(distance(j) - distance(j + 1) for j in range(f - 3, f)) * MOTION_HZ
        yield f, out, speed, np.asarray(pivot), np.asarray(normal)


def contacts(seed):
    rng = np.random.default_rng(seed)
    out = np.zeros((N, 2))

    def place(frame, seconds, mono, level, side):
        # Far ear receives a delayed and shadowed version. Keep the near
        # ear aligned to the exact contact sample. No room reflections.
        x = float(np.clip(side, -0.94, 0.94))
        index = round((frame - 1) * SPF + seconds * SR)
        lag = round(abs(itd(x)) * SR)
        far = 0 if x > 0 else 1
        dry = mono * level
        k = np.exp(-2 * np.pi * 1800 * np.arange(34) / SR)
        low = np.convolve(dry, k / k.sum())[: len(mono)]

        def add(ch, offset, signal):
            j = index + offset
            a, b = max(0, j), min(N, j + len(signal))
            if b > a:
                out[a:b, ch] += signal[a - j : b - j]

        for ch, h in enumerate((-1, 1)):
            source = dry if ch != far else dry + 0.53 * abs(x) * (low - dry)
            add(ch, lag if ch == far else 0, source * (1 + 0.22 * h * x))

    # A faster approach loads the spike more abruptly. The closing pitch
    # of the shaft is unrelated to that of the much softer boot body.
    for f, release, v, p, normal in axe_events():
        j = f - 1
        ray = p - POS[j]
        side = np.dot(ray, RIGHT[j]) / np.linalg.norm(ray)
        # Some vibration conducted via the right glove.
        side = 0.75 * side + 0.21
        strength = np.clip(0.85 + 0.19 * v, 0.9, 1.26)
        scrape = max(0.11, min(0.26, (release - f) / MOTION_HZ * 0.24))
        place(f, -0.223, brush(rng, 0.234, 295, 2530, 0.24, 0.74), 0.048 * strength, 0.52)
        # Flecks skimming the crust just ahead of full spike penetration.
        place(f, -0.094, brush(rng, 0.119, 1470, 8260, 0.53, 0.64), 0.057 * strength, side)
        tone = rng.uniform(0.92, 1.14)
        place(f, 0, crusher(rng, True, tone, 0.98 + v * 0.07), strength, side)
        # Use a separate stream per event so one long chain of cracks does
        # not change the synthesis of the next contact or the jacket.
        grain = np.random.default_rng([seed, f, 1])
        rim, spray = yielding_snow(grain, True, tone)
        place(f, 0, rim, 0.028 * strength, side)
        place(f, 0, spray, 0.028 * strength, side + grain.uniform(-0.13, 0.13))
        # Snow clinging to the shaft works free with a narrow break near
        # the first non-buried nominal position. Trailing granular spray.
        withdrawal = brush(rng, scrape + 0.081, 770, 4920, 0.49, 0.71)
        # The scraping load relaxes just before the point pops free.
        withdrawal *= 0.16 + 0.84 * smooth((scrape - np.arange(len(withdrawal)) / SR) / 0.122)
        place(release, -scrape, withdrawal, 0.053, side)
        t = np.arange(round(0.19 * SR)) / SR
        snap = modes(rng, t, (1120, 1951, 3791), 0.006, 1.0)
        snap += 1.21 * shaped(rng, len(t), 740, 4560) * smooth(t / 0.001) * np.exp(-t / 0.019)
        place(release, 0, snap, 0.046, side)
        place(release, 0.006, brush(rng, 0.15, 1500, 7400, 0.72, 0.20), 0.024, side)
        place(release, 0.026, brush(rng, 0.33, 221, 1410, 0.22), 0.014, 0.52)
    steps = LANDINGS
    for i, (foot, f, x, y) in enumerate(steps):
        if not 1 <= f <= len(POS):
            continue
        h = 1 if foot == "R" else -1
        j = f - 1
        # The horizontal projection follows the boot and the camera. A
        # nominal drop is used here because the full rig is never baked.
        ray = np.array([x - POS[j, 0], y - POS[j, 1], -1.45])
        side = 0.68 * np.dot(ray, RIGHT[j]) / np.linalg.norm(ray) + 0.16 * h
        a = steps[i - 1]
        stride = math.hypot(x - a[2], y - a[3])
        strength = rng.uniform(0.78, 1.03) * (0.87 + 0.25 * stride)
        # Sheltered tiptoe, then loaded climbing, then a softer traverse.
        effort = np.interp(
            f,
            [1, 170, 290, 480, 630, 825, 1000, 1270, 1420, 1600, 1800],
            [0.89, 0.76, 0.62, 0.92, 1.11, 1.13, 0.89, 0.76, 0.63, 0.80, 0.72],
        )
        level = strength * effort
        # The shallower, quieter steps throw fewer hard bright crystals.
        force = smooth((effort - 0.63) / 0.37)
        tone = rng.uniform(0.78, 1.19) * (0.84 + 0.16 * force)
        hit = crusher(rng, False, tone, rng.uniform(0.82, 1.14))
        place(f, 0, hit, level, side)
        grain = np.random.default_rng([seed, f, 2])
        loaded, spray = yielding_snow(grain, False, tone)
        # The fragments passing the outer edge have their own direction
        # and arrival time. No delayed copy of the compacted layer.
        place(f, 0, loaded, 0.043 * level, side)
        place(f, 0, spray, (0.026 + 0.022 * force) * level, side + h * grain.uniform(0.07, 0.18))
        # Knee passes the jacket and the sole scrapes the top layer. Old
        # foot starts its swing 15 frames after this step (human.tracks).
        place(f, -0.34, brush(rng, 0.328, 290, 2010, 0.19, 0.59), 0.018 * level, 0.32 * h)
        width = rng.uniform(0.083, 0.21)
        scuff = brush(rng, width + 0.015, 870, 4620 * tone, 0.58, 0.68)
        # The moving sole stops brushing at arrest, so the first tooth
        # remains distinct even during the simultaneous extraction of the axe.
        scuff *= smooth((width + 0.003 - np.arange(len(scuff)) / SR) / 0.021)
        place(f, -width, scuff, (0.031 + 0.012 * force) * level, side)
        # Previous boot lifts. Different amounts of snow stay on the sole,
        # and some grains may fall off well into the swing.
        shed = rng.uniform(0.011, 0.051)
        place(
            f + 15,
            shed,
            brush(rng, rng.uniform(0.127, 0.287), 770, 3940, 0.55, rng.uniform(0.12, 0.58)),
            rng.uniform(0.015, 0.033) * level,
            -0.26 * h,
        )
        place(f + 15, 0.033, brush(rng, 0.33, 215, 1210, 0.18, 0.36), 0.011 * level, -0.31 * h)
    # Nearby jacket / pack shifts with the head and the carrying arm.
    # Pick separated maxima to avoid an endless layer of fabric hiss.
    wrist = np.array([nominal(f) + 0.838 * direction(f) for f in range(1, len(POS) + 1)])
    motion = np.linalg.norm(np.gradient(wrist - POS, axis=0) * MOTION_HZ, axis=1)
    turn = np.linalg.norm(np.gradient(AHEAD, axis=0) * MOTION_HZ, axis=1)
    activity = moving_mean(0.52 * motion + 0.75 * turn, 19)
    chosen = []
    for j in np.argsort(activity)[::-1]:
        if activity[j] < 0.43 or len(chosen) >= 22:
            break
        if any(abs(k - j) < 39 for k in chosen):
            continue
        chosen.append(j)
        duration = rng.uniform(0.21, 0.5)
        place(
            int(j) + 1,
            -duration * 0.5,
            brush(rng, duration, 197, 1850, 0.18),
            0.013 * min(1.77, activity[j]),
            0.49 if motion[j] > turn[j] else -0.28,
        )
    return out


def write_pcm(output, name, data):
    assert data.shape == (N, 2) and np.max(np.abs(data)) < 32768
    file = output / (name + ".wav")
    with wave.open(str(file), "wb") as handle:
        handle.setparams((2, 2, SR, N, "NONE", "not compressed"))
        handle.writeframes(data.astype("<i2").tobytes())
    peak_db = 20 * np.log10(max(1, np.max(np.abs(data))) / 32768)
    rms_db = 10 * np.log10(max(1, np.mean(data.astype(float) ** 2)) / 32768**2)
    print(f"{name:<12} peak {peak_db:6.2f}  RMS {rms_db:6.2f} dBFS", flush=True)


def render(output):
    start = time.perf_counter()
    stems = {"Breath": breathing(N, 918), "Wind": wind(711), "Contacts": contacts(324)}
    stems["Contacts"] *= 1.18
    edge = smooth(np.linspace(0, 1, round(0.026 * SR)))[:, None]
    for y in stems.values():
        y[: len(edge)] *= edge
        y[-len(edge) :] *= edge[::-1]
        assert np.isfinite(y).all()
    peak = max(np.max(abs(y)) for y in [*stems.values(), sum(stems.values())])
    # Static, common attenuation only if needed. No limiter, compressor or
    # saturation. Integer summation AFTER stem quantization guarantees null.
    gain = min(1.0, 10 ** (-1.6 / 20) / max(peak, 1.0e-12))
    print(f"Common attenuation {20 * math.log10(gain):.4f} dB", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    master = np.zeros((N, 2), dtype=np.int32)
    for name, y in stems.items():
        pcm = np.rint(y * (gain * 32768)).astype(np.int32)
        master += pcm
        write_pcm(output, name, pcm)
    write_pcm(output, "Ascent", master)
    print(f"Audio synthesized in {time.perf_counter() - start:.3f}s", flush=True)
