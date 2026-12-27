"""Breathing under load, at the head. Synthesised sources only, 48 kHz.

A small source/filter model, deliberately independent of any recorded subject.
The functions for smooth stochastic controls and filtering are also used in
the wind and Foley paths. All filtering here is on finite audio buffers.
"""

import numpy as np

SR = 48000
# Breath-in onset, duration, short arrest, breath-out duration, effort,
# rough closure amount. The shot cuts in and out mid-cycle.
BREATHS = (
    (-1.03, 0.78, 0.08, 1.22, 0.86, 0.48),
    (1.29, 0.58, 0.27, 0.69, 0.76, 0.39),
    (3.38, 0.45, 0.11, 0.87, 0.51, 0.62),
    (5.12, 0.73, 0.39, 0.67, 0.79, 0.28),
    (7.04, 1.03, 0.58, 1.02, 0.91, 0.80),
    (9.78, 0.55, 0.08, 0.94, 0.94, 0.69),
    (11.54, 0.82, 0.22, 1.21, 1.19, 1.00),
    (13.97, 0.65, 0.23, 1.28, 1.06, 0.58),
    (16.43, 0.72, 0.32, 1.36, 0.87, 0.75),
    (19.32, 0.66, 0.11, 1.29, 0.74, 0.57),
    (21.69, 0.46, 0.16, 0.61, 0.50, 0.21),
    (23.79, 0.62, 0.29, 0.91, 0.75, 0.70),
    (26.01, 0.97, 0.26, 1.21, 0.72, 0.38),
    (29.06, 0.79, 0.04, 1.24, 0.86, 0.64),
)


def unit(x):
    return x / max(1.0e-12, np.sqrt(np.mean(x * x)))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def drift(rng, n, rate, sr=SR):
    """Bounded, C1 random modulation with about 'rate' new knots / second."""
    u = np.arange(n) * (rate / sr)
    k = u.astype(np.int32)
    y = rng.uniform(-1, 1, k[-1] + 2)
    return y[k] + (y[k + 1] - y[k]) * smooth(u - k)


def band(f, lo, hi, hp=2, lp=2):
    """Butterworth magnitude slopes, DC null and smooth skirts."""
    a = (f / lo) ** hp
    return a / np.sqrt((1 + a * a) * (1 + (f / hi) ** (2 * lp)))


def shaped(rng, n, lo, hi, hp=2, lp=2):
    # 25 ms guard on either side protects spot effects from circular wrap.
    size = ((n + 2400 + 1023) // 1024) * 1024
    w = np.fft.rfft(rng.standard_normal(size))
    w *= band(np.fft.rfftfreq(size, 1 / SR), lo, hi, hp, lp)
    return unit(np.fft.irfft(w)[1200 : 1200 + n])


def folds(rng, n, inhale, drive):
    """Short, irregular glottal closures. Return aperture and radiated dU/dt.

    A slow half-cosine opening, faster half-cosine return and a silent
    interval, with cycle-to-cycle jitter, shimmer and skipped closures.
    Each complete differentiated flow pulse integrates to zero.
    """
    aperture = np.zeros(n)
    k = 0
    rate = rng.uniform(77, 102) if not inhale else rng.uniform(103, 126)
    drift_rate = 0.0
    while k < n:
        # Neighbouring closures tend to move together as pressure changes.
        # At weak drive, some cycles miss closure or close only part-way.
        drift_rate = 0.68 * drift_rate + rng.uniform(-0.105, 0.105)
        hz = rate * (0.84 + 0.25 * drive[k] + drift_rate)
        period = int(SR / hz * rng.uniform(0.87, 1.16))
        length = int(period * rng.uniform(0.63, 0.96))
        peak = int(length * rng.uniform(0.69, 0.89))
        if k + length < n and rng.random() > (0.31 if inhale else 0.09) + 0.21 * (1 - drive[k]):
            i = np.arange(length)
            u = np.where(i < peak, i / peak, 1 + (i - peak) / (length - peak))
            aperture[k : k + len(i)] = (0.5 - 0.5 * np.cos(np.pi * u)) * rng.uniform(0.38, 1.18)
        k += period
    return aperture, np.gradient(aperture)


def tube(f, length, loss):
    """Lossy, quarter-wave round trip. Reflection sign changes at open end."""
    return (1 - loss) / (1 + loss * np.exp(-4j * np.pi * f * length / 350.0))


def airway(source, inhale, opening, scale):
    # Two lossy paths, not anatomical system identification. Low-Q oral
    # peaks move as the jaw opens. The effective tracheal length is steadier.
    n = len(source)
    size = ((n + 2048 + 1023) // 1024) * 1024
    f = np.fft.rfftfreq(size, 1 / SR)
    spec = np.fft.rfft(source, size)
    throat = tube(f, 0.155 * scale, 0.46)

    def transfer(wide):
        oral = tube(f, (0.191 - 0.047 * wide - 0.010 * inhale) * scale, 0.53)
        slope = band(f, 128 if inhale else 81, (1140 if inhale else 705) + 555 * wide, 2, 2)
        # Radiation and a diffuse bypass keep the deep comb dips shallow.
        return np.fft.irfft(spec * slope * (0.115 + 0.47 * throat + 0.72 * oral))[:n]

    # Equal DC gains, shared input phases. A middle length lets the oral
    # resonances move through the centre instead of just trading levels.
    mid = transfer(0.5)
    y = mid + smooth(1 - 2 * opening) * (transfer(0) - mid)
    y += smooth(2 * opening - 1) * (transfer(1) - mid)
    return unit(y)


def effort_curve(rng, t, inhale, rough):
    """Slow respiratory drive, interrupted flow and brief vocal-fold contact."""
    n = len(t)
    u = t / t[-1]
    if inhale:
        xp = [0, 0.09, 0.24, 0.45, 0.70, 0.86, 1]
        yp = [0, 0.49, 0.72, 0.96, 1, 0.65, 0]
    else:
        xp = [0, 0.052, 0.17, 0.34, 0.57, 0.80, 1]
        yp = [0, 0.66, 1, 0.84, 0.73, 0.40, 0]
    xp = np.asarray(xp)
    xp[1:-1] += rng.uniform(-0.036, 0.036, len(xp) - 2)
    drive = np.interp(u ** rng.uniform(0.79, 1.27), xp, yp)
    drive *= 1 + 0.19 * drift(rng, n, 8) + 0.064 * drift(rng, n, 27)

    # The fold flutter occurs in short groups. Pressure can build behind
    # a constriction, then escape more strongly as the passage reopens.
    def bell(centre, width):
        return np.exp(-(((t - centre) / width) ** 2))

    edge = rng.uniform(0.55, 0.80) if inhale else rng.uniform(0.10, 0.23)
    flutter = bell(t[-1] * edge, rng.uniform(0.046, 0.103))
    gate = np.ones(n)
    # Two different kinds of exertion: a clipped pant and a broken sigh.
    count = int(t[-1] > 0.61 or rng.random() < 0.45) + int(t[-1] > 1.0 and rough > 0.69)
    for j in range(count):
        centre = t[-1] * (rng.uniform(0.31, 0.62) if j == 0 else rng.uniform(0.68, 0.80))
        width = rng.uniform(0.030, 0.078)
        depth = rng.uniform(0.47, 0.95) if j == 0 else rng.uniform(0.23, 0.62)
        gate *= 1 - depth * bell(centre, width)
        reopen = centre + 1.45 * width
        drive += rng.uniform(0.10, 0.26) * bell(reopen, width * 1.38)
        flutter += rng.uniform(0.48, 0.99) * bell(reopen, width * 0.88)
    flow = np.clip(drive * gate, 0, 1.29) * smooth(t / 0.023) * smooth((t[-1] - t) / 0.039)
    return drive, flow, rough * np.minimum(1, flutter), gate


def one_phase(rng, duration, inhale, rough, scale, effort):
    n = round(duration * SR)
    t = np.arange(n) / SR
    drive, flow, flutter, gate = effort_curve(rng, t, inhale, rough)
    aperture, pressure = folds(rng, n, inhale, drive)
    # Jaw follows intent more slowly than the short catches at the glottis.
    # The two paths share geometry, but only the first is breath turbulence.
    exertion = smooth((effort - 0.49) / 0.51)
    opening = np.clip(0.10 + (0.55 + 0.22 * exertion) * drive + 0.18 * drift(rng, n, 5), 0, 1)
    turbulence = rng.standard_normal(n) * (1 + 1.63 * flutter * (aperture - 0.23))
    breath = airway(turbulence, inhale, opening, scale)
    pulse = airway(pressure, inhale, opening, scale)
    internal = (0.37 if inhale else 0.93) * flutter * pulse * flow**1.53
    # Short noisy constrictions high in the throat. Lip noise tracks the
    # narrower inlet on a gasp, and dies away faster on an open exhale.
    rasp = shaped(rng, n, 560, 1940, 2, 3)
    rasp *= (0.14 + 0.60 * flutter + 0.62 * (1 - gate)) * (0.98 + 0.56 * drift(rng, n, 49))
    lip = shaped(rng, n, 1150 if inhale else 830, 4220 if inhale else 2730, 2, 3)
    jet = (0.46 if inhale else 0.25) * lip * (1.23 - 0.40 * opening + 0.25 * drift(rng, n, 18))
    jet *= 0.49 + 0.51 * exertion
    near = (breath + jet) * flow**1.53 + rasp * flow**0.84
    # The mouth jet and the hood opening are slightly off the median
    # plane. A 2-sample path difference applies only to external sound.
    # Laryngeal vibration stays centred, and has no interaural delay.
    y = np.empty((n, 2))
    for ear in range(2):
        side = 0.38 * shaped(rng, n, 235, 1460 + 560 * exertion) * flow**1.34
        mouth = near if ear else np.pad(near[:-2], (2, 0))
        y[:, ear] = internal + mouth * (0.93 + 0.08 * ear) + side
    return y


def breathing(n, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 2))
    for start, di, hold, de, effort, rough in BREATHS:
        scale = rng.uniform(0.978, 1.022)
        for inhale, onset, duration, level in (
            (True, start, di, 0.89),
            (False, start + di + hold, de, 1.0),
        ):
            y = one_phase(rng, duration, inhale, rough, scale, effort)
            i = round(onset * SR)
            a, b = max(0, i), min(n, i + len(y))
            if a < b:
                out[a:b] += y[a - i : b - i] * (0.075 * level * effort * rng.uniform(0.92, 1.08))
    return out
