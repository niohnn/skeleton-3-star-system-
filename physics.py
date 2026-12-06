"""Pure N-body physics shared by the simulator and the study scripts.

Units: AU, solar masses, years (G = 4 pi^2). Nothing here holds state.
"""

import math

import numpy as np

G = 4.0 * math.pi**2  # AU^3 / (solar mass * year^2)
C_AU_PER_YEAR = 63241.077
DAYS_PER_YEAR = 365.25
SOLAR_MASS_KG = 1.98847e30
AU_METERS = 1.495978707e11


def sphere_radius_au(mass, density):
    """Radius of a uniform sphere; mass in solar masses, density in g/cm^3."""
    mass_kg = mass * SOLAR_MASS_KG
    density_kg_m3 = density * 1000.0
    return (3.0 * mass_kg / (4.0 * math.pi * density_kg_m3)) ** (1.0 / 3.0) / AU_METERS


def luminosity(masses):
    """Main-sequence luminosity in solar units, L ~ M^3.5."""
    return np.asarray(masses, dtype=np.float64) ** 3.5


# ============================================================
# STARLIGHT
# ============================================================

SUN_TEMPERATURE_K = 5772.0
SUN_RADIUS_AU = 0.00465047
PLANCK_C2 = 1.4387769e-2  # hc/k in m K
REC709_LUMA = np.array([0.2126, 0.7152, 0.0722])
XYZ_TO_LINEAR_SRGB = np.array(
    [
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ]
)


def star_temperature(masses, radii_au):
    """Effective temperature in K from L = 4 pi R^2 sigma T^4, relative to the Sun."""
    radii = np.maximum(np.asarray(radii_au, dtype=np.float64) / SUN_RADIUS_AU, 1e-12)
    return SUN_TEMPERATURE_K * (luminosity(masses) / radii**2) ** 0.25


def _lobe(wavelength, mean, left, right):
    sigma = np.where(wavelength < mean, left, right)
    return np.exp(-0.5 * ((wavelength - mean) / sigma) ** 2)


def _cie_1931(wavelength):
    """Colour matching functions, multi-lobe fit of Wyman, Sloan and Shirley (2013)."""
    x = (
        1.056 * _lobe(wavelength, 599.8, 37.9, 31.0)
        + 0.362 * _lobe(wavelength, 442.0, 16.0, 26.7)
        - 0.065 * _lobe(wavelength, 501.1, 20.4, 26.2)
    )
    y = 0.821 * _lobe(wavelength, 568.8, 46.9, 40.5) + 0.286 * _lobe(wavelength, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(wavelength, 437.0, 11.8, 36.0) + 0.681 * _lobe(wavelength, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=-1)


def blackbody_rgb(temperatures):
    """Linear Rec. 709 colour of a blackbody, scaled to unit luminance."""
    wavelength = np.arange(380.0, 781.0, 5.0)
    temperatures = np.atleast_1d(np.asarray(temperatures, dtype=np.float64))
    metres = wavelength * 1e-9
    planck = metres**-5 / np.expm1(PLANCK_C2 / (metres[None, :] * temperatures[:, None]))
    xyz = planck @ _cie_1931(wavelength)
    rgb = np.maximum(xyz @ XYZ_TO_LINEAR_SRGB.T, 0.0)
    return rgb / (rgb @ REC709_LUMA)[:, None]


# Per-body rows of the renderer's light table (RGBA texels):
#   texel 0: centre xyz, radius
#   star slot k, texels 1+3k..3+3k: star, occluder count, occluders 0..7, 0, 0
#   bounce slot b, texels 13+2b and 14+2b: source body, 0, 0, 0 / irradiance rgb, 0
STARS_PER_RECEIVER = 4
OCCLUDERS_PER_STAR = 8
BOUNCES_PER_RECEIVER = 4
STAR_SLOT_TEXEL = 1
BOUNCE_SLOT_TEXEL = STAR_SLOT_TEXEL + 3 * STARS_PER_RECEIVER
LIGHT_TABLE_WIDTH = BOUNCE_SLOT_TEXEL + 2 * BOUNCES_PER_RECEIVER


def strongest(values, k):
    """Indices of the k largest values per row, largest first; -1 where a value is not > 0."""
    k = min(k, values.shape[1])
    order = np.argsort(-values, axis=1)[:, :k]
    return np.where(np.take_along_axis(values, order, axis=1) > 0.0, order, -1)


def shadow_casters(positions, radii, receivers, stars, count):
    """For each (receiver, star) pair, the bodies that may cut the line between them."""
    start = positions[receivers][:, None, :]
    axis = positions[np.maximum(stars, 0)] - start
    length2 = np.maximum(np.einsum("rkx,rkx->rk", axis, axis), 1e-30)
    relative = positions[None, None, :count] - start[:, :, None, :]
    t = np.einsum("rkjx,rkx->rkj", relative, axis) / length2[..., None]
    miss = relative - t[..., None] * axis[:, :, None, :]
    gap = np.linalg.norm(miss, axis=-1) - radii[None, None, :count]
    reach = np.maximum(radii[receivers][:, None], radii[np.maximum(stars, 0)])
    body = np.arange(count)
    casts = (
        (t > 0.0)
        & (t < 1.0)
        & (gap < reach[..., None])
        & (radii[None, None, :count] > 0.0)
        & (body[None, None, :] != receivers[:, None, None])
        & (body[None, None, :] != stars[..., None])
        & (stars[..., None] >= 0)
    )
    key = np.where(casts, gap, np.inf)
    k = min(OCCLUDERS_PER_STAR, count)
    order = np.argsort(key, axis=-1)[..., :k]
    chosen = np.where(np.isfinite(np.take_along_axis(key, order, axis=-1)), order, -1)
    return chosen, casts.sum(axis=-1).clip(max=k)


def build_light_table(positions, radii, star_luminosities, count, albedos=None, star_colours=None):
    """Per-body light and shadow-caster lists for the renderer; bodies past count take no part."""
    positions = np.asarray(positions, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    table = np.zeros((len(positions), LIGHT_TABLE_WIDTH, 4), dtype=np.float32)
    table[:, 0, :3] = positions
    table[:, 0, 3] = radii
    table[:, STAR_SLOT_TEXEL::3, 0] = -1.0
    table[:, BOUNCE_SLOT_TEXEL:LIGHT_TABLE_WIDTH:2, 0] = -1.0

    n_stars = min(len(star_luminosities), count)
    receivers = np.arange(count)
    to_star = positions[None, :n_stars] - positions[:count, None]
    irradiance = star_luminosities[None, :n_stars] / np.maximum(
        np.einsum("rsx,rsx->rs", to_star, to_star), 1e-30
    )
    irradiance[receivers[:n_stars], receivers[:n_stars]] = 0.0
    stars = strongest(irradiance, STARS_PER_RECEIVER)
    casters, caster_counts = shadow_casters(positions, radii, receivers, stars, count)

    slots = np.full((count, STARS_PER_RECEIVER, 12), -1.0, dtype=np.float32)
    slots[:, : stars.shape[1], 0] = stars
    slots[:, :, 1] = 0.0
    slots[:, : stars.shape[1], 1] = caster_counts
    slots[:, : stars.shape[1], 2 : 2 + casters.shape[-1]] = casters
    slots[:, :, 10:] = 0.0
    table[:count, STAR_SLOT_TEXEL:BOUNCE_SLOT_TEXEL] = slots.reshape(count, -1, 4)

    if albedos is not None:
        bounce = reflected_irradiance(
            positions[:count], radii[:count], albedos[:count], star_luminosities, star_colours
        )
        bounce[:n_stars] = 0.0
        sources = strongest(bounce @ REC709_LUMA, BOUNCES_PER_RECEIVER)
        picked = np.take_along_axis(bounce, np.maximum(sources, 0)[..., None], axis=1)
        width = sources.shape[1]
        texels = slice(BOUNCE_SLOT_TEXEL, BOUNCE_SLOT_TEXEL + 2 * width, 2)
        table[:count, texels, 0] = sources
        table[:count, BOUNCE_SLOT_TEXEL + 1 : BOUNCE_SLOT_TEXEL + 2 * width : 2, :3] = np.where(
            sources[..., None] >= 0, picked, 0.0
        )
    return table


def lambert_phase(alpha):
    """Brightness of a Lambert sphere at phase angle alpha, relative to full phase."""
    return (np.sin(alpha) + (math.pi - alpha) * np.cos(alpha)) / math.pi


def reflected_irradiance(positions, radii, albedos, star_luminosities, star_colours):
    """Starlight body j reflects (as a Lambert sphere) onto body i's centre, shape (i, j, 3)."""
    n_stars = len(star_luminosities)
    to_star = positions[None, :n_stars] - positions[:, None]  # (source, star)
    star_distance2 = np.maximum(np.einsum("jsx,jsx->js", to_star, to_star), 1e-30)
    star_dir = to_star / np.sqrt(star_distance2)[..., None]
    to_receiver = positions[:, None] - positions[None, :]  # (receiver, source)
    receiver_distance2 = np.maximum(np.einsum("ijx,ijx->ij", to_receiver, to_receiver), 1e-30)
    receiver_dir = to_receiver / np.sqrt(receiver_distance2)[..., None]

    cos_phase = np.einsum("jsx,ijx->ijs", star_dir, receiver_dir)
    phase = lambert_phase(np.arccos(np.clip(cos_phase, -1.0, 1.0)))
    starlight = (star_luminosities / star_distance2)[
        ..., None
    ] * star_colours  # (source, star, rgb)
    geometric_albedo = 2.0 * np.asarray(albedos) / 3.0
    scale = geometric_albedo * radii**2  # (source,)
    reflected = (
        np.einsum("ijs,jsc->ijc", phase, starlight)
        * (scale[None, :] / receiver_distance2)[..., None]
    )
    reflected[np.arange(len(positions)), np.arange(len(positions))] = 0.0
    return reflected


# ============================================================
# GRAVITY
# ============================================================


def acceleration(pos, masses, radii):
    """Point-mass gravity, and a uniform sphere's linear force inside its radius."""
    # delta[i, j] points from body i toward body j.
    delta = pos[None, :, :] - pos[:, None, :]
    distance = np.linalg.norm(delta, axis=2)

    valid = distance >= 1e-12
    safe_distance = np.maximum(distance, 1e-12)
    source_radii = np.maximum(radii[None, :], 1e-12)

    point_mass_factor = G * masses[None, :] / safe_distance**3
    inside_sphere_factor = G * masses[None, :] / source_radii**3

    factors = np.where(
        distance >= source_radii,
        point_mass_factor,
        inside_sphere_factor,
    )
    factors[~valid] = 0.0

    return np.sum(delta * factors[:, :, None], axis=1)


# ============================================================
# INTEGRATORS
# Each advances pos/vel in place by dt. a_start is the acceleration at the
# incoming positions and accel(pos) computes it; the return value is the
# acceleration at the outgoing positions, or None when the method does not
# produce it.
# ============================================================


def step_euler(pos, vel, dt, a_start, accel):
    # Explicit Euler: 1st order, energy grows without bound.
    pos += vel * dt
    vel += a_start * dt
    return None


def step_symplectic_euler(pos, vel, dt, a_start, accel):
    # Kick then drift: 1st order but symplectic, so energy error stays bounded.
    vel += a_start * dt
    pos += vel * dt
    return None


def step_verlet(pos, vel, dt, a_start, accel):
    # Velocity Verlet (kick-drift-kick): 2nd order, symplectic, time-reversible.
    vel += 0.5 * a_start * dt
    pos += vel * dt
    a_end = accel(pos)
    vel += 0.5 * a_end * dt
    return a_end


def step_rk4(pos, vel, dt, a_start, accel):
    # Classic Runge-Kutta: 4th order, but not symplectic -> slow secular energy drift.
    x0, v0 = pos.copy(), vel.copy()
    k2x, k2v = v0 + 0.5 * dt * a_start, accel(x0 + 0.5 * dt * v0)
    k3x, k3v = v0 + 0.5 * dt * k2v, accel(x0 + 0.5 * dt * k2x)
    k4x, k4v = v0 + dt * k3v, accel(x0 + dt * k3x)
    pos[:] = x0 + dt / 6.0 * (v0 + 2.0 * k2x + 2.0 * k3x + k4x)
    vel[:] = v0 + dt / 6.0 * (a_start + 2.0 * k2v + 2.0 * k3v + k4v)
    return None


YOSHIDA_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
YOSHIDA_W0 = 1.0 - 2.0 * YOSHIDA_W1


def step_yoshida4(pos, vel, dt, a_start, accel):
    # Yoshida (1990): three Verlet sub-steps (one backwards) give 4th order, still symplectic.
    a = a_start
    for weight in (YOSHIDA_W1, YOSHIDA_W0, YOSHIDA_W1):
        a = step_verlet(pos, vel, weight * dt, a, accel)
    return a


INTEGRATORS = {
    "Euler (1st order)": step_euler,
    "Symplectic Euler (1st order)": step_symplectic_euler,
    "Velocity Verlet (2nd order)": step_verlet,
    "RK4 (4th order, non-symplectic)": step_rk4,
    "Yoshida (4th order, symplectic)": step_yoshida4,
}


def integrate(pos, vel, masses, radii, dt, steps, method, record_every=1, stop=None):
    """Integrate copies of pos/vel for `steps` steps of dt.

    Returns (times, positions, velocities) sampled every `record_every` steps, the
    start included. `stop(pos, vel)` is checked at each sample and ends the run early.
    """
    pos = np.array(pos, dtype=np.float64)
    vel = np.array(vel, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    step = INTEGRATORS[method]

    def accel(p):
        return acceleration(p, masses, radii)

    samples = steps // record_every + 1
    times = np.empty(samples)
    positions = np.empty((samples, *pos.shape))
    velocities = np.empty((samples, *vel.shape))
    times[0], positions[0], velocities[0] = 0.0, pos, vel

    a = accel(pos)
    sample = 0
    for i in range(1, steps + 1):
        a_end = step(pos, vel, dt, a, accel)
        a = a_end if a_end is not None else accel(pos)
        if i % record_every == 0:
            sample += 1
            times[sample], positions[sample], velocities[sample] = i * dt, pos, vel
            if stop is not None and stop(pos, vel):
                break
    return times[: sample + 1], positions[: sample + 1], velocities[: sample + 1]


# ============================================================
# CONSERVATION AND COLLISIONS
# ============================================================


def conserved_quantities(pos, vel, masses):
    """Return total energy (M_sun AU^2/yr^2), linear and angular momentum vectors."""
    kinetic = 0.5 * float(np.sum(masses * np.einsum("ij,ij->i", vel, vel)))

    i, j = np.triu_indices(len(masses), k=1)
    distance = np.linalg.norm(pos[i] - pos[j], axis=1)
    potential = -G * float(np.sum(masses[i] * masses[j] / np.maximum(distance, 1e-12)))

    momentum = np.sum(masses[:, None] * vel, axis=0)
    angular_momentum = np.sum(masses[:, None] * np.cross(pos, vel), axis=0)
    return kinetic + potential, momentum, angular_momentum


def detect_collision(pos, previous_pos, radii):
    """First pair (i, j) whose spheres touch while moving linearly from previous_pos to pos."""
    pairwise_offsets = previous_pos[:, None, :] - previous_pos[None, :, :]
    minimum_distances = radii[:, None] + radii[None, :]

    # Cheap rejection: the gap can shrink by at most both bodies' step lengths.
    start_distances = np.sqrt(np.einsum("ijk,ijk->ij", pairwise_offsets, pairwise_offsets))
    step_lengths = np.linalg.norm(pos - previous_pos, axis=1)
    gaps = start_distances - step_lengths[:, None] - step_lengths[None, :] - minimum_distances
    np.fill_diagonal(gaps, np.inf)
    if gaps.min() > 1e-9:
        return None

    pairwise_motion = (pos - previous_pos)[:, None, :] - (pos - previous_pos)[None, :, :]
    motion_squared = np.einsum("ijk,ijk->ij", pairwise_motion, pairwise_motion)
    start_motion_dot = np.einsum("ijk,ijk->ij", pairwise_offsets, pairwise_motion)
    closest_time = np.zeros_like(motion_squared)
    np.divide(-start_motion_dot, motion_squared, out=closest_time, where=motion_squared > 1e-20)
    np.clip(closest_time, 0.0, 1.0, out=closest_time)
    closest_offsets = pairwise_offsets + closest_time[:, :, None] * pairwise_motion
    pairwise_distances = np.linalg.norm(closest_offsets, axis=2)

    colliding_pairs = np.argwhere(np.triu(pairwise_distances <= minimum_distances, k=1))
    if len(colliding_pairs) == 0:
        return None
    return tuple(int(index) for index in colliding_pairs[0])


# ============================================================
# CLASSIC THREE-BODY STARTS
# Values from the literature use G = 1; in G = 4 pi^2 units the same positions
# and masses need velocities scaled by 2 pi (and times divided by 2 pi).
# Each returns (positions, velocities, masses) of three stars.
# ============================================================

SQRT_G = 2.0 * math.pi
FIGURE_EIGHT_PERIOD = 6.32591398 / SQRT_G  # years


def figure_eight_stars():
    # Chenciner & Montgomery (2000); period 6.32591398 (G = 1) = 1.00680 yr here.
    x1 = np.array([0.97000436, -0.24308753, 0.0])
    v3 = SQRT_G * np.array([-0.93240737, -0.86473146, 0.0])
    return np.array([x1, -x1, np.zeros(3)]), np.array([-v3 / 2, -v3 / 2, v3]), np.ones(3)


def lagrange_triangle_stars(side=1.5):
    # Equilateral rigid rotation, omega^2 = G M_total / side^3. Unstable for equal masses.
    masses_ = np.ones(3)
    radius = side / math.sqrt(3.0)
    omega = math.sqrt(G * masses_.sum() / side**3)
    angles = np.radians([90.0, 210.0, 330.0])
    pos = radius * np.stack([np.cos(angles), np.sin(angles), np.zeros(3)], axis=1)
    vel = omega * radius * np.stack([-np.sin(angles), np.cos(angles), np.zeros(3)], axis=1)
    return pos, vel, masses_


def hierarchical_triple_stars(inner=0.4, outer=5.0, inclination_deg=20.0):
    # Tight 1.0 + 0.8 binary orbited by a 1.2 star; stable (outer/inner ratio 12.5).
    m = np.array([1.0, 0.8, 1.2])
    m_in, m_tot = m[0] + m[1], m.sum()
    x_hat = np.array([1.0, 0.0, 0.0])
    y_hat = np.array([0.0, 1.0, 0.0])
    tilt = math.radians(inclination_deg)
    outer_dir = np.array([0.0, math.cos(tilt), math.sin(tilt)])

    v_in = math.sqrt(G * m_in / inner)
    v_out = math.sqrt(G * m_tot / outer)
    binary_pos = -(m[2] / m_tot) * outer * x_hat
    binary_vel = -(m[2] / m_tot) * v_out * outer_dir

    pos = np.array(
        [
            binary_pos - (m[1] / m_in) * inner * x_hat,
            binary_pos + (m[0] / m_in) * inner * x_hat,
            (m_in / m_tot) * outer * x_hat,
        ]
    )
    vel = np.array(
        [
            binary_vel - (m[1] / m_in) * v_in * y_hat,
            binary_vel + (m[0] / m_in) * v_in * y_hat,
            (m_in / m_tot) * v_out * outer_dir,
        ]
    )
    return pos, vel, m


def pythagorean_stars():
    # Burrau (1913): masses 3:4:5 at rest on a 3-4-5 triangle (scaled to 0.6:0.8:1.0).
    # Very close encounters: a fixed timestep fails here (watch |dE/E0|).
    pos = np.array([[1.0, 3.0, 0.0], [-2.0, -1.0, 0.0], [1.0, -1.0, 0.0]])
    return pos, np.zeros((3, 3)), np.array([0.6, 0.8, 1.0])
