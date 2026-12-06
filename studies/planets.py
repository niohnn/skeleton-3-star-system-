"""Planets in the hierarchical triple: which orbits survive, and what light they get.

Stars: a 1.0 + 0.8 binary (0.4 AU apart) orbited by a 1.2 star at 5 AU.
Massless test planets start on circular orbits either around star A (S-type)
or around the whole binary (P-type). Run: uv run studies/planets.py
"""

import math

import numpy as np
from common import GOOD, INK, RUBRIC, RULE, figure, save, table

from physics import G, hierarchical_triple_stars, integrate, luminosity, sphere_radius_au

VERLET = "Velocity Verlet (2nd order)"
DT = 1e-4  # years
BINARY_SEPARATION = 0.4
STAR_POS, STAR_VEL, STAR_MASSES = hierarchical_triple_stars(inner=BINARY_SEPARATION)
STAR_RADII = sphere_radius_au(STAR_MASSES, 1.41)
BINARY_PERIOD = math.sqrt(BINARY_SEPARATION**3 / (STAR_MASSES[0] + STAR_MASSES[1]))
PHASES = np.radians([0.0, 90.0, 180.0, 270.0])
S_RADII = np.linspace(0.04, 0.25, 15)
P_RADII = np.linspace(0.5, 2.5, 15)


def holman_wiegert(mu, e=0.0):
    """Critical semi-major axes (in binary separations) from Holman & Wiegert (1999)."""
    s_type = 0.464 - 0.380 * mu - 0.631 * e + 0.586 * mu * e + 0.150 * e**2 - 0.198 * mu * e**2
    p_type = (
        1.60
        + 5.10 * e
        - 2.22 * e**2
        + 4.12 * mu
        - 4.27 * e * mu
        - 5.09 * mu**2
        + 4.61 * e**2 * mu**2
    )
    return s_type, p_type


def binary_centre(pos, vel):
    weights = STAR_MASSES[:2]
    return np.average(pos[:2], axis=0, weights=weights), np.average(
        vel[:2], axis=0, weights=weights
    )


def circular_planets(radii, centre_pos, centre_vel, central_mass):
    """One planet per (radius, phase) on a circular orbit in the binary's plane."""
    r, phase = np.meshgrid(radii, PHASES, indexing="ij")
    r, phase = r.ravel(), phase.ravel()
    radial = np.stack([np.cos(phase), np.sin(phase), np.zeros_like(phase)], axis=1)
    tangent = np.stack([-np.sin(phase), np.cos(phase), np.zeros_like(phase)], axis=1)
    speed = np.sqrt(G * central_mass / r)
    return centre_pos + r[:, None] * radial, centre_vel + speed[:, None] * tangent


def build_system():
    s_pos, s_vel = circular_planets(S_RADII, STAR_POS[0], STAR_VEL[0], STAR_MASSES[0])
    c_pos, c_vel = binary_centre(STAR_POS, STAR_VEL)
    p_pos, p_vel = circular_planets(P_RADII, c_pos, c_vel, STAR_MASSES[:2].sum())
    pos = np.vstack([STAR_POS, s_pos, p_pos])
    vel = np.vstack([STAR_VEL, s_vel, p_vel])
    masses = np.concatenate([STAR_MASSES, np.zeros(len(s_pos) + len(p_pos))])
    radii = np.concatenate([STAR_RADII, np.full(len(s_pos) + len(p_pos), 1e-9)])
    return pos, vel, masses, radii, len(s_pos)


def bound_to(pos, vel, host_pos, host_vel, host_mass, limit):
    """Negative two-body energy relative to the host and closer than `limit`."""
    r = np.linalg.norm(pos - host_pos, axis=1)
    v2 = np.sum((vel - host_vel) ** 2, axis=1)
    return (0.5 * v2 - G * host_mass / r < 0.0) & (r < limit)


def survival(binary_periods=100):
    pos, vel, masses, radii, s_count = build_system()
    steps = int(binary_periods * BINARY_PERIOD / DT)
    _, positions, velocities = integrate(pos, vel, masses, radii, DT, steps, VERLET, 20)

    planets = slice(3, None)
    gaps = np.linalg.norm(positions[:, planets, None, :] - positions[:, None, :3, :], axis=3)
    collided = np.any(gaps < STAR_RADII, axis=(0, 2))

    end_pos, end_vel = positions[-1], velocities[-1]
    s_bound = bound_to(
        end_pos[planets][:s_count],
        end_vel[planets][:s_count],
        end_pos[0],
        end_vel[0],
        STAR_MASSES[0],
        BINARY_SEPARATION,
    )
    c_pos, c_vel = binary_centre(end_pos, end_vel)
    p_bound = bound_to(
        end_pos[planets][s_count:],
        end_vel[planets][s_count:],
        c_pos,
        c_vel,
        STAR_MASSES[:2].sum(),
        4.0,
    )
    survived = np.concatenate([s_bound, p_bound]) & ~collided
    s_fraction = survived[:s_count].reshape(len(S_RADII), -1).mean(axis=1)
    p_fraction = survived[s_count:].reshape(len(P_RADII), -1).mean(axis=1)
    return s_fraction, p_fraction, binary_periods


def plot_survival(s_fraction, p_fraction, binary_periods):
    mu = STAR_MASSES[1] / STAR_MASSES[:2].sum()
    s_crit, p_crit = (BINARY_SEPARATION * c for c in holman_wiegert(mu))
    fig, (ax_s, ax_p) = figure(1, 2)
    for ax, radii, fraction, critical, title in (
        (ax_s, S_RADII, s_fraction, s_crit, "Around star A (S-type)"),
        (ax_p, P_RADII, p_fraction, p_crit, "Around the binary (P-type)"),
    ):
        ax.plot(radii, fraction * 100, "o-", color=INK, markersize=7)
        ax.axvline(critical, color=RUBRIC, linewidth=1.4)
        ax.text(critical, 50, f"  Holman-Wiegert\n  limit {critical:.3f} AU", color=RUBRIC)
        ax.set_title(title)
        ax.set_xlabel("starting orbit radius (AU)")
        ax.set_ylim(-5, 105)
    ax_s.set_ylabel(f"planets surviving {binary_periods} binary periods (%)")
    save(fig, "planets_survival")
    table(
        f"Survival after {binary_periods} binary periods "
        f"({binary_periods * BINARY_PERIOD:.1f} yr); "
        f"HW limits: S {s_crit:.3f} AU, P {p_crit:.3f} AU",
        ("S radius", "S survive", "P radius", "P survive"),
        [
            (f"{s:.3f}", f"{sf:.0%}", f"{p:.3f}", f"{pf:.0%}")
            for s, sf, p, pf in zip(S_RADII, s_fraction, P_RADII, p_fraction, strict=True)
        ],
    )


def light(s_radius, p_radius, years=3.0):
    """Flux from all three stars, F/F_earth = sum L_i / d_i^2, and equilibrium temperature."""
    s_pos, s_vel = circular_planets([s_radius], STAR_POS[0], STAR_VEL[0], STAR_MASSES[0])
    c_pos, c_vel = binary_centre(STAR_POS, STAR_VEL)
    p_pos, p_vel = circular_planets([p_radius], c_pos, c_vel, STAR_MASSES[:2].sum())
    pos = np.vstack([STAR_POS, s_pos[:1], p_pos[:1]])
    vel = np.vstack([STAR_VEL, s_vel[:1], p_vel[:1]])
    masses = np.concatenate([STAR_MASSES, np.zeros(2)])
    radii = np.concatenate([STAR_RADII, np.full(2, 1e-9)])
    times, positions, _ = integrate(pos, vel, masses, radii, DT / 4, int(years / DT * 4), VERLET, 4)

    stellar_luminosity = luminosity(STAR_MASSES)
    fig, ax = figure()
    ax.axhspan(273, 373, color=RULE, alpha=0.6, label="liquid water, 273-373 K")
    rows = []
    for planet, color, label in (
        (3, RUBRIC, f"S-type, {s_radius:.2f} AU from star A"),
        (4, GOOD, f"P-type, {p_radius:.2f} AU from the binary"),
    ):
        distances = np.linalg.norm(positions[:, None, planet] - positions[:, :3], axis=2)
        flux = np.sum(stellar_luminosity / distances**2, axis=1)
        temperature = 278.0 * flux**0.25
        ax.plot(times, temperature, color=color, linewidth=1.2, label=label)
        rows.append(
            (
                label,
                f"{flux.min():.2f}",
                f"{flux.max():.2f}",
                f"{temperature.min():.0f}",
                f"{temperature.max():.0f}",
            )
        )
    ax.set_title("Equilibrium temperature of two surviving planets (albedo 0)")
    ax.set_xlabel("time (yr)")
    ax.set_ylabel("temperature (K)")
    ax.legend(loc="center right", fontsize=13)
    save(fig, "planets_light")
    table("Light on survivors", ("planet", "F min", "F max", "T min (K)", "T max (K)"), rows)
    print(f"Star luminosities (L_sun): {', '.join(f'{v:.2f}' for v in stellar_luminosity)}")
    print("F in units of the flux Earth gets from the Sun.")


def outermost_survivor(radii, fraction):
    full = np.flatnonzero(fraction == 1.0)
    return float(radii[full[-1]]) if len(full) else float(radii[0])


def innermost_survivor(radii, fraction):
    full = np.flatnonzero(fraction == 1.0)
    return float(radii[full[0]]) if len(full) else float(radii[-1])


if __name__ == "__main__":
    s_fraction, p_fraction, binary_periods = survival()
    plot_survival(s_fraction, p_fraction, binary_periods)
    light(outermost_survivor(S_RADII, s_fraction), innermost_survivor(P_RADII, p_fraction))
