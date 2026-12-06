"""Validation against known results: Kepler's laws, the figure-eight, the Lagrange triangle.

Run: uv run studies/validation.py
"""

import math

import numpy as np
from common import INK, INK_SOFT, RUBRIC, SERIES, figure, kepler_pair, save, table

from physics import (
    FIGURE_EIGHT_PERIOD,
    INTEGRATORS,
    G,
    figure_eight_stars,
    integrate,
    lagrange_triangle_stars,
)

YOSHIDA = "Yoshida (4th order, symplectic)"
POINT_RADII = np.full(3, 1e-9)


def orbit_angle(positions):
    relative = positions[:, 1, :] - positions[:, 0, :]
    return np.unwrap(np.arctan2(relative[:, 1], relative[:, 0]))


def kepler_third_law():
    """Measure each period from the simulated orbit and compare T^2 / a^3 with 1 / M."""
    semi_major_axes = [0.3, 0.5, 1.0, 2.0, 3.0, 5.0]
    rows, measured = [], []
    for a in semi_major_axes:
        pos, vel, masses, radii, expected = kepler_pair(a, e=0.3)
        n = 2000
        times, positions, _ = integrate(pos, vel, masses, radii, expected / n, n * 3 // 2, YOSHIDA)
        angle = orbit_angle(positions) - orbit_angle(positions[:1])[0]
        k = int(np.argmax(angle >= 2.0 * math.pi))
        period = np.interp(2.0 * math.pi, angle[k - 1 : k + 1], times[k - 1 : k + 1])
        measured.append(period)
        rows.append((f"{a:g}", f"{expected:.8f}", f"{period:.8f}", f"{period / expected - 1:.1e}"))

    a3 = np.array(semi_major_axes) ** 3
    t2 = np.array(measured) ** 2
    slope = float(np.sum(t2 * a3) / np.sum(a3**2))
    total_mass = float(masses.sum())
    table(
        f"Kepler's third law: fitted T^2/a^3 = {slope:.8f}, expected 1/M = {1 / total_mass:.8f}",
        ("a (AU)", "T expected (yr)", "T measured (yr)", "relative error"),
        rows,
    )

    fig, ax = figure()
    line = np.geomspace(a3.min() / 2, a3.max() * 2, 2)
    ax.loglog(line, line / total_mass, color=RUBRIC, linewidth=1.2, label="T² = a³ / M")
    ax.loglog(a3, t2, "o", color=INK, markersize=8, label="measured in the simulation")
    ax.set_title("Kepler's third law: T² is proportional to a³")
    ax.set_xlabel("a³ (AU³)")
    ax.set_ylabel("T² (yr²)")
    ax.legend(loc="upper left")
    save(fig, "validation_kepler")


def runge_lenz_angle(positions, velocities, mu):
    """Direction of the periapsis (Laplace-Runge-Lenz vector) of the relative orbit."""
    r = positions[1] - positions[0]
    v = velocities[1] - velocities[0]
    lenz = np.cross(v, np.cross(r, v)) - mu * r / np.linalg.norm(r)
    return math.atan2(lenz[1], lenz[0])


def periapsis_precession(orbits=100, steps_per_orbit=200):
    """Newtonian orbits do not precess; any drift of the periapsis is numerical."""
    pos, vel, masses, radii, period = kepler_pair(1.0, e=0.5)
    mu = G * masses.sum()
    rows = []
    for method in list(INTEGRATORS)[1:]:
        _, positions, velocities = integrate(
            pos,
            vel,
            masses,
            radii,
            period / steps_per_orbit,
            orbits * steps_per_orbit,
            method,
            orbits * steps_per_orbit,
        )
        start = runge_lenz_angle(positions[0], velocities[0], mu)
        end = runge_lenz_angle(positions[-1], velocities[-1], mu)
        drift = math.remainder(end - start, 2.0 * math.pi)
        rows.append((method, f"{math.degrees(drift) / orbits * 3600:.3e}"))
    table(
        f"Periapsis precession, {steps_per_orbit} steps per orbit (physical value: 0)",
        ("method", "arcsec per orbit"),
        rows,
    )


def figure_eight():
    pos, vel, masses = figure_eight_stars()
    steps_per_period = [250, 500, 1000, 2000, 4000, 8000]
    fig, (ax_error, ax_orbit) = figure(1, 2)
    rows = []
    for method in list(INTEGRATORS)[2:]:
        errors = []
        for n in steps_per_period:
            _, positions, _ = integrate(
                pos, vel, masses, POINT_RADII, FIGURE_EIGHT_PERIOD / n, n, method, n
            )
            errors.append(np.max(np.linalg.norm(positions[-1] - pos, axis=1)))
        ax_error.loglog(steps_per_period, errors, "o-", markersize=4, label=method)
        rows.append((method, *(f"{e:.1e}" for e in errors)))
    ax_error.set_title("Return error after one period")
    ax_error.set_xlabel("steps per period")
    ax_error.set_xticks(steps_per_period, [str(n) for n in steps_per_period])
    ax_error.minorticks_off()
    ax_error.axhline(4e-8, color=RUBRIC, linewidth=0.8, linestyle="--")
    ax_error.text(250, 5.5e-8, "floor: start values are given to 8 digits", color=RUBRIC)
    ax_error.set_ylabel("largest position error (AU)")
    ax_error.legend(loc="upper right", fontsize=12)

    _, positions, _ = integrate(
        pos, vel, masses, POINT_RADII, FIGURE_EIGHT_PERIOD / 2000, 2000, YOSHIDA
    )
    for body in range(3):
        ax_orbit.plot(positions[:, body, 0], positions[:, body, 1], color=SERIES[body * 2])
        ax_orbit.plot(*pos[body, :2], "o", color=SERIES[body * 2], markersize=9)
    ax_orbit.set_aspect("equal")
    ax_orbit.set_title(f"Three equal stars, period {FIGURE_EIGHT_PERIOD:.5f} yr")
    ax_orbit.set_xlabel("x (AU)")
    ax_orbit.set_ylabel("y (AU)")
    save(fig, "validation_figure_eight")
    table("Figure-eight return error (AU)", ("method", *map(str, steps_per_period)), rows)


def triangle_deviation(positions, side=1.5):
    """Largest relative difference of the three side lengths from `side`, for each sample."""
    pairs = ((0, 1), (1, 2), (2, 0))
    sides = np.stack([np.linalg.norm(positions[:, i] - positions[:, j], axis=1) for i, j in pairs])
    return np.max(np.abs(sides / side - 1.0), axis=0)


def lagrange_triangle(masses, side=1.5):
    """Equilateral triangle around the centre of mass, rotating rigidly."""
    masses = np.asarray(masses, dtype=np.float64)
    omega = math.sqrt(G * masses.sum() / side**3)
    angles = np.radians([90.0, 210.0, 330.0])
    pos = side / math.sqrt(3.0) * np.stack([np.cos(angles), np.sin(angles), np.zeros(3)], axis=1)
    pos -= np.average(pos, axis=0, weights=masses)
    vel = omega * np.stack([-pos[:, 1], pos[:, 0], np.zeros(3)], axis=1)
    return pos, vel, masses, 2.0 * math.pi / omega


def lagrange_breakup():
    """Equal masses: breakup time grows only like log(1/eps), so the instability is exponential."""
    pos, vel, masses = lagrange_triangle_stars()
    period = 2.0 * math.pi / math.sqrt(G * masses.sum() / 1.5**3)
    dt, steps = period / 1000, 30 * 1000
    epsilons = 10.0 ** np.arange(-12, -3)
    breakup = []
    for eps in epsilons:
        start = pos.copy()
        start[0, 0] += eps
        times, positions, _ = integrate(
            start,
            vel,
            masses,
            POINT_RADII,
            dt,
            steps,
            YOSHIDA,
            10,
            stop=lambda p, v: triangle_deviation(p[None])[0] > 0.1,
        )
        breakup.append(times[-1] / period)
    breakup = np.array(breakup)
    slope = np.polyfit(np.log(epsilons), breakup * period, 1)[0]
    growth_rate = -1.0 / slope

    routh = lagrange_triangle([1.0, 0.01, 0.0001])
    routh_pos = routh[0].copy()
    routh_pos[0, 0] += 1e-6
    _, routh_positions, _ = integrate(
        routh_pos, routh[1], routh[2], POINT_RADII, routh[3] / 1000, steps, YOSHIDA, 10
    )
    equal_pos = pos.copy()
    equal_pos[0, 0] += 1e-6
    equal_times, equal_positions, _ = integrate(
        equal_pos,
        vel,
        masses,
        POINT_RADII,
        dt,
        steps,
        YOSHIDA,
        10,
        stop=lambda p, v: triangle_deviation(p[None])[0] > 1.0,
    )
    plot_lagrange(
        epsilons,
        breakup,
        growth_rate,
        period,
        equal_times,
        equal_positions,
        routh_positions,
        routh[3],
    )
    table(
        f"Lagrange triangle (equal masses): growth rate {growth_rate:.3f}/yr "
        f"= {growth_rate * period:.2f} per rotation period "
        f"(linear theory, Re(lambda) = omega/sqrt(2): {2.0 * math.pi / math.sqrt(2.0):.2f})",
        ("eps", "breakup (rotations)"),
        [(f"{e:.0e}", f"{b:.2f}") for e, b in zip(epsilons, breakup, strict=True)],
    )
    print(
        f"Routh-stable masses 1 : 0.01 : 0.0001, 30 rotations: largest side change "
        f"{triangle_deviation(routh_positions).max():.1e}"
    )


def plot_lagrange(
    epsilons,
    breakup,
    growth_rate,
    period,
    equal_times,
    equal_positions,
    routh_positions,
    routh_period,
):
    fig, (ax_break, ax_dev) = figure(1, 2)
    ax_break.semilogx(epsilons, breakup, "o", color=INK, markersize=8)
    fit = breakup[0] - np.log(epsilons / epsilons[0]) / (growth_rate * period)
    ax_break.semilogx(
        epsilons,
        fit,
        color=RUBRIC,
        linewidth=1.2,
        label=f"exponential growth, {growth_rate * period:.2f} e-folds per rotation",
    )
    ax_break.set_title("Equal masses: breakup time vs push")
    ax_break.set_xlabel("initial push (AU)")
    ax_break.set_ylabel("rotations until a side changes by 10%")
    ax_break.legend(loc="upper right", fontsize=12)

    routh_times = np.arange(len(routh_positions)) * 10 * routh_period / 1000
    ax_dev.semilogy(
        equal_times / period,
        np.maximum(triangle_deviation(equal_positions), 1e-16),
        color=RUBRIC,
        label="equal masses 1 : 1 : 1",
    )
    ax_dev.semilogy(
        routh_times / routh_period,
        np.maximum(triangle_deviation(routh_positions), 1e-16),
        color=INK_SOFT,
        label="1 : 0.01 : 0.0001 (Routh-stable)",
    )
    ax_dev.set_title("Same push of 1e-6 AU, different masses")
    ax_dev.set_xlabel("time (rotations)")
    ax_dev.set_ylabel("largest relative side change")
    ax_dev.legend(loc="lower right", fontsize=12)
    save(fig, "validation_lagrange")


if __name__ == "__main__":
    kepler_third_law()
    periapsis_precession()
    figure_eight()
    lagrange_breakup()
