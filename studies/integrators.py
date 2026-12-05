"""Integrator study on a Kepler orbit: convergence order, long-term energy, time reversal.

Run: uv run studies/integrators.py
"""

import numpy as np
from common import INK_SOFT, RUBRIC, figure, kepler_pair, save, table

from physics import INTEGRATORS, conserved_quantities, integrate

A, E = 1.0, 0.5  # semi-major axis (AU) and eccentricity of the test orbit
# Start off periapsis: there the first-order velocity error is perpendicular to
# the motion and would hide Euler-type first-order behaviour.
POS, VEL, MASSES, RADII, PERIOD = kepler_pair(A, E, anomaly_deg=60.0)


def relative_position(pos):
    return pos[..., 1, :] - pos[..., 0, :]


def convergence():
    """Error after exactly one period, where the exact orbit is back at the start."""
    steps_per_period = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    fig, ax = figure()
    rows = []
    for method in INTEGRATORS:
        errors = []
        for n in steps_per_period:
            _, positions, _ = integrate(POS, VEL, MASSES, RADII, PERIOD / n, n, method, n)
            miss = relative_position(positions[-1]) - relative_position(POS)
            errors.append(np.linalg.norm(miss) / A)
        dts = PERIOD / np.array(steps_per_period)
        errors = np.array(errors)
        # Fit the four smallest steps that are still above the round-off floor.
        fit = np.flatnonzero((errors > 1e-11) & (errors < 0.5))[-4:]
        slope = np.polyfit(np.log(dts[fit]), np.log(errors[fit]), 1)[0] if len(fit) > 1 else np.nan
        ax.loglog(dts * 365.25, errors, "o-", markersize=4, label=f"{method}: slope {slope:.2f}")
        rows.append((method, f"{slope:.2f}", f"{errors[2]:.2e}", f"{errors[-1]:.2e}"))

    ax.set_title("Convergence: error after one orbit shrinks as dt^order")
    ax.set_xlabel("timestep dt (days)")
    ax.set_ylabel("position error / a")
    ax.legend(loc="lower right")
    save(fig, "integrators_convergence")
    table("Convergence (fitted order)", ("method", "order", "err n=200", "err n=12800"), rows)


def long_term_energy(periods=1000, steps_per_period=200):
    fig, ax = figure()
    steps = periods * steps_per_period
    dt = PERIOD / steps_per_period
    energy0 = conserved_quantities(POS, VEL, MASSES)[0]
    rows = []
    for method in INTEGRATORS:
        times, positions, velocities = integrate(
            POS, VEL, MASSES, RADII, dt, steps, method, steps_per_period // 10
        )
        energies = np.array(
            [
                conserved_quantities(p, v, MASSES)[0]
                for p, v in zip(positions, velocities, strict=True)
            ]
        )
        drift = np.maximum(np.abs((energies - energy0) / energy0), 1e-16)
        # Largest error within each orbit, so the curve shows the envelope, not the wiggle.
        per_orbit = drift[1:].reshape(periods, -1).max(axis=1)
        ax.semilogy(np.arange(1, periods + 1), per_orbit, label=method)
        tenth = len(drift) // 10
        rows.append((method, f"{drift[:tenth].max():.2e}", f"{drift[-tenth:].max():.2e}"))

    ax.set_title(f"Energy over {periods} orbits ({steps_per_period} steps per orbit)")
    ax.set_xlabel("time (orbits)")
    ax.set_ylabel("largest |dE/E0| within the orbit")
    ax.set_ylim(1e-8, 10.0)
    ax.legend(loc="lower right")
    save(fig, "integrators_energy")
    table("Long-term energy drift", ("method", "max, first 10%", "max, last 10%"), rows)


def time_reversal(periods=100, steps_per_period=200):
    """Integrate forward, flip the velocities, integrate back: how far from the start?"""
    steps = periods * steps_per_period
    dt = PERIOD / steps_per_period
    names, errors = [], []
    for method in INTEGRATORS:
        _, positions, velocities = integrate(POS, VEL, MASSES, RADII, dt, steps, method, steps)
        _, back, _ = integrate(
            positions[-1], -velocities[-1], MASSES, RADII, dt, steps, method, steps
        )
        names.append(method)
        errors.append(max(np.linalg.norm(relative_position(back[-1] - POS)) / A, 1e-17))

    fig, ax = figure()
    ax.barh(names, errors, color=[RUBRIC if e > 1e-8 else INK_SOFT for e in errors])
    ax.set_xscale("log")
    ax.set_xlim(1e-13, 1e4)
    for row, error in enumerate(errors):
        ax.text(error * 1.6, row, f"{error:.1e}", va="center")
    ax.invert_yaxis()
    ax.set_title(f"Time reversal: {periods} orbits forward, then {periods} back")
    ax.set_xlabel("distance from the start / a")
    save(fig, "integrators_reversal")
    table(
        "Time reversal",
        ("method", "return error"),
        [(n, f"{e:.2e}") for n, e in zip(names, errors, strict=True)],
    )


if __name__ == "__main__":
    print(f"Kepler orbit: a = {A} AU, e = {E}, period {PERIOD:.6f} yr")
    convergence()
    time_reversal()
    long_term_energy()
