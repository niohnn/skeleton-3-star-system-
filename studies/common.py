"""Shared setup for the study scripts: import path, plot style, output folder."""

import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "studies" / "out"
sys.path.insert(0, str(ROOT))

# Same almanac palette as the simulator's panel (three_body_3d.py).
PAPER = "#EFE8D8"
INK = "#1E1A16"
INK_SOFT = "#5A5148"
RULE = "#C9C0AE"
RUBRIC = "#A8281E"
GOOD = "#2F5D3A"
FAIR = "#7A570B"
# One ink per integrator, in INTEGRATORS order.
SERIES = [RUBRIC, FAIR, INK, "#2F4E7A", GOOD]

for style in ("Regular", "Bold", "Italic"):
    font_manager.fontManager.addfont(str(ROOT / "fonts" / f"OldStandard-{style}.ttf"))

plt.rcParams.update(
    {
        "font.family": "Old Standard TT",
        "font.size": 15,
        "axes.titlesize": 20,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK,
        "axes.edgecolor": INK_SOFT,
        "axes.facecolor": PAPER,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "axes.grid": True,
        "grid.color": RULE,
        "grid.linewidth": 0.6,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
    }
)


def figure(rows=1, cols=1):
    """A 1920x1080 figure for the video."""
    return plt.subplots(rows, cols, figsize=(12, 6.75), dpi=160, layout="constrained")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def kepler_pair(a=1.0, e=0.5, big=1.0, small=1e-3, anomaly_deg=0.0):
    """Two point masses on a Kepler orbit, centre of mass at rest at the origin.

    The pair starts at the given true anomaly (0 = periapsis).
    Returns (positions, velocities, masses, radii, period in years).
    """
    total = big + small
    mu = 4.0 * math.pi**2 * total
    nu = math.radians(anomaly_deg)
    semi_latus = a * (1.0 - e**2)
    r = semi_latus / (1.0 + e * math.cos(nu))
    speed = math.sqrt(mu / semi_latus)
    relative_pos = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
    relative_vel = np.array([-speed * math.sin(nu), speed * (e + math.cos(nu)), 0.0])
    pos = np.array([-small / total * relative_pos, big / total * relative_pos])
    vel = np.array([-small / total * relative_vel, big / total * relative_vel])
    return pos, vel, np.array([big, small]), np.full(2, 1e-9), math.sqrt(a**3 / total)


def table(title, header, rows):
    """Print a small aligned table of results."""
    print(f"\n{title}")
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows, strict=True)]
    for row in (header, *rows):
        print("  ".join(str(cell).rjust(width) for cell, width in zip(row, widths, strict=True)))
