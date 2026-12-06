import ctypes
import math
import sys
import time
from pathlib import Path

# isort: split
# imgui_bundle must load before glfw: pyGLFW then uses imgui_bundle's GLFW library.
from imgui_bundle import imgui, implot

# isort: split
import glfw
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import physics
from physics import (
    AU_METERS,
    C_AU_PER_YEAR,
    DAYS_PER_YEAR,
    INTEGRATORS,
    LIGHT_TABLE_WIDTH,
    SOLAR_MASS_KG,
    G,
    blackbody_rgb,
    build_light_table,
    figure_eight_stars,
    hierarchical_triple_stars,
    lagrange_triangle_stars,
    luminosity,
    pythagorean_stars,
    sphere_radius_au,
    star_temperature,
)

# ============================================================
# SETTINGS
# ============================================================

WIDTH, HEIGHT = 1400, 900
DT = 0.00001
STEPS_PER_FRAME = 10
TRAIL_LENGTH = 1800
HISTORY_TRIM_BATCH = 128
TRAIL_UPDATE_INTERVAL = 0.025

FOV_DEGREES = 60.0
WORLD_UP = np.array([0.0, 1.0, 0.0])
MAX_STAR_LIGHTS = 32
NUM_NEBULAE = 32
HDR_SAMPLES = 4
REFERENCE_EXPOSURE = 1.8  # a sunlit Lambert surface at 1 AU lands near middle grey
EXPOSURE_RANGE = (2.0**-10, 2.0**2)  # metered exposure limits, relative to the reference
EXPOSURE_ADAPT_SECONDS = 0.5
BLOOM_LEVELS = 6
BLOOM_STRENGTH = 0.04
METER_SIZE = 256
ROCKY_SHELL = 1.03  # atmosphere top, in planet radii; camera_clearance keeps the camera outside
GAS_SHELL = 1.04
SUBJECT_LUMINANCE = 0.005  # metering ignores planet pixels darker than this (night side)
METER_CENTRE_SIGMA = 0.15  # centre weighting of the meter, in frame widths

# Simulation controls
paused = False
time_scale = 1.0
star_scale = 1.0
planet_scale = 1.0
show_planets = True
show_trails = True
show_shadows = True
show_star_colour = True
show_planetshine = True
show_atmospheres = True
show_bloom = True
auto_exposure = True
exposure_ev = 0.0

# Interface palette (RGBA 0-1): the plate archive. Smoked plate glass, its green
# cut edge, emulsion-white text, manila sleeve tags and red marking ink.
# Text colours keep >= 4.5:1 contrast on every glass tone they sit on.
GLASS = (0.078, 0.102, 0.094, 1.0)
GLASS_RAISED = (0.110, 0.141, 0.129, 1.0)
GLASS_HOVER = (0.145, 0.188, 0.172, 1.0)
GLASS_ACTIVE = (0.184, 0.239, 0.220, 1.0)
TEXT = (0.890, 0.910, 0.882, 1.0)
TEXT_SOFT = (0.600, 0.660, 0.630, 1.0)
EDGE = (0.431, 0.604, 0.525, 1.0)
EDGE_LIGHT = (0.640, 0.820, 0.730, 1.0)
RULE = (0.431, 0.604, 0.525, 0.30)
RULE_STRONG = (0.431, 0.604, 0.525, 0.65)
MANILA = (0.851, 0.745, 0.525, 1.0)
MANILA_HOVER = (0.906, 0.812, 0.612, 1.0)
MARK_RED = (0.937, 0.455, 0.388, 1.0)
VERDICT_GOOD = (0.545, 0.812, 0.592, 1.0)
VERDICT_FAIR = (0.949, 0.690, 0.290, 1.0)
FONT_DIR = Path(__file__).parent / "fonts"
FONT_SIZE = 16
LABEL_SIZE = 13
TITLE_SIZE = 22
PANEL_WIDTH = 410  # logical pixels, docked to the right edge
CAPTURE_DIR = Path(__file__).parent / "captures"
ENERGY_ERROR_GOOD = 1e-6
ENERGY_ERROR_POOR = 1e-3
ESC_CONFIRM_SECONDS = 1.5
CAMERA_SPEED = 2.0  # AU per second
CAMERA_BOOST = 10.0  # speed multiplier while Shift is held
MOUSE_SENSITIVITY = 0.003
CLICK_PIXELS = 4.0  # a press and release closer than this selects instead of dragging
PICK_PIXELS = 9.0  # bodies smaller than this on screen are still clickable

# ============================================================
# SHADERS
# ============================================================

SHADER_DIR = Path(__file__).resolve().parent / "shaders"


def load_shader(name, defines=None, include=()):
    """Read shaders/<name>; #defines and included snippets go right after #version."""
    version, _, body = (SHADER_DIR / name).read_text().partition("\n")
    header = "".join(f"#define {key} {value}\n" for key, value in (defines or {}).items())
    for snippet in [include] if isinstance(include, str) else include:
        header += (SHADER_DIR / snippet).read_text()
    return f"{version}\n{header}{body}"


LABEL_VERTEX_SHADER = load_shader("label.vert")
LABEL_FRAGMENT_SHADER = load_shader("label.frag")
POINT_VERTEX_SHADER = load_shader("point.vert")
POINT_FRAGMENT_SHADER = load_shader("point.frag", include="display.glsl")
LINE_VERTEX_SHADER = load_shader("line.vert")
LINE_FRAGMENT_SHADER = load_shader("line.frag", include="display.glsl")
BODY_VERTEX_SHADER = load_shader("body.vert", include="body_noise.glsl")
BODY_FRAGMENT_SHADER = load_shader(
    "body.frag",
    defines={"MAX_STAR_LIGHTS": MAX_STAR_LIGHTS},
    include=["body_noise.glsl", "display.glsl", "lighting.glsl"],
)
FULLSCREEN_VERTEX_SHADER = load_shader("fullscreen.vert")
NEBULA_FRAGMENT_SHADER = load_shader(
    "nebula.frag", defines={"NUM_NEBULAE": NUM_NEBULAE}, include="display.glsl"
)
SHELL_DEFINES = {"ROCKY_SHELL": ROCKY_SHELL, "GAS_SHELL": GAS_SHELL}
ATMOSPHERE_VERTEX_SHADER = load_shader("atmosphere.vert", defines=SHELL_DEFINES)
ATMOSPHERE_FRAGMENT_SHADER = load_shader(
    "atmosphere.frag",
    defines={"MAX_STAR_LIGHTS": MAX_STAR_LIGHTS, **SHELL_DEFINES},
    include="lighting.glsl",
)
TONEMAP_FRAGMENT_SHADER = load_shader("tonemap.frag", defines={"BLOOM_LEVELS": BLOOM_LEVELS})
BLOOM_DOWN_FRAGMENT_SHADER = load_shader("bloom_down.frag")
BLOOM_UP_FRAGMENT_SHADER = load_shader("bloom_up.frag")
METER_FRAGMENT_SHADER = load_shader(
    "meter.frag",
    defines={"SUBJECT_LUMINANCE": SUBJECT_LUMINANCE, "CENTRE_SIGMA": METER_CENTRE_SIGMA},
)
EXPOSURE_FRAGMENT_SHADER = load_shader("exposure.frag")

# ============================================================
# CENTRAL TRINARY
# Units: solar masses, g/cm^3, AU, AU/yr. Planets start on circular orbits
# around star 0; the other two stars perturb them.
# ============================================================

# mass, density, position, velocity, colour, reference pixel size
TRINARY_STAR_TABLE = [
    (1.0, 1.41, (-0.8, 0.0, 0.3), (-1.5, -2.5, 1.2), (1.0, 0.82, 0.48), 42.0),
    (0.8, 1.41, (0.8, -0.3, -0.2), (2.5, 1.0, -1.5), (0.55, 0.72, 1.0), 38.0),
    (1.2, 1.41, (0.1, 1.0, 0.7), (-1.0, 0.8, 1.0), (1.0, 0.45, 0.28), 48.0),
]

# name, type, rotation period (h), mass, density, orbit radius, colour, reference pixel size
TRINARY_PLANET_TABLE = [
    ("Rock 1", "rocky", 24.0, 1.0e-6, 5.5, 0.12, (0.75, 0.67, 0.57), 5.0),
    ("Rock 2", "rocky", 36.0, 2.0e-6, 5.2, 0.18, (0.75, 0.35, 0.20), 5.0),
    ("Rock 3", "rocky", 23.93, 3.0e-6, 4.5, 0.25, (0.80, 0.72, 0.48), 6.0),
    ("Rock 4", "rocky", 24.62, 2.5e-6, 5.0, 0.34, (0.55, 0.52, 0.48), 6.0),
    ("Rock 5", "rocky", 18.0, 4.0e-6, 3.9, 0.44, (0.65, 0.38, 0.28), 6.0),
    ("Rock 6", "rocky", 30.0, 5.0e-6, 4.0, 0.56, (0.68, 0.58, 0.42), 7.0),
    ("Gas 1", "gas", 9.93, 1.0e-4, 1.3, 0.72, (0.85, 0.63, 0.40), 9.0),
    ("Gas 2", "gas", 10.7, 2.0e-4, 0.8, 0.88, (0.75, 0.67, 0.50), 10.0),
    ("Gas 3", "gas", 9.9, 3.0e-4, 0.5, 1.05, (0.70, 0.78, 0.85), 11.0),
    ("Gas 4", "gas", 16.1, 5.0e-4, 0.3, 1.22, (0.85, 0.72, 0.58), 12.0),
]

GOLDEN_ANGLE = 2.399963229728653


def circular_planet_orbits(radii, central_mass, inclination_step_deg=2.0):
    """Circular orbits around the origin, spread by the golden angle and slightly inclined."""
    pos, vel = [], []
    for i, radius in enumerate(radii):
        angle = i * GOLDEN_ANGLE
        inclination = math.radians((i - 4.5) * inclination_step_deg)
        radial = np.array(
            [
                math.cos(angle),
                math.sin(angle) * math.cos(inclination),
                math.sin(angle) * math.sin(inclination),
            ]
        )
        tangent = np.array(
            [
                -math.sin(angle),
                math.cos(angle) * math.cos(inclination),
                math.cos(angle) * math.sin(inclination),
            ]
        )
        pos.append(radius * radial)
        vel.append(math.sqrt(G * central_mass / radius) * tangent)
    return np.array(pos), np.array(vel)


def main_sequence_color(mass):
    if mass < 0.45:
        return (1.0, 0.32, 0.12)
    if mass < 0.8:
        return (1.0, 0.66, 0.38)
    if mass < 1.1:
        return (1.0, 0.91, 0.72)
    return (0.66, 0.78, 1.0)


star_masses, star_densities, star_positions, star_velocities, star_colors, star_sizes = map(
    list, zip(*TRINARY_STAR_TABLE, strict=True)
)
(
    planet_names,
    planet_types,
    planet_rotation_period_hours,
    planet_masses,
    planet_densities,
    planet_orbit_radii,
    planet_colors,
    planet_sizes,
) = map(list, zip(*TRINARY_PLANET_TABLE, strict=True))

trinary_offsets, trinary_orbit_velocities = circular_planet_orbits(
    planet_orbit_radii, star_masses[0], inclination_step_deg=5.0
)
planet_positions = list(np.asarray(star_positions[0]) + trinary_offsets)
planet_velocities = list(np.asarray(star_velocities[0]) + trinary_orbit_velocities)

# ============================================================
# OUTER STAR SYSTEMS
# Random single stars with planets on circular orbits around the trinary's
# centre of mass, plus one distant binary ("The Major Leagues").
# ============================================================

system_names = [
    "The Trinary",
    "Neonwake",
    "Glass Meridian",
    "Rustbelt Reach",
    "Blue Static",
    "Ghostline",
    "Chrome Orchard",
    "Nightmarket",
    "The Major Leagues",
]
system_star_indices = [list(range(len(star_masses)))]
system_planet_indices = [list(range(len(planet_masses)))]

base_masses = np.array(star_masses + planet_masses)
base_positions = np.vstack([star_positions, planet_positions])
base_velocities = np.vstack([star_velocities, planet_velocities])
central_mass = float(np.sum(base_masses))
central_position = np.sum(base_masses[:, None] * base_positions, axis=0) / central_mass
central_velocity = np.sum(base_masses[:, None] * base_velocities, axis=0) / central_mass

rocky_colors = [
    (0.62, 0.48, 0.38),
    (0.72, 0.34, 0.22),
    (0.76, 0.68, 0.50),
    (0.48, 0.52, 0.55),
]
gas_colors = [
    (0.78, 0.56, 0.36),
    (0.67, 0.72, 0.78),
    (0.82, 0.72, 0.54),
    (0.57, 0.64, 0.72),
]

system_rng = np.random.default_rng(20261109)

for system_name in system_names[1:]:
    direction = system_rng.normal(size=3)
    direction /= np.linalg.norm(direction)

    reference = np.array([0.0, 1.0, 0.0])
    tangent = np.cross(direction, reference)
    if np.linalg.norm(tangent) < 1e-8:
        reference = np.array([1.0, 0.0, 0.0])
        tangent = np.cross(direction, reference)
    tangent /= np.linalg.norm(tangent)

    is_major_leagues = system_name == "The Major Leagues"

    distance = 400.0 if is_major_leagues else system_rng.uniform(25.0, 200.0)
    system_position = central_position + direction * distance
    system_velocity = central_velocity + tangent * np.sqrt(G * central_mass / distance)

    star_mass = (
        2.0 if is_major_leagues else float(np.exp(system_rng.uniform(np.log(0.2), np.log(1.4))))
    )
    companion_mass = 1.6 if is_major_leagues else 0.0
    planet_central_mass = star_mass + companion_mass

    first_star_index = len(star_masses)

    if is_major_leagues:
        binary_separation = 0.12
        binary_normal = np.cross(direction, tangent)
        binary_normal /= np.linalg.norm(binary_normal)
        relative_speed = np.sqrt(G * planet_central_mass / binary_separation)

        primary_position = (
            system_position - (companion_mass / planet_central_mass) * binary_separation * tangent
        )
        primary_velocity = (
            system_velocity
            - (companion_mass / planet_central_mass) * relative_speed * binary_normal
        )
    else:
        primary_position = system_position
        primary_velocity = system_velocity

    star_masses.append(star_mass)
    star_densities.append(1.41 * star_mass**-1.4)
    star_positions.append(primary_position)
    star_velocities.append(primary_velocity)
    star_colors.append(main_sequence_color(star_mass))
    star_sizes.append(100.0 if is_major_leagues else float(np.clip(42.0 * star_mass**0.8, 16, 48)))

    if is_major_leagues:
        star_masses.append(companion_mass)
        star_densities.append(1.41 * companion_mass**-1.4)
        star_positions.append(
            system_position + (star_mass / planet_central_mass) * binary_separation * tangent
        )
        star_velocities.append(
            system_velocity + (star_mass / planet_central_mass) * relative_speed * binary_normal
        )
        star_colors.append((1.0, 0.66, 0.38))
        star_sizes.append(90.0)
        system_star_indices.append([first_star_index, first_star_index + 1])
        planet_count = 7
        inner_radius = 0.55
        outer_radius = 4.0
    else:
        system_star_indices.append([first_star_index])
        planet_count = int(system_rng.integers(2, 9))
        inner_radius = system_rng.uniform(0.08, 0.18)
        outer_radius = system_rng.uniform(0.8, 3.0)

    orbit_radii = np.geomspace(inner_radius, outer_radius, planet_count)
    orbit_radii *= system_rng.uniform(0.92, 1.08, size=planet_count)
    orbit_radii.sort()

    this_system_planets = []

    for planet_number, orbit_radius in enumerate(orbit_radii, start=1):
        this_system_planets.append(len(planet_masses))

        is_gas = bool(system_rng.random() < 0.35)
        planet_types.append("gas" if is_gas else "rocky")
        planet_names.append(f"{system_name} {planet_number}")

        if is_gas:
            planet_masses.append(system_rng.uniform(2e-5, 5e-4))
            planet_densities.append(system_rng.uniform(0.4, 1.8))
            planet_colors.append(gas_colors[int(system_rng.integers(len(gas_colors)))])
            planet_sizes.append(float(system_rng.uniform(8.0, 14.0)))
            planet_rotation_period_hours.append(10.5)
        else:
            planet_masses.append(system_rng.uniform(1e-6, 2e-5))
            planet_densities.append(system_rng.uniform(3.0, 7.0))
            planet_colors.append(rocky_colors[int(system_rng.integers(len(rocky_colors)))])
            planet_sizes.append(float(system_rng.uniform(5.0, 9.0)))
            planet_rotation_period_hours.append(24.0)

        planet_orbit_radii.append(orbit_radius)

        angle = system_rng.uniform(0.0, 2.0 * math.pi)
        normal = system_rng.normal(size=3)
        normal /= np.linalg.norm(normal)

        axis_u = np.cross(normal, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(axis_u) < 1e-8:
            axis_u = np.cross(normal, np.array([1.0, 0.0, 0.0]))
        axis_u /= np.linalg.norm(axis_u)
        axis_v = np.cross(normal, axis_u)

        radial = np.cos(angle) * axis_u + np.sin(angle) * axis_v
        orbital_tangent = -np.sin(angle) * axis_u + np.cos(angle) * axis_v

        planet_positions.append(system_position + orbit_radius * radial)
        planet_velocities.append(
            system_velocity + np.sqrt(G * planet_central_mass / orbit_radius) * orbital_tangent
        )

    system_planet_indices.append(this_system_planets)

planet_orbit_radii = np.asarray(planet_orbit_radii, dtype=np.float64)

NUM_STARS = len(star_masses)
NUM_PLANETS = len(planet_masses)
NUM_BODIES = NUM_STARS + NUM_PLANETS
if NUM_STARS > MAX_STAR_LIGHTS:
    raise ValueError(f"At most {MAX_STAR_LIGHTS} stars can be used as shader light sources.")

# Stars first, then planets, in one gravitational system with zero total momentum.
masses = np.asarray(star_masses + planet_masses, dtype=np.float64)
densities = np.asarray(star_densities + planet_densities, dtype=np.float64)
positions = np.vstack([star_positions, planet_positions]).astype(np.float64)
velocities = np.vstack([star_velocities, planet_velocities]).astype(np.float64)
velocities -= np.sum(masses[:, None] * velocities, axis=0) / np.sum(masses)

star_names = [""] * NUM_STARS
for system_name, star_indices in zip(system_names, system_star_indices, strict=True):
    for k, star_index in enumerate(star_indices):
        suffix = f" {chr(ord('A') + k)}" if len(star_indices) > 1 else ""
        star_names[star_index] = f"{system_name} Star{suffix}"
body_names = star_names + planet_names

# ============================================================
# SPIN
# ============================================================

rotation_rng = np.random.default_rng(20261119)
star_rotation_period_years = np.clip(25.0 / np.sqrt(masses[:NUM_STARS]), 5.0, 60.0) / DAYS_PER_YEAR
planet_rotation_period_years = np.asarray(planet_rotation_period_hours) / (24.0 * DAYS_PER_YEAR)
rotation_period_years = np.concatenate([star_rotation_period_years, planet_rotation_period_years])
rotation_phases = rotation_rng.uniform(0.0, 2.0 * math.pi, NUM_BODIES)
rotation_axes = np.zeros((NUM_BODIES, 3), dtype=np.float64)

for star_index in range(NUM_STARS):
    axis = rotation_rng.normal(size=3)
    rotation_axes[star_index] = axis / np.linalg.norm(axis)

# Planet spin axes: tilted up to 30 degrees from the orbit normal.
for system_index, planet_indices in enumerate(system_planet_indices):
    star_indices = np.asarray(system_star_indices[system_index], dtype=np.intp)
    system_center = np.average(positions[star_indices], axis=0, weights=masses[star_indices])
    system_velocity = np.average(velocities[star_indices], axis=0, weights=masses[star_indices])

    for planet_index in planet_indices:
        body_index = NUM_STARS + planet_index
        relative_position = positions[body_index] - system_center
        relative_velocity = velocities[body_index] - system_velocity
        orbit_normal = np.cross(relative_position, relative_velocity)
        orbit_normal /= np.linalg.norm(orbit_normal)

        reference = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(orbit_normal, reference))) > 0.9:
            reference = np.array([0.0, 0.0, 1.0])
        tangent = np.cross(orbit_normal, reference)
        tangent /= np.linalg.norm(tangent)
        bitangent = np.cross(orbit_normal, tangent)

        tilt = rotation_rng.uniform(0.0, math.radians(30.0))
        azimuth = rotation_rng.uniform(0.0, 2.0 * math.pi)
        tilt_direction = math.cos(azimuth) * tangent + math.sin(azimuth) * bitangent
        rotation_axes[body_index] = math.cos(tilt) * orbit_normal + math.sin(tilt) * tilt_direction

# ============================================================
# PHYSICAL RADII AND DISPLAY SETTINGS
# Radii follow from mass and density. Display exaggeration keeps the spheres
# visible at astronomical scales; physics always uses collision_radii.
# ============================================================

MIN_MASS_SOLAR = 1e-12
MIN_VOLUME_KM3 = 1e-12
MIN_VISUAL_SCALE = 0.01
MIN_ROTATION_PERIOD_DAYS = 0.01


collision_radii = sphere_radius_au(masses, densities)
volumes_km3 = (4.0 / 3.0) * math.pi * (collision_radii * AU_METERS / 1000.0) ** 3


def update_body_physics(body_index=slice(None)):
    """Recompute density and radius from mass and volume (one body, or all by default)."""
    volume_m3 = volumes_km3[body_index] * 1e9
    densities[body_index] = masses[body_index] * SOLAR_MASS_KG / volume_m3 / 1000.0
    radius_km = (3.0 * volumes_km3[body_index] / (4.0 * math.pi)) ** (1.0 / 3.0)
    collision_radii[body_index] = radius_km * 1000.0 / AU_METERS


body_colors = star_colors + planet_colors
body_reference_pixel_sizes = np.asarray(star_sizes + planet_sizes, dtype=np.float32)
REFERENCE_CAMERA_DISTANCE_AU = 4.5
REFERENCE_PROJECTION_SCALE = 1.0 / math.tan(math.radians(FOV_DEGREES) * 0.5)
body_visual_exaggeration = (
    body_reference_pixel_sizes
    * REFERENCE_CAMERA_DISTANCE_AU
    / (REFERENCE_PROJECTION_SCALE * HEIGHT * collision_radii)
)
body_visual_scales = np.ones(NUM_BODIES, dtype=np.float32)
body_is_star = np.zeros(NUM_BODIES, dtype=np.float32)
body_is_star[:NUM_STARS] = 1.0
body_is_gas = np.zeros(NUM_BODIES, dtype=np.float32)
body_is_gas[NUM_STARS:] = [planet_type == "gas" for planet_type in planet_types]

shape_rng = np.random.default_rng(777)
body_seeds = shape_rng.uniform(0.0, 100.0, NUM_BODIES).astype(np.float32)
body_oblateness = np.zeros(NUM_BODIES, dtype=np.float32)
body_roughness = np.zeros(NUM_BODIES, dtype=np.float32)

for planet_index, planet_type in enumerate(planet_types):
    body_index = NUM_STARS + planet_index
    if planet_type == "gas":
        # Faster spin -> flatter planet.
        period_hours = planet_rotation_period_hours[planet_index]
        body_oblateness[body_index] = float(np.clip(1.0 / period_hours, 0.03, 0.12))
    else:
        body_roughness[body_index] = shape_rng.uniform(0.03, 0.10)

initial_positions = positions.copy()
initial_velocities = velocities.copy()
initial_masses = masses.copy()
initial_volumes_km3 = volumes_km3.copy()
initial_body_visual_scales = body_visual_scales.copy()
initial_rotation_period_years = rotation_period_years.copy()
initial_rotation_phases = rotation_phases.copy()


# ============================================================
# GRAVITY
# ============================================================


def acceleration(pos):
    return physics.acceleration(pos, masses, collision_radii)


cached_acceleration = None


def invalidate_physics_cache():
    """Call after any edit to positions, masses or radii."""
    global cached_acceleration, diagnostics_rebaseline
    cached_acceleration = None
    diagnostics_rebaseline = True


# ============================================================
# INTEGRATION
# The step functions live in physics.py; physics_step applies the chosen one
# to the live arrays and keeps the outgoing acceleration for the next step.
# ============================================================


integrator_name = "Velocity Verlet (2nd order)"
TIMESTEP_OPTIONS = ["1e-06", "3e-06", "1e-05", "3e-05", "1e-04"]


def set_integrator(value):
    global integrator_name
    integrator_name = value
    invalidate_physics_cache()


def set_timestep(value):
    global DT
    DT = float(value)
    invalidate_physics_cache()


def physics_step():
    """Advance one DT; on a collision, undo the step, pause and return False."""
    global cached_acceleration

    previous_positions = positions.copy()
    previous_velocities = velocities.copy()

    a0 = cached_acceleration if cached_acceleration is not None else acceleration(positions)
    a_end = INTEGRATORS[integrator_name](positions, velocities, DT, a0, acceleration)

    collision = detect_collision(positions, previous_positions)
    if collision is not None:
        positions[:] = previous_positions
        velocities[:] = previous_velocities
        cached_acceleration = a0
        body_a, body_b = (body_names[index] for index in collision)
        set_paused(True)
        show_status(f"Collision: {body_a} and {body_b}. Paused before overlap.")
        return False

    cached_acceleration = a_end
    return True


# ============================================================
# CONSERVATION DIAGNOSTICS
# A symplectic integrator keeps the energy error bounded; linear and
# angular momentum should stay constant to round-off.
# ============================================================

DIAGNOSTICS_INTERVAL = 0.25  # wall-clock seconds between panel updates
DIAGNOSTICS_HISTORY = 600
diagnostics_rebaseline = True
diagnostics_baseline = None
last_diagnostics_update = 0.0
energy_error_times = []
energy_error_values = []
diagnostics = {"energy": 0.0, "energy_error": 0.0, "momentum": 0.0, "angular_error": 0.0}


def conserved_quantities():
    return physics.conserved_quantities(positions, velocities, masses)


def update_diagnostics(force=False):
    """Recompute conserved quantities for the panel and HUD."""
    global diagnostics_rebaseline, diagnostics_baseline, last_diagnostics_update

    now = time.perf_counter()
    if (
        not force
        and not diagnostics_rebaseline
        and now - last_diagnostics_update < DIAGNOSTICS_INTERVAL
    ):
        return
    last_diagnostics_update = now

    energy, momentum, angular_momentum = conserved_quantities()
    if diagnostics_rebaseline or diagnostics_baseline is None:
        diagnostics_baseline = (energy, momentum.copy(), angular_momentum.copy())
        diagnostics_rebaseline = False
        energy_error_times.clear()
        energy_error_values.clear()

    energy0, _, angular_momentum0 = diagnostics_baseline
    energy_error = abs((energy - energy0) / energy0) if energy0 != 0.0 else 0.0
    angular_error = float(
        np.linalg.norm(angular_momentum - angular_momentum0)
        / max(np.linalg.norm(angular_momentum0), 1e-300)
    )

    # While paused the time stands still; repeated points would only pile up.
    if not energy_error_times or simulation_years != energy_error_times[-1]:
        energy_error_times.append(simulation_years)
        energy_error_values.append(math.log10(max(energy_error, 1e-16)))
    if len(energy_error_times) > DIAGNOSTICS_HISTORY:
        del energy_error_times[0]
        del energy_error_values[0]

    diagnostics.update(
        energy=energy,
        energy_error=energy_error,
        momentum=float(np.linalg.norm(momentum)),
        angular_error=angular_error,
    )


def energy_verdict(energy_error):
    """Plain verdict and its colour for a relative energy error."""
    if energy_error < ENERGY_ERROR_GOOD:
        return "good", VERDICT_GOOD
    if energy_error < ENERGY_ERROR_POOR:
        return "acceptable", VERDICT_FAIR
    return "poor, reduce dt", MARK_RED


def detect_collision(pos, previous_pos):
    return physics.detect_collision(pos, previous_pos, collision_radii)


# ============================================================
# SCENARIOS
# Classic three-body initial conditions for the central trinary. Values from
# the literature use G = 1; in G = 4 pi^2 units the same positions and masses
# need velocities scaled by 2 pi (and times divided by 2 pi).
# The trinary's planets are moved onto circular orbits around the stars'
# centre of mass, far enough out to act as near-test particles.
# ============================================================

TRINARY_STARS = list(system_star_indices[0])
TRINARY_PLANETS = list(system_planet_indices[0])
TRINARY_BODIES = TRINARY_STARS + [NUM_STARS + p for p in TRINARY_PLANETS]
SCENARIO_BUILDERS = {
    "Figure-8 (periodic)": (figure_eight_stars, (4.0, 12.0)),
    "Lagrange triangle (unstable)": (lagrange_triangle_stars, (4.0, 12.0)),
    "Hierarchical triple (stable)": (hierarchical_triple_stars, (12.0, 22.0)),
    "Pythagorean (stress test)": (pythagorean_stars, (4.0, 12.0)),
}

SCENARIO_NOTES = {
    "Original (chaotic)": "Arbitrary start: chaotic, planets scatter quickly.",
    "Figure-8 (periodic)": "Equal masses on one figure-eight; repeats every 1.0068 yr.",
    "Lagrange triangle (unstable)": "Rigid rotating triangle; tiny perturbations break it up.",
    "Hierarchical triple (stable)": "Binary (P = 0.19 yr) + outer star (P = 6.45 yr).",
    "Pythagorean (stress test)": "Close encounters; fixed dt fails by ~3 yr. Watch |ΔE/E₀|.",
}


def build_scenario(name):
    """Full-system (positions, velocities, masses, trinary planet radii) for a scenario."""
    pos, vel, mass = initial_positions.copy(), initial_velocities.copy(), initial_masses.copy()
    planet_radii = planet_orbit_radii[TRINARY_PLANETS].copy()
    if name not in SCENARIO_BUILDERS:
        return pos, vel, mass, planet_radii

    builder, (r_in, r_out) = SCENARIO_BUILDERS[name]
    star_pos, star_vel, star_mass = builder()
    planet_radii = np.geomspace(r_in, r_out, len(TRINARY_PLANETS))
    planet_pos, planet_vel = circular_planet_orbits(planet_radii, float(star_mass.sum()))

    bodies = np.asarray(TRINARY_BODIES, dtype=np.intp)
    old_com_pos = np.average(pos[bodies], axis=0, weights=mass[bodies])
    old_com_vel = np.average(vel[bodies], axis=0, weights=mass[bodies])

    mass[TRINARY_STARS] = star_mass
    pos[bodies] = np.vstack([star_pos, planet_pos])
    vel[bodies] = np.vstack([star_vel, planet_vel])

    # Keep the trinary where it was in the galaxy, then zero total momentum again.
    pos[bodies] += old_com_pos - np.average(pos[bodies], axis=0, weights=mass[bodies])
    vel[bodies] += old_com_vel - np.average(vel[bodies], axis=0, weights=mass[bodies])
    vel -= np.sum(mass[:, None] * vel, axis=0) / np.sum(mass)
    return pos, vel, mass, planet_radii


SCENARIO_NAMES = ["Original (chaotic)", *SCENARIO_BUILDERS]
scenarios = {name: build_scenario(name) for name in SCENARIO_NAMES}
scenario_name = SCENARIO_NAMES[0]


def apply_scenario(name):
    """Load a scenario as the new initial state and restart from it."""
    global scenario_name
    scenario_name = name
    pos, vel, mass, planet_radii = scenarios[name]
    initial_positions[:] = pos
    initial_velocities[:] = vel
    initial_masses[:] = mass
    planet_orbit_radii[TRINARY_PLANETS] = planet_radii
    reset_simulation()


def limit_visual_overlap(centers, radii, floor_radii, gap=0.9):
    """Shrink displayed radii so no two spheres overlap, never below the physical radius."""
    delta = centers[:, None, :] - centers[None, :, :]
    dist = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(dist, np.inf)

    radius_sum = np.maximum(radii[:, None] + radii[None, :], 1e-30)
    pair_scale = np.minimum(1.0, gap * dist / radius_sum)
    body_scale = pair_scale.min(axis=1)

    return np.maximum(radii * body_scale, floor_radii)


# ============================================================
# BODY EDITING (control panel callbacks)
# ============================================================

# property: (minimum, label, unit); the widget tag is f"{property}_{body_index}".
BODY_VALUE_LIMITS = {
    "mass": (MIN_MASS_SOLAR, "Mass", "solar masses"),
    "volume": (MIN_VOLUME_KM3, "Volume", "km³"),
    "size": (MIN_VISUAL_SCALE, "Visual radius multiplier", ""),
    "rotation_period": (MIN_ROTATION_PERIOD_DAYS, "Rotation period", "days"),
}


def body_value(property_name, body_index):
    """Current value of an editable scalar property, in panel units."""
    if property_name == "mass":
        return float(masses[body_index])
    if property_name == "volume":
        return float(volumes_km3[body_index])
    if property_name == "size":
        return float(body_visual_scales[body_index])
    return float(rotation_period_years[body_index] * DAYS_PER_YEAR)


def set_body_value(property_name, body_index, component, value):
    """Apply one edited value from the panel; component is the axis for vectors."""
    if property_name in BODY_VALUE_LIMITS:
        minimum, label, unit = BODY_VALUE_LIMITS[property_name]
        if not (math.isfinite(value) and value >= minimum):
            show_status(f"{label} must be finite and at least {minimum:g} {unit}".rstrip() + ".")
            return
    elif not math.isfinite(value):
        show_status("Position and velocity must be finite.")
        return
    show_status("")

    if property_name == "position":
        positions[body_index, component] = value
        forget_history(body_index)
        invalidate_physics_cache()
    elif property_name == "velocity":
        velocities[body_index, component] = value
        invalidate_physics_cache()
    elif property_name in ("mass", "volume"):
        if property_name == "mass":
            masses[body_index] = value
        else:
            volumes_km3[body_index] = value
        update_body_physics(body_index)
        if property_name == "mass":
            reset_history()
        invalidate_physics_cache()
    elif property_name == "size":
        body_visual_scales[body_index] = value
    elif property_name == "rotation_period":
        # Keep the current spin angle continuous across the period change.
        old_period_years = rotation_period_years[body_index]
        new_period_years = value / DAYS_PER_YEAR
        current_angle = (
            rotation_phases[body_index] + 2.0 * math.pi * simulation_years / old_period_years
        )
        rotation_period_years[body_index] = new_period_years
        rotation_phases[body_index] = (
            current_angle - 2.0 * math.pi * simulation_years / new_period_years
        ) % (2.0 * math.pi)


def reset_simulation():
    global simulation_years, last_trail_update

    positions[:] = initial_positions
    velocities[:] = initial_velocities
    masses[:] = initial_masses
    volumes_km3[:] = initial_volumes_km3
    body_visual_scales[:] = initial_body_visual_scales
    rotation_period_years[:] = initial_rotation_period_years
    rotation_phases[:] = initial_rotation_phases
    update_body_physics()

    simulation_years = 0.0
    reset_history()
    invalidate_physics_cache()
    set_paused(False)
    show_status("")
    last_trail_update = 0.0  # refresh trails on the next frame


# ============================================================
# POSITION HISTORY (light delay and trails)
# Recent steps for all bodies, oldest first. When the buffer is full the
# oldest HISTORY_TRIM_BATCH entries are dropped in one shift.
# ============================================================

OBSERVER = np.array([0.0, 0.0, -100.0])
HISTORY_CAPACITY = TRAIL_LENGTH + HISTORY_TRIM_BATCH
history_times = np.zeros(HISTORY_CAPACITY)
history_positions = np.zeros((HISTORY_CAPACITY, NUM_BODIES, 3))
history_length = 0
simulation_years = 0.0


def record_history():
    global history_length

    if history_length == HISTORY_CAPACITY:
        keep = HISTORY_CAPACITY - HISTORY_TRIM_BATCH
        history_times[:keep] = history_times[HISTORY_TRIM_BATCH:]
        history_positions[:keep] = history_positions[HISTORY_TRIM_BATCH:]
        history_length = keep
    history_times[history_length] = simulation_years
    history_positions[history_length] = positions
    history_length += 1


def reset_history():
    global history_length

    history_times[0] = simulation_years
    history_positions[0] = positions
    history_length = 1


def forget_history(body_index):
    """Collapse one body's history onto its current position (after a teleport)."""
    history_positions[:history_length, body_index] = positions[body_index]


def light_delayed_times():
    """Per body, the time whose light reaches OBSERVER now."""
    return simulation_years - np.linalg.norm(positions - OBSERVER, axis=1) / C_AU_PER_YEAR


def apparent_positions():
    """Positions as seen from OBSERVER (retarded by light travel time), from the history."""
    if history_length < 2:
        return positions.copy()

    times = history_times[:history_length]
    target = light_delayed_times()
    high = np.clip(np.searchsorted(times, target, side="right"), 1, history_length - 1)
    low = high - 1
    span = times[high] - times[low]
    fraction = np.clip((target - times[low]) / np.where(span > 0.0, span, 1.0), 0.0, 1.0)

    bodies = np.arange(NUM_BODIES)
    start = history_positions[low, bodies]
    return start + (history_positions[high, bodies] - start) * fraction[:, None]


reset_history()

# ============================================================
# PROCEDURAL BACKGROUND STAR CHUNKS
# ============================================================

BACKGROUND_CHUNK_SIZE = 200.0
STARS_PER_CHUNK = 24000
BACKGROUND_CHUNK_OFFSETS = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]


def generate_star_chunk(chunk_x, chunk_y, chunk_z):
    chunk_coordinates = (chunk_x, chunk_y, chunk_z)
    seed = (chunk_x * 73856093 ^ chunk_y * 19349663 ^ chunk_z * 83492791) & 0xFFFFFFFF
    chunk_rng = np.random.default_rng(seed)

    origin = np.array(chunk_coordinates, dtype=np.float64) * BACKGROUND_CHUNK_SIZE

    # Most stars are scattered evenly; a quarter form loose local clusters.
    star_positions = origin + chunk_rng.random((STARS_PER_CHUNK, 3)) * BACKGROUND_CHUNK_SIZE

    cluster_count = STARS_PER_CHUNK // 4
    cluster_centers = origin + chunk_rng.random((16, 3)) * BACKGROUND_CHUNK_SIZE
    cluster_ids = chunk_rng.integers(0, len(cluster_centers), size=cluster_count)

    clustered_positions = cluster_centers[cluster_ids] + chunk_rng.normal(
        0.0,
        BACKGROUND_CHUNK_SIZE * 0.045,
        size=(cluster_count, 3),
    )
    clustered_positions = np.clip(
        clustered_positions,
        origin,
        origin + BACKGROUND_CHUNK_SIZE,
    )
    star_positions[:cluster_count] = clustered_positions

    spectral_classes = chunk_rng.choice(
        4,
        size=STARS_PER_CHUNK,
        p=[0.62, 0.25, 0.11, 0.02],
    )
    palette = np.array(
        [
            (0.72, 0.27, 0.12),  # red
            (1.00, 0.55, 0.28),  # orange
            (0.82, 0.88, 1.00),  # white
            (0.52, 0.68, 1.00),  # blue-white
        ],
        dtype=np.float32,
    )

    colors = palette[spectral_classes]
    brightness = np.clip(
        chunk_rng.lognormal(
            mean=-0.3,
            sigma=0.75,
            size=STARS_PER_CHUNK,
        ),
        0.12,
        1.5,
    ).astype(np.float32)
    colors = np.clip(
        colors * brightness[:, None],
        0.0,
        1.5,
    )

    class_sizes = np.array([0.8, 0.95, 1.15, 1.5], dtype=np.float32)
    sizes = np.clip(
        class_sizes[spectral_classes]
        * chunk_rng.lognormal(
            mean=0.0,
            sigma=0.35,
            size=STARS_PER_CHUNK,
        ),
        0.7,
        3.5,
    ).astype(np.float32)

    return np.column_stack([star_positions, colors, sizes]).astype(np.float32)


# ============================================================
# NEBULAE (fixed backdrop blobs, raymarched in NEBULA_FRAGMENT_SHADER)
# ============================================================

nebula_rng = np.random.default_rng(42)
nebula_directions = nebula_rng.normal(size=(NUM_NEBULAE, 3))
nebula_directions /= np.linalg.norm(nebula_directions, axis=1, keepdims=True)

nebula_distances = nebula_rng.uniform(12.0, 85.0, size=NUM_NEBULAE)
nebula_positions = nebula_directions * nebula_distances[:, None]
nebula_radii = nebula_rng.uniform(2.0, 5.0, size=NUM_NEBULAE)

nebula_palette = np.array(
    [
        (0.035, 0.012, 0.075),  # violet
        (0.008, 0.045, 0.055),  # teal
        (0.055, 0.014, 0.025),  # rose
        (0.050, 0.032, 0.008),  # amber
    ],
    dtype=np.float32,
)

nebula_colors = nebula_palette[nebula_rng.integers(0, len(nebula_palette), size=NUM_NEBULAE)]

nebula_strengths = nebula_rng.uniform(0.35, 0.8, size=NUM_NEBULAE).astype(np.float32)

nebula_centers_data = np.column_stack(
    [
        nebula_positions,
        nebula_radii,
    ]
).astype(np.float32)

nebula_colors_data = np.column_stack(
    [
        nebula_colors,
        nebula_strengths,
    ]
).astype(np.float32)

# ============================================================
# CAMERA MATRIX HELPERS
# ============================================================


def perspective(fov_degrees, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_degrees) / 2.0)
    return np.array(
        [
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
            [0, 0, -1, 0],
        ],
        dtype=np.float32,
    )


def look_at(eye, target, up):
    forward = target - eye
    forward /= np.linalg.norm(forward)

    side = np.cross(forward, up)
    side /= np.linalg.norm(side)

    up_vector = np.cross(side, forward)

    return np.array(
        [
            [side[0], side[1], side[2], -np.dot(side, eye)],
            [up_vector[0], up_vector[1], up_vector[2], -np.dot(up_vector, eye)],
            [-forward[0], -forward[1], -forward[2], np.dot(forward, eye)],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def gl_matrix(matrix):
    """Column-major float32 bytes for a mat4 uniform."""
    return matrix.T.astype("f4").tobytes()


# ============================================================
# OPENGL INITIALIZATION
# ============================================================

if not glfw.init():
    raise RuntimeError("Could not initialize GLFW.")

glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
glfw.window_hint(glfw.SAMPLES, 0)  # the scene is multisampled in its own HDR buffer
glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)

WINDOW_TITLE = "N-body Star Systems"
window = glfw.create_window(WIDTH, HEIGHT, WINDOW_TITLE, None, None)

if not window:
    glfw.terminate()
    raise RuntimeError("Could not create OpenGL window.")

glfw.make_context_current(window)
glfw.swap_interval(1)

ctx = moderngl.create_context()
ctx.enable(moderngl.PROGRAM_POINT_SIZE)
ctx.enable(moderngl.DEPTH_TEST)
ctx.enable(moderngl.BLEND)
ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

point_program = ctx.program(
    vertex_shader=POINT_VERTEX_SHADER, fragment_shader=POINT_FRAGMENT_SHADER
)
body_program = ctx.program(vertex_shader=BODY_VERTEX_SHADER, fragment_shader=BODY_FRAGMENT_SHADER)
line_program = ctx.program(vertex_shader=LINE_VERTEX_SHADER, fragment_shader=LINE_FRAGMENT_SHADER)
nebula_program = ctx.program(
    vertex_shader=FULLSCREEN_VERTEX_SHADER, fragment_shader=NEBULA_FRAGMENT_SHADER
)
label_program = ctx.program(
    vertex_shader=LABEL_VERTEX_SHADER, fragment_shader=LABEL_FRAGMENT_SHADER
)

nebula_program["nebula_centers"].write(nebula_centers_data.tobytes())
nebula_program["nebula_colors"].write(nebula_colors_data.tobytes())
nebula_vao = ctx.vertex_array(nebula_program, [])
label_program["label_texture"].value = 0
label_vao = ctx.vertex_array(label_program, [])

body_color_array = np.asarray(body_colors, dtype=np.float32)
star_light_data = np.zeros((MAX_STAR_LIGHTS, 4), dtype=np.float32)
star_light_color_data = np.zeros((MAX_STAR_LIGHTS, 4), dtype=np.float32)
star_radius_data = np.zeros(MAX_STAR_LIGHTS, dtype=np.float32)
linear_body_colors = np.where(
    body_color_array <= 0.04045,
    body_color_array / 12.92,
    ((body_color_array + 0.055) / 1.055) ** 2.4,
)
# Mean linear reflectance of each planet's palette colour; stars reflect nothing.
body_albedos = linear_body_colors.mean(axis=1)
body_albedos[:NUM_STARS] = 0.0
LIGHT_TABLE_UNIT = 1
light_table_texture = ctx.texture((LIGHT_TABLE_WIDTH, NUM_BODIES), 4, dtype="f4")
light_table_texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
body_program["light_table"].value = LIGHT_TABLE_UNIT

# ============================================================
# SYSTEM LABELS (PIL-rendered textures drawn as screen-space quads)
# ============================================================


def palette_bytes(color, alpha=1.0):
    return tuple(round(channel * 255) for channel in (*color[:3], color[3] * alpha))


def make_label_texture(text, font):
    """A manila sleeve tag with the system name in dark caps."""
    bounds = font.getbbox(text)
    pad_x, pad_y = round(9 * label_scale), round(6 * label_scale)
    image_width = bounds[2] - bounds[0] + pad_x * 2
    image_height = bounds[3] - bounds[1] + pad_y * 2

    image = Image.new("RGBA", (image_width, image_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (0, 0, image_width - 1, image_height - 1),
        fill=palette_bytes(MANILA, 0.92),
        outline=palette_bytes(GLASS, 0.5),
    )
    draw.text((pad_x - bounds[0], pad_y - bounds[1]), text, font=font, fill=palette_bytes(GLASS))

    texture = ctx.texture(image.size, 4, image.tobytes(), alignment=1)
    texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
    return texture, image.size


# Tags are rasterised in framebuffer pixels, so scale them by the display's content scale.
label_scale = max(glfw.get_window_content_scale(window)[0], 1.0)
label_font = ImageFont.truetype(str(FONT_DIR / "Chivo-SemiBold.ttf"), round(13 * label_scale))
system_label_textures = [make_label_texture(name.upper(), label_font) for name in system_names]


def draw_system_labels(projection, view, width, height):
    """Draw each system's name above its projected centre of mass, lifting any overlaps."""
    ctx.disable(moderngl.DEPTH_TEST)
    view_projection = projection @ view
    lift = 12.0 * label_scale
    gap = 4.0 * label_scale

    placed = []  # (centre x, centre y, width, height, texture) in framebuffer pixels
    for star_indices, (texture, (label_width, label_height)) in zip(
        system_star_indices, system_label_textures, strict=True
    ):
        indices = np.asarray(star_indices, dtype=np.intp)
        center = np.average(positions[indices], axis=0, weights=masses[indices])
        clip = view_projection @ np.append(center, 1.0)
        if clip[3] <= 0.0:
            continue

        ndc = clip[:3] / clip[3]
        if abs(ndc[0]) > 1.0 or abs(ndc[1]) > 1.0 or not -1.0 <= ndc[2] <= 1.0:
            continue
        x = (ndc[0] + 1.0) * 0.5 * width
        y = (ndc[1] + 1.0) * 0.5 * height + label_height * 0.5 + lift
        moved = True
        while moved:
            moved = False
            for px, py, pw, ph, _ in placed:
                if abs(x - px) * 2 < label_width + pw and abs(y - py) * 2 < label_height + ph:
                    y = py + (ph + label_height) * 0.5 + gap
                    moved = True
        placed.append((x, y, label_width, label_height, texture))

    for x, y, label_width, label_height, texture in placed:
        label_program["center_ndc"].value = (x * 2.0 / width - 1.0, y * 2.0 / height - 1.0)
        label_program["size_ndc"].value = (label_width * 2.0 / width, label_height * 2.0 / height)
        texture.use(location=0)
        label_vao.render(mode=moderngl.TRIANGLE_STRIP, vertices=4)

    ctx.enable(moderngl.DEPTH_TEST)


print("OpenGL renderer:", ctx.info.get("GL_RENDERER", "Unknown"))
print(f"Bodies: {NUM_STARS} stars, {NUM_PLANETS} planets in {len(system_names)} systems")
print("Drag mouse to rotate; scroll to zoom; Esc twice to exit.")

# ============================================================
# BACKGROUND STAR BUFFERS
# The 3x3x3 chunks around the camera; one missing chunk is generated per frame.
# ============================================================

background_chunks = {}
pending_background_chunks = []
loaded_background_chunk = None


def load_background_chunks(center_chunk):
    global loaded_background_chunk, pending_background_chunks

    if center_chunk != loaded_background_chunk:
        wanted = {
            tuple(c + o for c, o in zip(center_chunk, offset, strict=True))
            for offset in BACKGROUND_CHUNK_OFFSETS
        }

        for chunk_key in list(background_chunks):
            if chunk_key not in wanted:
                buffer, vao = background_chunks.pop(chunk_key)
                vao.release()
                buffer.release()

        pending_background_chunks = sorted(
            (chunk_key for chunk_key in wanted if chunk_key not in background_chunks),
            key=lambda key: sum((k - c) ** 2 for k, c in zip(key, center_chunk, strict=True)),
        )
        loaded_background_chunk = center_chunk

    if pending_background_chunks:
        chunk_key = pending_background_chunks.pop(0)
        buffer = ctx.buffer(generate_star_chunk(*chunk_key).tobytes())
        vao = ctx.vertex_array(
            point_program,
            [(buffer, "3f 3f 1f", "in_position", "in_color", "in_size")],
        )
        background_chunks[chunk_key] = (buffer, vao)


def chunk_is_visible(chunk_key, forward, right, camera_up, aspect, far_plane):
    """Conservative frustum test for one background chunk."""
    chunk_center = (np.asarray(chunk_key, dtype=np.float64) + 0.5) * BACKGROUND_CHUNK_SIZE
    relative = chunk_center - camera_position

    depth = float(np.dot(relative, forward))
    half_size = BACKGROUND_CHUNK_SIZE * 0.5
    depth_extent = half_size * np.abs(forward).sum()
    horizontal_extent = half_size * np.abs(right).sum()
    vertical_extent = half_size * np.abs(camera_up).sum()

    if depth + depth_extent < 0.1 or depth - depth_extent > far_plane:
        return False

    farthest_depth = max(depth + depth_extent, 0.0)
    half_height = farthest_depth * math.tan(math.radians(FOV_DEGREES) * 0.5)
    half_width = half_height * aspect

    horizontal = abs(float(np.dot(relative, right)))
    vertical = abs(float(np.dot(relative, camera_up)))

    return (
        horizontal <= half_width + horizontal_extent and vertical <= half_height + vertical_extent
    )


# ============================================================
# BODY MESH (one unit sphere, instanced per body)
# ============================================================


def create_sphere_mesh(latitude_segments=128, longitude_segments=256):
    lat = np.linspace(0.0, math.pi, latitude_segments + 1)
    lon = np.linspace(0.0, 2.0 * math.pi, longitude_segments + 1)
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    vertices = (
        np.stack(
            [
                np.sin(lat_grid) * np.cos(lon_grid),
                np.cos(lat_grid),
                np.sin(lat_grid) * np.sin(lon_grid),
            ],
            axis=-1,
        )
        .reshape(-1, 3)
        .astype(np.float32)
    )

    row = longitude_segments + 1
    i = np.arange(latitude_segments)[:, None]
    j = np.arange(longitude_segments)[None, :]
    top_left = i * row + j
    bottom_left = (i + 1) * row + j
    top_right = top_left + 1
    bottom_right = bottom_left + 1
    indices = (
        np.stack(
            [top_left, bottom_left, top_right, top_right, bottom_left, bottom_right],
            axis=-1,
        )
        .reshape(-1)
        .astype(np.uint32)
    )
    return vertices, indices


BODY_INSTANCE_FLOATS = 16
sphere_vertices, sphere_indices = create_sphere_mesh()
sphere_buffer = ctx.buffer(sphere_vertices.tobytes())
sphere_index_buffer = ctx.buffer(sphere_indices.tobytes())
body_buffer = ctx.buffer(reserve=NUM_BODIES * BODY_INSTANCE_FLOATS * 4)
body_vao = ctx.vertex_array(
    body_program,
    [
        (sphere_buffer, "3f", "in_unit_position"),
        (
            body_buffer,
            "3f 3f 1f 1f 3f 1f 1f 1f 1f 1f /i",
            "in_center",
            "in_color",
            "in_radius",
            "in_is_star",
            "in_rotation_axis",
            "in_rotation_angle",
            "in_is_gas",
            "in_seed",
            "in_oblateness",
            "in_roughness",
        ),
    ],
    index_buffer=sphere_index_buffer,
    index_element_size=4,
)

# ============================================================
# LIGHTING AND POST-PROCESSING
# The scene renders into a multisampled float buffer in linear radiance; the
# tonemap pass turns it into display colour. Labels and the UI draw afterwards.
# ============================================================


def fullscreen_program(fragment_shader, **samplers):
    program = ctx.program(vertex_shader=FULLSCREEN_VERTEX_SHADER, fragment_shader=fragment_shader)
    for name, unit in samplers.items():
        program[name].value = unit
    return program, ctx.vertex_array(program, [])


tonemap_program, tonemap_vao = fullscreen_program(
    TONEMAP_FRAGMENT_SHADER, hdr=0, bloom=2, exposure=3
)
bloom_down_program, bloom_down_vao = fullscreen_program(BLOOM_DOWN_FRAGMENT_SHADER, source=0)
bloom_up_program, bloom_up_vao = fullscreen_program(BLOOM_UP_FRAGMENT_SHADER, source=0)
meter_program, meter_vao = fullscreen_program(METER_FRAGMENT_SHADER, hdr=0)
exposure_program, exposure_vao = fullscreen_program(EXPOSURE_FRAGMENT_SHADER, meter=0, previous=1)

meter_texture = ctx.texture((METER_SIZE, METER_SIZE), 4, dtype="f2")
meter_texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
meter_fbo = ctx.framebuffer(color_attachments=[meter_texture])
exposure_program["meter_level"].value = math.log2(METER_SIZE)
exposure_program["reference"].value = REFERENCE_EXPOSURE
exposure_program["metered_range"].value = EXPOSURE_RANGE
_meter_axis = (np.arange(METER_SIZE) + 0.5) / METER_SIZE - 0.5
exposure_program["centre_weight"].value = float(
    np.mean(np.exp(-(_meter_axis**2) / (2 * METER_CENTRE_SIGMA**2))) ** 2
)

# The exposure lives in a 1x1 texture that the GPU updates each frame (ping-pong),
# so the CPU never waits for the metered value. Tonemap and trails read it.
EXPOSURE_TEXTURE_UNIT = 3
exposure_targets = []
for _ in range(2):
    _texture = ctx.texture((1, 1), 1, np.float32([REFERENCE_EXPOSURE]).tobytes(), dtype="f4")
    _texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
    exposure_targets.append((_texture, ctx.framebuffer(color_attachments=[_texture])))
render_size = None
render_targets = []
bloom_levels = []  # (texture, framebuffer), half resolution first


def release_render_targets():
    for gl_object in render_targets:
        gl_object.release()
    render_targets.clear()
    bloom_levels.clear()


def float_target(width, height):
    texture = ctx.texture((width, height), 4, dtype="f2")
    texture.repeat_x = texture.repeat_y = False
    framebuffer = ctx.framebuffer(color_attachments=[texture])
    render_targets.extend([framebuffer, texture])
    return texture, framebuffer


def ensure_render_targets(width, height):
    """(Re)create the HDR and bloom targets when the scene size changes."""
    global render_size, hdr_fbo, resolved_texture, resolved_fbo

    if render_size == (width, height):
        return
    release_render_targets()
    render_size = (width, height)
    samples = min(HDR_SAMPLES, ctx.max_samples)
    hdr_color = ctx.renderbuffer((width, height), 4, samples=samples, dtype="f2")
    hdr_depth = ctx.depth_renderbuffer((width, height), samples=samples)
    hdr_fbo = ctx.framebuffer(color_attachments=[hdr_color], depth_attachment=hdr_depth)
    render_targets.extend([hdr_fbo, hdr_color, hdr_depth])
    resolved_texture, resolved_fbo = float_target(width, height)
    for level in range(1, BLOOM_LEVELS + 1):
        bloom_levels.append(float_target(max(width >> level, 1), max(height >> level, 1)))


def run_fullscreen(vao, framebuffer):
    framebuffer.use()
    vao.render(mode=moderngl.TRIANGLES, vertices=3)


def run_bloom():
    """Blur the scene through a mip chain and sum it back up; returns the half-size result."""
    source = resolved_texture
    for texture, framebuffer in bloom_levels:
        source.use(0)
        bloom_down_program["texel"].value = (1.0 / source.width, 1.0 / source.height)
        run_fullscreen(bloom_down_vao, framebuffer)
        source = texture

    ctx.enable(moderngl.BLEND)
    ctx.blend_func = moderngl.ONE, moderngl.ONE
    for (coarse, _), (_, finer_fbo) in zip(bloom_levels[:0:-1], bloom_levels[-2::-1], strict=True):
        coarse.use(0)
        bloom_up_program["texel"].value = (1.0 / coarse.width, 1.0 / coarse.height)
        run_fullscreen(bloom_up_vao, finer_fbo)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    ctx.disable(moderngl.BLEND)
    return bloom_levels[0][0]


def meter_exposure(delta_time):
    """Ease the exposure toward middle grey over the scene's geometric mean luminance."""
    if auto_exposure:
        resolved_texture.use(0)
        run_fullscreen(meter_vao, meter_fbo)
        meter_texture.build_mipmaps()
    meter_texture.use(0)
    exposure_targets[0][0].use(1)
    exposure_program["metered"].value = int(auto_exposure)
    exposure_program["compensation"].value = 2.0**exposure_ev
    blend = 1.0 - math.exp(-delta_time / EXPOSURE_ADAPT_SECONDS) if auto_exposure else 1.0
    exposure_program["blend"].value = blend
    run_fullscreen(exposure_vao, exposure_targets[1][1])
    exposure_targets.reverse()


def post_process(width, height, delta_time):
    """Resolve the HDR frame, meter it, add bloom and tonemap it onto the screen."""
    ctx.copy_framebuffer(resolved_fbo, hdr_fbo)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
    meter_exposure(delta_time)
    bloom_texture = run_bloom() if show_bloom else resolved_texture

    ctx.screen.use()
    ctx.viewport = (0, 0, width, height)
    resolved_texture.use(0)
    bloom_texture.use(2)
    exposure_targets[0][0].use(EXPOSURE_TEXTURE_UNIT)
    tonemap_program["bloom_strength"].value = BLOOM_STRENGTH if show_bloom else 0.0
    tonemap_vao.render(mode=moderngl.TRIANGLES, vertices=3)
    ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)


# ============================================================
# ATMOSPHERES
# A shell around each planet with air, drawn after the opaque bodies: it adds the
# scattered light and dims what lies behind by the transmittance.
# ============================================================


def fraction(values):
    return values - np.floor(values)


def has_atmosphere(seeds, is_gas):
    """Gas giants always; rocky worlds by the same seed rules as their ocean colouring."""
    seeds = seeds.astype(np.float32)
    ocean_world = fraction(seeds * np.float32(3.7)) > 0.65
    return (is_gas > 0.5) | ocean_world | (fraction(seeds * np.float32(9.1)) > 0.45)


atmosphere_bodies = (
    np.flatnonzero(has_atmosphere(body_seeds[NUM_STARS:], body_is_gas[NUM_STARS:])) + NUM_STARS
)
atmosphere_data = np.hstack(
    [
        atmosphere_bodies[:, None],
        body_is_gas[atmosphere_bodies, None],
        np.where(
            body_is_gas[atmosphere_bodies, None] > 0.5, linear_body_colors[atmosphere_bodies], 1.0
        ),
    ]
).astype(np.float32)

atmosphere_program = ctx.program(
    vertex_shader=ATMOSPHERE_VERTEX_SHADER, fragment_shader=ATMOSPHERE_FRAGMENT_SHADER
)
atmosphere_program["light_table"].value = LIGHT_TABLE_UNIT
shell_vertices, shell_indices = create_sphere_mesh(48, 96)
shell_buffer = ctx.buffer(shell_vertices.tobytes())
shell_index_buffer = ctx.buffer(shell_indices.tobytes())
atmosphere_buffer = ctx.buffer(atmosphere_data.tobytes())
atmosphere_vao = ctx.vertex_array(
    atmosphere_program,
    [
        (shell_buffer, "3f", "in_unit_position"),
        (atmosphere_buffer, "1f 1f 3f /i", "in_body", "in_is_gas", "in_haze"),
    ],
    index_buffer=shell_index_buffer,
    index_element_size=4,
)


def draw_atmospheres():
    for name in ("view", "projection", "camera_position", "star_lights", "star_light_colors"):
        atmosphere_program[name].write(body_program[name].read())
    atmosphere_program["star_radii"].write(star_radius_data.tobytes())
    atmosphere_program["use_shadows"].value = int(show_shadows)

    ctx.enable(moderngl.CULL_FACE)
    ctx.depth_mask = False
    ctx.blend_func = moderngl.ONE, moderngl.SRC_ALPHA, moderngl.ZERO, moderngl.ONE
    atmosphere_vao.render(mode=moderngl.TRIANGLES, instances=len(atmosphere_bodies))
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ZERO, moderngl.ONE
    ctx.depth_mask = True
    ctx.disable(moderngl.CULL_FACE)


# ============================================================
# TRAJECTORY RENDERING
# ============================================================

trail_vaos = [None] * NUM_BODIES
trail_buffers = [None] * NUM_BODIES
trail_vertex_counts = np.zeros(NUM_BODIES, dtype=np.int32)
MAX_TRAIL_VERTICES = 2 * HISTORY_CAPACITY + 1
last_trail_update = 0.0


def visible_body_count():
    """Stars come first, so hiding planets means drawing only the first NUM_STARS bodies."""
    return NUM_BODIES if show_planets else NUM_STARS


def smooth_trail_points(points, samples_per_segment=2):
    """Catmull-Rom resampling of a polyline."""
    if len(points) < 3:
        return points

    p0 = np.vstack([points[0], points[:-2]])
    p1 = points[:-1]
    p2 = points[1:]
    p3 = np.vstack([points[2:], points[-1]])
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False, dtype=np.float32)[None, :, None]

    segments = 0.5 * (
        2.0 * p1[:, None, :]
        + (-p0 + p2)[:, None, :] * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[:, None, :] * t**2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[:, None, :] * t**3
    )
    return np.vstack([segments.reshape(-1, 3), points[-1]])


def trim_trail_at_body(points, center, body_radius):
    """Cut the trail where it enters the body's sphere, so it never pokes through."""
    trail_gap = body_radius * 1.03
    distances = np.linalg.norm(points - center, axis=1)
    outside_indices = np.flatnonzero(distances >= trail_gap)
    if len(outside_indices) == 0:
        return np.empty((0, 3), dtype=np.float32)

    last_outside = int(outside_indices[-1])
    if last_outside == len(points) - 1:
        return points

    segment_start = points[last_outside]
    segment = points[last_outside + 1] - segment_start
    relative_start = segment_start - center
    quadratic_a = float(np.dot(segment, segment))
    if quadratic_a < 1e-20:
        return points[: last_outside + 1]

    quadratic_b = 2.0 * float(np.dot(relative_start, segment))
    quadratic_c = float(np.dot(relative_start, relative_start)) - trail_gap**2
    discriminant = max(quadratic_b**2 - 4.0 * quadratic_a * quadratic_c, 0.0)
    intersection_fraction = (-quadratic_b - math.sqrt(discriminant)) / (2.0 * quadratic_a)
    intersection_fraction = float(np.clip(intersection_fraction, 0.0, 1.0))
    intersection = segment_start + intersection_fraction * segment
    intersection = center + (intersection - center) * 1.01

    return np.vstack([points[: last_outside + 1], intersection.astype(np.float32)])


def update_trails(displayed_positions, displayed_radii):
    """Rebuild trail vertex buffers from the light-delayed part of the history."""
    cuts = np.searchsorted(history_times[:history_length], light_delayed_times(), side="right")

    for i in range(visible_body_count()):
        trail_vertex_counts[i] = 0
        if history_length < 2 or cuts[i] < 1:
            continue

        points = np.vstack([history_positions[: cuts[i], i], displayed_positions[i]])
        points = smooth_trail_points(points.astype(np.float32))
        points = trim_trail_at_body(points, displayed_positions[i], float(displayed_radii[i]))
        if len(points) < 2:
            continue

        data = np.empty((len(points), 6), dtype=np.float32)
        data[:, :3] = points
        data[:, 3:] = body_color_array[i]

        if trail_buffers[i] is None:
            trail_buffers[i] = ctx.buffer(reserve=MAX_TRAIL_VERTICES * 6 * 4, dynamic=True)
            trail_vaos[i] = ctx.vertex_array(
                line_program,
                [(trail_buffers[i], "3f 3f", "in_position", "in_color")],
            )

        trail_buffers[i].write(data.tobytes())
        trail_vertex_counts[i] = len(points)


# ============================================================
# FREE-FLY CAMERA CONTROLS
# ============================================================

camera_position = np.array([0.0, 0.0, 4.5], dtype=np.float64)
camera_yaw = -math.pi / 2
camera_pitch = 0.0
# Displayed bodies from the last frame; the camera must stay outside them.
camera_body_positions = positions.copy()
camera_body_radii = collision_radii.copy()

mouse_down = False  # left button pressed in the scene, not over the panel
last_mouse_x = 0.0
last_mouse_y = 0.0
press_x = 0.0
press_y = 0.0
last_escape_press = -math.inf

# Follow camera: orbit a body ("body") or a system's centre of mass ("system").
follow_mode = None
follow_index = 0
follow_distance = 1.0
system_body_indices = [
    np.array([*stars, *(NUM_STARS + planet for planet in planets)], dtype=np.intp)
    for stars, planets in zip(system_star_indices, system_planet_indices, strict=True)
]
body_system = np.empty(NUM_BODIES, dtype=np.intp)
for system_index, members in enumerate(system_body_indices):
    body_system[members] = system_index


def get_camera_forward():
    return np.array(
        [
            math.cos(camera_yaw) * math.cos(camera_pitch),
            math.sin(camera_pitch),
            math.sin(camera_yaw) * math.cos(camera_pitch),
        ],
        dtype=np.float64,
    )


def camera_basis():
    """Forward, right and up unit vectors of the camera."""
    forward = get_camera_forward()
    right = np.cross(forward, WORLD_UP)
    right /= np.linalg.norm(right)
    return forward, right, np.cross(right, forward)


def key_held(key):
    return glfw.get_key(window, key) == glfw.PRESS


def ui_wants_mouse():
    return imgui.get_io().want_capture_mouse


def ui_wants_keyboard():
    return imgui.get_io().want_capture_keyboard


def mouse_button_callback(window, button, action, mods):
    """Drag in the scene to look; a short click selects the body under the cursor."""
    global mouse_down, last_mouse_x, last_mouse_y, press_x, press_y

    if button != glfw.MOUSE_BUTTON_LEFT:
        return
    x, y = glfw.get_cursor_pos(window)
    if action == glfw.PRESS:
        mouse_down = not ui_wants_mouse()
        press_x, press_y = x, y
    elif mouse_down:
        mouse_down = False
        if math.hypot(x - press_x, y - press_y) < CLICK_PIXELS:
            select_body(pick_body(x, y))
    last_mouse_x, last_mouse_y = x, y


def sync_mouse_down(window):
    global mouse_down, last_mouse_x, last_mouse_y

    pressed = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
    mouse_down = pressed and not ui_wants_mouse()
    last_mouse_x, last_mouse_y = glfw.get_cursor_pos(window)


def window_focus_callback(window, focused):
    global mouse_down

    if focused:
        sync_mouse_down(window)
    else:
        mouse_down = False


def cursor_enter_callback(window, entered):
    if entered:
        sync_mouse_down(window)


def key_callback(window, key, scancode, action, mods):
    global last_escape_press

    global capture_requested

    if action != glfw.PRESS:
        return
    if key == glfw.KEY_ESCAPE:
        now = glfw.get_time()
        if now - last_escape_press < ESC_CONFIRM_SECONDS:
            glfw.set_window_should_close(window, True)
        else:
            last_escape_press = now
    elif ui_wants_keyboard():
        return
    elif key == glfw.KEY_P:
        toggle_pause()
    elif key == glfw.KEY_H:
        cycle_ui_mode()
    elif key == glfw.KEY_F:
        toggle_follow_selected()
    elif key == glfw.KEY_F12:
        capture_requested = True


def cursor_position_callback(window, x, y):
    global camera_yaw, camera_pitch, last_mouse_x, last_mouse_y

    if mouse_down:
        camera_yaw += (x - last_mouse_x) * MOUSE_SENSITIVITY
        camera_pitch -= (y - last_mouse_y) * MOUSE_SENSITIVITY
        camera_pitch = float(np.clip(camera_pitch, -1.5, 1.5))

    last_mouse_x = x
    last_mouse_y = y


def scroll_callback(window, x_offset, y_offset):
    global follow_distance

    if ui_wants_mouse():
        return
    if follow_mode is None:
        move_camera_by(get_camera_forward() * y_offset * 0.5)
    else:
        follow_distance = max(follow_distance * 0.85**y_offset, follow_minimum_distance())


def pick_body(x, y):
    """Nearest visible body under the cursor (window coordinates), or None."""
    scene_width, height = ui_layout()
    if x >= scene_width:
        return None

    tan_half = math.tan(math.radians(FOV_DEGREES) / 2.0)
    forward, right, up = camera_basis()
    ndc_x = 2.0 * x / scene_width - 1.0
    ndc_y = 1.0 - 2.0 * y / height
    ray = forward + (right * ndc_x * scene_width / height + up * ndc_y) * tan_half
    ray /= np.linalg.norm(ray)

    count = visible_body_count()
    offsets = camera_body_positions[:count] - camera_position
    along = offsets @ ray
    miss = np.linalg.norm(offsets - along[:, None] * ray, axis=1)
    reach = np.maximum(camera_body_radii[:count], along * tan_half * 2.0 * PICK_PIXELS / height)
    hits = np.flatnonzero((along > 0.0) & (miss <= reach))
    if hits.size == 0:
        return None
    return int(hits[np.argmin(along[hits])])


def follow_target():
    if follow_mode == "body":
        return camera_body_positions[follow_index]
    members = system_body_indices[follow_index]
    return np.average(camera_body_positions[members], axis=0, weights=masses[members])


def follow_minimum_distance():
    if follow_mode == "body":
        return camera_clearance(float(camera_body_radii[follow_index])) * 1.5
    return 0.05


def start_following(mode, index):
    """Orbit a body or a system's centre of mass, looking at it from the current side."""
    global follow_mode, follow_index, follow_distance, camera_yaw, camera_pitch

    follow_mode, follow_index = mode, index
    offset = follow_target() - camera_position
    distance = float(np.linalg.norm(offset))
    if mode == "body":
        distance = min(distance, float(camera_body_radii[index]) * 15.0)
    follow_distance = max(distance, follow_minimum_distance())
    if distance > 1e-9:
        direction = offset / np.linalg.norm(offset)
        camera_yaw = math.atan2(direction[2], direction[0])
        camera_pitch = float(np.clip(math.asin(float(direction[1])), -1.5, 1.5))


def stop_following():
    global follow_mode
    follow_mode = None


def toggle_follow_selected():
    if follow_mode == "body" and follow_index == selected_body:
        stop_following()
    elif selected_body is not None:
        start_following("body", selected_body)


def update_follow_camera():
    global camera_position

    if follow_mode is None:
        return
    if follow_mode == "body" and follow_index >= visible_body_count():
        stop_following()
        return
    camera_position = follow_target() - get_camera_forward() * follow_distance


def travel_to_system(system_index):
    """Jump the camera to a viewpoint above and in front of a system."""
    global camera_position, camera_yaw, camera_pitch

    stop_following()
    star_indices = np.asarray(system_star_indices[system_index], dtype=np.intp)
    center = np.average(positions[star_indices], axis=0, weights=masses[star_indices])

    largest_orbit = float(np.max(planet_orbit_radii[system_planet_indices[system_index]]))
    viewing_distance = max(12.0, largest_orbit * 5.0)
    camera_position = center + np.array([0.0, viewing_distance * 0.25, viewing_distance])

    direction = center - camera_position
    direction /= np.linalg.norm(direction)
    camera_yaw = math.atan2(direction[2], direction[0])
    camera_pitch = math.asin(float(direction[1]))


def update_camera(delta_time):
    forward, right, _ = camera_basis()
    movement = (
        forward * (key_held(glfw.KEY_W) - key_held(glfw.KEY_S))
        + right * (key_held(glfw.KEY_D) - key_held(glfw.KEY_A))
        + WORLD_UP * (key_held(glfw.KEY_SPACE) - key_held(glfw.KEY_LEFT_CONTROL))
    )
    length = float(np.linalg.norm(movement))
    if length == 0.0 or ui_wants_keyboard():
        constrain_camera_to_bodies(camera_body_positions, camera_body_radii)
        return
    stop_following()

    boosted = key_held(glfw.KEY_LEFT_SHIFT) or key_held(glfw.KEY_RIGHT_SHIFT)
    speed = CAMERA_SPEED * (CAMERA_BOOST if boosted else 1.0)
    move_camera_by(movement / length * speed * delta_time)


def move_camera_by(displacement):
    """Move the camera, stopping just short of the first body in the way."""
    global camera_position

    constrain_camera_to_bodies(camera_body_positions, camera_body_radii)
    start = camera_position.copy()
    camera_position = resolve_camera_motion(
        start, start + displacement, camera_body_positions, camera_body_radii
    )


def camera_clearance(radius):
    return radius + max(radius * 0.05, 1e-3)


def constrain_camera_to_bodies(centers, radii):
    """Push the camera out of any visible body it ended up inside."""
    global camera_position

    count = visible_body_count()
    for center, radius in zip(centers[:count], radii[:count], strict=True):
        offset = camera_position - center
        distance = float(np.linalg.norm(offset))
        minimum_distance = camera_clearance(radius)
        if distance >= minimum_distance:
            continue

        if distance < 1e-12:
            offset = -get_camera_forward()
        else:
            offset /= distance
        camera_position = center + offset * minimum_distance


def resolve_camera_motion(start, end, centers, radii):
    """Clip the segment start->end at the first visible body sphere it hits."""
    displacement = end - start
    displacement_squared = float(np.dot(displacement, displacement))
    if displacement_squared < 1e-20:
        return end

    earliest_intersection = 1.0
    displacement_length = math.sqrt(displacement_squared)
    count = visible_body_count()
    for center, radius in zip(centers[:count], radii[:count], strict=True):
        safe_radius = camera_clearance(radius)
        relative_start = start - center
        quadratic_c = float(np.dot(relative_start, relative_start)) - safe_radius**2
        quadratic_b = 2.0 * float(np.dot(relative_start, displacement))
        if quadratic_c <= 1e-10:
            if quadratic_b < 0.0:
                earliest_intersection = 0.0
            continue

        discriminant = quadratic_b**2 - 4.0 * displacement_squared * quadratic_c
        if discriminant < 0.0:
            continue

        intersection = (-quadratic_b - math.sqrt(discriminant)) / (2.0 * displacement_squared)
        if 0.0 <= intersection < earliest_intersection:
            earliest_intersection = intersection

    if earliest_intersection < 1.0:
        safe_fraction = max(0.0, earliest_intersection - 1e-3 / displacement_length)
        return start + displacement * safe_fraction
    return end


glfw.set_mouse_button_callback(window, mouse_button_callback)
glfw.set_cursor_pos_callback(window, cursor_position_callback)
glfw.set_scroll_callback(window, scroll_callback)
glfw.set_window_focus_callback(window, window_focus_callback)
glfw.set_cursor_enter_callback(window, cursor_enter_callback)
glfw.set_key_callback(window, key_callback)


# ============================================================
# INTERFACE
# Dear ImGui drawn into the simulation window: a glass panel docked to the
# right and a HUD slip over the scene. The UI is built each frame on the main
# thread before the physics steps, so edits never race the integrator.
# ============================================================

UI_MODES = ("panel", "hud", "none")  # H cycles: panel and HUD, HUD only, scene only
ui_mode = "panel"
ui_scale = 1.0  # extra scale on platforms whose window coordinates are pixels
ui_fonts = {}
status_message = ""
selected_body = None
listed_system = 0
open_tab = None  # tab to bring forward on the next frame
capture_requested = False
FOLLOW_OPTIONS = ["Free flight", "Selected body", *(f"Centre of {n}" for n in system_names)]
KEY_HELP = (
    ("Drag", "look, or orbit when following"),
    ("W A S D", "fly forward, left, back, right"),
    ("Space, Ctrl", "fly up, down"),
    ("Shift", "fly ten times faster"),
    ("Scroll", "zoom"),
    ("Click", "select a body"),
    ("F", "follow the selected body"),
    ("P", "pause or resume"),
    ("H", "panel, HUD only, scene only"),
    ("F12", "save a still to captures/"),
    ("Esc twice", "quit"),
)


def set_paused(value):
    global paused
    paused = value


def toggle_pause():
    set_paused(not paused)


def show_status(message):
    global status_message
    if message:
        print(message)
    status_message = message


def set_time_scale(value):
    global time_scale
    time_scale = value


def cycle_ui_mode():
    global ui_mode
    ui_mode = UI_MODES[(UI_MODES.index(ui_mode) + 1) % len(UI_MODES)]


def select_body(index):
    global selected_body, listed_system, open_tab

    selected_body = index
    if index is None:
        return
    listed_system = int(body_system[index])
    open_tab = "Bodies"
    if follow_mode == "body":
        start_following("body", index)


def ui_layout():
    """Logical window size minus the docked panel: (scene width, height)."""
    width, height = glfw.get_window_size(window)
    panel_width = PANEL_WIDTH * ui_scale if ui_mode == "panel" else 0.0
    return max(width - panel_width, 1.0), max(height, 1)


def color(rgba, alpha=None):
    return imgui.ImVec4(*rgba[:3], rgba[3] if alpha is None else alpha)


def color_u32(rgba, alpha=None):
    return imgui.get_color_u32(color(rgba, alpha))


def setup_ui():
    global ui_scale

    imgui.create_context()
    implot.create_context()
    io = imgui.get_io()
    io.set_ini_filename("")
    for style_name in ("Regular", "SemiBold", "Bold"):
        path = FONT_DIR / f"Chivo-{style_name}.ttf"
        ui_fonts[style_name] = io.fonts.add_font_from_file_ttf(str(path), FONT_SIZE)

    # macOS window coordinates are already logical points; elsewhere scale by the DPI.
    if sys.platform != "darwin":
        ui_scale = max(glfw.get_window_content_scale(window)[0], 1.0)
    apply_ui_style()

    imgui.backends.glfw_init_for_opengl(ctypes.cast(window, ctypes.c_void_p).value, True)
    imgui.backends.opengl3_init("#version 330")


def apply_ui_style():
    style = imgui.get_style()
    Col = imgui.Col_
    colors = {
        Col.text: TEXT,
        Col.text_disabled: TEXT_SOFT,
        Col.window_bg: GLASS,
        Col.child_bg: GLASS,
        Col.popup_bg: GLASS_RAISED,
        Col.border: RULE_STRONG,
        Col.frame_bg: GLASS_RAISED,
        Col.frame_bg_hovered: GLASS_HOVER,
        Col.frame_bg_active: GLASS_ACTIVE,
        Col.button: GLASS_RAISED,
        Col.button_hovered: GLASS_HOVER,
        Col.button_active: GLASS_ACTIVE,
        Col.header: (*EDGE[:3], 0.34),
        Col.header_hovered: (*EDGE[:3], 0.18),
        Col.header_active: (*EDGE[:3], 0.45),
        Col.check_mark: EDGE_LIGHT,
        Col.checkbox_selected_bg: GLASS_RAISED,
        Col.slider_grab: EDGE_LIGHT,
        Col.slider_grab_active: MANILA,
        Col.separator: RULE,
        Col.separator_hovered: RULE_STRONG,
        Col.separator_active: EDGE_LIGHT,
        Col.tab: GLASS,
        Col.tab_hovered: GLASS_HOVER,
        Col.tab_selected: GLASS_ACTIVE,
        Col.tab_selected_overline: EDGE_LIGHT,
        Col.tab_dimmed: GLASS,
        Col.tab_dimmed_selected: GLASS_ACTIVE,
        Col.tab_dimmed_selected_overline: EDGE_LIGHT,
        Col.table_header_bg: GLASS,
        Col.table_border_light: RULE,
        Col.table_border_strong: RULE_STRONG,
        Col.table_row_bg: (0.0, 0.0, 0.0, 0.0),
        Col.table_row_bg_alt: (0.0, 0.0, 0.0, 0.0),
        Col.scrollbar_bg: GLASS,
        Col.scrollbar_grab: GLASS_ACTIVE,
        Col.scrollbar_grab_hovered: EDGE,
        Col.scrollbar_grab_active: EDGE_LIGHT,
        Col.text_selected_bg: (*EDGE[:3], 0.40),
        Col.input_text_cursor: MANILA,
        Col.nav_cursor: EDGE_LIGHT,
        Col.resize_grip: (0.0, 0.0, 0.0, 0.0),
    }
    for index, rgba in colors.items():
        style.set_color_(index, color(rgba))

    # One 8 px grid for panel and HUD.
    style.window_padding = imgui.ImVec2(16, 16)
    style.frame_padding = imgui.ImVec2(8, 6)
    style.item_spacing = imgui.ImVec2(8, 8)
    style.item_inner_spacing = imgui.ImVec2(8, 4)
    style.cell_padding = imgui.ImVec2(8, 6)
    style.scrollbar_size = 8
    style.grab_min_size = 12
    style.window_border_size = 1
    style.frame_border_size = 1
    style.tab_border_size = 0
    style.tab_bar_border_size = 1
    style.tab_bar_overline_size = 2
    for name in ("window", "child", "frame", "popup", "grab", "tab", "scrollbar"):
        setattr(style, f"{name}_rounding", 0)
    style.scale_all_sizes(ui_scale)
    style.font_scale_dpi = ui_scale

    plot_style = implot.get_style()
    for index, rgba in {
        implot.Col_.frame_bg: GLASS,
        implot.Col_.plot_bg: GLASS_RAISED,
        implot.Col_.plot_border: RULE_STRONG,
        implot.Col_.axis_text: TEXT_SOFT,
        implot.Col_.axis_grid: RULE,
        implot.Col_.axis_tick: RULE_STRONG,
        implot.Col_.title_text: TEXT,
        implot.Col_.legend_bg: GLASS,
        implot.Col_.legend_border: RULE,
        implot.Col_.legend_text: TEXT,
    }.items():
        plot_style.set_color_(index, color(rgba))


def begin_ui_frame():
    imgui.backends.opengl3_new_frame()
    imgui.backends.glfw_new_frame()
    imgui.new_frame()


def end_ui_frame():
    imgui.render()
    imgui.backends.opengl3_render_draw_data(imgui.get_draw_data())


def shutdown_ui():
    imgui.backends.opengl3_shutdown()
    imgui.backends.glfw_shutdown()
    implot.destroy_context()
    imgui.destroy_context()


# ---------- small building blocks ----------


def heading(text):
    """Section label in manila caps over an edge rule; more space above than below."""
    imgui.dummy(imgui.ImVec2(0, 8 * ui_scale))
    imgui.push_font(ui_fonts["SemiBold"], LABEL_SIZE)
    imgui.text_colored(color(MANILA), text.upper())
    imgui.pop_font()
    x, y = imgui.get_cursor_screen_pos()
    width = imgui.get_content_region_avail().x
    y -= 4 * ui_scale
    imgui.get_window_draw_list().add_line(
        imgui.ImVec2(x, y), imgui.ImVec2(x + width, y), color_u32(RULE_STRONG), 1.0
    )


def note(text, rgba=TEXT_SOFT):
    imgui.push_style_color(imgui.Col_.text, color(rgba))
    imgui.text_wrapped(text)
    imgui.pop_style_color()


def text_right(text, rgba=TEXT):
    """Right-align text in the current cell, so tabular figures line up."""
    offset = imgui.get_content_region_avail().x - imgui.calc_text_size(text).x
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(offset, 0.0))
    imgui.text_colored(color(rgba), text)


def swatch(rgb):
    size = imgui.get_text_line_height() * 0.62
    x, y = imgui.get_cursor_screen_pos()
    y += (imgui.get_text_line_height() - size) * 0.5
    draw_list = imgui.get_window_draw_list()
    draw_list.add_rect_filled(
        imgui.ImVec2(x, y), imgui.ImVec2(x + size, y + size), color_u32(rgb, 1.0)
    )
    draw_list.add_rect(imgui.ImVec2(x, y), imgui.ImVec2(x + size, y + size), color_u32(RULE_STRONG))
    imgui.dummy(imgui.ImVec2(size, imgui.get_text_line_height()))
    imgui.same_line()


def primary_button(label, width):
    """Manila-filled button: the one reversed element on the panel."""
    imgui.push_style_color(imgui.Col_.button, color(MANILA))
    imgui.push_style_color(imgui.Col_.button_hovered, color(MANILA_HOVER))
    imgui.push_style_color(imgui.Col_.button_active, color(EDGE_LIGHT))
    imgui.push_style_color(imgui.Col_.text, color(GLASS))
    imgui.push_style_color(imgui.Col_.border, color(MANILA))
    imgui.push_font(ui_fonts["SemiBold"], FONT_SIZE)
    pressed = imgui.button(label, imgui.ImVec2(width, 0))
    imgui.pop_font()
    imgui.pop_style_color(5)
    return pressed


def outline_button(label, width):
    """Unfilled button for an action that discards state."""
    imgui.push_style_color(imgui.Col_.button, color(GLASS, 0.0))
    imgui.push_style_color(imgui.Col_.border, color(EDGE))
    pressed = imgui.button(label, imgui.ImVec2(width, 0))
    imgui.pop_style_color(2)
    return pressed


def begin_form(table_id, label_width=118):
    """Two-column ruled table: label on the left, control filling the right."""
    flags = imgui.TableFlags_.borders_inner_h | imgui.TableFlags_.sizing_fixed_fit
    if not imgui.begin_table(table_id, 2, flags):
        return False
    imgui.table_setup_column("label", imgui.TableColumnFlags_.width_fixed, label_width * ui_scale)
    imgui.table_setup_column("value", imgui.TableColumnFlags_.width_stretch)
    return True


def form_row(label):
    imgui.table_next_row()
    imgui.table_next_column()
    imgui.align_text_to_frame_padding()
    imgui.text(label)
    imgui.table_next_column()
    imgui.set_next_item_width(-1)


def edit_float(widget_id, value, value_format, step=0.0):
    """Float field that commits on Enter or a step click; returns the new value or None."""
    flags = imgui.InputTextFlags_.enter_returns_true
    changed, new_value = imgui.input_float(widget_id, value, step, step * 10.0, value_format, flags)
    return new_value if changed else None


# ---------- panel ----------


def draw_panel(scene_width, height):
    imgui.set_next_window_pos(imgui.ImVec2(scene_width, 0))
    imgui.set_next_window_size(imgui.ImVec2(PANEL_WIDTH * ui_scale, height))
    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_collapse
        | imgui.WindowFlags_.no_saved_settings
    )
    imgui.begin("Panel", None, flags)
    draw_panel_head()
    if imgui.begin_tab_bar("tabs"):
        for name, draw_tab in PANEL_TABS:
            flags = imgui.TabItemFlags_.set_selected if open_tab == name else 0
            selected, _ = imgui.begin_tab_item(name, None, flags)
            if selected:
                draw_tab()
                imgui.end_tab_item()
        imgui.end_tab_bar()
    imgui.end()


def draw_panel_head():
    imgui.push_font(ui_fonts["Bold"], TITLE_SIZE)
    imgui.text(WINDOW_TITLE)
    imgui.pop_font()
    note(f"{NUM_STARS} stars, {NUM_PLANETS} planets, {len(system_names)} systems")
    imgui.dummy(imgui.ImVec2(0, 8 * ui_scale))

    # Reset discards the run, so it sits apart from Pause and stays unfilled.
    avail = imgui.get_content_region_avail().x
    reset_width = 96 * ui_scale
    gap = 24 * ui_scale
    if primary_button("Resume  (P)" if paused else "Pause  (P)", avail - reset_width - gap):
        toggle_pause()
    imgui.same_line(0, gap)
    if outline_button("Reset", reset_width):
        reset_simulation()
    imgui.dummy(imgui.ImVec2(0, 8 * ui_scale))


def draw_simulation_tab():
    heading("Scenario")
    if begin_form("scenario"):
        form_row("Start")
        changed, index = imgui.combo(
            "##scenario", SCENARIO_NAMES.index(scenario_name), SCENARIO_NAMES
        )
        if changed:
            apply_scenario(SCENARIO_NAMES[index])
        imgui.end_table()
    note(SCENARIO_NOTES[scenario_name])

    heading("Integration")
    if begin_form("integration"):
        form_row("Integrator")
        names = list(INTEGRATORS)
        changed, index = imgui.combo("##integrator", names.index(integrator_name), names)
        if changed:
            set_integrator(names[index])

        form_row("Timestep dt")
        current = min(TIMESTEP_OPTIONS, key=lambda option: abs(float(option) - DT))
        labels = [f"{option} yr" for option in TIMESTEP_OPTIONS]
        changed, index = imgui.combo("##dt", TIMESTEP_OPTIONS.index(current), labels)
        if changed:
            set_timestep(TIMESTEP_OPTIONS[index])

        form_row("Time speed")
        changed, value = imgui.slider_float("##speed", time_scale, 0.1, 10.0, "×%.1f")
        if changed:
            set_time_scale(value)
        imgui.end_table()
    steps = max(1, int(STEPS_PER_FRAME * time_scale))
    note(f"{steps} steps of dt per frame, {steps * DT:.1e} yr of simulated time per frame.")


def draw_bodies_tab():
    global listed_system

    heading("Systems")
    if begin_form("systems", 90):
        form_row("System")
        imgui.set_next_item_width(-90 * ui_scale)
        _, listed_system = imgui.combo("##system", listed_system, system_names)
        imgui.same_line()
        if imgui.button("Travel", imgui.ImVec2(-1, 0)):
            travel_to_system(listed_system)
        imgui.end_table()
    draw_ephemeris_table(listed_system)

    if selected_body is None:
        heading("Entry")
        note("Click a body in the sky, or a row above, to open its entry.")
    else:
        draw_body_entry(selected_body)


def short_body_name(body_index):
    """Body name without its system's name, which the system picker already shows."""
    name = body_names[body_index].removeprefix(system_names[body_system[body_index]] + " ")
    return f"Planet {name}" if name.isdigit() else name


def draw_ephemeris_table(system_index):
    members = system_body_indices[system_index]
    flags = (
        imgui.TableFlags_.borders_inner_h
        | imgui.TableFlags_.borders_outer_h
        | imgui.TableFlags_.scroll_y
    )
    row_height = imgui.get_frame_height()
    visible_rows = min(len(members), 7) + 1
    if not imgui.begin_table("ephemeris", 3, flags, imgui.ImVec2(0, visible_rows * row_height)):
        return
    imgui.table_setup_scroll_freeze(0, 1)
    imgui.table_setup_column("Body", imgui.TableColumnFlags_.width_stretch)
    imgui.table_setup_column("Mass (solar)", imgui.TableColumnFlags_.width_fixed)
    imgui.table_setup_column("|v| (AU/yr)", imgui.TableColumnFlags_.width_fixed)
    imgui.push_style_color(imgui.Col_.text, color(TEXT_SOFT))
    imgui.table_headers_row()
    imgui.pop_style_color()

    for body_index in members:
        body_index = int(body_index)
        imgui.table_next_row()
        imgui.table_next_column()
        clicked, _ = imgui.selectable(
            f"##row{body_index}",
            body_index == selected_body,
            imgui.SelectableFlags_.span_all_columns | imgui.SelectableFlags_.allow_overlap,
        )
        if clicked:
            select_body(body_index)
        imgui.same_line()
        swatch(body_colors[body_index])
        imgui.text(short_body_name(body_index))
        imgui.table_next_column()
        text_right(f"{masses[body_index]:.3e}")
        imgui.table_next_column()
        text_right(f"{np.linalg.norm(velocities[body_index]):.3f}")
    imgui.end_table()


def draw_body_entry(body_index):
    """The selected body as a live ephemeris entry; every value can be edited."""
    heading(body_names[body_index])
    swatch(body_colors[body_index])
    kind = "star" if body_index < NUM_STARS else "planet"
    note(f"{kind} in {system_names[body_system[body_index]]}")

    flags = imgui.TableFlags_.borders_inner_h | imgui.TableFlags_.borders_outer_h
    if imgui.begin_table("entry", 3, flags):
        imgui.table_setup_column("", imgui.TableColumnFlags_.width_fixed, 18 * ui_scale)
        imgui.table_setup_column("Position (AU)", imgui.TableColumnFlags_.width_stretch)
        imgui.table_setup_column("Velocity (AU/yr)", imgui.TableColumnFlags_.width_stretch)
        imgui.push_style_color(imgui.Col_.text, color(TEXT_SOFT))
        imgui.table_headers_row()
        imgui.pop_style_color()
        for component, axis in enumerate("xyz"):
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.align_text_to_frame_padding()
            imgui.text_colored(color(TEXT_SOFT), axis)
            for property_name, values in (("position", positions), ("velocity", velocities)):
                imgui.table_next_column()
                imgui.set_next_item_width(-1)
                value = edit_float(
                    f"##{property_name}{component}", float(values[body_index, component]), "%.6f"
                )
                if value is not None:
                    set_body_value(property_name, body_index, component, value)
        imgui.end_table()

    if begin_form("physical"):
        for property_name, label, value_format, step in (
            ("mass", "Mass (solar)", "%.4e", body_value("mass", body_index) * 0.01),
            ("volume", "Volume (km³)", "%.4e", body_value("volume", body_index) * 0.01),
        ):
            form_row(label)
            value = edit_float(
                f"##{property_name}", body_value(property_name, body_index), value_format, step
            )
            if value is not None:
                set_body_value(property_name, body_index, None, value)
        form_row("Density")
        imgui.text(f"{densities[body_index]:.3f} g/cm³")
        imgui.end_table()

    heading("Display only")
    if begin_form("display"):
        period = body_value("rotation_period", body_index)
        for property_name, label, value_format, step in (
            ("size", "Radius ×", "%.2f", 0.1),
            (
                "rotation_period",
                "Spin (days)",
                "%.4f",
                max(period * 0.01, MIN_ROTATION_PERIOD_DAYS),
            ),
        ):
            form_row(label)
            value = edit_float(
                f"##{property_name}", body_value(property_name, body_index), value_format, step
            )
            if value is not None:
                set_body_value(property_name, body_index, None, value)
        imgui.end_table()

    following = follow_mode == "body" and follow_index == body_index
    width = imgui.get_content_region_avail().x
    if imgui.button("Stop following  (F)" if following else "Follow  (F)", imgui.ImVec2(width, 0)):
        toggle_follow_selected()


def draw_lighting_options():
    global show_shadows, show_planetshine, show_atmospheres, show_star_colour, show_bloom
    global auto_exposure, exposure_ev

    heading("Lighting")
    if begin_form("lighting"):
        form_row("Shadows")
        _, show_shadows = imgui.checkbox("##shadows", show_shadows)
        form_row("Atmospheres")
        _, show_atmospheres = imgui.checkbox("##atmospheres", show_atmospheres)
        form_row("Planetshine")
        _, show_planetshine = imgui.checkbox("##planetshine", show_planetshine)
        form_row("Star colour")
        _, show_star_colour = imgui.checkbox("##star_colour", show_star_colour)
        form_row("Bloom")
        _, show_bloom = imgui.checkbox("##bloom", show_bloom)
        form_row("Auto exposure")
        _, auto_exposure = imgui.checkbox("##auto_exposure", auto_exposure)
        form_row("Exposure")
        _, exposure_ev = imgui.slider_float("##exposure", exposure_ev, -10.0, 4.0, "%+.1f EV")
        imgui.end_table()


def draw_view_tab():
    global show_trails, show_planets, star_scale, planet_scale

    heading("Display")
    note("Visual only; the physics is unchanged.")
    if begin_form("display_options"):
        form_row("Trajectories")
        _, show_trails = imgui.checkbox("##trails", show_trails)
        form_row("Planets")
        _, show_planets = imgui.checkbox("##planets", show_planets)
        form_row("Star size")
        _, star_scale = imgui.slider_float("##star_scale", star_scale, 0.25, 4.0, "×%.2f")
        form_row("Planet size")
        _, planet_scale = imgui.slider_float("##planet_scale", planet_scale, 0.25, 4.0, "×%.2f")
        imgui.end_table()

    draw_lighting_options()

    heading("Camera")
    if begin_form("camera"):
        form_row("Follow")
        if follow_mode == "body":
            current = 1
        elif follow_mode == "system":
            current = 2 + follow_index
        else:
            current = 0
        changed, index = imgui.combo("##follow", current, FOLLOW_OPTIONS)
        if changed:
            if index == 0:
                stop_following()
            elif index == 1:
                if selected_body is None:
                    show_status("Select a body first: click it in the sky.")
                else:
                    start_following("body", selected_body)
            else:
                start_following("system", index - 2)
        imgui.end_table()

    heading("Keys")
    if begin_form("keys", 110):
        for key, action in KEY_HELP:
            form_row(key)
            imgui.text_colored(color(TEXT_SOFT), action)
        imgui.end_table()


def draw_diagnostics_tab():
    heading("Conservation")
    note(
        "Drift since the baseline. The baseline resets after Reset, a body edit, "
        "or a change of integrator or dt."
    )
    verdict, verdict_color = energy_verdict(diagnostics["energy_error"])
    if begin_form("conservation", 190):
        for label, text, rgba in (
            ("Energy E", f"{diagnostics['energy']:.6e}", TEXT),
            ("Energy drift |ΔE/E₀|", f"{diagnostics['energy_error']:.2e}", TEXT),
            ("Verdict", verdict, verdict_color),
            ("Momentum |P|, ideal 0", f"{diagnostics['momentum']:.2e}", TEXT),
            ("Spin drift |dL|/|L₀|", f"{diagnostics['angular_error']:.2e}", TEXT),
        ):
            form_row(label)
            text_right(text, rgba)
        imgui.end_table()

    heading("Energy drift over time")
    plot_flags = implot.Flags_.no_legend | implot.Flags_.no_menus
    if implot.begin_plot("##energy", imgui.ImVec2(-1, 230 * ui_scale), plot_flags):
        implot.setup_axes("t (yr)", "log₁₀ |ΔE/E₀|", implot.AxisFlags_.auto_fit)
        implot.setup_axis_limits(implot.ImAxis_.y1, -16.0, 0.0, implot.Cond_.always)
        thresholds = implot.Spec()
        thresholds.flags = implot.InfLinesFlags_.horizontal
        thresholds.line_color = color(MARK_RED, 0.9)
        implot.plot_inf_lines(
            "limits",
            np.log10([ENERGY_ERROR_GOOD, ENERGY_ERROR_POOR]),
            thresholds,
        )
        drift = implot.Spec()
        drift.line_color = color(TEXT)
        drift.line_weight = 1.5
        implot.plot_line(
            "|ΔE/E₀|",
            np.asarray(energy_error_times, dtype=np.float64),
            np.asarray(energy_error_values, dtype=np.float64),
            drift,
        )
        implot.end_plot()
    note(f"Red rules: below {ENERGY_ERROR_GOOD:.0e} good, above {ENERGY_ERROR_POOR:.0e} poor.")


PANEL_TABS = (
    ("Simulation", draw_simulation_tab),
    ("Bodies", draw_bodies_tab),
    ("View", draw_view_tab),
    ("Diagnostics", draw_diagnostics_tab),
)


# ---------- scene overlays ----------


def hud_label(text, raise_by=0.0):
    """Manila caps label, dropped so its baseline meets a larger value beside it."""
    imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + raise_by * ui_scale)
    imgui.push_font(ui_fonts["SemiBold"], LABEL_SIZE)
    imgui.text_colored(color(MANILA), text)
    imgui.pop_font()


def stamp(text, rgba=MARK_RED):
    """A reversed state stamp: filled block, glass-dark bold caps."""
    imgui.push_font(ui_fonts["Bold"], LABEL_SIZE)
    size = imgui.calc_text_size(text)
    pad = imgui.ImVec2(8 * ui_scale, 3 * ui_scale)
    x, y = imgui.get_cursor_screen_pos()
    imgui.get_window_draw_list().add_rect_filled(
        imgui.ImVec2(x, y),
        imgui.ImVec2(x + size.x + pad.x * 2, y + size.y + pad.y * 2),
        color_u32(rgba),
    )
    imgui.set_cursor_screen_pos(imgui.ImVec2(x + pad.x, y + pad.y))
    imgui.text_colored(color(GLASS), text)
    imgui.pop_font()
    imgui.dummy(imgui.ImVec2(0, pad.y))


def draw_hud():
    """Running head on a glass slip: time, integration, energy verdict, stamps."""
    margin = 16 * ui_scale
    imgui.set_next_window_pos(imgui.ImVec2(margin, margin))
    imgui.set_next_window_bg_alpha(0.88)
    flags = (
        imgui.WindowFlags_.no_decoration
        | imgui.WindowFlags_.always_auto_resize
        | imgui.WindowFlags_.no_inputs
        | imgui.WindowFlags_.no_saved_settings
        | imgui.WindowFlags_.no_focus_on_appearing
        | imgui.WindowFlags_.no_nav
        | imgui.WindowFlags_.no_move
    )
    imgui.begin("HUD", None, flags)
    verdict, verdict_color = energy_verdict(diagnostics["energy_error"])
    table_flags = imgui.TableFlags_.borders_inner_h | imgui.TableFlags_.sizing_fixed_fit
    if imgui.begin_table("hud", 2, table_flags):
        imgui.table_setup_column("label", imgui.TableColumnFlags_.width_fixed, 72 * ui_scale)
        imgui.table_setup_column("value", imgui.TableColumnFlags_.width_fixed, 232 * ui_scale)

        # Time leads by weight and size; the label drops to share its baseline.
        imgui.table_next_row()
        imgui.table_next_column()
        hud_label("TIME", (TITLE_SIZE - LABEL_SIZE) * 0.72)
        imgui.table_next_column()
        imgui.push_font(ui_fonts["Bold"], TITLE_SIZE)
        text_right(f"{simulation_years:.5f} yr")
        imgui.pop_font()

        for label, text, rgba, font in (
            ("METHOD", integrator_name, TEXT, "Regular"),
            ("STEP", f"dt {DT:.0e} yr   ×{time_scale:.1f}", TEXT, "Regular"),
            (
                "|ΔE/E₀|",
                f"{diagnostics['energy_error']:.2e}   {verdict}",
                verdict_color,
                "SemiBold",
            ),
            ("FRAME", f"{imgui.get_io().framerate:4.0f} fps", TEXT_SOFT, "Regular"),
        ):
            imgui.table_next_row()
            imgui.table_next_column()
            hud_label(label, (FONT_SIZE - LABEL_SIZE) * 0.72)
            imgui.table_next_column()
            imgui.push_font(ui_fonts[font], FONT_SIZE)
            text_right(text, rgba)
            imgui.pop_font()
        imgui.end_table()

    alerts = [status_message] if status_message else []
    if math.isfinite(last_escape_press):
        alerts.append("Press Esc again to quit.")
    if paused or alerts:
        imgui.dummy(imgui.ImVec2(0, 2 * ui_scale))
    if paused:
        stamp("PAUSED")
    imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + 304 * ui_scale)
    for alert in alerts:
        imgui.text_colored(color(MARK_RED), alert)
    imgui.pop_text_wrap_pos()
    imgui.end()


def draw_selection_marker(projection, view, scene_width, height):
    """Measuring mark and sleeve tag around the selected body in the scene."""
    if selected_body is None or selected_body >= visible_body_count():
        return
    center = camera_body_positions[selected_body]
    clip = projection @ view @ np.append(center, 1.0)
    if clip[3] <= 0.0:
        return
    ndc = clip[:3] / clip[3]
    x = (ndc[0] + 1.0) * 0.5 * scene_width
    y = (1.0 - ndc[1]) * 0.5 * height
    distance = max(float(np.linalg.norm(center - camera_position)), 1e-9)
    pixel_radius = camera_body_radii[selected_body] / distance * projection[1, 1] * height * 0.5
    ring = max(pixel_radius * 1.2 + 4.0, 10.0) * 1.0

    # The plate measurer's mark: a circle with two ticks pointing in from left and below.
    draw_list = imgui.get_background_draw_list()
    line = 1.5 * ui_scale
    tick = 10.0 * ui_scale
    draw_list.add_circle(imgui.ImVec2(x, y), ring, color_u32(EDGE_LIGHT), 64, line)
    gap = ring + 4.0 * ui_scale
    draw_list.add_line(
        imgui.ImVec2(x - gap - tick, y), imgui.ImVec2(x - gap, y), color_u32(EDGE_LIGHT), line
    )
    draw_list.add_line(
        imgui.ImVec2(x, y + gap), imgui.ImVec2(x, y + gap + tick), color_u32(EDGE_LIGHT), line
    )

    # Manila sleeve tag up and to the right, joined to the ring by a leader.
    name = body_names[selected_body]
    imgui.push_font(ui_fonts["SemiBold"], FONT_SIZE)
    text_size = imgui.calc_text_size(name)
    pad = imgui.ImVec2(8.0 * ui_scale, 4.0 * ui_scale)
    corner = imgui.ImVec2(x + ring * 0.71, y - ring * 0.71)
    left = corner.x + 14.0 * ui_scale
    bottom = corner.y - 14.0 * ui_scale
    top = bottom - text_size.y - pad.y * 2
    draw_list.add_line(corner, imgui.ImVec2(left, bottom), color_u32(EDGE_LIGHT), line)
    draw_list.add_rect_filled(
        imgui.ImVec2(left, top),
        imgui.ImVec2(left + text_size.x + pad.x * 2, bottom),
        color_u32(MANILA, 0.94),
    )
    draw_list.add_text(imgui.ImVec2(left + pad.x, top + pad.y), color_u32(GLASS), name)
    imgui.pop_font()


def build_ui(scene_width, height):
    global open_tab

    if ui_mode == "panel":
        draw_panel(scene_width, height)
        open_tab = None
    if ui_mode != "none":
        draw_hud()


# ============================================================
# FRAME STEPS
# ============================================================


def advance_simulation():
    """Run this frame's physics steps; returns the number of steps attempted."""
    global simulation_years

    if paused:
        return 0
    steps = max(1, int(STEPS_PER_FRAME * time_scale))
    for _ in range(steps):
        if not physics_step():
            break
        simulation_years += DT
        record_history()
    return steps


def displayed_state():
    """Light-delayed positions and exaggerated, non-overlapping radii for rendering."""
    shown_positions = apparent_positions()
    shown_radii = collision_radii * body_visual_exaggeration * body_visual_scales
    shown_radii[:NUM_STARS] *= star_scale
    shown_radii[NUM_STARS:] *= planet_scale

    count = visible_body_count()
    shown_radii[:count] = limit_visual_overlap(
        shown_positions[:count], shown_radii[:count], collision_radii[:count]
    )
    return shown_positions, shown_radii


def refresh_trails(shown_positions, shown_radii, steps, delta_time):
    """Rebuild trails every TRAIL_UPDATE_INTERVAL; cut them further out at high speed."""
    global last_trail_update

    now = time.perf_counter()
    interval = TRAIL_UPDATE_INTERVAL / max(time_scale, 1.0)
    if now - last_trail_update < interval:
        return

    # A body moves this far before the next refresh; keep the trail tip out of its sphere.
    simulation_interval = DT * steps * interval / delta_time
    cut_radii = shown_radii + np.linalg.norm(velocities, axis=1) * simulation_interval
    update_trails(shown_positions, cut_radii)
    last_trail_update = now


def write_body_instances(shown_positions, shown_radii):
    rotation_angles = (
        rotation_phases + 2.0 * math.pi * simulation_years / rotation_period_years
    ) % (2.0 * math.pi)

    star_luminosities = luminosity(np.maximum(masses[:NUM_STARS], MIN_MASS_SOLAR))
    star_light_data[:NUM_STARS, :3] = shown_positions[:NUM_STARS]
    star_light_data[:NUM_STARS, 3] = star_luminosities
    star_radius_data[:NUM_STARS] = collision_radii[:NUM_STARS]
    if show_star_colour:
        temperatures = star_temperature(masses[:NUM_STARS], collision_radii[:NUM_STARS])
        star_light_color_data[:NUM_STARS, :3] = blackbody_rgb(temperatures)
    else:
        star_light_color_data[:NUM_STARS, :3] = 1.0
    table = build_light_table(
        shown_positions,
        shown_radii,
        star_luminosities,
        visible_body_count(),
        body_albedos if show_planetshine else None,
        star_light_color_data[:NUM_STARS, :3],
    )
    light_table_texture.write(table.tobytes())

    body_data = np.hstack(
        [
            shown_positions,
            body_color_array,
            shown_radii[:, None],
            body_is_star[:, None],
            rotation_axes,
            rotation_angles[:, None],
            body_is_gas[:, None],
            body_seeds[:, None],
            body_oblateness[:, None],
            body_roughness[:, None],
        ]
    ).astype(np.float32)
    body_buffer.write(body_data.tobytes())


def camera_matrices(shown_positions, shown_radii, aspect):
    """Projection and view; the near plane shrinks as the camera nears a surface."""
    body_distances = np.linalg.norm(shown_positions - camera_position, axis=1)
    far_plane = max(200.0, float(np.max(body_distances + shown_radii)) + 100.0)

    count = visible_body_count()
    shells = shown_radii[:count] * GAS_SHELL
    nearest_surface = max(float(np.min(body_distances[:count] - shells)), 1e-5)
    near_plane = max(1e-5, min(0.01, nearest_surface * 0.25))

    projection = perspective(FOV_DEGREES, aspect, near_plane, far_plane)
    view = look_at(camera_position, camera_position + get_camera_forward(), WORLD_UP)
    return projection, view, far_plane


def draw_background(projection, view, width, height, far_plane):
    nebula_program["resolution"].value = (float(width), float(height))
    nebula_program["inverse_projection"].write(gl_matrix(np.linalg.inv(projection)))
    nebula_program["inverse_view"].write(gl_matrix(np.linalg.inv(view)))
    nebula_program["camera_position"].value = tuple(float(v) for v in camera_position)
    nebula_vao.render(mode=moderngl.TRIANGLES, vertices=3)

    current_chunk = tuple(int(c) for c in np.floor(camera_position / BACKGROUND_CHUNK_SIZE))
    load_background_chunks(current_chunk)
    forward, right, camera_up = camera_basis()
    for chunk_key, (_buffer, vao) in background_chunks.items():
        if chunk_is_visible(chunk_key, forward, right, camera_up, width / height, far_plane):
            vao.render(mode=moderngl.POINTS)


def draw_scene(projection, view, far_plane, width, height, current_time, delta_time):
    mvp = gl_matrix(projection @ view)
    point_program["mvp"].write(mvp)
    line_program["mvp"].write(mvp)
    body_program["view"].write(gl_matrix(view))
    body_program["projection"].write(gl_matrix(projection))
    body_program["star_lights"].write(star_light_data.tobytes())
    body_program["star_light_colors"].write(star_light_color_data.tobytes())
    body_program["star_radii"].write(star_radius_data.tobytes())
    body_program["use_shadows"].value = int(show_shadows)
    body_program["use_bounce"].value = int(show_planetshine)
    light_table_texture.use(LIGHT_TABLE_UNIT)
    body_program["camera_position"].value = tuple(float(v) for v in camera_position)
    body_program["time"].value = float(current_time)
    background_exposure = REFERENCE_EXPOSURE
    point_program["exposure"].value = background_exposure
    nebula_program["exposure"].value = background_exposure
    line_program["exposure"].value = EXPOSURE_TEXTURE_UNIT
    exposure_targets[0][0].use(EXPOSURE_TEXTURE_UNIT)

    ctx.screen.use()
    ctx.clear(0.0, 0.0, 0.0, 1.0)
    ensure_render_targets(width, height)
    hdr_fbo.use()
    hdr_fbo.clear(0.0, 0.0, 0.0, 0.0)
    # Blended draws leave alpha alone; bodies write +1 (planet) or -1 (star) for the meter.
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ZERO, moderngl.ONE
    draw_background(projection, view, width, height, far_plane)

    count = visible_body_count()
    ctx.disable(moderngl.BLEND)
    body_vao.render(mode=moderngl.TRIANGLES, vertices=len(sphere_indices), instances=count)
    ctx.enable(moderngl.BLEND)
    if show_atmospheres and show_planets:
        draw_atmospheres()

    # Trails test against the finished body depth buffer without writing to it.
    if show_trails:
        ctx.depth_mask = False
        try:
            for vao, vertex_count in zip(
                trail_vaos[:count], trail_vertex_counts[:count], strict=True
            ):
                if vao is not None and vertex_count > 1:
                    vao.render(mode=moderngl.LINE_STRIP, vertices=int(vertex_count))
        finally:
            ctx.depth_mask = True

    post_process(width, height, delta_time)
    draw_system_labels(projection, view, width, height)


def expire_escape_hint(now):
    global last_escape_press

    if now - last_escape_press >= ESC_CONFIRM_SECONDS:
        last_escape_press = -math.inf


def save_capture(width, height):
    """Write the finished frame, panel and HUD included, to captures/ as a PNG."""
    global capture_requested

    capture_requested = False
    CAPTURE_DIR.mkdir(exist_ok=True)
    data = ctx.screen.read(viewport=(0, 0, width, height), components=3)
    image = Image.frombytes("RGB", (width, height), data).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    path = CAPTURE_DIR / time.strftime("still-%Y%m%d-%H%M%S.png")
    image.save(path)
    print(f"Saved {path}")


def release_gl_resources():
    for texture, _ in system_label_textures:
        texture.release()
    for gl_object in [*trail_vaos, *trail_buffers]:
        if gl_object is not None:
            gl_object.release()
    for buffer, vao in background_chunks.values():
        vao.release()
        buffer.release()
    release_render_targets()
    for gl_object in (
        tonemap_vao,
        tonemap_program,
        bloom_down_vao,
        bloom_down_program,
        bloom_up_vao,
        bloom_up_program,
        meter_vao,
        meter_program,
        meter_fbo,
        meter_texture,
        exposure_vao,
        exposure_program,
        *(gl_object for target in exposure_targets for gl_object in target),
        label_vao,
        nebula_vao,
        body_vao,
        body_buffer,
        sphere_index_buffer,
        sphere_buffer,
        label_program,
        nebula_program,
        point_program,
        line_program,
        body_program,
        light_table_texture,
        atmosphere_vao,
        atmosphere_program,
        atmosphere_buffer,
        shell_buffer,
        shell_index_buffer,
    ):
        gl_object.release()
    ctx.release()


# ============================================================
# MAIN LOOP
# ============================================================

setup_ui()
last_frame_time = glfw.get_time()

try:
    while not glfw.window_should_close(window):
        glfw.poll_events()
        current_time = glfw.get_time()
        delta_time = max(current_time - last_frame_time, 1e-6)
        last_frame_time = current_time
        expire_escape_hint(current_time)

        scene_width, window_height = ui_layout()
        begin_ui_frame()
        build_ui(scene_width, window_height)

        steps = advance_simulation()
        update_diagnostics()

        shown_positions, shown_radii = displayed_state()
        camera_body_positions[:] = shown_positions
        camera_body_radii[:] = shown_radii
        refresh_trails(shown_positions, shown_radii, steps, delta_time)
        write_body_instances(shown_positions, shown_radii)

        update_camera(delta_time)
        update_follow_camera()
        constrain_camera_to_bodies(shown_positions, shown_radii)

        # The scene fills the window left of the panel, in framebuffer pixels.
        width, height = (max(size, 1) for size in glfw.get_framebuffer_size(window))
        pixels_per_point = width / max(glfw.get_window_size(window)[0], 1)
        scene_pixels = max(1, min(width, round(scene_width * pixels_per_point)))
        projection, view, far_plane = camera_matrices(
            shown_positions, shown_radii, scene_pixels / height
        )
        draw_scene(projection, view, far_plane, scene_pixels, height, current_time, delta_time)
        if ui_mode != "none":
            draw_selection_marker(projection, view, scene_width, window_height)
        end_ui_frame()
        if capture_requested:
            save_capture(width, height)
        glfw.swap_buffers(window)
finally:
    shutdown_ui()
    release_gl_resources()
    glfw.destroy_window(window)
    glfw.terminate()
