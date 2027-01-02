#include <glad/gl.h>
// glad must come first.
#ifndef GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>
#include <cstdio>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <chrono>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "implot.h"
#include "physics.hpp"
#include "hydrodynamics.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "stb_image_write.h"
#include "stb_truetype.h"

using namespace physics;
namespace fs = std::filesystem;

#ifndef APP_ROOT
#define APP_ROOT "."
#endif

using Rgba = std::array<float, 4>;
using Rgb = std::array<double, 3>;

enum class StellarType { MainSequence, BrownDwarf, RedGiant, NeutronStar, Pulsar, Count };
static constexpr int STAR_TYPE_COUNT = static_cast<int>(StellarType::Count);

static const char* stellar_type_name(StellarType type) {
    switch (type) {
        case StellarType::MainSequence: return "main-sequence star";
        case StellarType::BrownDwarf: return "brown dwarf";
        case StellarType::RedGiant: return "red giant";
        case StellarType::NeutronStar: return "neutron star";
        case StellarType::Pulsar: return "pulsar";
        case StellarType::Count: break;
    }
    return "star";
}

static std::string fmt(const char* format, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(buffer, sizeof buffer, format, args);
    va_end(args);
    return buffer;
}

// ---------- random numbers (stand-in for numpy's Generator) ----------

class Rng {
  public:
    explicit Rng(uint64_t seed) : gen_(seed) {}
    double random() { return std::uniform_real_distribution<double>(0.0, 1.0)(gen_); }
    double uniform(double lo, double hi) { return lo + (hi - lo) * random(); }
    double normal(double mean = 0.0, double sd = 1.0) {
        return std::normal_distribution<double>(mean, sd)(gen_);
    }
    double lognormal(double mean, double sigma) { return std::exp(normal(mean, sigma)); }
    int integers(int lo, int hi) { return lo + static_cast<int>(gen_() % static_cast<uint64_t>(hi - lo)); }
    Vec3 normal3() { return {normal(), normal(), normal()}; }
    int choice(const std::vector<double>& p) {
        double u = random(), c = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            c += p[i];
            if (u < c) return static_cast<int>(i);
        }
        return static_cast<int>(p.size()) - 1;
    }

  private:
    std::mt19937_64 gen_;
};

// ---------- 4x4 matrices (row-major, as in the numpy code) ----------

struct Mat4 {
    double m[4][4] = {};
};
static Mat4 mat_mul(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}
static std::array<double, 4> mat_vec(const Mat4& a, const std::array<double, 4>& v) {
    std::array<double, 4> r{};
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k) r.at(i) += a.m[i][k] * v.at(k);
    return r;
}
static Mat4 mat_inverse(Mat4 a) {
    Mat4 inv;
    for (int i = 0; i < 4; ++i) inv.m[i][i] = 1.0;
    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::fabs(a.m[r][col]) > std::fabs(a.m[pivot][col])) pivot = r;
        for (int k = 0; k < 4; ++k) {
            std::swap(a.m[col][k], a.m[pivot][k]);
            std::swap(inv.m[col][k], inv.m[pivot][k]);
        }
        double d = a.m[col][col];
        for (int k = 0; k < 4; ++k) {
            a.m[col][k] /= d;
            inv.m[col][k] /= d;
        }
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            double f = a.m[r][col];
            for (int k = 0; k < 4; ++k) {
                a.m[r][k] -= f * a.m[col][k];
                inv.m[r][k] -= f * inv.m[col][k];
            }
        }
    }
    return inv;
}

// ============================================================
// SETTINGS
// ============================================================

static const int WIDTH = 1400, HEIGHT = 900;
static double DT = 0.00001;
static const int STEPS_PER_FRAME = 10;
static const int TRAIL_LENGTH = 7200;
static const int HISTORY_TRIM_BATCH = 128;
static const double TRAIL_UPDATE_INTERVAL = 0.01;

static const double FOV_DEGREES = 60.0;
static const Vec3 WORLD_UP{0.0, 1.0, 0.0};
static const int MAX_STAR_LIGHTS = 32;
static const int NUM_NEBULAE = 32;
static const int HDR_SAMPLES = 4;
static const double REFERENCE_EXPOSURE = 1.8;  // a sunlit Lambert surface at 1 AU lands near middle grey
static const double STELLAR_LIGHT_GAIN = 4.0;  // render-only gain; physical stellar luminosities are unchanged
static const float EXPOSURE_RANGE[2] = {1.0f / 1024.0f, 4.0f};  // metered limits, relative to the reference
static const double EXPOSURE_ADAPT_SECONDS = 0.5;
static const int BLOOM_LEVELS = 6;
static const float BLOOM_STRENGTH = 0.04f;
static const int METER_SIZE = 256;
static const double ROCKY_SHELL = 1.03;  // atmosphere top, in planet radii; camera_clearance keeps the camera outside
static const double GAS_SHELL = 1.04;
static const double SUBJECT_LUMINANCE = 0.005;  // metering ignores planet pixels darker than this (night side)
static const double METER_CENTRE_SIGMA = 0.15;  // centre weighting of the meter, in frame widths
// Lens glare: fractions of a star's light the camera spreads into a halo and into
// diffraction spikes, with their scales in pixels.
static const double GLARE_HALO_FRACTION = 0.01;
static const double GLARE_HALO_CORE = 3.0;
static const double GLARE_SPIKE_FRACTION = 0.002;
static const double GLARE_SPIKE_SCALE = 6.0;
static const double GLARE_SPIKE_ANGLE = 0.26;  // radians
static const double GLARE_SPIKE_LENGTH = 180.0;  // e-folding length of a spike, pixels
// The K-corona is about 1e-8 of the disk's brightness; it is raised, as the star radii are,
// so that it shows at the planets' exposure when a planet covers the star.
static const double CORONA_EXTENT = 4.0;  // star radii
static const double CORONA_GAIN = 1e6;
static const double CHROMOSPHERE_BRIGHTNESS = 5e-3;  // of the disk, at the limb

// Simulation controls
static bool paused = false;
static double time_scale = 1.0;
static double simulation_step_accumulator = 0.0;
static bool show_planets = true;
static bool show_trails = true;
static bool show_shadows = true;
static bool show_star_colour = true;
static bool show_planetshine = true;
static bool show_atmospheres = true;
static bool show_bloom = true;
static bool auto_exposure = true;
static float exposure_ev = 0.0f;
static bool show_glare = true;
static bool show_corona = true;
static bool show_vignette = true;

// Interface palette (RGBA 0-1): the plate archive. Smoked plate glass, its green
// cut edge, emulsion-white text, manila sleeve tags and red marking ink.
// Text colours keep >= 4.5:1 contrast on every glass tone they sit on.
static const Rgba GLASS = {0.078f, 0.102f, 0.094f, 1.0f};
static const Rgba GLASS_RAISED = {0.110f, 0.141f, 0.129f, 1.0f};
static const Rgba GLASS_HOVER = {0.145f, 0.188f, 0.172f, 1.0f};
static const Rgba GLASS_ACTIVE = {0.184f, 0.239f, 0.220f, 1.0f};
static const Rgba TEXT = {0.890f, 0.910f, 0.882f, 1.0f};
static const Rgba TEXT_SOFT = {0.600f, 0.660f, 0.630f, 1.0f};
static const Rgba EDGE = {0.431f, 0.604f, 0.525f, 1.0f};
static const Rgba EDGE_LIGHT = {0.640f, 0.820f, 0.730f, 1.0f};
static const Rgba RULE = {0.431f, 0.604f, 0.525f, 0.30f};
static const Rgba RULE_STRONG = {0.431f, 0.604f, 0.525f, 0.65f};
static const Rgba MANILA = {0.851f, 0.745f, 0.525f, 1.0f};
static const Rgba MANILA_HOVER = {0.906f, 0.812f, 0.612f, 1.0f};
static const Rgba MARK_RED = {0.937f, 0.455f, 0.388f, 1.0f};
static const Rgba VERDICT_GOOD = {0.545f, 0.812f, 0.592f, 1.0f};
static const Rgba VERDICT_FAIR = {0.949f, 0.690f, 0.290f, 1.0f};
static const fs::path ROOT_DIR = fs::path(APP_ROOT);
static const fs::path FONT_DIR = ROOT_DIR / "fonts";
static const float FONT_SIZE = 16;
static const float LABEL_SIZE = 13;
static const float TITLE_SIZE = 22;
static const float PANEL_WIDTH = 410;  // logical pixels, docked to the right edge
static const fs::path CAPTURE_DIR = ROOT_DIR / "captures";
static const double ENERGY_ERROR_GOOD = 1e-6;
static const double ENERGY_ERROR_POOR = 1e-3;
static const double ESC_CONFIRM_SECONDS = 1.5;
static const double CAMERA_SPEED = 2.0;   // AU per second
static const double CAMERA_BOOST = 10.0;  // speed multiplier while Shift is held
static const double MOUSE_SENSITIVITY = 0.003;
static const double CLICK_PIXELS = 4.0;  // a press and release closer than this selects instead of dragging
static const double PICK_PIXELS = 9.0;   // bodies smaller than this on screen are still clickable

// ============================================================
// SHADERS
// ============================================================

static const fs::path SHADER_DIR = ROOT_DIR / "shaders";

static std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot read " + path.string());
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Read shaders/<name>; #defines and included snippets go right after #version.
static std::string load_shader(const std::string& name,
                               const std::vector<std::pair<std::string, std::string>>& defines = {},
                               const std::vector<std::string>& includes = {}) {
    std::string text = read_text(SHADER_DIR / name);
    size_t newline = text.find('\n');
    std::string version = text.substr(0, newline);
    std::string body = newline == std::string::npos ? "" : text.substr(newline + 1);
    std::string header;
    for (const auto& [key, value] : defines) header += "#define " + key + " " + value + "\n";
    for (const auto& include : includes) header += read_text(SHADER_DIR / include);
    return version + "\n" + header + body;
}

static std::string LABEL_VERTEX_SHADER, LABEL_FRAGMENT_SHADER, POINT_VERTEX_SHADER,
    POINT_FRAGMENT_SHADER, LINE_VERTEX_SHADER, LINE_FRAGMENT_SHADER, BODY_VERTEX_SHADER,
    BODY_FRAGMENT_SHADER, STAR_VERTEX_SHADER, STAR_FRAGMENT_SHADER, FULLSCREEN_VERTEX_SHADER,
    NEBULA_FRAGMENT_SHADER, ATMOSPHERE_VERTEX_SHADER, ATMOSPHERE_FRAGMENT_SHADER, TONEMAP_FRAGMENT_SHADER,
    BLOOM_DOWN_FRAGMENT_SHADER, BLOOM_UP_FRAGMENT_SHADER, METER_FRAGMENT_SHADER, EXPOSURE_FRAGMENT_SHADER,
    GLARE_VERTEX_SHADER, GLARE_FRAGMENT_SHADER, CORONA_VERTEX_SHADER, CORONA_FRAGMENT_SHADER,
    DEBRIS_VERTEX_SHADER, DEBRIS_FRAGMENT_SHADER;
static int NUM_STARS = 0, NUM_PLANETS = 0, NUM_BODIES = 0, NUM_MOONS = 0;
static const int MAX_DEBRIS_BODIES = 128;
static const int MAX_DEBRIS_PER_IMPACT = 16;

struct DebrisThermalState {
    double temperature_kelvin = 300.0;
    double vapor_fraction = 0.0;
    double condensed_density = 1.0;
    double specific_internal_energy = 0.0;
    double smoothing_length_au = 0.0;
    int system_index = -1;
    Rgb surface_color{0.42, 0.34, 0.25};
    double surface_seed = 0.0;
    Vec3 spin_axis{0.0, 1.0, 0.0};
    double spin_phase = 0.0;
    double spin_rate = 0.0;
    double roughness = 0.4;
};
struct CollisionVisualState {
    Vec3 local_axis{1.0, 0.0, 0.0};
    double deformation = 0.0;
    double heat = 0.0;
};
struct PendingCollision {
    CollisionEvent event;
    double simulation_time = 0.0;
    double elapsed_in_step = 0.0;
    double energy_before = 0.0;
    double wall_elapsed = 0.0;
    uint64_t serial = 0;
};
struct CollisionEventDisplay {
    int first_body = -1;
    int second_body = -1;
    double simulation_time = 0.0;
};
static std::vector<DebrisThermalState> debris_thermal_state;
static std::vector<Vec3> debris_spin;
static std::vector<CollisionVisualState> collision_visual_state;
static std::optional<PendingCollision> pending_collision;
static std::optional<CollisionEventDisplay> collision_event_display;
static uint64_t collision_event_serial = 0;
static int debris_body_index(int slot);

static std::string shader_number(double value) { return fmt("%.9g", value); }

static void load_all_shaders() {
    const std::pair<std::string, std::string> max_lights = {"MAX_STAR_LIGHTS", std::to_string(MAX_STAR_LIGHTS)};
    const std::pair<std::string, std::string> moon_start = {
    "MOON_START", std::to_string(NUM_STARS + NUM_PLANETS)
   };
    const std::pair<std::string, std::string> rocky = {"ROCKY_SHELL", shader_number(ROCKY_SHELL)};
    const std::pair<std::string, std::string> gas = {"GAS_SHELL", shader_number(GAS_SHELL)};
    LABEL_VERTEX_SHADER = load_shader("label.vert");
    LABEL_FRAGMENT_SHADER = load_shader("label.frag");
    POINT_VERTEX_SHADER = load_shader("point.vert");
    POINT_FRAGMENT_SHADER = load_shader("point.frag", {}, {"display.glsl"});
    LINE_VERTEX_SHADER = load_shader("line.vert");
    LINE_FRAGMENT_SHADER = load_shader("line.frag", {}, {"display.glsl"});
    BODY_VERTEX_SHADER = load_shader("body.vert", {}, {"body_noise.glsl", "collision_deformation.glsl"});
    BODY_FRAGMENT_SHADER =
    load_shader("body.frag", {max_lights, moon_start},
                {"body_noise.glsl", "display.glsl", "lighting.glsl", "collision_deformation.glsl"});
    STAR_VERTEX_SHADER = load_shader("star.vert", {}, {"body_noise.glsl", "collision_deformation.glsl"});
    STAR_FRAGMENT_SHADER =
        load_shader("star.frag", {max_lights}, {"body_noise.glsl", "collision_deformation.glsl"});
    FULLSCREEN_VERTEX_SHADER = load_shader("fullscreen.vert");
    NEBULA_FRAGMENT_SHADER =
        load_shader("nebula.frag", {{"NUM_NEBULAE", std::to_string(NUM_NEBULAE)}}, {"display.glsl"});
    ATMOSPHERE_VERTEX_SHADER = load_shader("atmosphere.vert", {rocky, gas});
    ATMOSPHERE_FRAGMENT_SHADER = load_shader("atmosphere.frag", {max_lights, rocky, gas}, {"lighting.glsl"});
    TONEMAP_FRAGMENT_SHADER = load_shader("tonemap.frag", {{"BLOOM_LEVELS", std::to_string(BLOOM_LEVELS)}});
    BLOOM_DOWN_FRAGMENT_SHADER = load_shader("bloom_down.frag");
    BLOOM_UP_FRAGMENT_SHADER = load_shader("bloom_up.frag");
    METER_FRAGMENT_SHADER = load_shader("meter.frag", {{"SUBJECT_LUMINANCE", shader_number(SUBJECT_LUMINANCE)},
                                                       {"CENTRE_SIGMA", shader_number(METER_CENTRE_SIGMA)}});
    EXPOSURE_FRAGMENT_SHADER = load_shader("exposure.frag");
    const std::pair<std::string, std::string> spike_fraction = {"SPIKE_FRACTION", shader_number(GLARE_SPIKE_FRACTION)};
    const std::pair<std::string, std::string> spike_scale = {"SPIKE_SCALE", shader_number(GLARE_SPIKE_SCALE)};
    const std::pair<std::string, std::string> spike_length = {"SPIKE_LENGTH", shader_number(GLARE_SPIKE_LENGTH)};
    GLARE_VERTEX_SHADER = load_shader("glare.vert", {spike_fraction, spike_scale, spike_length});
    GLARE_FRAGMENT_SHADER = load_shader("glare.frag", {spike_fraction, spike_scale, spike_length,
                                                       {"HALO_FRACTION", shader_number(GLARE_HALO_FRACTION)},
                                                       {"HALO_CORE", shader_number(GLARE_HALO_CORE)},
                                                       {"SPIKE_ANGLE", shader_number(GLARE_SPIKE_ANGLE)}});
    const std::pair<std::string, std::string> extent = {"CORONA_EXTENT", shader_number(CORONA_EXTENT)};
    CORONA_VERTEX_SHADER = load_shader("corona.vert", {extent});
    CORONA_FRAGMENT_SHADER = load_shader(
        "corona.frag",
        {max_lights, extent, {"CORONA_GAIN", shader_number(CORONA_GAIN)},
         {"CHROMOSPHERE_BRIGHTNESS", shader_number(CHROMOSPHERE_BRIGHTNESS)}},
        {"body_noise.glsl"});
    DEBRIS_VERTEX_SHADER = load_shader("debris.vert");
    DEBRIS_FRAGMENT_SHADER = load_shader("debris.frag", {max_lights}, {"display.glsl"});
}

// ============================================================
// CENTRAL TRINARY
// Units: solar masses, g/cm^3, AU, AU/yr. Planets start on circular orbits
// around star 0; the other two stars perturb them.
// ============================================================

struct StarRow {
    double mass, density;
    Vec3 position, velocity;
    Rgb color;
};
// mass, density, position, velocity, colour
static const std::vector<StarRow> TRINARY_STAR_TABLE = {
    {1.0, 1.41, {-2.373333, -0.640000,  0.246667}, {-1.5, -2.5, 1.2}, {1.0, 0.82, 0.48}},
    {0.8, 1.41, { 2.426667, -1.540000, -1.253333}, { 2.5,  1.0, -1.5}, {0.55, 0.72, 1.0}},
    {1.2, 1.41, { 0.326667,  2.360000,  1.446667}, {-1.0,  0.8,  1.0}, {1.0, 0.45, 0.28}},
};

struct PlanetRow {
    const char* name;
    const char* type;
    double rotation_period_h, mass, density, orbit_radius;
    Rgb color;
};
// name, type, rotation period (h), mass, density, orbit radius, colour
static const std::vector<PlanetRow> TRINARY_PLANET_TABLE = {
    {"Blackglass-01", "rocky", 24.0, 1.0e-6, 5.5, 8.0, {0.75, 0.67, 0.57}},
    {"Ghostwire-02", "rocky", 36.0, 2.0e-6, 5.2, 9.6, {0.75, 0.35, 0.20}},
    {"Neon Scar-03", "rocky", 23.93, 3.0e-6, 4.5, 11.5, {0.80, 0.72, 0.48}},
    {"Null Harbor-04", "rocky", 24.62, 2.5e-6, 5.0, 13.8, {0.55, 0.52, 0.48}},
    {"Chrome Tide-05", "rocky", 18.0, 4.0e-6, 3.9, 16.6, {0.65, 0.38, 0.28}},
    {"Afterglow-06", "rocky", 30.0, 5.0e-6, 4.0, 19.9, {0.68, 0.58, 0.42}},
    {"Wire Saint-07", "gas", 9.93, 1.0e-4, 1.3, 23.9, {0.85, 0.63, 0.40}},
    {"Phantom Grid-08", "gas", 10.7, 2.0e-4, 0.8, 28.7, {0.75, 0.67, 0.50}},
    {"Redline-09", "gas", 9.9, 3.0e-4, 0.5, 34.4, {0.70, 0.78, 0.85}},
    {"Signal Bloom-10", "gas", 16.1, 5.0e-4, 0.3, 41.3, {0.85, 0.72, 0.58}},
};

static const double GOLDEN_ANGLE = 2.399963229728653;

// Circular orbits around the origin, spread by the golden angle and slightly inclined.
static std::pair<Vec3s, Vec3s> circular_planet_orbits(const Doubles& radii, double central_mass_,
                                                      double inclination_step_deg = 2.0) {
    if (!(central_mass_ > 0.0) || !std::isfinite(central_mass_))
        throw std::invalid_argument("Circular orbit central mass must be finite and positive.");
    Vec3s pos, vel;
    for (size_t i = 0; i < radii.size(); ++i) {
        if (!(radii[i] > 0.0) || !std::isfinite(radii[i]))
            throw std::invalid_argument("Circular orbit radius must be finite and positive.");
        double angle = static_cast<double>(i) * GOLDEN_ANGLE;
        double inclination = (static_cast<double>(i) - 4.5) * inclination_step_deg * PI / 180.0;
        Vec3 radial{std::cos(angle), std::sin(angle) * std::cos(inclination),
                    std::sin(angle) * std::sin(inclination)};
        Vec3 tangent{-std::sin(angle), std::cos(angle) * std::cos(inclination),
                     std::cos(angle) * std::sin(inclination)};
        pos.push_back(radii[i] * radial);
        vel.push_back(std::sqrt(G * central_mass_ / radii[i]) * tangent);
    }
    return {pos, vel};
}

static Rgb main_sequence_color(double mass) {
    if (mass < 0.45) return {1.0, 0.32, 0.12};
    if (mass < 0.8) return {1.0, 0.66, 0.38};
    if (mass < 1.1) return {1.0, 0.91, 0.72};
    return {0.66, 0.78, 1.0};
}

static double stellar_radius_au(StellarType type, double mass) {
    switch (type) {
        case StellarType::BrownDwarf:
            return 0.10 * SUN_RADIUS_AU * std::pow(std::max(mass, 1e-6) / 0.055, 0.1);
        case StellarType::RedGiant:
            return 25.0 * SUN_RADIUS_AU * std::pow(std::max(mass, 1e-6) / 1.2, 0.7);
        case StellarType::NeutronStar:
        case StellarType::Pulsar:
            return (12.0 * 1000.0 / AU_METERS) * std::pow(std::max(mass, 1e-6) / 1.4, -1.0 / 3.0);
        case StellarType::MainSequence:
        case StellarType::Count: return SUN_RADIUS_AU * std::pow(std::max(mass, 1e-6), 0.8);
    }
    return SUN_RADIUS_AU;
}

static double stellar_surface_temperature(StellarType type, double mass) {
    switch (type) {
        case StellarType::BrownDwarf:
            return std::clamp(1300.0 * std::pow(std::max(mass, 1e-6) / 0.055, 0.4), 600.0, 2600.0);
        case StellarType::RedGiant:
            return 3600.0 * std::pow(std::max(mass, 1e-6) / 1.2, 0.03);
        case StellarType::NeutronStar: return 12000.0;
        case StellarType::Pulsar: return 18000.0;
        case StellarType::MainSequence:
        case StellarType::Count:
            return SUN_TEMPERATURE_K * std::pow(std::max(mass, 1e-6), 0.475);
    }
    return SUN_TEMPERATURE_K;
}

static double stellar_luminosity(StellarType type, double mass, double radius_au) {
    double radius_solar = std::max(radius_au / SUN_RADIUS_AU, 1e-12);
    switch (type) {
        // Compact-remnant output is a tunable cooling/spin-down proxy, scaled by mass and emitting area.
        case StellarType::NeutronStar:
            return 0.02 * std::pow(std::max(mass, 1e-6) / 1.4, 1.5) *
                   std::pow(radius_solar / (12.0 * 1000.0 / AU_METERS / SUN_RADIUS_AU), 2.0);
        case StellarType::Pulsar:
            return 0.05 * std::pow(std::max(mass, 1e-6) / 1.4, 2.0) *
                   std::pow(radius_solar / (12.0 * 1000.0 / AU_METERS / SUN_RADIUS_AU), 2.0);
        case StellarType::BrownDwarf:
        case StellarType::RedGiant:
        case StellarType::MainSequence:
        case StellarType::Count: {
            double temperature_ratio = stellar_surface_temperature(type, mass) / SUN_TEMPERATURE_K;
            return radius_solar * radius_solar * std::pow(temperature_ratio, 4.0);
        }
    }
    return 0.0;
}

static double density_for_radius(double mass, double radius_au) {
    double radius_m = radius_au * AU_METERS;
    double mass_kg = mass * SOLAR_MASS_KG;
    double density_kg_m3 = mass_kg / ((4.0 / 3.0) * PI * radius_m * radius_m * radius_m);
    return density_kg_m3 / 1000.0;
}

static double volume_km3_for_radius(double radius_au) {
    double radius_km = radius_au * AU_METERS / 1000.0;
    return (4.0 / 3.0) * PI * radius_km * radius_km * radius_km;
}

struct SystemRecipe {
    int planet_count = 0;
    double inner_orbit = 0.0, outer_orbit = 0.0, proxy_mass = 0.0;
    uint64_t seed = 0;
};

// ---------- world state (filled in init_world) ----------

static std::vector<double> star_masses, star_densities, star_luminosities;
static Vec3s star_positions, star_velocities;
static std::vector<Rgb> star_colors;
static std::vector<StellarType> star_types;

static std::vector<std::string> planet_names, planet_types;
static std::vector<double> planet_rotation_period_hours, planet_masses, planet_densities,
    planet_orbit_radii;
static std::vector<Rgb> planet_colors;
static Vec3s planet_positions, planet_velocities;

static std::vector<std::string> moon_names, moon_types;
static std::vector<double> moon_rotation_period_hours, moon_masses, moon_densities,
    moon_orbit_radii;
static std::vector<Rgb> moon_colors;
static Vec3s moon_positions, moon_velocities;

static std::vector<std::string> system_names = {
    "The Trinary",   "Neonwake",   "Glass Meridian",    "Rustbelt Reach", "Blue Static",
    "Ghostline",     "Chrome Orchard", "Nightmarket",   "The Major Leagues",
};
static const std::vector<std::string> CYBERPUNK_PLANET_NAMES = {
    "Blackglass", "Ghostwire", "Neon Scar", "Null Harbor", "Chrome Tide", "Afterglow",
    "Wire Saint", "Phantom Grid", "Redline", "Signal Bloom", "Velvet Engine", "Static Eden",
};
static const std::vector<std::string> CYBERPUNK_MOON_NAMES = {
    "Chrome Shard", "Dead Channel", "Glitchlight", "Copper Wraith",
    "Hollow Signal", "Night Bloom", "Silver Static", "Ghost Relay",
};

static std::string cyberpunk_planet_name(int system_index, int ordinal) {
    const std::string& codename =
        CYBERPUNK_PLANET_NAMES[static_cast<size_t>(ordinal + system_index * 3) %
                               CYBERPUNK_PLANET_NAMES.size()];
    return system_names[system_index] + " " + codename + "-" + std::to_string(ordinal + 1);
}

static std::string cyberpunk_moon_name(const std::string& parent_name, int ordinal) {
    const std::string& codename =
        CYBERPUNK_MOON_NAMES[static_cast<size_t>(ordinal) % CYBERPUNK_MOON_NAMES.size()];
    return parent_name + " / " + codename + "-" + std::to_string(ordinal + 1);
}

static std::vector<std::vector<int>> system_star_indices, system_planet_indices;
static std::vector<int> moon_parent_planet_indices;
static std::vector<int> moon_parent_body_indices;
static std::vector<std::vector<int>> planet_moon_indices;
static std::vector<int> body_system;
static std::vector<SystemRecipe> system_recipes;
static std::vector<int> system_proxy_planet_indices;
static std::vector<unsigned char> system_generated;
static std::vector<unsigned char> initial_system_generated;
static Doubles initial_system_proxy_masses;

static std::vector<float> body_color_array;
static std::vector<std::array<float, 3>> linear_body_colors;
static Doubles body_albedos;
static Doubles masses, densities, volumes_km3, collision_radii;
static Doubles body_specific_internal_energy;
static Vec3s positions, velocities;
static std::vector<std::string> star_names, body_names;

static Doubles star_rotation_period_years, planet_rotation_period_years, rotation_period_years,
    rotation_phases;
static Vec3s rotation_axes;

static const double MIN_MASS_SOLAR = 1e-12;
static const double MIN_VOLUME_KM3 = 1e-12;
static const double MIN_ROTATION_PERIOD_DAYS = 0.01;

static std::vector<Rgb> body_colors;
static Doubles body_is_star, body_is_gas, body_seeds, body_oblateness, body_roughness;

static Vec3s initial_positions, initial_velocities;
static Doubles initial_masses, initial_volumes_km3, initial_rotation_period_years, initial_rotation_phases;
static std::vector<unsigned char> body_active, body_is_proxy, initial_body_active, initial_body_is_proxy;
static std::vector<int> body_merged_into;
static Vec3s initial_rotation_axes;
static Doubles initial_star_masses, initial_star_densities, initial_star_luminosities,
    initial_star_rotation_period_years, initial_planet_masses, initial_planet_densities,
    initial_planet_rotation_period_hours, initial_moon_masses, initial_moon_densities,
    initial_moon_rotation_period_hours, initial_moon_orbit_radii, initial_body_albedos,
    initial_body_is_gas;
static std::vector<std::string> initial_body_names, initial_star_names, initial_planet_names, initial_moon_names;
static std::vector<std::string> initial_planet_types;
static std::vector<Rgb> initial_body_colors, initial_star_colors, initial_planet_colors, initial_moon_colors;
static std::vector<float> initial_body_color_array;
static std::vector<std::array<float, 3>> initial_linear_body_colors;
static double simulation_years = 0.0;
static double radiated_energy = 0.0;
static double thermal_floor_energy_added = 0.0;
static double collision_energy_residual = 0.0;
static bool atmospheres_initialized = false;
static bool streamed_state_changed = false;
static std::vector<int> active_physics_bodies, rendered_star_indices, rendered_planet_indices,
    rendered_body_indices;
static std::array<std::vector<int>, STAR_TYPE_COUNT> rendered_stars_by_type;
static std::vector<int> active_relativistic_bodies;
static int active_generated_system = -1;

static Vec3 weighted_average(const Vec3s& values, const Doubles& weights, const std::vector<int>& idx) {
    Vec3 sum;
    double total = 0.0;
    for (int i : idx) {
        sum += values[i] * weights[i];
        total += weights[i];
    }
    return sum / total;
}

static void capture_initial_state() {
    initial_positions = positions;
    initial_velocities = velocities;
    initial_masses = masses;
    initial_volumes_km3 = volumes_km3;
    initial_rotation_period_years = rotation_period_years;
    initial_rotation_phases = rotation_phases;
    initial_body_active = body_active;
    initial_body_is_proxy = body_is_proxy;
    initial_rotation_axes = rotation_axes;
    initial_body_is_gas = body_is_gas;
    initial_planet_types = planet_types;
    initial_body_names = body_names;
    initial_body_colors = body_colors;
    initial_body_color_array = body_color_array;
    initial_linear_body_colors = linear_body_colors;
    initial_body_albedos = body_albedos;
    initial_star_names = star_names;
    initial_star_masses = star_masses;
    initial_star_densities = star_densities;
    initial_star_luminosities = star_luminosities;
    initial_star_colors = star_colors;
    initial_star_rotation_period_years = star_rotation_period_years;
    initial_planet_names = planet_names;
    initial_planet_masses = planet_masses;
    initial_planet_densities = planet_densities;
    initial_planet_colors = planet_colors;
    initial_planet_rotation_period_hours = planet_rotation_period_hours;
    initial_moon_names = moon_names;
    initial_moon_masses = moon_masses;
    initial_moon_densities = moon_densities;
    initial_moon_colors = moon_colors;
    initial_moon_rotation_period_hours = moon_rotation_period_hours;
    initial_moon_orbit_radii = moon_orbit_radii;
    initial_system_generated = system_generated;
    initial_system_proxy_masses.clear();
    for (const SystemRecipe& recipe : system_recipes)
        initial_system_proxy_masses.push_back(recipe.proxy_mass);
}

static void update_body_physics(int body_index = -1);
static void stream_system_planets(int system_index, bool generate);

static void init_world() {
    // ---- central trinary ----
    for (const auto& row : TRINARY_STAR_TABLE) {
        star_masses.push_back(row.mass);
        star_densities.push_back(row.density);
        star_positions.push_back(row.position);
        star_velocities.push_back(row.velocity);
        star_colors.push_back(row.color);
        star_types.push_back(StellarType::MainSequence);
        star_luminosities.push_back(stellar_luminosity(StellarType::MainSequence, row.mass,
                                                       stellar_radius_au(StellarType::MainSequence, row.mass)));
    }

   
    for (const auto& row : TRINARY_PLANET_TABLE) {
        planet_names.push_back(system_names[0] + " " + row.name);
        planet_types.push_back(row.type);
        planet_rotation_period_hours.push_back(row.rotation_period_h);
        planet_masses.push_back(row.mass);
        planet_densities.push_back(row.density);
        planet_orbit_radii.push_back(row.orbit_radius);
        planet_colors.push_back(row.color);
    }

    double trinary_mass = 0.0;
    Vec3 trinary_center, trinary_velocity;
    for (size_t i = 0; i < star_masses.size(); ++i) {
        trinary_mass += star_masses[i];
        trinary_center += star_masses[i] * star_positions[i];
        trinary_velocity += star_masses[i] * star_velocities[i];
    }
    trinary_center /= trinary_mass;
    trinary_velocity /= trinary_mass;
    auto [trinary_offsets, trinary_orbit_velocities] =
        circular_planet_orbits(planet_orbit_radii, trinary_mass, 2.0);
    for (size_t i = 0; i < trinary_offsets.size(); ++i) {
        planet_positions.push_back(trinary_center + trinary_offsets[i]);
        planet_velocities.push_back(trinary_velocity + trinary_orbit_velocities[i]);
    }

    // ============================================================
    // OUTER STAR SYSTEMS
    // Random single stars with planets on circular orbits around the trinary's
    // centre of mass, plus one distant binary ("The Major Leagues").
    // ============================================================
    for (int i = 0; i < static_cast<int>(star_masses.size()); ++i)
        system_star_indices.push_back({});
    system_star_indices.clear();
    system_planet_indices.clear();
    {
        std::vector<int> s, p;
        for (int i = 0; i < static_cast<int>(star_masses.size()); ++i) s.push_back(i);
        for (int i = 0; i < static_cast<int>(planet_masses.size()); ++i) p.push_back(i);
        system_star_indices.push_back(s);
        system_planet_indices.push_back(p);
        system_recipes.push_back({});
        system_proxy_planet_indices.push_back(-1);
        system_generated.push_back(1);
    }

    double central_mass = 0.0;
    Vec3 central_position, central_velocity;
    {
        Doubles base_masses = star_masses;
        base_masses.insert(base_masses.end(), planet_masses.begin(), planet_masses.end());
        Vec3s base_positions = star_positions, base_velocities = star_velocities;
        base_positions.insert(base_positions.end(), planet_positions.begin(), planet_positions.end());
        base_velocities.insert(base_velocities.end(), planet_velocities.begin(), planet_velocities.end());
        for (size_t i = 0; i < base_masses.size(); ++i) {
            central_mass += base_masses[i];
            central_position += base_masses[i] * base_positions[i];
            central_velocity += base_masses[i] * base_velocities[i];
        }
        central_position /= central_mass;
        central_velocity /= central_mass;
    }

    Rng system_rng(20261109);
    int next_planet_slot = static_cast<int>(planet_names.size());

    for (size_t system_index = 1; system_index < system_names.size(); ++system_index) {
        const std::string& system_name = system_names[system_index];
        Vec3 direction = system_rng.normal3();
        direction /= norm(direction);

        Vec3 reference{0.0, 1.0, 0.0};
        Vec3 tangent = cross(direction, reference);
        if (norm(tangent) < 1e-8) {
            reference = {1.0, 0.0, 0.0};
            tangent = cross(direction, reference);
        }
        tangent /= norm(tangent);

        bool is_major_leagues = system_name == "The Major Leagues";

        double distance = is_major_leagues ? 400.0 : system_rng.uniform(25.0, 200.0);
        Vec3 system_position = central_position + direction * distance;
        Vec3 system_velocity = central_velocity + tangent * std::sqrt(G * central_mass / distance);

        StellarType type = StellarType::MainSequence;
        if (system_name == "Neonwake") type = StellarType::BrownDwarf;
        else if (system_name == "Glass Meridian") type = StellarType::RedGiant;
        else if (system_name == "Rustbelt Reach") type = StellarType::NeutronStar;
        else if (system_name == "Blue Static") type = StellarType::Pulsar;
        double star_mass = is_major_leagues
                               ? 2.0
                               : type == StellarType::BrownDwarf
                                     ? 0.055
                                     : type == StellarType::RedGiant
                                           ? 1.2
                                           : type == StellarType::NeutronStar || type == StellarType::Pulsar
                                                 ? 1.4
                                                 : std::exp(system_rng.uniform(std::log(0.2), std::log(1.4)));
        double star_radius = stellar_radius_au(type, star_mass);
        double companion_mass = is_major_leagues ? 1.6 : 0.0;
        double planet_central_mass = star_mass + companion_mass;

        int first_star_index = static_cast<int>(star_masses.size());

        Vec3 primary_position, primary_velocity;
        double binary_separation = 0.50, relative_speed = 0.0;
        Vec3 binary_normal;
        if (is_major_leagues) {
            binary_normal = cross(direction, tangent);
            binary_normal /= norm(binary_normal);
            relative_speed = std::sqrt(G * planet_central_mass / binary_separation);

            primary_position =
                system_position - (companion_mass / planet_central_mass) * binary_separation * tangent;
            primary_velocity =
                system_velocity - (companion_mass / planet_central_mass) * relative_speed * binary_normal;
        } else {
            primary_position = system_position;
            primary_velocity = system_velocity;
        }

        star_masses.push_back(star_mass);
        star_densities.push_back(density_for_radius(star_mass, star_radius));
        star_positions.push_back(primary_position);
        star_velocities.push_back(primary_velocity);
        star_colors.push_back(type == StellarType::MainSequence
                                  ? main_sequence_color(star_mass)
                                  : type == StellarType::BrownDwarf
                                        ? Rgb{0.78, 0.25, 0.08}
                                        : type == StellarType::RedGiant
                                              ? Rgb{1.0, 0.30, 0.08}
                                              : Rgb{0.72, 0.86, 1.0});
        star_types.push_back(type);
        star_luminosities.push_back(stellar_luminosity(type, star_mass, star_radius));

        int planet_count;
        double inner_radius, outer_radius;
        if (is_major_leagues) {
            star_masses.push_back(companion_mass);
            star_densities.push_back(density_for_radius(companion_mass,
                                                        stellar_radius_au(StellarType::MainSequence, companion_mass)));
            star_positions.push_back(system_position +
                                     (star_mass / planet_central_mass) * binary_separation * tangent);
            star_velocities.push_back(system_velocity +
                                      (star_mass / planet_central_mass) * relative_speed * binary_normal);
            star_colors.push_back({1.0, 0.66, 0.38});
            star_types.push_back(StellarType::MainSequence);
            double companion_radius = stellar_radius_au(StellarType::MainSequence, companion_mass);
            star_luminosities.push_back(
                stellar_luminosity(StellarType::MainSequence, companion_mass, companion_radius));
            system_star_indices.push_back({first_star_index, first_star_index + 1});
            planet_count = 7;
            inner_radius = 0.55;
            outer_radius = 4.0;
        } else {
            system_star_indices.push_back({first_star_index});
            planet_count = system_rng.integers(2, 9);
            inner_radius = system_rng.uniform(0.08, 0.18);
            outer_radius = system_rng.uniform(0.8, 3.0);
        }

        inner_radius = std::max(inner_radius, 2.5 * star_radius / 3.0);
        SystemRecipe recipe;
        recipe.planet_count = planet_count;
        recipe.inner_orbit = inner_radius * 3.0;
        recipe.outer_orbit = outer_radius * 3.0 * 1.08;
        recipe.proxy_mass = planet_count * 1e-4;
        recipe.seed = 20261222 + 977 * system_index;
        system_recipes.push_back(recipe);
        std::vector<int> this_system_planets;
        int first_planet_slot = next_planet_slot;
        for (int k = 0; k < planet_count; ++k) this_system_planets.push_back(next_planet_slot++);
        system_proxy_planet_indices.push_back(first_planet_slot);
        system_planet_indices.push_back(this_system_planets);
        system_generated.push_back(0);
    }

  NUM_STARS = static_cast<int>(star_masses.size());

    NUM_PLANETS = 0;
       for (const auto& slots : system_planet_indices)
    NUM_PLANETS += static_cast<int>(slots.size());

// Allocate moon slots and establish parent mappings.
    moon_parent_planet_indices.clear();
    planet_moon_indices.assign(NUM_PLANETS, {});

       for (int planet = 0; planet < NUM_PLANETS; ++planet) {
    // Initially, assign either one or two moons per planet.
    const int moon_count = 1 + (planet % 2);

       for (int j = 0; j < moon_count; ++j) {
        const int moon = static_cast<int>(moon_parent_planet_indices.size());

        moon_parent_planet_indices.push_back(planet);
        planet_moon_indices[planet].push_back(moon);
       }
    }

    NUM_MOONS = static_cast<int>(moon_parent_planet_indices.size());
    moon_parent_body_indices.resize(NUM_MOONS);
    for (int moon = 0; moon < NUM_MOONS; ++moon)
        moon_parent_body_indices[moon] = NUM_STARS + moon_parent_planet_indices[moon];

    NUM_BODIES = NUM_STARS + NUM_PLANETS + NUM_MOONS;
    planet_names.resize(NUM_PLANETS);
    planet_types.resize(NUM_PLANETS);
    planet_rotation_period_hours.resize(NUM_PLANETS, 0.0);
    planet_masses.resize(NUM_PLANETS, 0.0);
    planet_densities.resize(NUM_PLANETS, 0.0);
    planet_orbit_radii.resize(NUM_PLANETS, 0.0);
    planet_colors.resize(NUM_PLANETS, Rgb{});
    planet_positions.resize(NUM_PLANETS);
    planet_velocities.resize(NUM_PLANETS);
    for (size_t system = 1; system < system_planet_indices.size(); ++system)
        for (size_t ordinal = 0; ordinal < system_planet_indices[system].size(); ++ordinal)
            planet_names[system_planet_indices[system][ordinal]] =
                cyberpunk_planet_name(static_cast<int>(system), static_cast<int>(ordinal));
    moon_names.resize(NUM_MOONS);
    moon_types.resize(NUM_MOONS);
    moon_rotation_period_hours.resize(NUM_MOONS, 0.0);
    moon_masses.resize(NUM_MOONS, 0.0);
    moon_densities.resize(NUM_MOONS, 0.0);
    moon_orbit_radii.resize(NUM_MOONS, 0.0);
    moon_colors.resize(NUM_MOONS, Rgb{});
    moon_positions.resize(NUM_MOONS);
    moon_velocities.resize(NUM_MOONS);
    for (int moon = 0; moon < NUM_MOONS; ++moon) {
        int parent = moon_parent_planet_indices[moon];
        const auto& siblings = planet_moon_indices[parent];
        auto sibling = std::find(siblings.begin(), siblings.end(), moon);
        moon_names[moon] =
            cyberpunk_moon_name(planet_names[parent], static_cast<int>(sibling - siblings.begin()));
    }
    if (NUM_STARS > MAX_STAR_LIGHTS)
        throw std::runtime_error("At most " + std::to_string(MAX_STAR_LIGHTS) +
                                 " stars can be used as shader light sources.");

    // Stars first, then planets, in one gravitational system with zero total momentum.
   masses = star_masses;
   masses.insert(masses.end(), planet_masses.begin(), planet_masses.end());
   masses.insert(masses.end(), moon_masses.begin(), moon_masses.end());

   densities = star_densities;
   densities.insert(densities.end(), planet_densities.begin(), planet_densities.end());
   densities.insert(densities.end(), moon_densities.begin(), moon_densities.end());

   positions = star_positions;
   positions.insert(positions.end(), planet_positions.begin(), planet_positions.end());
   positions.insert(positions.end(), moon_positions.begin(), moon_positions.end());

   velocities = star_velocities;
   velocities.insert(velocities.end(), planet_velocities.begin(), planet_velocities.end());
   velocities.insert(velocities.end(), moon_velocities.begin(), moon_velocities.end());
    body_active.assign(NUM_BODIES, 0);
    body_is_proxy.assign(NUM_BODIES, 0);
    body_merged_into.assign(NUM_BODIES, -1);
    for (int i = 0; i < NUM_STARS; ++i) body_active[i] = 1;
    for (int planet : system_planet_indices[0]) body_active[NUM_STARS + planet] = 1;
    // Outer systems start with a temporary proxy before their deterministic bodies are expanded.
    for (size_t s = 1; s < system_planet_indices.size(); ++s) {
        const auto& recipe = system_recipes[s];
        const auto& slots = system_planet_indices[s];
        int proxy = NUM_STARS + system_proxy_planet_indices[s];
        Rng proxy_rng(recipe.seed);
        Doubles weights(slots.size()), orbits(slots.size());
        double weight_sum = 0.0, host_mass = 0.0;
        for (size_t k = 0; k < slots.size(); ++k) {
            double type_weight = k % 3 == 0 ? 1.0 : (k % 3 == 1 ? 2.5 : 1.6);
            weights[k] = type_weight * proxy_rng.uniform(0.7, 1.3);
            weight_sum += weights[k];
            double fraction = slots.size() > 1 ? static_cast<double>(k) / (slots.size() - 1) : 0.0;
            orbits[k] = recipe.inner_orbit * std::pow(recipe.outer_orbit / recipe.inner_orbit, fraction);
        }
        for (int star : system_star_indices[s]) host_mass += masses[star];
        auto [offsets, orbit_velocities] = circular_planet_orbits(orbits, host_mass);
        Vec3 proxy_offset, proxy_velocity;
        for (size_t k = 0; k < slots.size(); ++k) {
            proxy_offset += (weights[k] / weight_sum) * offsets[k];
            proxy_velocity += (weights[k] / weight_sum) * orbit_velocities[k];
        }
        masses[proxy] = recipe.proxy_mass;
        positions[proxy] = weighted_average(positions, masses, system_star_indices[s]) + proxy_offset;
        velocities[proxy] = weighted_average(velocities, masses, system_star_indices[s]) + proxy_velocity;
        body_active[proxy] = 1;
        body_is_proxy[proxy] = 1;
        const int proxy_planet = system_proxy_planet_indices[s];
        planet_names[proxy_planet] = system_names[s] + " planetary mass proxy";
        planet_types[proxy_planet] = "proxy";
        planet_masses[proxy_planet] = recipe.proxy_mass;
        planet_densities[proxy_planet] = 1.0;
        planet_orbit_radii[proxy_planet] = 0.0;
        planet_colors[proxy_planet] = Rgb{0.36, 0.52, 0.66};
    }
    {
        Vec3 momentum;
        double total_mass = 0.0;
        for (int i = 0; i < NUM_BODIES; ++i) {
            momentum += masses[i] * velocities[i];
            total_mass += masses[i];
        }
        for (auto& v : velocities) v -= momentum / total_mass;
    }

    star_names.assign(NUM_STARS, "");
    for (size_t s = 0; s < system_names.size(); ++s) {
        const auto& star_indices = system_star_indices[s];
        for (size_t k = 0; k < star_indices.size(); ++k) {
            std::string suffix = star_indices.size() > 1 ? std::string(" ") + char('A' + k) : "";
            star_names[star_indices[k]] = system_names[s] + " Star" + suffix;
        }
    }
    body_names = star_names;
    body_names.insert(body_names.end(), planet_names.begin(), planet_names.end());
    body_names.insert(body_names.end(), moon_names.begin(), moon_names.end());
           for (size_t s = 1; s < system_proxy_planet_indices.size(); ++s)
    body_names[NUM_STARS + system_proxy_planet_indices[s]] =
        system_names[s] + " planetary mass proxy";

    // ============================================================
    // SPIN
    // ============================================================
    Rng rotation_rng(20261119);
    for (int i = 0; i < NUM_STARS; ++i) {
        double period_days = std::clamp(25.0 / std::sqrt(masses[i]), 5.0, 60.0);
        if (star_types[i] == StellarType::BrownDwarf) period_days = 0.5;
        else if (star_types[i] == StellarType::RedGiant) period_days = 100.0;
        else if (star_types[i] == StellarType::NeutronStar) period_days = 1.0 / 86400.0;
        else if (star_types[i] == StellarType::Pulsar) period_days = 0.1 / 86400.0;
        star_rotation_period_years.push_back(period_days / DAYS_PER_YEAR);
    }
    for (double hours : planet_rotation_period_hours)
    planet_rotation_period_years.push_back(
        hours > 0.0 ? hours / (24.0 * DAYS_PER_YEAR) : 1.0);

    rotation_period_years = star_rotation_period_years;
    rotation_period_years.insert(
    rotation_period_years.end(),
    planet_rotation_period_years.begin(),
    planet_rotation_period_years.end());

// Reserve one rotation period for every moon.
// Actual values will be assigned when each moon is generated.
    for (int i = 0; i < NUM_MOONS; ++i)
    rotation_period_years.push_back(1.0);

    for (int i = 0; i < NUM_BODIES; ++i) rotation_phases.push_back(rotation_rng.uniform(0.0, 2.0 * PI));
    rotation_axes.assign(NUM_BODIES, Vec3{});

    for (int star_index = 0; star_index < NUM_STARS; ++star_index) {
        Vec3 axis = rotation_rng.normal3();
        rotation_axes[star_index] = axis / norm(axis);
    }

    // Planet spin axes: tilted up to 30 degrees from the orbit normal.
    for (size_t system_index = 0; system_index < system_planet_indices.size(); ++system_index) {
        if (!system_generated[system_index]) continue;
        const auto& star_indices = system_star_indices[system_index];
        Vec3 system_center = weighted_average(positions, masses, star_indices);
        Vec3 system_velocity = weighted_average(velocities, masses, star_indices);

        for (int planet_index : system_planet_indices[system_index]) {
            int body_index = NUM_STARS + planet_index;
            Vec3 relative_position = positions[body_index] - system_center;
            Vec3 relative_velocity = velocities[body_index] - system_velocity;
            Vec3 orbit_normal = cross(relative_position, relative_velocity);
            orbit_normal /= norm(orbit_normal);

            Vec3 reference{1.0, 0.0, 0.0};
            if (std::fabs(dot(orbit_normal, reference)) > 0.9) reference = {0.0, 0.0, 1.0};
            Vec3 tangent = cross(orbit_normal, reference);
            tangent /= norm(tangent);
            Vec3 bitangent = cross(orbit_normal, tangent);

            double tilt = rotation_rng.uniform(0.0, 30.0 * PI / 180.0);
            double azimuth = rotation_rng.uniform(0.0, 2.0 * PI);
            Vec3 tilt_direction = std::cos(azimuth) * tangent + std::sin(azimuth) * bitangent;
            rotation_axes[body_index] = std::cos(tilt) * orbit_normal + std::sin(tilt) * tilt_direction;
        }
    }

    // ============================================================
    // PHYSICAL RADII
    // Render meshes and collisions both use radii derived from mass and density.
    // ============================================================
    collision_radii.resize(NUM_BODIES);
    volumes_km3.resize(NUM_BODIES);
    for (int i = 0; i < NUM_BODIES; ++i) {
        if (!body_active[i] || body_is_proxy[i]) continue;
        collision_radii[i] = sphere_radius_au(masses[i], densities[i]);
        double r_km = collision_radii[i] * AU_METERS / 1000.0;
        volumes_km3[i] = (4.0 / 3.0) * PI * r_km * r_km * r_km;
    }
    for (size_t system = 1; system < system_proxy_planet_indices.size(); ++system) {
        const int proxy = NUM_STARS + system_proxy_planet_indices[system];
        densities[proxy] = 1.0;
        collision_radii[proxy] = sphere_radius_au(masses[proxy], densities[proxy]);
        volumes_km3[proxy] = volume_km3_for_radius(collision_radii[proxy]);
    }
    body_colors = star_colors;
    body_colors.insert(body_colors.end(), planet_colors.begin(), planet_colors.end());
    body_colors.insert(body_colors.end(), moon_colors.begin(), moon_colors.end());
    for (size_t system = 1; system < system_proxy_planet_indices.size(); ++system) {
        const int proxy = NUM_STARS + system_proxy_planet_indices[system];
        body_colors[proxy] = Rgb{0.36, 0.52, 0.66};
    }

    collision_visual_state.assign(NUM_BODIES, CollisionVisualState{});
    body_is_star.assign(NUM_BODIES, 0.0);
    for (int i = 0; i < NUM_STARS; ++i) body_is_star[i] = 1.0;
    body_is_gas.assign(NUM_BODIES, 0.0);
    for (int i = 0; i < NUM_PLANETS; ++i)
        body_is_gas[NUM_STARS + i] = planet_types[i] == "gas" ? 1.0 : 0.0;
    for (size_t system = 1; system < system_proxy_planet_indices.size(); ++system)
        body_is_gas[NUM_STARS + system_proxy_planet_indices[system]] = 0.0;

    Rng shape_rng(777);
    body_seeds.resize(NUM_BODIES);
    for (auto& s : body_seeds) s = shape_rng.uniform(0.0, 100.0);
    body_oblateness.assign(NUM_BODIES, 0.0);
    body_roughness.assign(NUM_BODIES, 0.0);

       for (int planet_index = 0; planet_index < static_cast<int>(planet_types.size()); ++planet_index) {
        int body_index = NUM_STARS + planet_index;
        if (planet_types[planet_index] == "gas") {
            // Faster spin -> flatter planet.
            double period_hours = planet_rotation_period_hours[planet_index];
            body_oblateness[body_index] = std::clamp(1.0 / period_hours, 0.03, 0.12);
        } else {
            body_roughness[body_index] = shape_rng.uniform(0.03, 0.10);
        }
    }
    for (size_t system = 1; system < system_proxy_planet_indices.size(); ++system) {
        const int proxy = NUM_STARS + system_proxy_planet_indices[system];
        body_oblateness[proxy] = 0.0;
        body_roughness[proxy] = 0.0;
    }

    // ============================================================
    // CENTRAL SYSTEM MOONS
    // Initialize the moons of the already-generated trinary planets.
    // ============================================================

    double central_planet_mass = 0.0;
    double central_host_mass = 0.0;

    for (int planet : system_planet_indices[0])
        central_planet_mass += masses[NUM_STARS + planet];

    for (int star : system_star_indices[0])
        central_host_mass += masses[star];

    // Keep the original combined planet mass as the planet-plus-moon budget.
    const double planet_mass_budget = central_planet_mass / 1.001;
    const double total_moon_mass_budget = central_planet_mass - planet_mass_budget;
    double adjusted_planet_mass_sum = 0.0;
    for (int planet : system_planet_indices[0]) {
        const int body = NUM_STARS + planet;
        masses[body] /= 1.001;
        planet_masses[planet] = masses[body];
        collision_radii[body] = sphere_radius_au(masses[body], densities[body]);
        volumes_km3[body] = volume_km3_for_radius(collision_radii[body]);
        adjusted_planet_mass_sum += masses[body];
    }

    for (int planet : system_planet_indices[0]) {
        const int planet_body = NUM_STARS + planet;
        const auto& moons = planet_moon_indices[planet];

        if (moons.empty())
            continue;

        const double parent_mass = masses[planet_body];

        const double moon_mass_per_body =
            total_moon_mass_budget *
            (parent_mass / adjusted_planet_mass_sum) /
            static_cast<double>(moons.size());

        const double hill_radius =
            planet_orbit_radii[planet] *
            std::cbrt(parent_mass / (3.0 * central_host_mass));

        const Vec3 parent_reference_position = positions[planet_body];
        const Vec3 parent_reference_velocity = velocities[planet_body];

        Vec3 weighted_position_offset;
        Vec3 weighted_velocity_offset;
        double total_moon_mass = 0.0;

        for (size_t moon_orbit = 0; moon_orbit < moons.size(); ++moon_orbit) {
            const int moon = moons[moon_orbit];
            const int moon_body = NUM_STARS + NUM_PLANETS + moon;

            const double moon_radius =
                std::max(3.0 * collision_radii[planet_body],
                         (0.18 + 0.18 * static_cast<double>(moon_orbit)) * hill_radius);

            const double angle = rotation_rng.uniform(0.0, 2.0 * PI);

            // Construct the moon's orbital plane from the planet's spin axis.
            Vec3 normal = rotation_axes[planet_body];

            Vec3 reference = std::abs(normal.y) < 0.9
                                 ? Vec3{0.0, 1.0, 0.0}
                                 : Vec3{1.0, 0.0, 0.0};

            Vec3 tangent = cross(normal, reference);
            tangent /= norm(tangent);

            Vec3 bitangent = cross(normal, tangent);

            Vec3 radial =
                std::cos(angle) * tangent +
                std::sin(angle) * bitangent;

            Vec3 orbital_direction = cross(normal, radial);

            const Vec3 relative_position = moon_radius * radial;

            const double orbital_speed =
                std::sqrt(G * (parent_mass + moon_mass_per_body) /
                          moon_radius);

            const Vec3 relative_velocity =
                orbital_speed * orbital_direction;

            moon_names[moon] =
                cyberpunk_moon_name(planet_names[planet], static_cast<int>(moon_orbit));

            moon_types[moon] = "rocky";
            moon_masses[moon] = moon_mass_per_body;
            moon_densities[moon] = rotation_rng.uniform(2.0, 5.0);
            moon_orbit_radii[moon] = moon_radius;
            moon_rotation_period_hours[moon] =
                rotation_rng.uniform(10.0, 80.0);

            moon_colors[moon] = Rgb{0.72, 0.72, 0.68};

            masses[moon_body] = moon_mass_per_body;
            densities[moon_body] = moon_densities[moon];

            collision_radii[moon_body] =
                sphere_radius_au(moon_mass_per_body, moon_densities[moon]);

            const double radius_km =
                collision_radii[moon_body] * AU_METERS / 1000.0;

            volumes_km3[moon_body] =
                (4.0 / 3.0) * PI *
                radius_km * radius_km * radius_km;

            rotation_period_years[moon_body] =
                moon_rotation_period_hours[moon] /
                (24.0 * DAYS_PER_YEAR);

            rotation_phases[moon_body] =
                rotation_rng.uniform(0.0, 2.0 * PI);

            rotation_axes[moon_body] = normal;

            body_names[moon_body] = moon_names[moon];
            body_colors[moon_body] = moon_colors[moon];

            body_is_star[moon_body] = 0.0;
            body_is_gas[moon_body] = 0.0;
            body_oblateness[moon_body] = 0.0;
            body_roughness[moon_body] =
                shape_rng.uniform(0.03, 0.10);

            body_seeds[moon_body] =
                shape_rng.uniform(0.0, 100.0);

            body_active[moon_body] = 1;
            body_is_proxy[moon_body] = 0;

            // Store relative offsets until the parent recoil is calculated.
            moon_positions[moon] = relative_position;
            moon_velocities[moon] = relative_velocity;

            weighted_position_offset +=
                moon_mass_per_body * relative_position;

            weighted_velocity_offset +=
                moon_mass_per_body * relative_velocity;

            total_moon_mass += moon_mass_per_body;
        }

        // Recoil the parent so the planet-moon barycentre stays at its
        // original system-level position and velocity.
        const double combined_mass = parent_mass + total_moon_mass;

        positions[planet_body] =
            parent_reference_position -
            weighted_position_offset / combined_mass;

        velocities[planet_body] =
            parent_reference_velocity -
            weighted_velocity_offset / combined_mass;

        // Place the moons relative to the recoiling parent.
        for (int moon : moons) {
            const int moon_body = NUM_STARS + NUM_PLANETS + moon;

            positions[moon_body] =
                positions[planet_body] + moon_positions[moon];

            velocities[moon_body] =
                velocities[planet_body] + moon_velocities[moon];

            moon_positions[moon] = positions[moon_body];
            moon_velocities[moon] = velocities[moon_body];
        }
    }

    debris_thermal_state.assign(MAX_DEBRIS_BODIES, DebrisThermalState{});
    debris_spin.assign(MAX_DEBRIS_BODIES, Vec3{});
    const size_t physics_capacity = static_cast<size_t>(NUM_BODIES + MAX_DEBRIS_BODIES);
    positions.resize(physics_capacity);
    velocities.resize(physics_capacity);
    masses.resize(physics_capacity, 0.0);
    densities.resize(physics_capacity, 0.0);
    volumes_km3.resize(physics_capacity, 0.0);
    collision_radii.resize(physics_capacity, 0.0);
    body_active.resize(physics_capacity, 0);
    body_is_proxy.resize(physics_capacity, 0);
    body_specific_internal_energy.assign(NUM_BODIES, 0.0);

    capture_initial_state();
}

// Recompute density and radius from mass and volume (one body, or all by default).
static void update_body_physics(int body_index) {
    int lo = body_index < 0 ? 0 : body_index;
    int hi = body_index < 0 ? NUM_BODIES : body_index + 1;

    for (int i = lo; i < hi; ++i) {
        if (!body_active[i] || body_is_proxy[i]) continue;

        double volume_m3 = volumes_km3[i] * 1e9;

        if (!(volume_m3 > 0.0) || !std::isfinite(volume_m3))
            throw std::invalid_argument("Body volume must be finite and positive.");

        if (!(masses[i] > 0.0) || !std::isfinite(masses[i]))
            throw std::invalid_argument("Body mass must be finite and positive.");

        densities[i] = masses[i] * SOLAR_MASS_KG / volume_m3 / 1000.0;

        double radius_km = std::cbrt(3.0 * volumes_km3[i] / (4.0 * PI));
        collision_radii[i] = radius_km * 1000.0 / AU_METERS;
    }
}

static void refresh_planet_appearance(int planet_index);
static void refresh_moon_appearance(int moon_index);
static void rebuild_atmospheres();
static void invalidate_physics_cache();
static void forget_history(int body_index);

static void clear_streamed_planet(int planet_index) {
    const int body = NUM_STARS + planet_index;

    // Clear the planet's physical state.
    body_active[body] = 0;
    body_is_proxy[body] = 0;
    body_merged_into[body] = -1;
    masses[body] = 0.0;
    densities[body] = 0.0;
    volumes_km3[body] = 0.0;
    collision_radii[body] = 0.0;
    positions[body] = Vec3{};
    velocities[body] = Vec3{};

    rotation_period_years[body] = 1.0;
    rotation_phases[body] = 0.0;
    rotation_axes[body] = Vec3{};

    // Clear the planet's metadata.
    planet_types[planet_index].clear();
    planet_rotation_period_hours[planet_index] = 0.0;
    planet_masses[planet_index] = 0.0;
    planet_densities[planet_index] = 0.0;
    planet_orbit_radii[planet_index] = 0.0;
    planet_colors[planet_index] = Rgb{};

    body_is_gas[body] = 0.0;
    body_oblateness[body] = 0.0;
    body_roughness[body] = 0.0;

    // Clear all moons belonging to this planet.
    for (int moon : planet_moon_indices[planet_index]) {
        const int moon_body = NUM_STARS + NUM_PLANETS + moon;
        moon_parent_body_indices[moon] = body;

        body_active[moon_body] = 0;
        body_is_proxy[moon_body] = 0;
        body_merged_into[moon_body] = -1;
        masses[moon_body] = 0.0;
        densities[moon_body] = 0.0;
        volumes_km3[moon_body] = 0.0;
        collision_radii[moon_body] = 0.0;
        positions[moon_body] = Vec3{};
        velocities[moon_body] = Vec3{};

        rotation_period_years[moon_body] = 1.0;
        rotation_phases[moon_body] = 0.0;
        rotation_axes[moon_body] = Vec3{};

        moon_types[moon].clear();
        moon_masses[moon] = 0.0;
        moon_densities[moon] = 0.0;
        moon_orbit_radii[moon] = 0.0;
        moon_rotation_period_hours[moon] = 0.0;
        moon_colors[moon] = Rgb{};
        moon_positions[moon] = Vec3{};
        moon_velocities[moon] = Vec3{};

        refresh_moon_appearance(moon);

        forget_history(moon_body);
    }

    refresh_planet_appearance(planet_index);
    forget_history(body);
}

static void stream_system_planets(int system_index, bool generate) {
    if (system_index <= 0 || system_index >= static_cast<int>(system_planet_indices.size())) return;
    if (system_generated[system_index] == static_cast<unsigned char>(generate)) return;

    const auto& slots = system_planet_indices[system_index];
    const int proxy_body = NUM_STARS + system_proxy_planet_indices[system_index];
    if (!generate) {
        Vec3 center, center_velocity;
        double proxy_mass = 0.0;
        auto include_in_proxy = [&](int body) {
            if (!body_active[body] || !(masses[body] > 0.0)) return;
            proxy_mass += masses[body];
            center += masses[body] * positions[body];
            center_velocity += masses[body] * velocities[body];
        };
        for (int planet : slots) {
            include_in_proxy(NUM_STARS + planet);
            for (int moon : planet_moon_indices[planet])
                include_in_proxy(NUM_STARS + NUM_PLANETS + moon);
        }
        std::vector<int> system_debris;
        for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
            const int body = debris_body_index(slot);
            if (body_active[body] &&
                debris_thermal_state[static_cast<size_t>(slot)].system_index == system_index) {
                include_in_proxy(body);
                system_debris.push_back(body);
            }
        }
        if (!(proxy_mass > 0.0))
            throw std::runtime_error("Cannot collapse a generated system with no active mass.");
        center /= proxy_mass;
        center_velocity /= proxy_mass;

        for (int planet : slots) {
            for (int moon : planet_moon_indices[planet]) {
                const int moon_body = NUM_STARS + NUM_PLANETS + moon;
                body_active[moon_body] = 0;
                body_is_proxy[moon_body] = 0;
                body_merged_into[moon_body] = -1;
                masses[moon_body] = 0.0;
                densities[moon_body] = 0.0;
                volumes_km3[moon_body] = 0.0;
                collision_radii[moon_body] = 0.0;
                positions[moon_body] = Vec3{};
                velocities[moon_body] = Vec3{};
                rotation_period_years[moon_body] = 1.0;
                rotation_phases[moon_body] = 0.0;
                rotation_axes[moon_body] = Vec3{};
                body_names[moon_body].clear();
                moon_masses[moon] = 0.0;
                moon_densities[moon] = 0.0;
                moon_orbit_radii[moon] = 0.0;
                moon_positions[moon] = Vec3{};
                moon_velocities[moon] = Vec3{};
            }
            clear_streamed_planet(planet);
        }
        for (int body : system_debris) {
            const int slot = body - NUM_BODIES;
            body_active[body] = 0;
            masses[body] = 0.0;
            densities[body] = 0.0;
            volumes_km3[body] = 0.0;
            collision_radii[body] = 0.0;
            positions[body] = Vec3{};
            velocities[body] = Vec3{};
            debris_spin[static_cast<size_t>(slot)] = Vec3{};
            debris_thermal_state[static_cast<size_t>(slot)] = DebrisThermalState{};
        }

        system_recipes[system_index].proxy_mass = proxy_mass;
        masses[proxy_body] = proxy_mass;
        positions[proxy_body] = center;
        velocities[proxy_body] = center_velocity;
        body_active[proxy_body] = 1;
        body_is_proxy[proxy_body] = 1;
        body_names[proxy_body] = system_names[system_index] + " planetary mass proxy";
        densities[proxy_body] = 1.0;
        collision_radii[proxy_body] = sphere_radius_au(proxy_mass, densities[proxy_body]);
        volumes_km3[proxy_body] = volume_km3_for_radius(collision_radii[proxy_body]);
        const int proxy_planet = system_proxy_planet_indices[system_index];
        planet_names[proxy_planet] = body_names[proxy_body];
        planet_types[proxy_planet] = "proxy";
        planet_masses[proxy_planet] = proxy_mass;
        planet_densities[proxy_planet] = densities[proxy_body];
        planet_orbit_radii[proxy_planet] = 0.0;
        planet_colors[proxy_planet] = Rgb{0.36, 0.52, 0.66};
        body_is_gas[proxy_body] = 0.0;
        body_oblateness[proxy_body] = 0.0;
        body_roughness[proxy_body] = 0.0;
        body_colors[proxy_body] = planet_colors[proxy_planet];
        for (int channel = 0; channel < 3; ++channel) {
            const float color = static_cast<float>(body_colors[proxy_body][channel]);
            body_color_array[proxy_body * 3 + channel] = color;
            linear_body_colors[proxy_body][channel] =
                color <= 0.04045f ? color / 12.92f : std::pow((color + 0.055f) / 1.055f, 2.4f);
        }
        body_albedos[proxy_body] =
            (linear_body_colors[proxy_body][0] + linear_body_colors[proxy_body][1] +
             linear_body_colors[proxy_body][2]) /
            3.0;
        forget_history(proxy_body);
        system_generated[system_index] = 0;
    } else {
        // Deterministic generation recreates the proxy mass and recentres it to preserve COM and momentum.
        Vec3 center = positions[proxy_body];
        Vec3 center_velocity = velocities[proxy_body];
        Rng rng(system_recipes[system_index].seed);
        std::vector<double> raw_masses(slots.size());
        double raw_mass_sum = 0.0;
        for (size_t k = 0; k < slots.size(); ++k) {
            double type_weight = k % 3 == 0 ? 1.0 : (k % 3 == 1 ? 2.5 : 1.6);
            raw_masses[k] = type_weight * rng.uniform(0.7, 1.3);
            raw_mass_sum += raw_masses[k];
        }

        Doubles orbits(slots.size());
        const auto& recipe = system_recipes[system_index];
        const double orbit_span = recipe.outer_orbit / recipe.inner_orbit;
        for (size_t k = 0; k < slots.size(); ++k) {
            double fraction = slots.size() > 1 ? static_cast<double>(k) / (slots.size() - 1) : 0.0;
            orbits[k] = recipe.inner_orbit * std::pow(orbit_span, fraction);
        }
        double system_mass = 0.0;
        for (int star : system_star_indices[system_index]) system_mass += masses[star];
        auto [offsets, orbit_velocities] = circular_planet_orbits(orbits, system_mass);

        double assigned_mass = 0.0;
        for (size_t k = 0; k < slots.size(); ++k) {
            const int planet = slots[k];
            const int body = NUM_STARS + planet;
            bool gas = k % 3 == 1;
            bool ice = k % 3 == 2;
            // Reserve 0.1% of the total mass budget for moons.
        const double planet_mass_budget = recipe.proxy_mass / 1.001;
        double planet_mass = k + 1 == slots.size()
                         ? planet_mass_budget - assigned_mass
                         : planet_mass_budget * raw_masses[k] / raw_mass_sum;
            assigned_mass += planet_mass;
            double density = gas ? rng.uniform(0.3, 1.5) : ice ? rng.uniform(1.2, 2.5) : rng.uniform(3.0, 5.5);
            double period_hours = rng.uniform(gas ? 8.0 : 12.0, gas ? 20.0 : 40.0);
            Rgb color = gas ? Rgb{0.78, 0.64, 0.48}
                            : ice ? Rgb{0.48, 0.68, 0.82}
                                  : Rgb{0.68, 0.54, 0.40};

            planet_names[planet] =
                cyberpunk_planet_name(system_index, static_cast<int>(k));
            planet_types[planet] = gas ? "gas" : ice ? "ice" : "rocky";
            planet_rotation_period_hours[planet] = period_hours;
            planet_masses[planet] = planet_mass;
            planet_densities[planet] = density;
            planet_orbit_radii[planet] = orbits[k];
            planet_colors[planet] = color;

            masses[body] = planet_mass;
            densities[body] = density;
            positions[body] = center + offsets[k];
            velocities[body] = center_velocity + orbit_velocities[k];
            body_active[body] = 1;
            body_is_proxy[body] = 0;
            body_names[body] = planet_names[planet];
            body_is_gas[body] = gas ? 1.0 : 0.0;
            rotation_period_years[body] = period_hours / (24.0 * DAYS_PER_YEAR);
            rotation_phases[body] = rng.uniform(0.0, 2.0 * PI);
            Vec3 normal = cross(offsets[k], orbit_velocities[k]);
            rotation_axes[body] = normal / norm(normal);
            body_seeds[body] = rng.uniform(0.0, 100.0);
            body_oblateness[body] = gas ? std::clamp(1.0 / period_hours, 0.03, 0.12) : 0.0;
            body_roughness[body] = gas ? 0.0 : rng.uniform(0.03, 0.10);
            collision_radii[body] = sphere_radius_au(planet_mass, density);
            double radius_km = collision_radii[body] * AU_METERS / 1000.0;
            volumes_km3[body] = (4.0 / 3.0) * PI * radius_km * radius_km * radius_km;
            refresh_planet_appearance(planet);
        }

        // Generate moons around their parent planets.
const double total_moon_mass_budget = recipe.proxy_mass - assigned_mass;

for (int planet : slots) {
    const int planet_body = NUM_STARS + planet;
    const auto& moons = planet_moon_indices[planet];

    if (moons.empty())
        continue;

    const double parent_mass = masses[planet_body];

    const double moon_mass_per_body =
        total_moon_mass_budget *
        (parent_mass / assigned_mass) /
        static_cast<double>(moons.size());

    const double hill_radius =
        planet_orbit_radii[planet] *
        std::cbrt(parent_mass / (3.0 * system_mass));

    // Accumulate the moon system's mass-weighted relative offsets.
    Vec3 weighted_position_offset;
    Vec3 weighted_velocity_offset;
    double total_moon_mass = 0.0;

    // Keep the planet's original system-level state as the barycentre reference.
    const Vec3 parent_reference_position = positions[planet_body];
    const Vec3 parent_reference_velocity = velocities[planet_body];

    for (size_t moon_orbit = 0; moon_orbit < moons.size(); ++moon_orbit) {
        const int moon = moons[moon_orbit];
        const int moon_body = NUM_STARS + NUM_PLANETS + moon;

    const double moon_radius =
        std::max(3.0 * collision_radii[planet_body],
                 (0.18 + 0.18 * static_cast<double>(moon_orbit)) * hill_radius);

        const double angle = rng.uniform(0.0, 2.0 * PI);

        // Construct an orbital plane using the planet's rotation axis.
        Vec3 normal = rotation_axes[planet_body];

        Vec3 reference = std::abs(normal.y) < 0.9
                             ? Vec3{0.0, 1.0, 0.0}
                             : Vec3{1.0, 0.0, 0.0};

        Vec3 tangent = cross(normal, reference);
        tangent /= norm(tangent);

        Vec3 bitangent = cross(normal, tangent);

        Vec3 radial =
            std::cos(angle) * tangent +
            std::sin(angle) * bitangent;

        Vec3 orbital_direction = cross(normal, radial);

        const double orbital_speed =
            std::sqrt(G * (parent_mass + moon_mass_per_body) /
                      moon_radius);

        // Relative position and velocity with respect to the parent.
        const Vec3 relative_position = moon_radius * radial;
        const Vec3 relative_velocity = orbital_speed * orbital_direction;

        moon_masses[moon] = moon_mass_per_body;
        moon_densities[moon] = rng.uniform(2.0, 5.0);
        moon_orbit_radii[moon] = moon_radius;
        moon_rotation_period_hours[moon] = rng.uniform(10.0, 80.0);

        masses[moon_body] = moon_mass_per_body;
        densities[moon_body] = moon_densities[moon];

        body_active[moon_body] = 1;
        body_is_proxy[moon_body] = 0;

        body_names[moon_body] =
            cyberpunk_moon_name(planet_names[planet], static_cast<int>(moon_orbit));
        moon_types[moon] = "rocky";

        rotation_period_years[moon_body] =
            moon_rotation_period_hours[moon] / (24.0 * DAYS_PER_YEAR);

        rotation_axes[moon_body] = normal;
        rotation_phases[moon_body] = rng.uniform(0.0, 2.0 * PI);
        body_seeds[moon_body] = rng.uniform(0.0, 100.0);

        collision_radii[moon_body] =
            sphere_radius_au(moon_mass_per_body, moon_densities[moon]);

        const double radius_km =
            collision_radii[moon_body] * AU_METERS / 1000.0;

        volumes_km3[moon_body] =
            (4.0 / 3.0) * PI *
            radius_km * radius_km * radius_km;

       // Moon appearance.
        moon_colors[moon] = Rgb{0.72, 0.72, 0.68};
        body_is_star[moon_body] = 0.0;
        body_is_gas[moon_body] = 0.0;
        body_oblateness[moon_body] = 0.0;
        body_roughness[moon_body] = rng.uniform(0.03, 0.10);
        refresh_moon_appearance(moon);

        // Accumulate the recoil required to keep the combined barycentre fixed.
        weighted_position_offset +=
            moon_mass_per_body * relative_position;

        weighted_velocity_offset +=
            moon_mass_per_body * relative_velocity;

        total_moon_mass += moon_mass_per_body;

        // Temporarily store the relative offsets.
        moon_positions[moon] = relative_position;
        moon_velocities[moon] = relative_velocity;

        forget_history(moon_body);
    }



    // Shift the parent so the planet-plus-moons barycentre remains at
    // the original planet state.
    const double combined_mass = parent_mass + total_moon_mass;

    positions[planet_body] =
        parent_reference_position -
        weighted_position_offset / combined_mass;

    velocities[planet_body] =
        parent_reference_velocity -
        weighted_velocity_offset / combined_mass;

    // Place each moon relative to the recoiling parent.
    for (int moon : moons) {
        const int moon_body = NUM_STARS + NUM_PLANETS + moon;

        positions[moon_body] =
            positions[planet_body] + moon_positions[moon];

        velocities[moon_body] =
            velocities[planet_body] + moon_velocities[moon];

        moon_positions[moon] = positions[moon_body];
        moon_velocities[moon] = velocities[moon_body];
    }

    forget_history(planet_body);
}
 Vec3 generated_center, generated_velocity;

// Include planets.
    for (int planet : slots) {
    const int body = NUM_STARS + planet;
    generated_center += masses[body] * positions[body];
    generated_velocity += masses[body] * velocities[body];
}

// Include moons.
    for (int planet : slots) {
      for (int moon : planet_moon_indices[planet]) {
        const int body = NUM_STARS + NUM_PLANETS + moon;
        generated_center += masses[body] * positions[body];
        generated_velocity += masses[body] * velocities[body];
    }
}

// The total mass is still recipe.proxy_mass.
generated_center /= recipe.proxy_mass;
generated_velocity /= recipe.proxy_mass;

const Vec3 position_shift = center - generated_center;
const Vec3 velocity_shift = center_velocity - generated_velocity;

// Apply the same correction to planets and moons.
for (int planet : slots) {
    const int body = NUM_STARS + planet;

    positions[body] += position_shift;
    velocities[body] += velocity_shift;

    forget_history(body);

    for (int moon : planet_moon_indices[planet]) {
        const int moon_body = NUM_STARS + NUM_PLANETS + moon;

        positions[moon_body] += position_shift;
        velocities[moon_body] += velocity_shift;

        moon_positions[moon] = positions[moon_body];
        moon_velocities[moon] = velocities[moon_body];

        forget_history(moon_body);
    }
}

        // The proxy shared Planet 1's slot; generation has replaced it with the real planet.
        body_is_proxy[proxy_body] = 0;
        system_generated[system_index] = 1;
    }

    streamed_state_changed = true;
    if (atmospheres_initialized) rebuild_atmospheres();
    invalidate_physics_cache();
}

// ============================================================
// GRAVITY
// ============================================================

static void update_active_relativistic_system();

static constexpr double SPH_GAMMA = 5.0 / 3.0;
static constexpr double BOLTZMANN_CONSTANT = 1.380649e-23;
static constexpr double MEAN_PARTICLE_MASS = 0.6 * 1.67262192369e-27;
static const double CODE_VELOCITY_METERS_PER_SECOND = AU_METERS / (DAYS_PER_YEAR * 86400.0);

static double specific_internal_energy_for_temperature(double temperature_kelvin) {
    return BOLTZMANN_CONSTANT * temperature_kelvin /
           ((SPH_GAMMA - 1.0) * MEAN_PARTICLE_MASS *
            CODE_VELOCITY_METERS_PER_SECOND * CODE_VELOCITY_METERS_PER_SECOND);
}

static double temperature_for_specific_internal_energy(double specific_internal_energy) {
    return specific_internal_energy * CODE_VELOCITY_METERS_PER_SECOND *
           CODE_VELOCITY_METERS_PER_SECOND * (SPH_GAMMA - 1.0) * MEAN_PARTICLE_MASS /
           BOLTZMANN_CONSTANT;
}

static SphResult evaluate_debris_sph(const Vec3s& pos, const Vec3s& vel) {
    Doubles specific_internal_energy(pos.size(), 0.0);
    Doubles smoothing_lengths(pos.size(), 0.0);
    Doubles vapor_fraction(pos.size(), 0.0);
    std::vector<unsigned char> fluid(pos.size(), 0);
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
        const int body = debris_body_index(slot);
        const auto& thermal = debris_thermal_state[static_cast<size_t>(slot)];
        if (!body_active[body] || thermal.vapor_fraction <= 0.0 || masses[body] <= 0.0) continue;
        fluid[static_cast<size_t>(body)] = 1;
        specific_internal_energy[static_cast<size_t>(body)] =
            std::max(thermal.specific_internal_energy, specific_internal_energy_for_temperature(300.0));
        smoothing_lengths[static_cast<size_t>(body)] =
            std::max({thermal.smoothing_length_au, 2.0 * collision_radii[body], 1e-12});
        vapor_fraction[static_cast<size_t>(body)] = std::clamp(thermal.vapor_fraction, 0.0, 1.0);
    }
    return evaluate_sph(pos, vel, masses, specific_internal_energy, smoothing_lengths, fluid, SPH_GAMMA,
                        1.0, vapor_fraction);
}

static double debris_sph_cfl_timestep(const Vec3s& pos, const Vec3s& vel) {
    const SphResult sph = evaluate_debris_sph(pos, vel);
    double limit = std::numeric_limits<double>::infinity();
    for (int first_slot = 0; first_slot < MAX_DEBRIS_BODIES; ++first_slot) {
        const int first = debris_body_index(first_slot);
        const auto& first_state = debris_thermal_state[static_cast<size_t>(first_slot)];
        if (!body_active[first] || first_state.vapor_fraction <= 0.0) continue;
        const double first_h =
            std::max({first_state.smoothing_length_au, 2.0 * collision_radii[first], 1e-12});
        const double first_sound = std::sqrt(std::max(
            0.0, SPH_GAMMA * sph.pressure[static_cast<size_t>(first)] /
                     sph.density[static_cast<size_t>(first)]));
        double signal_speed = 0.0;
        bool has_neighbor = false;
        for (int second_slot = 0; second_slot < MAX_DEBRIS_BODIES; ++second_slot) {
            if (second_slot == first_slot) continue;
            const int second = debris_body_index(second_slot);
            const auto& second_state = debris_thermal_state[static_cast<size_t>(second_slot)];
            if (!body_active[second] || second_state.vapor_fraction <= 0.0) continue;
            const double second_h =
                std::max({second_state.smoothing_length_au, 2.0 * collision_radii[second], 1e-12});
            if (norm(pos[first] - pos[second]) > first_h + second_h) continue;
            has_neighbor = true;
            const double second_sound = std::sqrt(std::max(
                0.0, SPH_GAMMA * sph.pressure[static_cast<size_t>(second)] /
                         sph.density[static_cast<size_t>(second)]));
            signal_speed =
                std::max(signal_speed, norm(vel[first] - vel[second]) + first_sound + second_sound);
        }
        if (has_neighbor && signal_speed > 0.0)
            limit = std::min(limit, 0.25 * first_h / signal_speed);
    }
    return limit;
}

static void advance_debris_internal_energy(double elapsed, const Doubles& start_rates,
                                          const Doubles& end_rates) {
    if (!(elapsed > 0.0)) return;
    if (start_rates.size() != masses.size() || end_rates.size() != masses.size())
        throw std::invalid_argument("SPH energy integration requires matching rate and body arrays");
    const double floor_energy = specific_internal_energy_for_temperature(300.0);
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
        const int body = debris_body_index(slot);
        auto& thermal = debris_thermal_state[static_cast<size_t>(slot)];
        if (!body_active[body] || thermal.vapor_fraction <= 0.0) continue;
        const double energy_rate = 0.5 * (start_rates[static_cast<size_t>(body)] +
                                          end_rates[static_cast<size_t>(body)]);
        if (!std::isfinite(energy_rate))
            throw std::runtime_error("SPH produced a non-finite internal-energy rate");
        const double updated_energy = thermal.specific_internal_energy + elapsed * energy_rate;
        if (updated_energy < floor_energy)
            thermal_floor_energy_added += masses[body] * (floor_energy - updated_energy);
        thermal.specific_internal_energy = std::max(floor_energy, updated_energy);
    }
}

static void place_collision_pair_at_contact(const CollisionEvent& impact) {
    const int first = impact.first, second = impact.second;
    const double total_mass = masses[first] + masses[second];
    Vec3 normal = positions[first] - positions[second];
    const double separation = norm(normal);
    if (separation > 0.0) normal /= separation;
    else {
        normal = impact.relative_velocity;
        const double speed = norm(normal);
        normal = speed > 0.0 ? normal / speed : Vec3{1.0, 0.0, 0.0};
    }

    const Vec3 center = (masses[first] * positions[first] + masses[second] * positions[second]) / total_mass;
    const double contact_distance = collision_radii[first] + collision_radii[second];
    positions[first] = center + normal * (contact_distance * masses[second] / total_mass);
    positions[second] = center - normal * (contact_distance * masses[first] / total_mass);
}

static Vec3s acceleration_now(const Vec3s& pos, const Vec3s& vel) {
    Vec3s total = acceleration(pos, vel, masses, collision_radii, active_relativistic_bodies, &body_active);
    SphResult hydro = evaluate_debris_sph(pos, vel);
    total += hydro.acceleration;
    return total;
}
static std::optional<Vec3s> cached_acceleration;
static bool diagnostics_rebaseline = true;

// Call after any edit to positions, masses or radii.
static void invalidate_physics_cache() {
    cached_acceleration.reset();
    diagnostics_rebaseline = true;
}

// ============================================================
// INTEGRATION
// The step functions live in physics.hpp; physics_step applies the chosen one
// to the live arrays and keeps the outgoing acceleration for the next step.
// ============================================================

static std::string integrator_name = "Velocity Verlet (2nd order)";
static const std::vector<std::string> TIMESTEP_OPTIONS = {
    "1e-07", "3e-07", "1e-06", "3e-06", "1e-05", "3e-05", "1e-04"};

static void set_paused(bool value);
static void show_status(const std::string& message);
static void record_history();
static void focus_on_collision(int first_body, int second_body);

static void set_integrator(const std::string& value) {
    if (value == "Yoshida (4th order, symplectic)") {
        show_status("Yoshida is unavailable while dissipative 2.5PN radiation reaction is enabled.");
        return;
    }
    integrator_name = value;
    invalidate_physics_cache();
}

static void set_timestep(const std::string& value) {
    DT = std::stod(value);
    invalidate_physics_cache();
}

static int debris_body_index(int slot) { return NUM_BODIES + slot; }

static Vec3 body_spin_angular_momentum(int body) {
    if (body >= NUM_BODIES) return debris_spin[static_cast<size_t>(body - NUM_BODIES)];
    if (!(masses[body] > 0.0) || !(collision_radii[body] > 0.0) ||
        !(rotation_period_years[body] > 0.0))
        return {};
    const double moment_of_inertia = 0.4 * masses[body] * collision_radii[body] * collision_radii[body];
    const double angular_speed = 2.0 * PI / rotation_period_years[body];
    return moment_of_inertia * angular_speed * rotation_axes[body];
}

static double tracked_energy() {
    Conserved state = conserved_quantities(positions, velocities, masses, collision_radii);
    double energy = state.energy + radiated_energy - thermal_floor_energy_added;
    for (int body = 0; body < NUM_BODIES; ++body) {
        if (!body_active[body] || body_is_proxy[body]) continue;
        const Vec3 spin = body_spin_angular_momentum(body);
        const double inertia = 0.4 * masses[body] * collision_radii[body] * collision_radii[body];
        if (inertia > 0.0) energy += dot(spin, spin) / (2.0 * inertia);
        energy += masses[body] * body_specific_internal_energy[body];
    }
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
        const int body = debris_body_index(slot);
        if (!body_active[body]) continue;
        const Vec3 spin = debris_spin[static_cast<size_t>(slot)];
        const double inertia = 0.4 * masses[body] * collision_radii[body] * collision_radii[body];
        if (inertia > 0.0) energy += dot(spin, spin) / (2.0 * inertia);
        energy += masses[body] * debris_thermal_state[static_cast<size_t>(slot)].specific_internal_energy;
    }
    return energy;
}

static int active_collision_energy_recipient(int body) {
    for (int depth = 0; depth < NUM_BODIES; ++depth) {
        if (body < 0 || body >= static_cast<int>(masses.size())) return -1;
        if (body_active[body] && masses[body] > 0.0) return body;
        if (body >= NUM_BODIES || body >= static_cast<int>(body_merged_into.size()) ||
            body_merged_into[body] < 0)
            return -1;
        body = body_merged_into[body];
    }
    return -1;
}

static double stored_internal_energy(int body) {
    if (body < NUM_BODIES) return masses[body] * body_specific_internal_energy[body];
    const int slot = body - NUM_BODIES;
    return masses[body] * debris_thermal_state[static_cast<size_t>(slot)].specific_internal_energy;
}

static void change_specific_internal_energy(int body, double delta) {
    if (body < NUM_BODIES) {
        body_specific_internal_energy[body] = std::max(0.0, body_specific_internal_energy[body] + delta);
        return;
    }
    auto& thermal = debris_thermal_state[static_cast<size_t>(body - NUM_BODIES)];
    thermal.specific_internal_energy = std::max(0.0, thermal.specific_internal_energy + delta);
    thermal.temperature_kelvin =
        std::max(0.0, temperature_for_specific_internal_energy(thermal.specific_internal_energy));
}

static void account_collision_energy(double energy_before, const CollisionEvent& impact) {
    const double energy_change = energy_before - tracked_energy();
    if (!std::isfinite(energy_change))
        throw std::runtime_error("Collision produced a non-finite energy change.");
    if (energy_change == 0.0) return;

    std::vector<int> recipients;
    for (int body : {impact.first, impact.second}) {
        const int recipient = active_collision_energy_recipient(body);
        if (recipient >= 0 && std::find(recipients.begin(), recipients.end(), recipient) == recipients.end())
            recipients.push_back(recipient);
    }

    double applied_change = 0.0;
    if (energy_change > 0.0 && !recipients.empty()) {
        double total_mass = 0.0;
        for (int body : recipients) total_mass += masses[body];
        for (int body : recipients) change_specific_internal_energy(body, energy_change / total_mass);
        applied_change = energy_change;
    } else if (energy_change < 0.0) {
        double remaining = -energy_change;
        for (int body : recipients) {
            const double available = stored_internal_energy(body);
            const double removed = std::min(remaining, available);
            if (removed > 0.0) {
                change_specific_internal_energy(body, -removed / masses[body]);
                remaining -= removed;
            }
        }
        applied_change = energy_change + remaining;
    }
    collision_energy_residual += energy_change - applied_change;
}

static void deactivate_collision_body(int body, int survivor) {
    if (body < NUM_BODIES) {
        body_names[body] += " (merged into " + body_names[survivor] + ")";
        body_merged_into[body] = survivor;
    } else {
        debris_spin[static_cast<size_t>(body - NUM_BODIES)] = Vec3{};
        debris_thermal_state[static_cast<size_t>(body - NUM_BODIES)] = DebrisThermalState{};
    }
    body_active[body] = 0;
    body_is_proxy[body] = 0;
    masses[body] = 0.0;
    densities[body] = 0.0;
    volumes_km3[body] = 0.0;
    collision_radii[body] = 0.0;
    positions[body] = Vec3{};
    velocities[body] = Vec3{};
    if (body < NUM_BODIES) {
        rotation_period_years[body] = 1.0;
        rotation_phases[body] = 0.0;
        rotation_axes[body] = Vec3{};
    }
}

static void update_debris_thermal_state(double elapsed) {
    if (!(elapsed > 0.0)) return;
    constexpr double cooling_time_years = 0.05;
    constexpr double condensation_time_years = 0.2;
    const double cooling = std::exp(-elapsed / cooling_time_years);
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
        const int body = debris_body_index(slot);
        if (!body_active[body]) continue;
        auto& thermal = debris_thermal_state[static_cast<size_t>(slot)];
        const double floor_energy = specific_internal_energy_for_temperature(300.0);
        const double old_energy = thermal.specific_internal_energy;
        const double cooled_energy =
            floor_energy + std::max(old_energy - floor_energy, 0.0) * cooling;
        if (cooled_energy <= old_energy)
            radiated_energy += masses[body] * (old_energy - cooled_energy);
        else
            thermal_floor_energy_added += masses[body] * (cooled_energy - old_energy);
        thermal.specific_internal_energy = cooled_energy;
        thermal.temperature_kelvin =
            std::max(300.0, temperature_for_specific_internal_energy(thermal.specific_internal_energy));
        const double coldness = std::clamp((16000.0 - thermal.temperature_kelvin) / 12000.0, 0.0, 1.0);
        thermal.vapor_fraction *= std::exp(-elapsed * coldness / condensation_time_years);
        const double density =
            thermal.condensed_density * (1.0 - 0.95 * thermal.vapor_fraction);
        densities[body] = std::max(0.01, density);
        collision_radii[body] = sphere_radius_au(masses[body], densities[body]);
        volumes_km3[body] = volume_km3_for_radius(collision_radii[body]);
    }
}

static double body_gas_fraction(int body) {
    if (body < 0 || body >= static_cast<int>(masses.size())) return 0.0;
    if (body < NUM_BODIES) return std::clamp(body_is_gas[body], 0.0, 1.0);
    return std::clamp(debris_thermal_state[static_cast<size_t>(body - NUM_BODIES)].vapor_fraction, 0.0, 1.0);
}

static int collision_system_index(int first, int second) {
    const auto system_for = [](int body) {
        if (body < NUM_BODIES)
            return body_system.size() == static_cast<size_t>(NUM_BODIES) ? body_system[body] : -1;
        const int slot = body - NUM_BODIES;
        return slot < MAX_DEBRIS_BODIES
                   ? debris_thermal_state[static_cast<size_t>(slot)].system_index
                   : -1;
    };
    const int first_system = system_for(first);
    return first_system >= 0 ? first_system : system_for(second);
}

static CollisionMaterial collision_material(int body) {
    if (body < NUM_BODIES && body_is_star[body] > 0.5) return CollisionMaterial::Stellar;
    if (body_gas_fraction(body) > 0.5) return CollisionMaterial::Gas;
    return CollisionMaterial::Rocky;
}

static void age_collision_visuals(double elapsed) {
    if (!(elapsed > 0.0)) return;
    const double fade = std::exp(-elapsed / 0.00025);
    for (auto& visual : collision_visual_state) {
        visual.deformation *= fade;
        visual.heat *= fade;
        if (visual.deformation < 1e-4 && visual.heat < 1e-4)
            visual = CollisionVisualState{};
    }
}

static void set_collision_visual(int body, Vec3 world_axis, double contact_phase, double energy_ratio,
                                 double specific_energy, CollisionMaterial material) {
    if (body < 0 || body >= NUM_BODIES) return;
    const double axis_length = norm(rotation_axes[body]);
    Vec3 spin_axis = axis_length > 0.0 ? rotation_axes[body] / axis_length : Vec3{0.0, 0.0, 1.0};
    double direction_length = norm(world_axis);
    if (!(direction_length > 0.0)) world_axis = {1.0, 0.0, 0.0};
    else world_axis /= direction_length;
    const double c = std::cos(contact_phase);
    const double s = std::sin(contact_phase);
    Vec3 local_axis = world_axis * c - cross(spin_axis, world_axis) * s +
                      spin_axis * dot(spin_axis, world_axis) * (1.0 - c);
    const double local_length = norm(local_axis);
    if (local_length > 0.0) local_axis /= local_length;

    constexpr double velocity_unit =
        AU_METERS / (DAYS_PER_YEAR * 86400.0);
    const double energy_joules_per_kg = specific_energy * velocity_unit * velocity_unit;
    const double heat_scale = material == CollisionMaterial::Stellar
                                  ? 5e7
                                  : material == CollisionMaterial::Gas ? 5e5 : 8e6;
    collision_visual_state[body] = {
        local_axis,
        std::clamp(0.12 + 0.18 * std::sqrt(std::max(energy_ratio, 0.0)), 0.10, 0.65),
        std::clamp(0.65 * energy_joules_per_kg / heat_scale, 0.02, 1.0)};
}

static void set_pending_collision_visuals(const CollisionEvent& impact, double collision_time,
                                          double wall_elapsed) {
    const int first = impact.first, second = impact.second;
    const CollisionMaterial first_material = collision_material(first);
    const CollisionMaterial second_material = collision_material(second);
    const CollisionAssessment assessment =
        assess_collision(masses[first], masses[second], collision_radii[first], collision_radii[second],
                         norm(impact.relative_velocity), impact.impact_parameter,
                         collision_disruption_scale(first_material, second_material));

    Vec3 axis = positions[first] - positions[second];
    const double axis_length = norm(axis);
    if (axis_length > 0.0) axis /= axis_length;
    else axis = {1.0, 0.0, 0.0};

    const auto apply_visual = [&](int body, Vec3 impact_axis, CollisionMaterial material) {
        if (body >= NUM_BODIES) return;
        const double phase =
            rotation_phases[body] + 2.0 * PI * collision_time / rotation_period_years[body];
        set_collision_visual(body, impact_axis, phase, assessment.energy_ratio,
                             assessment.specific_energy, material);
        auto& visual = collision_visual_state[body];
        const double phase_offset = body_seeds[body];
        const double compression = 0.75 + 0.25 * std::sin(14.0 * wall_elapsed + phase_offset);
        const double heat_pulse = 0.35 + 0.65 * (0.5 + 0.5 *
            std::sin(29.0 * wall_elapsed + phase_offset * 1.7));
        visual.deformation *= std::exp(-0.7 * wall_elapsed) * compression;
        visual.heat *= std::exp(-0.9 * wall_elapsed) * heat_pulse;
    };
    apply_visual(first, -axis, first_material);
    apply_visual(second, axis, second_material);
}

static void resolve_hit_and_run(const CollisionEvent& impact, const CollisionAssessment& assessment,
                                double collision_time) {
    const int first = impact.first, second = impact.second;
    const double first_mass = masses[first], second_mass = masses[second];
    const double total_mass = first_mass + second_mass;
    Vec3 normal = positions[first] - positions[second];
    double separation = norm(normal);
    if (!(separation > 0.0)) {
        normal = impact.relative_velocity;
        separation = norm(normal);
    }
    if (!(separation > 0.0)) normal = {1.0, 0.0, 0.0};
    else normal /= separation;

    const Vec3 center = (first_mass * positions[first] + second_mass * positions[second]) / total_mass;
    const double contact_separation = (collision_radii[first] + collision_radii[second]) * (1.0 + 1e-6);
    positions[first] = center + normal * (contact_separation * second_mass / total_mass);
    positions[second] = center - normal * (contact_separation * first_mass / total_mass);

    const double incoming_normal_speed = dot(velocities[first] - velocities[second], normal);
    if (incoming_normal_speed < 0.0) {
        const double restitution = std::clamp(0.82 - 0.10 * assessment.energy_ratio, 0.35, 0.82);
        const PairVelocity response =
            hit_and_run_response(first_mass, second_mass, velocities[first], velocities[second], normal, restitution);
        velocities[first] = response.first;
        velocities[second] = response.second;
    }

    for (int body : {first, second}) {
        if (body < NUM_BODIES) {
            const double contact_phase =
                rotation_phases[body] + 2.0 * PI * collision_time / rotation_period_years[body];
            set_collision_visual(body, normal, contact_phase, assessment.energy_ratio,
                                 assessment.specific_energy, collision_material(body));
            forget_history(body);
        }
    }
    streamed_state_changed = true;
    cached_acceleration.reset();
    show_status("Hit-and-run: both bodies survived (Q/Q* = " + fmt("%.2f).", assessment.energy_ratio));
}

static bool fragment_collision_bodies(const CollisionEvent& impact, double collision_time,
                                      const CollisionAssessment& assessment, uint64_t event_serial) {
    std::vector<int> free_slots;
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot)
        if (!body_active[debris_body_index(slot)]) free_slots.push_back(slot);
    const int requested_fragments =
        std::clamp(assessment.debris_count + static_cast<int>(std::lround(3.0 * impact.impact_parameter)),
                   8, MAX_DEBRIS_PER_IMPACT);
    const int debris_count =
        std::min({requested_fragments, MAX_DEBRIS_PER_IMPACT, static_cast<int>(free_slots.size())});
    if (debris_count == 0) return false;

    const int first = impact.first, second = impact.second;
    const double first_mass = masses[first], second_mass = masses[second];
    const double total_mass = first_mass + second_mass;
    int survivor = first;
    if (first < NUM_BODIES && second >= NUM_BODIES)
        survivor = first;
    else if (second < NUM_BODIES && first >= NUM_BODIES)
        survivor = second;
    else if (first < NUM_STARS && second >= NUM_STARS)
        survivor = first;
    else if (second < NUM_STARS && first >= NUM_STARS)
        survivor = second;
    else if (second_mass > first_mass)
        survivor = second;
    const int absorbed = survivor == first ? second : first;
    const std::string survivor_name =
        survivor < NUM_BODIES && !body_names[survivor].empty() ? body_names[survivor] : "body";
    const double survivor_angle =
        survivor < NUM_BODIES
            ? rotation_phases[survivor] + 2.0 * PI * collision_time / rotation_period_years[survivor]
            : 0.0;
    const uint64_t event_time = static_cast<uint64_t>(std::llround(std::fabs(collision_time) * 1e9));
    Rng rng((static_cast<uint64_t>(first + 1) << 32) ^ static_cast<uint64_t>(second + 1) ^ event_time ^
            (event_serial * 0xd6e8feb86659fd93ULL) ^ 0x9e3779b97f4a7c15ULL);
    const double gas_mass = first_mass * body_gas_fraction(first) + second_mass * body_gas_fraction(second);
    const double surface_mass = (first < NUM_BODIES ? first_mass : 0.0) +
                               (second < NUM_BODIES ? second_mass : 0.0);
    const double remnant_roughness =
        surface_mass > 0.0
            ? ((first < NUM_BODIES ? first_mass * body_roughness[first] : 0.0) +
               (second < NUM_BODIES ? second_mass * body_roughness[second] : 0.0)) /
                  surface_mass
            : 0.0;
    const double remnant_oblateness =
        surface_mass > 0.0
            ? ((first < NUM_BODIES ? first_mass * body_oblateness[first] : 0.0) +
               (second < NUM_BODIES ? second_mass * body_oblateness[second] : 0.0)) /
                  surface_mass
            : 0.0;
    const double remnant_fraction =
        std::clamp(assessment.largest_remnant_fraction * rng.uniform(0.9, 1.1), 0.05, 0.95);
    const double vaporized_fraction =
        std::clamp(std::max(assessment.vaporized_fraction * rng.uniform(0.85, 1.15),
                            0.75 * gas_mass / total_mass),
                   0.0, 0.80);
    const auto surface_color = [](int body) {
        return body < NUM_BODIES
                   ? body_colors[body]
                   : debris_thermal_state[static_cast<size_t>(body - NUM_BODIES)].surface_color;
    };
    const Rgb first_color = surface_color(first), second_color = surface_color(second);
    Rgb fragment_base_color{};
    for (int channel = 0; channel < 3; ++channel)
        fragment_base_color[channel] =
            (first_mass * first_color[channel] + second_mass * second_color[channel]) / total_mass;

    double first_volume = volumes_km3[first];
    double second_volume = volumes_km3[second];
    if (!(first_volume > 0.0)) first_volume = volume_km3_for_radius(collision_radii[first]);
    if (!(second_volume > 0.0)) second_volume = volume_km3_for_radius(collision_radii[second]);
    const double total_volume = first_volume + second_volume;
    if (!(total_volume > 0.0) || !std::isfinite(total_volume))
        throw std::runtime_error("fragmentation produced an invalid parent volume");

    const Vec3 center = (first_mass * positions[first] + second_mass * positions[second]) / total_mass;
    const Vec3 center_velocity = (first_mass * velocities[first] + second_mass * velocities[second]) / total_mass;
    const Vec3 relative_position = positions[first] - positions[second];
    const Vec3 relative_velocity = velocities[first] - velocities[second];
    Vec3 impact_normal = relative_position;
    const double impact_normal_length = norm(impact_normal);
    impact_normal = impact_normal_length > 0.0 ? impact_normal / impact_normal_length : Vec3{0.0, 0.0, 1.0};
    Vec3 incoming_direction = relative_velocity;
    const double incoming_speed = norm(incoming_direction);
    incoming_direction = incoming_speed > 0.0 ? incoming_direction / incoming_speed : -impact_normal;
    Vec3 tangent_direction = incoming_direction - dot(incoming_direction, impact_normal) * impact_normal;
    const double tangent_length = norm(tangent_direction);
    if (tangent_length > 1e-12) tangent_direction /= tangent_length;
    else {
        const Vec3 helper = std::fabs(impact_normal.y) < 0.9 ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
        tangent_direction = cross(impact_normal, helper);
        tangent_direction /= norm(tangent_direction);
    }
    const double reduced_mass = first_mass * second_mass / total_mass;
    const Vec3 incoming_angular_momentum =
        body_spin_angular_momentum(first) + body_spin_angular_momentum(second) +
        reduced_mass * cross(relative_position, relative_velocity);

    const double remnant_mass = total_mass * remnant_fraction;
    const double ejecta_mass = total_mass - remnant_mass;
    std::vector<double> fragment_masses(static_cast<size_t>(debris_count));
    double weight_sum = 0.0;
    const double mass_slope = rng.uniform(1.65, 1.95);
    for (int i = 0; i < debris_count; ++i) weight_sum += 1.0 / std::pow(i + 1.0, mass_slope);
    for (int i = 0; i < debris_count; ++i)
        fragment_masses[static_cast<size_t>(i)] = ejecta_mass / weight_sum / std::pow(i + 1.0, mass_slope);

    Vec3s offsets(static_cast<size_t>(debris_count));
    Vec3s velocity_offsets(static_cast<size_t>(debris_count));
    const double impact_obliquity = impact.impact_parameter;
    const double spawn_radius = (collision_radii[first] + collision_radii[second]) *
                                (1.8 + 0.35 * std::sqrt(assessment.energy_ratio) +
                                 0.35 * impact_obliquity);
    Vec3 ejection_axis = -impact_normal * 0.65 + incoming_direction * 0.35 +
                         tangent_direction * (0.8 * impact_obliquity);
    const double ejection_length = norm(ejection_axis);
    ejection_axis = ejection_length > 1e-12 ? ejection_axis / ejection_length : -impact_normal;
    const Vec3 basis_helper = std::fabs(ejection_axis.y) < 0.9 ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
    Vec3 basis_one = cross(ejection_axis, basis_helper);
    basis_one /= norm(basis_one);
    const Vec3 basis_two = cross(ejection_axis, basis_one);
    for (int i = 0; i < debris_count; ++i) {
        const double cos_theta = rng.uniform(-0.2 - 0.25 * impact_obliquity, 0.92);
        const double azimuth = rng.uniform(0.0, 2.0 * PI);
        const double sin_theta = std::sqrt(1.0 - cos_theta * cos_theta);
        Vec3 direction = ejection_axis * cos_theta +
                         (basis_one * std::cos(azimuth) + basis_two * std::sin(azimuth)) * sin_theta;
        if (rng.uniform(0.0, 1.0) < 0.12) direction = -direction;
        direction /= norm(direction);
        offsets[static_cast<size_t>(i)] =
            spawn_radius * rng.uniform(0.82, 1.28) * direction;
        velocity_offsets[static_cast<size_t>(i)] =
            direction * rng.uniform(0.65, 1.4) +
            tangent_direction * (impact_obliquity * rng.uniform(-0.35, 0.35));
    }

    const double available_kinetic =
        (0.45 - 0.18 * impact_obliquity) * 0.5 * reduced_mass *
        dot(relative_velocity, relative_velocity);
    const FragmentKinematics fragment_motion =
        conserve_fragment_kinematics(remnant_mass, fragment_masses, offsets, velocity_offsets, available_kinetic);

    masses[survivor] = remnant_mass;
    volumes_km3[survivor] = total_volume * remnant_mass / total_mass;
    positions[survivor] = center + fragment_motion.remnant_offset;
    velocities[survivor] = center_velocity + fragment_motion.velocity_scale * fragment_motion.remnant_velocity_offset;
    body_active[survivor] = 1;
    body_is_proxy[survivor] = 0;
    if (survivor < NUM_BODIES) {
        body_names[survivor] = survivor_name + " remnant";
        if (survivor >= NUM_STARS) {
            body_is_gas[survivor] = std::clamp(gas_mass / total_mass, 0.0, 1.0);
            body_roughness[survivor] = remnant_roughness;
            body_oblateness[survivor] = remnant_oblateness;
        }
        update_body_physics(survivor);
    }

    const double base_density = total_mass * SOLAR_MASS_KG / (total_volume * 1e9) / 1000.0;
    const double specific_internal_energy =
        std::max(specific_internal_energy_for_temperature(300.0), 0.85 * assessment.specific_energy);
    const double temperature = temperature_for_specific_internal_energy(specific_internal_energy);
    Vec3 fragment_angular_momentum = fragment_motion.orbital_angular_momentum;
    for (int i = 0; i < debris_count; ++i) {
        const int slot = free_slots[static_cast<size_t>(i)];
        const int body = debris_body_index(slot);
        const double fragment_mass = fragment_masses[static_cast<size_t>(i)];
        const double fragment_density = std::max(0.01, base_density * (1.0 - 0.95 * vaporized_fraction));
        masses[body] = fragment_mass;
        densities[body] = fragment_density;
        collision_radii[body] = sphere_radius_au(fragment_mass, fragment_density);
        volumes_km3[body] = volume_km3_for_radius(collision_radii[body]);
        positions[body] = center + offsets[static_cast<size_t>(i)];
        velocities[body] =
            center_velocity + fragment_motion.velocity_scale * velocity_offsets[static_cast<size_t>(i)];
        body_active[body] = 1;
        body_is_proxy[body] = 0;
        debris_spin[static_cast<size_t>(slot)] = Vec3{};
        debris_thermal_state[static_cast<size_t>(slot)] =
            {temperature, vaporized_fraction, base_density, specific_internal_energy,
             std::max(spawn_radius * 0.75, 1e-12)};
        auto& state = debris_thermal_state[static_cast<size_t>(slot)];
        state.surface_color = fragment_base_color;
        state.surface_seed = rng.uniform(0.0, 100.0);
        state.spin_axis = {rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)};
        const double spin_axis_length = norm(state.spin_axis);
        state.spin_axis = spin_axis_length > 1e-12 ? state.spin_axis / spin_axis_length : Vec3{0.0, 1.0, 0.0};
        state.spin_phase = rng.uniform(0.0, 2.0 * PI);
        state.spin_rate = rng.uniform(0.7, 2.4);
        state.roughness = std::clamp(0.28 + rng.uniform(-0.1, 0.16) +
                                         (1.0 - vaporized_fraction) * 0.18,
                                     0.08, 0.72);
        debris_thermal_state[static_cast<size_t>(slot)].system_index =
            collision_system_index(first, second);
    }

    const Vec3 remnant_spin = incoming_angular_momentum - fragment_angular_momentum;
    if (survivor < NUM_BODIES) {
        const double inertia = 0.4 * remnant_mass * collision_radii[survivor] * collision_radii[survivor];
        const double spin_size = norm(remnant_spin);
        rotation_period_years[survivor] = spin_size > 0.0 ? 2.0 * PI * inertia / spin_size : 1e100;
        if (spin_size > 0.0) rotation_axes[survivor] = remnant_spin / spin_size;
        rotation_phases[survivor] = survivor_angle - 2.0 * PI * collision_time / rotation_period_years[survivor];
        set_collision_visual(survivor, relative_position, survivor_angle, assessment.energy_ratio,
                             assessment.specific_energy,
                             body_is_star[survivor] > 0.5
                                 ? CollisionMaterial::Stellar
                                 : body_is_gas[survivor] > 0.5 ? CollisionMaterial::Gas
                                                               : CollisionMaterial::Rocky);
        if (survivor < NUM_STARS) {
            star_names[survivor] = body_names[survivor];
            star_masses[survivor] = remnant_mass;
            star_densities[survivor] = densities[survivor];
            star_colors[survivor] = body_colors[survivor];
            star_rotation_period_years[survivor] = rotation_period_years[survivor];
            star_luminosities[survivor] =
                stellar_luminosity(star_types[survivor], remnant_mass, collision_radii[survivor]);
        } else if (survivor < NUM_STARS + NUM_PLANETS) {
            const int planet = survivor - NUM_STARS;
            planet_names[planet] = body_names[survivor];
            planet_masses[planet] = remnant_mass;
            planet_densities[planet] = densities[survivor];
            planet_colors[planet] = body_colors[survivor];
            planet_rotation_period_hours[planet] = rotation_period_years[survivor] * 24.0 * DAYS_PER_YEAR;
        } else {
            const int moon = survivor - NUM_STARS - NUM_PLANETS;
            moon_names[moon] = body_names[survivor];
            moon_masses[moon] = remnant_mass;
            moon_densities[moon] = densities[survivor];
            moon_colors[moon] = body_colors[survivor];
            moon_rotation_period_hours[moon] = rotation_period_years[survivor] * 24.0 * DAYS_PER_YEAR;
        }
        for (int channel = 0; channel < 3; ++channel) {
            const float color = static_cast<float>(body_colors[survivor][channel]);
            body_color_array[survivor * 3 + channel] = color;
            linear_body_colors[survivor][channel] =
                color <= 0.04045f ? color / 12.92f : std::pow((color + 0.055f) / 1.055f, 2.4f);
        }
        body_albedos[survivor] = (linear_body_colors[survivor][0] + linear_body_colors[survivor][1] +
                                   linear_body_colors[survivor][2]) /
                                  3.0;
    } else {
        const int slot = survivor - NUM_BODIES;
        const double remnant_density =
            remnant_mass * SOLAR_MASS_KG / (volumes_km3[survivor] * 1e9) / 1000.0;
        densities[survivor] = remnant_density;
        collision_radii[survivor] = sphere_radius_au(remnant_mass, remnant_density);
        volumes_km3[survivor] = volume_km3_for_radius(collision_radii[survivor]);
        debris_spin[static_cast<size_t>(slot)] = remnant_spin;
        debris_thermal_state[static_cast<size_t>(slot)] =
            {temperature, vaporized_fraction, base_density, specific_internal_energy,
             std::max(2.0 * collision_radii[survivor], spawn_radius * 0.5)};
    }

    deactivate_collision_body(absorbed, survivor);
    for (int moon = 0; moon < NUM_MOONS; ++moon) {
        if (moon_parent_body_indices[moon] != absorbed) continue;
        moon_parent_body_indices[moon] = survivor;
        const int moon_body = NUM_STARS + NUM_PLANETS + moon;
        if (body_active[moon_body]) moon_orbit_radii[moon] = norm(positions[moon_body] - positions[survivor]);
    }

    for (int body : {survivor, absorbed})
        if (body < NUM_BODIES) forget_history(body);
    streamed_state_changed = true;
    cached_acceleration.reset();
    if (atmospheres_initialized) rebuild_atmospheres();
    const char* outcome =
        assessment.outcome == CollisionOutcome::Vaporization ? "Vaporizing impact" : "Fragmentation";
    show_status(fmt("%s: %d gravitating debris fragments, Q/Q* = %.2f.",
                    outcome, debris_count, assessment.energy_ratio));
    return true;
}

static void merge_collision_bodies(const CollisionEvent& impact, double collision_time, uint64_t event_serial) {
    const int first = impact.first;
    const int second = impact.second;
    const double first_mass = masses[first];
    const double second_mass = masses[second];
    const double first_density_before = densities[first];
    const double second_density_before = densities[second];
    const double first_radius_before = collision_radii[first];
    const double second_radius_before = collision_radii[second];
    const double merged_mass = first_mass + second_mass;
    if (!(first_mass > 0.0) || !(second_mass > 0.0) || !(merged_mass > 0.0))
        throw std::runtime_error("collision merge requires positive body masses");

    const uint64_t event_time = static_cast<uint64_t>(std::llround(std::fabs(collision_time) * 1e9));
    Rng outcome_rng((static_cast<uint64_t>(first + 1) << 32) ^ static_cast<uint64_t>(second + 1) ^ event_time ^
                    (event_serial * 0xa0761d6478bd642fULL) ^ 0x243f6a8885a308d3ULL);
    const CollisionMaterial first_material = collision_material(first);
    const CollisionMaterial second_material = collision_material(second);
    const CollisionAssessment assessment =
        assess_collision(first_mass, second_mass, collision_radii[first], collision_radii[second],
                         norm(impact.relative_velocity), impact.impact_parameter,
                         collision_disruption_scale(first_material, second_material) *
                             outcome_rng.uniform(0.9, 1.1));
    if (assessment.outcome == CollisionOutcome::HitAndRun) {
        resolve_hit_and_run(impact, assessment, collision_time);
        return;
    }
    bool debris_capacity_fallback = false;
    if (assessment.outcome == CollisionOutcome::Fragmentation ||
        assessment.outcome == CollisionOutcome::Vaporization) {
        if (fragment_collision_bodies(impact, collision_time, assessment, event_serial)) return;
        debris_capacity_fallback = true;
    }

    int survivor = first;
    if (first < NUM_BODIES && second >= NUM_BODIES)
        survivor = first;
    else if (second < NUM_BODIES && first >= NUM_BODIES)
        survivor = second;
    else if (first < NUM_STARS && second >= NUM_STARS)
        survivor = first;
    else if (second < NUM_STARS && first >= NUM_STARS)
        survivor = second;
    else if (second_mass > first_mass)
        survivor = second;
    const int absorbed = survivor == first ? second : first;
    const double gas_mass = first_mass * body_gas_fraction(first) + second_mass * body_gas_fraction(second);
    const double surface_mass = (first < NUM_BODIES ? first_mass : 0.0) +
                               (second < NUM_BODIES ? second_mass : 0.0);
    const double remnant_roughness =
        surface_mass > 0.0
            ? ((first < NUM_BODIES ? first_mass * body_roughness[first] : 0.0) +
               (second < NUM_BODIES ? second_mass * body_roughness[second] : 0.0)) /
                  surface_mass
            : 0.0;
    const double remnant_oblateness =
        surface_mass > 0.0
            ? ((first < NUM_BODIES ? first_mass * body_oblateness[first] : 0.0) +
               (second < NUM_BODIES ? second_mass * body_oblateness[second] : 0.0)) /
                  surface_mass
            : 0.0;

    const Vec3 merged_position =
        (first_mass * positions[first] + second_mass * positions[second]) / merged_mass;
    const Vec3 merged_velocity =
        (first_mass * velocities[first] + second_mass * velocities[second]) / merged_mass;
    const Vec3 relative_position = positions[first] - positions[second];
    const Vec3 relative_velocity = velocities[first] - velocities[second];
    const double reduced_mass = first_mass * second_mass / merged_mass;
    Vec3 merged_spin = body_spin_angular_momentum(first) + body_spin_angular_momentum(second) +
                       reduced_mass * cross(relative_position, relative_velocity);

    double first_volume = volumes_km3[first];
    double second_volume = volumes_km3[second];
    if (!(first_volume > 0.0))
        first_volume = volume_km3_for_radius(collision_radii[first]);
    if (!(second_volume > 0.0))
        second_volume = volume_km3_for_radius(collision_radii[second]);
    const double merged_volume = first_volume + second_volume;
    if (!(merged_volume > 0.0) || !std::isfinite(merged_volume))
        throw std::runtime_error("collision merge produced an invalid volume");

    const bool survivor_is_body = survivor < NUM_BODIES;
    const double survivor_angle =
        survivor_is_body
            ? rotation_phases[survivor] + 2.0 * PI * collision_time / rotation_period_years[survivor]
            : 0.0;
    const std::string first_name =
        first < NUM_BODIES && !body_names[first].empty() ? body_names[first] : "debris fragment";
    const std::string second_name =
        second < NUM_BODIES && !body_names[second].empty() ? body_names[second] : "debris fragment";
    const std::string survivor_name = survivor_is_body ? body_names[survivor] : "debris remnant";
    Rgb merged_color =
        survivor_is_body ? body_colors[survivor]
                         : debris_thermal_state[static_cast<size_t>(survivor - NUM_BODIES)].surface_color;

    body_active[survivor] = 1;
    body_is_proxy[survivor] = 0;
    masses[survivor] = merged_mass;
    volumes_km3[survivor] = merged_volume;
    positions[survivor] = merged_position;
    velocities[survivor] = merged_velocity;
    if (survivor_is_body) {
        body_names[survivor] = survivor_name + " remnant";
        body_colors[survivor] = merged_color;
        if (survivor >= NUM_STARS) {
            body_is_gas[survivor] = std::clamp(gas_mass / merged_mass, 0.0, 1.0);
            body_roughness[survivor] = remnant_roughness;
            body_oblateness[survivor] = remnant_oblateness;
        }
        update_body_physics(survivor);
        const double inertia = 0.4 * merged_mass * collision_radii[survivor] * collision_radii[survivor];
        const double spin_size = norm(merged_spin);
        const double new_period = spin_size > 0.0 ? 2.0 * PI * inertia / spin_size : 1e100;
        rotation_period_years[survivor] = new_period;
        rotation_phases[survivor] = survivor_angle - 2.0 * PI * collision_time / new_period;
        if (spin_size > 0.0) rotation_axes[survivor] = merged_spin / spin_size;
        set_collision_visual(survivor, relative_position, survivor_angle, assessment.energy_ratio,
                             assessment.specific_energy,
                             body_is_star[survivor] > 0.5
                                 ? CollisionMaterial::Stellar
                                 : body_is_gas[survivor] > 0.5 ? CollisionMaterial::Gas
                                                               : CollisionMaterial::Rocky);
    } else {
        const int slot = survivor - NUM_BODIES;
        const double density = merged_mass * SOLAR_MASS_KG / (merged_volume * 1e9) / 1000.0;
        densities[survivor] = density;
        collision_radii[survivor] = sphere_radius_au(merged_mass, density);
        volumes_km3[survivor] = volume_km3_for_radius(collision_radii[survivor]);
        debris_spin[static_cast<size_t>(slot)] = merged_spin;
        auto& thermal = debris_thermal_state[static_cast<size_t>(slot)];
        const Rgb incoming_color =
            survivor == first
                ? (second < NUM_BODIES ? body_colors[second]
                                       : debris_thermal_state[static_cast<size_t>(second - NUM_BODIES)].surface_color)
                : (first < NUM_BODIES ? body_colors[first]
                                      : debris_thermal_state[static_cast<size_t>(first - NUM_BODIES)].surface_color);
        const double color_blend =
            std::clamp(0.06 + 0.05 * std::sqrt(assessment.energy_ratio), 0.06, 0.22) *
            (masses[absorbed] / merged_mass);
        for (int channel = 0; channel < 3; ++channel)
            thermal.surface_color[channel] =
                std::clamp(merged_color[channel] * (1.0 - color_blend) +
                               incoming_color[channel] * color_blend,
                           0.0, 1.0);
        const double first_temp = first < NUM_BODIES ? 300.0 : debris_thermal_state[first - NUM_BODIES].temperature_kelvin;
        const double second_temp =
            second < NUM_BODIES ? 300.0 : debris_thermal_state[second - NUM_BODIES].temperature_kelvin;
        const double first_vapor = first < NUM_BODIES ? 0.0 : debris_thermal_state[first - NUM_BODIES].vapor_fraction;
        const double second_vapor =
            second < NUM_BODIES ? 0.0 : debris_thermal_state[second - NUM_BODIES].vapor_fraction;
        const double first_condensed_density =
            first < NUM_BODIES ? first_density_before
                               : debris_thermal_state[first - NUM_BODIES].condensed_density;
        const double second_condensed_density =
            second < NUM_BODIES ? second_density_before
                                : debris_thermal_state[second - NUM_BODIES].condensed_density;
        const double first_internal_energy =
            first < NUM_BODIES ? specific_internal_energy_for_temperature(300.0)
                               : debris_thermal_state[first - NUM_BODIES].specific_internal_energy;
        const double second_internal_energy =
            second < NUM_BODIES ? specific_internal_energy_for_temperature(300.0)
                                : debris_thermal_state[second - NUM_BODIES].specific_internal_energy;
        const double first_smoothing_length =
            first < NUM_BODIES ? 2.0 * first_radius_before
                               : debris_thermal_state[first - NUM_BODIES].smoothing_length_au;
        const double second_smoothing_length =
            second < NUM_BODIES ? 2.0 * second_radius_before
                                : debris_thermal_state[second - NUM_BODIES].smoothing_length_au;
        thermal.temperature_kelvin = (first_mass * first_temp + second_mass * second_temp) / merged_mass;
        thermal.vapor_fraction = (first_mass * first_vapor + second_mass * second_vapor) / merged_mass;
        thermal.condensed_density =
            (first_mass * first_condensed_density + second_mass * second_condensed_density) / merged_mass;
        thermal.specific_internal_energy =
            (first_mass * first_internal_energy + second_mass * second_internal_energy) / merged_mass +
            assessment.specific_energy;
        thermal.system_index = collision_system_index(first, second);
        thermal.temperature_kelvin =
            std::max(300.0, temperature_for_specific_internal_energy(thermal.specific_internal_energy));
        thermal.smoothing_length_au =
            std::max(2.0 * collision_radii[survivor],
                     (first_mass * first_smoothing_length + second_mass * second_smoothing_length) / merged_mass);
    }

    deactivate_collision_body(absorbed, survivor);

    for (int moon = 0; moon < NUM_MOONS; ++moon) {
        if (absorbed >= NUM_BODIES) break;
        if (moon_parent_body_indices[moon] != absorbed) continue;
        moon_parent_body_indices[moon] = survivor;
        const int moon_body = NUM_STARS + NUM_PLANETS + moon;
        if (body_active[moon_body])
            moon_orbit_radii[moon] = norm(positions[moon_body] - positions[survivor]);
    }

    if (survivor_is_body) {
        for (int channel = 0; channel < 3; ++channel) {
            const float c = static_cast<float>(merged_color[channel]);
            body_color_array[survivor * 3 + channel] = c;
            linear_body_colors[survivor][channel] =
                c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        body_albedos[survivor] = (linear_body_colors[survivor][0] + linear_body_colors[survivor][1] +
                                   linear_body_colors[survivor][2]) /
                                  3.0;

        const double new_density = densities[survivor];
        if (survivor < NUM_STARS) {
            star_masses[survivor] = merged_mass;
            star_colors[survivor] = merged_color;
            star_names[survivor] = body_names[survivor];
            star_densities[survivor] = new_density;
            star_rotation_period_years[survivor] = rotation_period_years[survivor];
            star_luminosities[survivor] =
                stellar_luminosity(star_types[survivor], merged_mass, collision_radii[survivor]);
        } else if (survivor < NUM_STARS + NUM_PLANETS) {
            const int planet = survivor - NUM_STARS;
            planet_names[planet] = body_names[survivor];
            planet_masses[planet] = merged_mass;
            planet_densities[planet] = new_density;
            planet_colors[planet] = merged_color;
            planet_rotation_period_hours[planet] = rotation_period_years[survivor] * 24.0 * DAYS_PER_YEAR;
        } else {
            const int moon = survivor - NUM_STARS - NUM_PLANETS;
            moon_names[moon] = body_names[survivor];
            moon_masses[moon] = merged_mass;
            moon_densities[moon] = new_density;
            moon_colors[moon] = merged_color;
            moon_rotation_period_hours[moon] = rotation_period_years[survivor] * 24.0 * DAYS_PER_YEAR;
        }
        forget_history(survivor);
    }
    if (absorbed < NUM_BODIES) forget_history(absorbed);
    streamed_state_changed = true;

    cached_acceleration.reset();
    if (atmospheres_initialized) rebuild_atmospheres();

    if (debris_capacity_fallback)
        show_status("Debris pool full; merged " + first_name + " and " + second_name + " instead.");
    else
        show_status("Merged " + first_name + " and " + second_name + " at " +
                    fmt("%.2f deg, b/R = %.2f, v = %.3g AU/yr.",
                        impact.impact_angle * 180.0 / PI, impact.impact_parameter,
                        norm(impact.relative_velocity)));
}

// Advance one DT, resolving each swept collision at its estimated contact time.
static bool physics_step() {
    if (pending_collision) return false;
    update_active_relativistic_system();
    static const AccelFn accel = [](const Vec3s& p, const Vec3s& v) { return acceleration_now(p, v); };
    double remaining = DT;
    double elapsed = 0.0;

    while (remaining > 0.0) {
        Vec3s previous_positions = positions;
        Vec3s previous_velocities = velocities;
        const SphResult sph_start = evaluate_debris_sph(positions, velocities);
        const double cfl_dt = debris_sph_cfl_timestep(positions, velocities);
        const double step_dt = std::min(remaining, std::max(cfl_dt, 1e-12));
        Vec3s a0 = cached_acceleration ? *cached_acceleration : acceleration_now(positions, velocities);
        std::optional<Vec3s> a_end =
            find_integrator(integrator_name)(positions, velocities, step_dt, a0, accel);

        auto collision = detect_collision_event(positions, previous_positions, velocities, previous_velocities,
                                                collision_radii, &body_active, &body_is_proxy);
        if (!collision) {
            const SphResult sph_end = evaluate_debris_sph(positions, velocities);
            advance_debris_internal_energy(step_dt, sph_start.specific_energy_rate,
                                           sph_end.specific_energy_rate);
            elapsed += step_dt;
            remaining -= step_dt;
            bool debris_active = false;
            for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot)
                debris_active = debris_active || body_active[debris_body_index(slot)];
            if (debris_active) cached_acceleration.reset();
            else cached_acceleration = std::move(a_end);
            if (remaining > 0.0) continue;
            update_debris_thermal_state(DT);
            age_collision_visuals(DT);
            if (debris_active) cached_acceleration.reset();
            return true;
        }

        const double collision_dt = step_dt * collision->time_fraction;
        positions = std::move(previous_positions);
        velocities = std::move(previous_velocities);
        if (collision_dt > 0.0) {
            find_integrator(integrator_name)(positions, velocities, collision_dt, a0, accel);
            const SphResult sph_end = evaluate_debris_sph(positions, velocities);
            advance_debris_internal_energy(collision_dt, sph_start.specific_energy_rate,
                                           sph_end.specific_energy_rate);
        }
        place_collision_pair_at_contact(*collision);
        const double collision_time = simulation_years + elapsed + collision_dt;
        const double energy_before_collision = tracked_energy();
        const double elapsed_in_step = elapsed + collision_dt;
        age_collision_visuals(elapsed_in_step);
        const uint64_t event_serial = ++collision_event_serial;
        pending_collision = PendingCollision{*collision, collision_time, elapsed_in_step,
                                             energy_before_collision, 0.0, event_serial};
        collision_event_display =
            CollisionEventDisplay{collision->first, collision->second, collision_time};
        set_pending_collision_visuals(*collision, collision_time, 0.0);
        cached_acceleration.reset();
        const auto body_label = [](int body) {
            return body >= 0 && body < static_cast<int>(body_names.size()) && !body_names[body].empty()
                       ? body_names[body]
                       : std::string("debris");
        };
        show_status(fmt("Impact: %s and %s are deforming at contact; ejecta will release as the impact evolves.",
                        body_label(collision->first).c_str(), body_label(collision->second).c_str()));
        return false;
    }
    update_debris_thermal_state(DT);
    age_collision_visuals(DT);
    cached_acceleration.reset();
    return true;
}

static void resolve_pending_collision() {
    if (!pending_collision) return;
    const PendingCollision impact = *pending_collision;
    merge_collision_bodies(impact.event, impact.simulation_time, impact.serial);
    account_collision_energy(impact.energy_before, impact.event);
    update_debris_thermal_state(impact.elapsed_in_step);
    pending_collision.reset();
    simulation_step_accumulator = 0.0;
    update_active_relativistic_system();
    cached_acceleration.reset();
    diagnostics_rebaseline = true;
    record_history();
    show_status("Impact resolved; ejecta are evolving.");
}

static void advance_pending_collision_event(double delta_time) {
    if (!pending_collision) return;
    pending_collision->wall_elapsed += std::clamp(delta_time, 0.0, 0.1);
    set_pending_collision_visuals(pending_collision->event, pending_collision->simulation_time,
                                  pending_collision->wall_elapsed);
    if (pending_collision->wall_elapsed >= 1.25) resolve_pending_collision();
}

// ============================================================
// CONSERVATION DIAGNOSTICS
// A symplectic integrator keeps the energy error bounded; linear and
// angular momentum should stay constant to round-off.
// ============================================================

static const double DIAGNOSTICS_INTERVAL = 0.25;  // wall-clock seconds between panel updates
static const size_t DIAGNOSTICS_HISTORY = 600;
static bool have_baseline = false;
static double baseline_energy = 0.0;
static Vec3 baseline_angular_momentum;
static double last_diagnostics_update = 0.0;
static std::vector<double> energy_error_times, energy_error_values;
struct Diagnostics {
    double energy = 0.0, energy_error = 0.0, momentum = 0.0, angular_error = 0.0;
};
static Diagnostics diagnostics;

static double perf_now() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Recompute conserved quantities for the panel and HUD.
static void update_diagnostics(bool force = false) {
    double now = perf_now();
    if (!force && !diagnostics_rebaseline && now - last_diagnostics_update < DIAGNOSTICS_INTERVAL) return;
    last_diagnostics_update = now;

    Conserved c = conserved_quantities(positions, velocities, masses,collision_radii);
    for (int body = 0; body < NUM_BODIES; ++body) {
        if (!body_active[body] || body_is_proxy[body]) continue;
        const Vec3 spin = body_spin_angular_momentum(body);
        c.angular_momentum += spin;
        const double moment_of_inertia = 0.4 * masses[body] * collision_radii[body] * collision_radii[body];
        if (moment_of_inertia > 0.0)
            c.energy += dot(spin, spin) / (2.0 * moment_of_inertia);
        c.energy += masses[body] * body_specific_internal_energy[body];
    }
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
        const int body = debris_body_index(slot);
        if (!body_active[body]) continue;
        const Vec3 spin = debris_spin[static_cast<size_t>(slot)];
        const double inertia = 0.4 * masses[body] * collision_radii[body] * collision_radii[body];
        c.angular_momentum += spin;
        if (inertia > 0.0) c.energy += dot(spin, spin) / (2.0 * inertia);
        c.energy += masses[body] *
                    debris_thermal_state[static_cast<size_t>(slot)].specific_internal_energy;
    }
    c.energy += radiated_energy - thermal_floor_energy_added;
    if (diagnostics_rebaseline || !have_baseline) {
        baseline_energy = c.energy;
        baseline_angular_momentum = c.angular_momentum;
        have_baseline = true;
        diagnostics_rebaseline = false;
        energy_error_times.clear();
        energy_error_values.clear();
    }

    double energy_error = baseline_energy != 0.0 ? std::fabs((c.energy - baseline_energy) / baseline_energy) : 0.0;
    double angular_error = norm(c.angular_momentum - baseline_angular_momentum) /
                           std::max(norm(baseline_angular_momentum), 1e-300);

    // While paused the time stands still; repeated points would only pile up.
    if (energy_error_times.empty() || simulation_years != energy_error_times.back()) {
        energy_error_times.push_back(simulation_years);
        energy_error_values.push_back(std::log10(std::max(energy_error, 1e-16)));
    }
    if (energy_error_times.size() > DIAGNOSTICS_HISTORY) {
        energy_error_times.erase(energy_error_times.begin());
        energy_error_values.erase(energy_error_values.begin());
    }

    diagnostics = {c.energy, energy_error, norm(c.momentum), angular_error};
}

// Plain verdict and its colour for a relative energy error.
static std::pair<std::string, Rgba> energy_verdict(double energy_error) {
    if (energy_error < ENERGY_ERROR_GOOD) return {"good", VERDICT_GOOD};
    if (energy_error < ENERGY_ERROR_POOR) return {"acceptable", VERDICT_FAIR};
    return {"poor, reduce dt", MARK_RED};
}

// ============================================================
// SCENARIOS
// Classic three-body initial conditions for the central trinary. Values from
// the literature use G = 1; in G = 4 pi^2 units the same positions and masses
// need velocities scaled by 2 pi (and times divided by 2 pi).
// The trinary's planets are moved onto circular orbits around the stars'
// centre of mass, far enough out to act as near-test particles.
// ============================================================

static std::vector<int> TRINARY_STARS, TRINARY_PLANETS, TRINARY_BODIES;

struct ScenarioBuilder {
    std::string name;
    Stars (*builder)();
    double r_in, r_out;
};
static Stars figure_eight_builder() { return figure_eight_stars(); }
static Stars lagrange_builder() { return lagrange_triangle_stars(); }
static Stars hierarchical_builder() { return hierarchical_triple_stars(); }
static Stars pythagorean_builder() { return pythagorean_stars(); }
static const std::vector<ScenarioBuilder> SCENARIO_BUILDERS = {
    {"Figure-8 (periodic)", figure_eight_builder, 10.0, 30.0},
    {"Lagrange triangle (unstable)", lagrange_builder, 10.0, 30.0},
    {"Hierarchical triple (stable)", hierarchical_builder, 12.0, 32.0},
    {"Pythagorean (stress test)", pythagorean_builder, 10.0, 30.0},
};

struct CollisionPreset {
    std::string name;
    int first_body;
    int second_body;
    double contact_speed_in_escape_speeds;
};
static std::vector<CollisionPreset> COLLISION_PRESETS;

static void initialize_collision_presets() {
    const auto planet_body = [](size_t trinary_planet_index) {
        return NUM_STARS + TRINARY_PLANETS.at(trinary_planet_index);
    };
    const auto first_moon_body = [](int planet) {
        if (planet_moon_indices.at(planet).empty())
            throw std::logic_error("A collision preset requires a moon for its trinary planet.");
        return NUM_STARS + NUM_PLANETS + planet_moon_indices[planet].front();
    };

    const int rocky_one = planet_body(0);
    const int rocky_two = planet_body(1);
    const int gas_one = planet_body(6);
    const int rocky_moon = first_moon_body(TRINARY_PLANETS.at(0));
    const int gas_moon = first_moon_body(TRINARY_PLANETS.at(6));
    COLLISION_PRESETS = {
        {"Rock on rock (pre-impact)", rocky_one, rocky_two, 1.2},
        {"Rock on moon (pre-impact)", rocky_one, rocky_moon, 1.2},
        {"Gas on rock (pre-impact)", gas_one, rocky_one, 1.2},
        {"Gas on moon (pre-impact)", gas_one, gas_moon, 1.2},
        {"Star on star (pre-impact)", TRINARY_STARS.at(0), TRINARY_STARS.at(1), 1.2},
        {"Star on gas (pre-impact)", TRINARY_STARS.at(0), gas_one, 1.2},
        {"Star on rock (pre-impact)", TRINARY_STARS.at(0), rocky_one, 1.2},
    };
}

static const CollisionPreset* collision_preset_for(const std::string& name) {
    const auto found = std::find_if(COLLISION_PRESETS.begin(), COLLISION_PRESETS.end(),
                                    [&](const CollisionPreset& preset) { return preset.name == name; });
    return found == COLLISION_PRESETS.end() ? nullptr : &*found;
}

static const std::map<std::string, std::string> SCENARIO_NOTES = {
    {"Original (chaotic)", "Arbitrary start: chaotic, planets scatter quickly."},
    {"Figure-8 (periodic)", "Equal masses on one figure-eight; repeats every 1.0068 yr."},
    {"Lagrange triangle (unstable)", "Rigid rotating triangle; tiny perturbations break it up."},
    {"Hierarchical triple (stable)", "Binary (P = 0.19 yr) + outer star (P = 6.45 yr)."},
    {"Pythagorean (stress test)", "Close encounters; fixed dt fails by ~3 yr. Watch |ΔE/E₀|."},
    {"Rock on rock (pre-impact)", "Two rocky planets approach head-on; camera follows the encounter through impact."},
    {"Rock on moon (pre-impact)", "A rocky planet approaches its moon; camera follows the encounter through impact."},
    {"Gas on rock (pre-impact)", "A gas giant approaches a rocky planet; camera follows the encounter through impact."},
    {"Gas on moon (pre-impact)", "A gas giant approaches a rocky moon; camera follows the encounter through impact."},
    {"Star on star (pre-impact)", "Two stars approach head-on; camera follows the encounter and remnant."},
    {"Star on gas (pre-impact)", "A star approaches a gas giant; camera follows the encounter through impact."},
    {"Star on rock (pre-impact)", "A star approaches a rocky planet; camera follows the encounter through impact."},
};

struct Scenario {
    Vec3s pos, vel;
    Doubles mass, planet_radii;
    int collision_first = -1;
    int collision_second = -1;
};

// Full-system (positions, velocities, masses, trinary planet radii) for a scenario.
static Scenario build_scenario(const std::string& name) {
    Scenario s{initial_positions, initial_velocities, initial_masses, {}};
    for (int p : TRINARY_PLANETS) s.planet_radii.push_back(planet_orbit_radii[p]);
    if (const CollisionPreset* preset = collision_preset_for(name)) {
        const int first = preset->first_body;
        const int second = preset->second_body;
        const double first_mass = s.mass.at(first);
        const double second_mass = s.mass.at(second);
        const Vec3 center = (s.pos.at(first) * first_mass + s.pos.at(second) * second_mass) /
                            (first_mass + second_mass);
        const Vec3 center_velocity = (s.vel.at(first) * first_mass + s.vel.at(second) * second_mass) /
                                     (first_mass + second_mass);
        const PreimpactCollisionApproach approach = preimpact_collision_approach(
            center, center_velocity, first_mass, second_mass, collision_radii.at(first),
            collision_radii.at(second), {0.0, 0.0, 1.0}, 2.2,
            preset->contact_speed_in_escape_speeds);
        s.pos[first] = approach.first_position;
        s.pos[second] = approach.second_position;
        s.vel[first] = approach.first_velocity;
        s.vel[second] = approach.second_velocity;
        s.collision_first = first;
        s.collision_second = second;
        return s;
    }

    const ScenarioBuilder* found = nullptr;
    for (const auto& b : SCENARIO_BUILDERS)
        if (b.name == name) found = &b;
    if (!found) return s;

    Stars stars = found->builder();
    size_t n_planets = TRINARY_PLANETS.size();
    s.planet_radii.assign(n_planets, 0.0);
    for (size_t k = 0; k < n_planets; ++k) {
        double t = n_planets == 1 ? 0.0 : static_cast<double>(k) / (n_planets - 1);
        s.planet_radii[k] = found->r_in * std::pow(found->r_out / found->r_in, t);
    }
    double star_mass_sum = 0.0;
    for (double m : stars.masses) star_mass_sum += m;
    auto [planet_pos, planet_vel] = circular_planet_orbits(s.planet_radii, star_mass_sum);

    Vec3 old_com_pos = weighted_average(s.pos, s.mass, TRINARY_BODIES);
    Vec3 old_com_vel = weighted_average(s.vel, s.mass, TRINARY_BODIES);
    Vec3s moon_position_offsets(NUM_MOONS), moon_velocity_offsets(NUM_MOONS);
    for (int planet : TRINARY_PLANETS) {
        int planet_body = NUM_STARS + planet;
        for (int moon : planet_moon_indices[planet]) {
            int moon_body = NUM_STARS + NUM_PLANETS + moon;
            moon_position_offsets[moon] = s.pos[moon_body] - s.pos[planet_body];
            moon_velocity_offsets[moon] = s.vel[moon_body] - s.vel[planet_body];
        }
    }

    for (size_t k = 0; k < TRINARY_STARS.size(); ++k) s.mass[TRINARY_STARS[k]] = stars.masses[k];
    for (size_t k = 0; k < TRINARY_STARS.size(); ++k) {
        s.pos[TRINARY_STARS[k]] = stars.pos[k];
        s.vel[TRINARY_STARS[k]] = stars.vel[k];
    }
    for (size_t k = 0; k < TRINARY_PLANETS.size(); ++k) {
        int planet = TRINARY_PLANETS[k];
        int planet_body = NUM_STARS + planet;
        s.pos[planet_body] = planet_pos[k];
        s.vel[planet_body] = planet_vel[k];
        for (int moon : planet_moon_indices[planet]) {
            int moon_body = NUM_STARS + NUM_PLANETS + moon;
            s.pos[moon_body] = planet_pos[k] + moon_position_offsets[moon];
            s.vel[moon_body] = planet_vel[k] + moon_velocity_offsets[moon];
        }
    }

    // Keep the trinary where it was in the galaxy, then zero total momentum again.
    Vec3 pos_shift = old_com_pos - weighted_average(s.pos, s.mass, TRINARY_BODIES);
    for (int b : TRINARY_BODIES) s.pos[b] += pos_shift;
    Vec3 vel_shift = old_com_vel - weighted_average(s.vel, s.mass, TRINARY_BODIES);
    for (int b : TRINARY_BODIES) s.vel[b] += vel_shift;
    Vec3 momentum;
    double total_mass = 0.0;
    for (int i = 0; i < NUM_BODIES; ++i) {
        momentum += s.mass[i] * s.vel[i];
        total_mass += s.mass[i];
    }
    for (auto& v : s.vel) v -= momentum / total_mass;
    return s;
}

static std::vector<std::string> SCENARIO_NAMES;
static std::map<std::string, Scenario> scenarios;
static std::string scenario_name;

static void reset_simulation();
static void focus_on_collision(int first_body, int second_body);
static void clear_collision_focus();

// Load a scenario as the new initial state and restart from it.
static void apply_scenario(const std::string& name) {
    scenario_name = name;
    const Scenario& s = scenarios.at(name);
    if (s.collision_first >= 0) {
        DT = std::min(DT, 1e-7);
        time_scale = std::min(time_scale, 0.5);
    }
    initial_positions = s.pos;
    initial_velocities = s.vel;
    initial_masses = s.mass;
    for (int star : TRINARY_STARS)
        initial_volumes_km3[star] = volume_km3_for_radius(stellar_radius_au(star_types[star], initial_masses[star]));
    for (size_t k = 0; k < TRINARY_PLANETS.size(); ++k) planet_orbit_radii[TRINARY_PLANETS[k]] = s.planet_radii[k];
    reset_simulation();
    if (s.collision_first >= 0)
        focus_on_collision(s.collision_first, s.collision_second);
    else
        clear_collision_focus();
}



// ============================================================
// POSITION HISTORY (light delay and trails)
// Recent steps for all bodies, oldest first. When the buffer is full the
// oldest HISTORY_TRIM_BATCH entries are dropped in one shift.
// ============================================================

static const Vec3 OBSERVER{0.0, 0.0, -100.0};
static const int HISTORY_CAPACITY = TRAIL_LENGTH + HISTORY_TRIM_BATCH;
static Doubles history_times;
static Vec3s history_positions;  // HISTORY_CAPACITY x NUM_BODIES, row-major
static int history_length = 0;

static Vec3& history_at(int row, int body) { return history_positions[static_cast<size_t>(row) * NUM_BODIES + body]; }

static void record_history() {
    if (history_length > 0 && simulation_years == history_times[history_length - 1]) {
        for (int b = 0; b < NUM_BODIES; ++b)
            history_at(history_length - 1, b) = positions[b];
        return;
    }
    if (history_length == HISTORY_CAPACITY) {
        int keep = HISTORY_CAPACITY - HISTORY_TRIM_BATCH;
        std::copy(history_times.begin() + HISTORY_TRIM_BATCH, history_times.end(), history_times.begin());
        std::copy(history_positions.begin() + static_cast<long>(HISTORY_TRIM_BATCH) * NUM_BODIES,
                  history_positions.end(), history_positions.begin());
        history_length = keep;
    }
    history_times[history_length] = simulation_years;
    for (int b = 0; b < NUM_BODIES; ++b) history_at(history_length, b) = positions[b];
    history_length += 1;
}

static void reset_history() {
    history_times[0] = simulation_years;
    for (int b = 0; b < NUM_BODIES; ++b) history_at(0, b) = positions[b];
    history_length = 1;
}

// Collapse one body's history onto its current position (after a teleport).
static void forget_history(int body_index) {
    for (int r = 0; r < history_length; ++r) history_at(r, body_index) = positions[body_index];
}

// Per body, the time whose light reaches OBSERVER now.
static Doubles light_delayed_times() {
    Doubles t(NUM_BODIES);
    for (int i = 0; i < NUM_BODIES; ++i) t[i] = simulation_years - norm(positions[i] - OBSERVER) / C_AU_PER_YEAR;
    return t;
}

// Positions as seen from OBSERVER (retarded by light travel time), from the history.
static Vec3s apparent_positions() {
    if (history_length < 2)
        return Vec3s(positions.begin(), positions.begin() + NUM_BODIES);

    auto first = history_times.begin(), last = history_times.begin() + history_length;
    Doubles target = light_delayed_times();
    Vec3s out(NUM_BODIES);
    for (int b = 0; b < NUM_BODIES; ++b) {
        int high = static_cast<int>(std::upper_bound(first, last, target[b]) - first);
        high = std::clamp(high, 1, history_length - 1);
        int low = high - 1;
        double span = history_times[high] - history_times[low];
        double fraction = std::clamp((target[b] - history_times[low]) / (span > 0.0 ? span : 1.0), 0.0, 1.0);
        Vec3 start = history_at(low, b);
        out[b] = start + (history_at(high, b) - start) * fraction;
    }
    return out;
}

// ============================================================
// BODY EDITING (control panel callbacks)
// ============================================================

struct ValueLimit {
    double minimum;
    const char* label;
    const char* unit;
};
// property: (minimum, label, unit)
static const std::map<std::string, ValueLimit> BODY_VALUE_LIMITS = {
    {"mass", {MIN_MASS_SOLAR, "Mass", "solar masses"}},
    {"volume", {MIN_VOLUME_KM3, "Volume", "km³"}},
    {"rotation_period", {MIN_ROTATION_PERIOD_DAYS, "Rotation period", "days"}},
};

// Current value of an editable scalar property, in panel units.
static double body_value(const std::string& property_name, int body_index) {
    if (property_name == "mass") return masses[body_index];
    if (property_name == "volume") return volumes_km3[body_index];
    return rotation_period_years[body_index] * DAYS_PER_YEAR;
}

// Apply one edited value from the panel; component is the axis for vectors.
static void set_body_value(const std::string& property_name, int body_index, int component, double value) {
    if (pending_collision) {
        show_status("Resolve the collision event before editing body properties.");
        return;
    }
    auto limit = BODY_VALUE_LIMITS.find(property_name);
    if (limit != BODY_VALUE_LIMITS.end()) {
        if (!(std::isfinite(value) && value >= limit->second.minimum)) {
            std::string message = fmt("%s must be finite and at least %g %s", limit->second.label,
                                      limit->second.minimum, limit->second.unit);
            while (!message.empty() && message.back() == ' ') message.pop_back();
            show_status(message + ".");
            return;
        }
    } else if (!std::isfinite(value)) {
        show_status("Position and velocity must be finite.");
        return;
    }
    show_status("");

    if (property_name == "position") {
        positions[body_index][component] = value;
        forget_history(body_index);
        invalidate_physics_cache();
    } else if (property_name == "velocity") {
        velocities[body_index][component] = value;
        invalidate_physics_cache();
    } else if (property_name == "mass" || property_name == "volume") {
        if (property_name == "mass")
            masses[body_index] = value;
        else
            volumes_km3[body_index] = value;
        if (property_name == "mass" && body_index < NUM_STARS)
            volumes_km3[body_index] = volume_km3_for_radius(stellar_radius_au(star_types[body_index], value));
        update_body_physics(body_index);
        if (property_name == "mass") reset_history();
        invalidate_physics_cache();
    } else if (property_name == "rotation_period") {
        // Keep the current spin angle continuous across the period change.
        double old_period_years = rotation_period_years[body_index];
        double new_period_years = value / DAYS_PER_YEAR;
        double current_angle = rotation_phases[body_index] + 2.0 * PI * simulation_years / old_period_years;
        rotation_period_years[body_index] = new_period_years;
        rotation_phases[body_index] =
            std::fmod(std::fmod(current_angle - 2.0 * PI * simulation_years / new_period_years, 2.0 * PI) +
                          2.0 * PI,
                      2.0 * PI);
    }
}

static double last_trail_update = 0.0;

static void reset_simulation() {
    simulation_step_accumulator = 0.0;
    pending_collision.reset();
    collision_event_display.reset();
    active_generated_system = 0;
    system_generated = initial_system_generated;
    for (size_t system = 0; system < system_recipes.size(); ++system)
        system_recipes[system].proxy_mass = initial_system_proxy_masses[system];
    radiated_energy = 0.0;
    thermal_floor_energy_added = 0.0;
    collision_energy_residual = 0.0;
    body_active = initial_body_active;
    body_is_proxy = initial_body_is_proxy;
    body_merged_into.assign(NUM_BODIES, -1);
    debris_spin.assign(MAX_DEBRIS_BODIES, Vec3{});
    debris_thermal_state.assign(MAX_DEBRIS_BODIES, DebrisThermalState{});
    body_specific_internal_energy.assign(NUM_BODIES, 0.0);
    collision_visual_state.assign(NUM_BODIES, CollisionVisualState{});
    for (int moon = 0; moon < NUM_MOONS; ++moon)
        moon_parent_body_indices[moon] = NUM_STARS + moon_parent_planet_indices[moon];
    for (int moon = 0; moon < NUM_MOONS; ++moon) {
        int parent = moon_parent_planet_indices[moon];
        const auto& siblings = planet_moon_indices[parent];
        auto sibling = std::find(siblings.begin(), siblings.end(), moon);
        int ordinal = static_cast<int>(sibling - siblings.begin());
        moon_names[moon] = cyberpunk_moon_name(planet_names[parent], ordinal);
    }
    positions = initial_positions;
    velocities = initial_velocities;
    masses = initial_masses;
    volumes_km3 = initial_volumes_km3;
    rotation_period_years = initial_rotation_period_years;
    rotation_phases = initial_rotation_phases;
    rotation_axes = initial_rotation_axes;
    body_is_gas = initial_body_is_gas;
    planet_types = initial_planet_types;
    body_names = initial_body_names;
    body_colors = initial_body_colors;
    body_color_array = initial_body_color_array;
    linear_body_colors = initial_linear_body_colors;
    body_albedos = initial_body_albedos;
    star_names = initial_star_names;
    star_masses = initial_star_masses;
    star_densities = initial_star_densities;
    star_luminosities = initial_star_luminosities;
    star_colors = initial_star_colors;
    star_rotation_period_years = initial_star_rotation_period_years;
    planet_names = initial_planet_names;
    planet_masses = initial_planet_masses;
    planet_densities = initial_planet_densities;
    planet_colors = initial_planet_colors;
    planet_rotation_period_hours = initial_planet_rotation_period_hours;
    moon_names = initial_moon_names;
    moon_masses = initial_moon_masses;
    moon_densities = initial_moon_densities;
    moon_colors = initial_moon_colors;
    moon_rotation_period_hours = initial_moon_rotation_period_hours;
    moon_orbit_radii = initial_moon_orbit_radii;
    if (atmospheres_initialized) rebuild_atmospheres();
    update_body_physics();
    for (int body = 0; body < NUM_BODIES; ++body) {
        if (!body_active[body] || !body_is_proxy[body]) continue;
        densities[body] = 1.0;
        collision_radii[body] = sphere_radius_au(masses[body], densities[body]);
        volumes_km3[body] = volume_km3_for_radius(collision_radii[body]);
    }

    simulation_years = 0.0;
    reset_history();
    invalidate_physics_cache();
    set_paused(false);
    show_status("");
    last_trail_update = 0.0;  // refresh trails on the next frame
}

// ============================================================
// PROCEDURAL BACKGROUND STAR CHUNKS
// ============================================================

static const double BACKGROUND_CHUNK_SIZE = 200.0;
static const int STARS_PER_CHUNK = 24000;
using ChunkKey = std::array<int, 3>;
static std::vector<ChunkKey> BACKGROUND_CHUNK_OFFSETS;

// One row per star: x y z r g b size.
static std::vector<float> generate_star_chunk(int chunk_x, int chunk_y, int chunk_z) {
    int64_t seed = (static_cast<int64_t>(chunk_x) * 73856093 ^ static_cast<int64_t>(chunk_y) * 19349663 ^
                    static_cast<int64_t>(chunk_z) * 83492791) &
                   0xFFFFFFFFLL;
    Rng chunk_rng(static_cast<uint64_t>(seed));

    Vec3 origin = Vec3{static_cast<double>(chunk_x), static_cast<double>(chunk_y), static_cast<double>(chunk_z)} *
                  BACKGROUND_CHUNK_SIZE;
    Vec3 upper = origin + Vec3{BACKGROUND_CHUNK_SIZE, BACKGROUND_CHUNK_SIZE, BACKGROUND_CHUNK_SIZE};

    // Most stars are scattered evenly; a quarter form loose local clusters.
    Vec3s star_pos(STARS_PER_CHUNK);
    for (auto& p : star_pos)
        p = origin + Vec3{chunk_rng.random(), chunk_rng.random(), chunk_rng.random()} * BACKGROUND_CHUNK_SIZE;

    int cluster_count = STARS_PER_CHUNK / 4;
    Vec3s cluster_centers(16);
    for (auto& c : cluster_centers)
        c = origin + Vec3{chunk_rng.random(), chunk_rng.random(), chunk_rng.random()} * BACKGROUND_CHUNK_SIZE;
    std::vector<int> cluster_ids(cluster_count);
    for (auto& id : cluster_ids) id = chunk_rng.integers(0, static_cast<int>(cluster_centers.size()));

    for (int i = 0; i < cluster_count; ++i) {
        Vec3 jitter{chunk_rng.normal(0.0, BACKGROUND_CHUNK_SIZE * 0.045),
                    chunk_rng.normal(0.0, BACKGROUND_CHUNK_SIZE * 0.045),
                    chunk_rng.normal(0.0, BACKGROUND_CHUNK_SIZE * 0.045)};
        Vec3 p = cluster_centers[cluster_ids[i]] + jitter;
        for (int k = 0; k < 3; ++k) p[k] = std::clamp(p[k], origin[k], upper[k]);
        star_pos[i] = p;
    }

    std::vector<int> spectral_classes(STARS_PER_CHUNK);
    for (auto& c : spectral_classes) c = chunk_rng.choice({0.62, 0.25, 0.11, 0.02});
    static const double palette[4][3] = {
        {0.72, 0.27, 0.12},  // red
        {1.00, 0.55, 0.28},  // orange
        {0.82, 0.88, 1.00},  // white
        {0.52, 0.68, 1.00},  // blue-white
    };

    std::vector<double> brightness(STARS_PER_CHUNK);
    for (auto& b : brightness) b = std::clamp(chunk_rng.lognormal(-0.3, 0.75), 0.12, 1.5);

    static const double class_sizes[4] = {0.8, 0.95, 1.15, 1.5};
    std::vector<float> out;
    out.reserve(static_cast<size_t>(STARS_PER_CHUNK) * 7);
    std::vector<double> sizes(STARS_PER_CHUNK);
    for (int i = 0; i < STARS_PER_CHUNK; ++i)
        sizes[i] = std::clamp(class_sizes[spectral_classes[i]] * chunk_rng.lognormal(0.0, 0.35), 0.7, 3.5);

    for (int i = 0; i < STARS_PER_CHUNK; ++i) {
        out.push_back(static_cast<float>(star_pos[i].x));
        out.push_back(static_cast<float>(star_pos[i].y));
        out.push_back(static_cast<float>(star_pos[i].z));
        for (int k = 0; k < 3; ++k)
            out.push_back(static_cast<float>(std::clamp(palette[spectral_classes[i]][k] * brightness[i], 0.0, 1.5)));
        out.push_back(static_cast<float>(sizes[i]));
    }
    return out;
}

// ============================================================
// NEBULAE (fixed backdrop blobs, raymarched in NEBULA_FRAGMENT_SHADER)
// ============================================================

static std::vector<float> nebula_centers_data, nebula_colors_data;

static void init_nebulae() {
    Rng nebula_rng(42);
    Vec3s directions(NUM_NEBULAE);
    for (auto& d : directions) {
        d = nebula_rng.normal3();
    }
    for (auto& d : directions) d /= norm(d);

    Doubles distances(NUM_NEBULAE), radii(NUM_NEBULAE);
    for (auto& d : distances) d = nebula_rng.uniform(12.0, 85.0);
    for (auto& r : radii) r = nebula_rng.uniform(2.0, 5.0);

    static const float palette[4][3] = {
        {0.035f, 0.012f, 0.075f},  // violet
        {0.008f, 0.045f, 0.055f},  // teal
        {0.055f, 0.014f, 0.025f},  // rose
        {0.050f, 0.032f, 0.008f},  // amber
    };
    std::vector<int> color_ids(NUM_NEBULAE);
    for (auto& c : color_ids) c = nebula_rng.integers(0, 4);
    std::vector<float> strengths(NUM_NEBULAE);
    for (auto& s : strengths) s = static_cast<float>(nebula_rng.uniform(0.35, 0.8));

    for (int i = 0; i < NUM_NEBULAE; ++i) {
        Vec3 p = directions[i] * distances[i];
        nebula_centers_data.insert(nebula_centers_data.end(),
                                   {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z),
                                    static_cast<float>(radii[i])});
        nebula_colors_data.insert(nebula_colors_data.end(),
                                  {palette[color_ids[i]][0], palette[color_ids[i]][1], palette[color_ids[i]][2],
                                   strengths[i]});
    }
}

// ============================================================
// CAMERA MATRIX HELPERS
// ============================================================

static Mat4 perspective(double fov_degrees, double aspect, double near_, double far_) {
    double f = 1.0 / std::tan(fov_degrees * PI / 180.0 / 2.0);
    Mat4 m;
    m.m[0][0] = f / aspect;
    m.m[1][1] = f;
    m.m[2][2] = (far_ + near_) / (near_ - far_);
    m.m[2][3] = (2 * far_ * near_) / (near_ - far_);
    m.m[3][2] = -1;
    return m;
}

static Mat4 look_at(Vec3 eye, Vec3 target, Vec3 up) {
    Vec3 forward = target - eye;
    forward /= norm(forward);

    Vec3 side = cross(forward, up);
    side /= norm(side);

    Vec3 up_vector = cross(side, forward);

    Mat4 m;
    m.m[0][0] = side.x, m.m[0][1] = side.y, m.m[0][2] = side.z, m.m[0][3] = -dot(side, eye);
    m.m[1][0] = up_vector.x, m.m[1][1] = up_vector.y, m.m[1][2] = up_vector.z, m.m[1][3] = -dot(up_vector, eye);
    m.m[2][0] = -forward.x, m.m[2][1] = -forward.y, m.m[2][2] = -forward.z, m.m[2][3] = dot(forward, eye);
    m.m[3][3] = 1;
    return m;
}

// Column-major float32 for a mat4 uniform.
static std::array<float, 16> gl_matrix(const Mat4& matrix) {
    std::array<float, 16> out;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out[c * 4 + r] = static_cast<float>(matrix.m[r][c]);
    return out;
}

// ============================================================
// OPENGL HELPERS (moderngl equivalents)
// ============================================================

static GLuint make_program(const std::string& vs_src, const std::string& fs_src) {
    auto compile = [](GLenum type, const std::string& src) {
        GLuint s = glCreateShader(type);
        const char* p = src.c_str();
        glShaderSource(s, 1, &p, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096];
            glGetShaderInfoLog(s, sizeof log, nullptr, log);
            throw std::runtime_error(std::string("Shader compile error:\n") + log);
        }
        return s;
    };
    GLuint vs = compile(GL_VERTEX_SHADER, vs_src), fs_ = compile(GL_FRAGMENT_SHADER, fs_src);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs_);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetProgramInfoLog(prog, sizeof log, nullptr, log);
        throw std::runtime_error(std::string("Program link error:\n") + log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs_);
    return prog;
}

static GLint uloc(GLuint prog, const char* name) { return glGetUniformLocation(prog, name); }
static void set_mat4(GLuint prog, const char* name, const std::array<float, 16>& m) {
    glUseProgram(prog);
    glUniformMatrix4fv(uloc(prog, name), 1, GL_FALSE, m.data());
}
static void set_vec3(GLuint prog, const char* name, Vec3 v) {
    glUseProgram(prog);
    glUniform3f(uloc(prog, name), static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z));
}
static void set_vec2(GLuint prog, const char* name, float x, float y) {
    glUseProgram(prog);
    glUniform2f(uloc(prog, name), x, y);
}
static void set_float(GLuint prog, const char* name, float v) {
    glUseProgram(prog);
    glUniform1f(uloc(prog, name), v);
}
static void set_int(GLuint prog, const char* name, int v) {
    glUseProgram(prog);
    glUniform1i(uloc(prog, name), v);
}
static void set_vec4_array(GLuint prog, const char* name, const float* data, int count) {
    glUseProgram(prog);
    glUniform4fv(uloc(prog, name), count, data);
}
static void set_float_array(GLuint prog, const char* name, const float* data, int count) {
    glUseProgram(prog);
    glUniform1fv(uloc(prog, name), count, data);
}
static void set_int_array(GLuint prog, const char* name, const GLint* data, int count) {
    glUseProgram(prog);
    glUniform1iv(uloc(prog, name), count, data);
}

// Float attribute layout for one interleaved buffer.
struct Attrib {
    const char* name;
    int components;
};
static std::vector<Attrib> body_instance_attribs;
static void bind_attribs(GLuint vao, GLuint program, GLuint buffer, const std::vector<Attrib>& attribs,
                         GLuint divisor = 0, int base_offset = 0) {
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    int stride = 0;
    for (const auto& a : attribs) stride += a.components;
    int offset = 0;
    for (const auto& a : attribs) {
        GLint loc = glGetAttribLocation(program, a.name);
        if (loc >= 0) {
            glEnableVertexAttribArray(loc);
            glVertexAttribPointer(loc, a.components, GL_FLOAT, GL_FALSE, stride * 4,
                                  reinterpret_cast<void*>(static_cast<intptr_t>((base_offset + offset) * 4)));
            glVertexAttribDivisor(loc, divisor);
        }
        offset += a.components;
    }
}

// ============================================================
// OPENGL INITIALIZATION
// ============================================================

static GLFWwindow* window = nullptr;
static const char* WINDOW_TITLE = "N-body Star Systems";

static GLuint point_program, body_program, line_program, nebula_program, label_program, debris_program;
static GLuint nebula_vao, label_vao;
static GLuint debris_vao, debris_buffer, debris_mesh_buffer, debris_index_buffer;
static GLsizei debris_index_count = 0;
static std::array<GLuint, STAR_TYPE_COUNT> star_programs{}, star_vaos{};
static std::array<GLint, MAX_STAR_LIGHTS> star_type_ids{}, star_render_enabled{};
static std::vector<float> star_light_data, star_light_color_data, star_radius_data;
static const int LIGHT_TABLE_UNIT = 1;
static const int EXPOSURE_TEXTURE_UNIT = 3;
static GLuint light_table_texture;

static void refresh_planet_appearance(int planet_index) {
    const int body = NUM_STARS + planet_index;
    body_colors[body] = planet_colors[planet_index];
    std::array<float, 3> linear{};
    for (int k = 0; k < 3; ++k) {
        float c = static_cast<float>(planet_colors[planet_index][k]);
        if (body_color_array.size() >= static_cast<size_t>((body + 1) * 3))
            body_color_array[body * 3 + k] = c;
        linear[k] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    if (linear_body_colors.size() > static_cast<size_t>(body)) linear_body_colors[body] = linear;
    if (body_albedos.size() > static_cast<size_t>(body))
        body_albedos[body] = (linear[0] + linear[1] + linear[2]) / 3.0;
}

static void refresh_moon_appearance(int moon_index) {
    const int body = NUM_STARS + NUM_PLANETS + moon_index;
    body_colors[body] = moon_colors[moon_index];
    std::array<float, 3> linear{};
    for (int k = 0; k < 3; ++k) {
        float c = static_cast<float>(moon_colors[moon_index][k]);
        if (body_color_array.size() >= static_cast<size_t>((body + 1) * 3))
            body_color_array[body * 3 + k] = c;
        linear[k] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    if (linear_body_colors.size() > static_cast<size_t>(body)) linear_body_colors[body] = linear;
    if (body_albedos.size() > static_cast<size_t>(body))
        body_albedos[body] = (linear[0] + linear[1] + linear[2]) / 3.0;
}

// ============================================================
// SYSTEM LABELS (rasterised textures drawn as screen-space quads)
// ============================================================

struct LabelTexture {
    GLuint id;
    int width, height;
};
static std::vector<LabelTexture> system_label_textures;
static float label_scale = 1.0f;

static std::array<uint8_t, 4> palette_bytes(const Rgba& c, float alpha = 1.0f) {
    auto r = [](double v) { return static_cast<uint8_t>(std::nearbyint(v * 255.0)); };
    return {r(c[0]), r(c[1]), r(c[2]), r(c[3] * alpha)};
}

// A manila sleeve tag with the system name in dark caps.
static LabelTexture make_label_texture(const std::string& text, const std::vector<unsigned char>& font_data,
                                       float pixel_size) {
    stbtt_fontinfo font;
    stbtt_InitFont(&font, font_data.data(), stbtt_GetFontOffsetForIndex(font_data.data(), 0));
    float scale = stbtt_ScaleForMappingEmToPixels(&font, pixel_size);
    int ascent_i, descent_i, gap_i;
    stbtt_GetFontVMetrics(&font, &ascent_i, &descent_i, &gap_i);
    float ascent = ascent_i * scale;

    // Text bounds relative to the top-left anchor (ascender line), like PIL's getbbox.
    int bx0 = 1 << 30, by0 = 1 << 30, bx1 = -(1 << 30), by1 = -(1 << 30);
    float pen = 0.0f;
    struct Glyph {
        int codepoint, x0, y0, x1, y1;
        float pen;
    };
    std::vector<Glyph> glyphs;
    for (size_t i = 0; i < text.size(); ++i) {
        int cp = static_cast<unsigned char>(text[i]);
        int x0, y0, x1, y1;
        stbtt_GetCodepointBitmapBox(&font, cp, scale, scale, &x0, &y0, &x1, &y1);
        glyphs.push_back({cp, x0, y0, x1, y1, pen});
        if (x1 > x0 && y1 > y0) {
            bx0 = std::min(bx0, static_cast<int>(pen) + x0);
            bx1 = std::max(bx1, static_cast<int>(pen) + x1);
            by0 = std::min(by0, static_cast<int>(ascent) + y0);
            by1 = std::max(by1, static_cast<int>(ascent) + y1);
        }
        int advance, lsb;
        stbtt_GetCodepointHMetrics(&font, cp, &advance, &lsb);
        pen += advance * scale;
        if (i + 1 < text.size())
            pen += stbtt_GetCodepointKernAdvance(&font, cp, static_cast<unsigned char>(text[i + 1])) * scale;
    }

    int pad_x = static_cast<int>(std::nearbyint(9 * label_scale));
    int pad_y = static_cast<int>(std::nearbyint(6 * label_scale));
    int image_width = bx1 - bx0 + pad_x * 2;
    int image_height = by1 - by0 + pad_y * 2;

    std::vector<uint8_t> image(static_cast<size_t>(image_width) * image_height * 4, 0);
    auto fill = palette_bytes(MANILA, 0.92f);
    auto outline = palette_bytes(GLASS, 0.5f);
    for (int y = 0; y < image_height; ++y)
        for (int x = 0; x < image_width; ++x) {
            bool border = x == 0 || y == 0 || x == image_width - 1 || y == image_height - 1;
            const auto& c = border ? outline : fill;
            for (int k = 0; k < 4; ++k) image[(static_cast<size_t>(y) * image_width + x) * 4 + k] = c[k];
        }

    auto ink = palette_bytes(GLASS);
    for (const auto& g : glyphs) {
        int gw = g.x1 - g.x0, gh = g.y1 - g.y0;
        if (gw <= 0 || gh <= 0) continue;
        std::vector<unsigned char> coverage(static_cast<size_t>(gw) * gh);
        stbtt_MakeCodepointBitmap(&font, coverage.data(), gw, gh, gw, scale, scale, g.codepoint);
        int ox = pad_x - bx0 + static_cast<int>(g.pen) + g.x0;
        int oy = pad_y - by0 + static_cast<int>(ascent) + g.y0;
        for (int y = 0; y < gh; ++y)
            for (int x = 0; x < gw; ++x) {
                int px = ox + x, py = oy + y;
                if (px < 0 || py < 0 || px >= image_width || py >= image_height) continue;
                float m = coverage[static_cast<size_t>(y) * gw + x] / 255.0f;
                for (int k = 0; k < 4; ++k) {
                    uint8_t& dst = image[(static_cast<size_t>(py) * image_width + px) * 4 + k];
                    dst = static_cast<uint8_t>(std::nearbyint(dst * (1.0f - m) + ink[k] * m));
                }
            }
    }

    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, image_width, image_height, 0, GL_RGBA, GL_UNSIGNED_BYTE, image.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return {texture, image_width, image_height};
}

static Vec3 camera_position{0.0, 0.0, 4.5};

// Draw each system's name above its projected centre of mass, lifting any overlaps.
static void draw_system_labels(const Mat4& projection, const Mat4& view, int width, int height) {
    glDisable(GL_DEPTH_TEST);
    Mat4 view_projection = mat_mul(projection, view);
    double lift = 12.0 * label_scale;
    double gap = 4.0 * label_scale;

    struct Placed {
        double x, y, w, h;
        GLuint texture;
    };
    std::vector<Placed> placed;  // centre x, centre y, width, height, texture in framebuffer pixels
    for (size_t s = 0; s < system_star_indices.size(); ++s) {
        const LabelTexture& label = system_label_textures[s];
        Vec3 center = weighted_average(positions, masses, system_star_indices[s]);
        auto clip = mat_vec(view_projection, {center.x, center.y, center.z, 1.0});
        if (clip[3] <= 0.0) continue;

        double ndc_x = clip[0] / clip[3], ndc_y = clip[1] / clip[3], ndc_z = clip[2] / clip[3];
        if (std::fabs(ndc_x) > 1.0 || std::fabs(ndc_y) > 1.0 || !(-1.0 <= ndc_z && ndc_z <= 1.0)) continue;
        double x = (ndc_x + 1.0) * 0.5 * width;
        double y = (ndc_y + 1.0) * 0.5 * height + label.height * 0.5 + lift;
        bool moved = true;
        while (moved) {
            moved = false;
            for (const auto& p : placed) {
                if (std::fabs(x - p.x) * 2 < label.width + p.w && std::fabs(y - p.y) * 2 < label.height + p.h) {
                    y = p.y + (p.h + label.height) * 0.5 + gap;
                    moved = true;
                }
            }
        }
        placed.push_back({x, y, static_cast<double>(label.width), static_cast<double>(label.height), label.id});
    }

    glUseProgram(label_program);
    glBindVertexArray(label_vao);
    for (const auto& p : placed) {
        set_vec2(label_program, "center_ndc", static_cast<float>(p.x * 2.0 / width - 1.0),
                 static_cast<float>(p.y * 2.0 / height - 1.0));
        set_vec2(label_program, "size_ndc", static_cast<float>(p.w * 2.0 / width),
                 static_cast<float>(p.h * 2.0 / height));
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, p.texture);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }

    glEnable(GL_DEPTH_TEST);
}

// ============================================================
// BACKGROUND STAR BUFFERS
// The 3x3x3 chunks around the camera; one missing chunk is generated per frame.
// ============================================================

struct ChunkGL {
    GLuint buffer, vao;
    int count;
};
static std::map<ChunkKey, ChunkGL> background_chunks;
static std::vector<ChunkKey> pending_background_chunks;
static std::optional<ChunkKey> loaded_background_chunk;

static void release_chunk(const ChunkGL& c) {
    glDeleteVertexArrays(1, &c.vao);
    glDeleteBuffers(1, &c.buffer);
}

static void load_background_chunks(const ChunkKey& center_chunk) {
    if (!loaded_background_chunk || *loaded_background_chunk != center_chunk) {
        std::set<ChunkKey> wanted;
        for (const auto& offset : BACKGROUND_CHUNK_OFFSETS)
            wanted.insert({center_chunk[0] + offset[0], center_chunk[1] + offset[1], center_chunk[2] + offset[2]});

        for (auto it = background_chunks.begin(); it != background_chunks.end();) {
            if (!wanted.count(it->first)) {
                release_chunk(it->second);
                it = background_chunks.erase(it);
            } else {
                ++it;
            }
        }

        pending_background_chunks.clear();
        for (const auto& key : wanted)
            if (!background_chunks.count(key)) pending_background_chunks.push_back(key);
        auto dist2 = [&](const ChunkKey& k) {
            int s = 0;
            for (int i = 0; i < 3; ++i) s += (k[i] - center_chunk[i]) * (k[i] - center_chunk[i]);
            return s;
        };
        std::stable_sort(pending_background_chunks.begin(), pending_background_chunks.end(),
                         [&](const ChunkKey& a, const ChunkKey& b) { return dist2(a) < dist2(b); });
        loaded_background_chunk = center_chunk;
    }

    if (!pending_background_chunks.empty()) {
        ChunkKey chunk_key = pending_background_chunks.front();
        pending_background_chunks.erase(pending_background_chunks.begin());
        std::vector<float> data = generate_star_chunk(chunk_key[0], chunk_key[1], chunk_key[2]);
        ChunkGL c;
        c.count = static_cast<int>(data.size() / 7);
        glGenBuffers(1, &c.buffer);
        glBindBuffer(GL_ARRAY_BUFFER, c.buffer);
        glBufferData(GL_ARRAY_BUFFER, data.size() * sizeof(float), data.data(), GL_STATIC_DRAW);
        glGenVertexArrays(1, &c.vao);
        bind_attribs(c.vao, point_program, c.buffer, {{"in_position", 3}, {"in_color", 3}, {"in_size", 1}});
        background_chunks[chunk_key] = c;
    }
}

static Vec3 get_camera_forward();
static double camera_yaw = -PI / 2;
static double camera_pitch = 0.0;

// Forward, right and up unit vectors of the camera.
static std::array<Vec3, 3> camera_basis() {
    Vec3 forward = get_camera_forward();
    Vec3 right = cross(forward, WORLD_UP);
    right /= norm(right);
    return {forward, right, cross(right, forward)};
}

// Conservative frustum test for one background chunk.
static bool chunk_is_visible(const ChunkKey& chunk_key, Vec3 forward, Vec3 right, Vec3 camera_up, double aspect,
                             double far_plane) {
    Vec3 chunk_center = Vec3{chunk_key[0] + 0.5, chunk_key[1] + 0.5, chunk_key[2] + 0.5} * BACKGROUND_CHUNK_SIZE;
    Vec3 relative = chunk_center - camera_position;

    auto abs_sum = [](Vec3 v) { return std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z); };
    double depth = dot(relative, forward);
    double half_size = BACKGROUND_CHUNK_SIZE * 0.5;
    double depth_extent = half_size * abs_sum(forward);
    double horizontal_extent = half_size * abs_sum(right);
    double vertical_extent = half_size * abs_sum(camera_up);

    if (depth + depth_extent < 0.1 || depth - depth_extent > far_plane) return false;

    double farthest_depth = std::max(depth + depth_extent, 0.0);
    double half_height = farthest_depth * std::tan(FOV_DEGREES * PI / 180.0 * 0.5);
    double half_width = half_height * aspect;

    double horizontal = std::fabs(dot(relative, right));
    double vertical = std::fabs(dot(relative, camera_up));

    return horizontal <= half_width + horizontal_extent && vertical <= half_height + vertical_extent;
}

// ============================================================
// BODY MESH (one unit sphere, instanced per body)
// ============================================================

static void create_sphere_mesh(std::vector<float>& vertices, std::vector<uint32_t>& indices,
                               int latitude_segments = 192, int longitude_segments = 384) {
    for (int i = 0; i <= latitude_segments; ++i) {
        double lat = PI * i / latitude_segments;
        for (int j = 0; j <= longitude_segments; ++j) {
            double lon = 2.0 * PI * j / longitude_segments;
            vertices.push_back(static_cast<float>(std::sin(lat) * std::cos(lon)));
            vertices.push_back(static_cast<float>(std::cos(lat)));
            vertices.push_back(static_cast<float>(std::sin(lat) * std::sin(lon)));
        }
    }
    uint32_t row = longitude_segments + 1;
    for (int i = 0; i < latitude_segments; ++i)
        for (int j = 0; j < longitude_segments; ++j) {
            uint32_t top_left = i * row + j, bottom_left = (i + 1) * row + j;
            uint32_t top_right = top_left + 1, bottom_right = bottom_left + 1;
            for (uint32_t v : {top_left, bottom_left, top_right, top_right, bottom_left, bottom_right})
                indices.push_back(v);
        }
}

static const int BODY_INSTANCE_FLOATS = 21;
static std::vector<uint32_t> sphere_indices;
static std::vector<uint32_t> moon_sphere_indices;
static GLuint sphere_buffer, sphere_index_buffer, moon_sphere_buffer, moon_sphere_index_buffer;
static GLuint body_buffer, planet_vao, moon_vao;

// ============================================================
// LIGHTING AND POST-PROCESSING
// The scene renders into a multisampled float buffer in linear radiance; the
// tonemap pass turns it into display colour. Labels and the UI draw afterwards.
// ============================================================

struct Target {
    GLuint texture = 0, framebuffer = 0;
    int width = 0, height = 0;
};

static GLuint fullscreen_vao;
static GLuint tonemap_program, bloom_down_program, bloom_up_program, meter_program, exposure_program;
static Target meter_target;
// The exposure lives in a 1x1 texture that the GPU updates each frame (ping-pong),
// so the CPU never waits for the metered value. Tonemap and trails read it.
static std::array<Target, 2> exposure_targets;
static std::pair<int, int> render_size{0, 0};
static GLuint hdr_fbo = 0, hdr_color = 0, hdr_depth = 0;
static Target resolved;
static std::vector<Target> bloom_levels;  // half resolution first

static GLuint fullscreen_program(const std::string& fragment_shader,
                                 const std::vector<std::pair<const char*, int>>& samplers) {
    GLuint program = make_program(FULLSCREEN_VERTEX_SHADER, fragment_shader);
    for (const auto& [name, unit] : samplers) set_int(program, name, unit);
    return program;
}

static GLuint make_texture(int width, int height, GLenum internal_format, GLenum format, GLenum min_filter,
                           const float* data = nullptr) {
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, internal_format, width, height, 0, format, GL_FLOAT, data);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min_filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, min_filter == GL_NEAREST ? GL_NEAREST : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return texture;
}

static Target texture_target(GLuint texture, int width, int height) {
    Target t{texture, 0, width, height};
    glGenFramebuffers(1, &t.framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, t.framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.texture, 0);
    return t;
}

static Target float_target(int width, int height) {
    return texture_target(make_texture(width, height, GL_RGBA16F, GL_RGBA, GL_LINEAR), width, height);
}

static void release_target(Target& t) {
    if (t.framebuffer) glDeleteFramebuffers(1, &t.framebuffer);
    if (t.texture) glDeleteTextures(1, &t.texture);
    t = Target{};
}

static void release_render_targets() {
    if (hdr_fbo) glDeleteFramebuffers(1, &hdr_fbo);
    if (hdr_color) glDeleteRenderbuffers(1, &hdr_color);
    if (hdr_depth) glDeleteRenderbuffers(1, &hdr_depth);
    hdr_fbo = hdr_color = hdr_depth = 0;
    release_target(resolved);
    for (auto& level : bloom_levels) release_target(level);
    bloom_levels.clear();
    render_size = {0, 0};
}

// (Re)create the HDR and bloom targets when the scene size changes.
static void ensure_render_targets(int width, int height) {
    if (render_size == std::make_pair(width, height)) return;
    release_render_targets();
    render_size = {width, height};
    GLint max_samples = 1;
    glGetIntegerv(GL_MAX_SAMPLES, &max_samples);
    int samples = std::min(HDR_SAMPLES, static_cast<int>(max_samples));
    glGenRenderbuffers(1, &hdr_color);
    glBindRenderbuffer(GL_RENDERBUFFER, hdr_color);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_RGBA16F, width, height);
    glGenRenderbuffers(1, &hdr_depth);
    glBindRenderbuffer(GL_RENDERBUFFER, hdr_depth);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_DEPTH_COMPONENT24, width, height);
    glGenFramebuffers(1, &hdr_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, hdr_fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, hdr_color);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, hdr_depth);
    resolved = float_target(width, height);
    for (int level = 1; level <= BLOOM_LEVELS; ++level)
        bloom_levels.push_back(float_target(std::max(width >> level, 1), std::max(height >> level, 1)));
}

static void bind_texture(int unit, GLuint texture) {
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, texture);
}

static void run_fullscreen(GLuint program, const Target& target) {
    glBindFramebuffer(GL_FRAMEBUFFER, target.framebuffer);
    glViewport(0, 0, target.width, target.height);
    glUseProgram(program);
    glBindVertexArray(fullscreen_vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void init_post_processing() {
    glGenVertexArrays(1, &fullscreen_vao);
    tonemap_program = fullscreen_program(TONEMAP_FRAGMENT_SHADER, {{"hdr", 0}, {"bloom", 2}, {"exposure", 3}});
    bloom_down_program = fullscreen_program(BLOOM_DOWN_FRAGMENT_SHADER, {{"source", 0}});
    bloom_up_program = fullscreen_program(BLOOM_UP_FRAGMENT_SHADER, {{"source", 0}});
    meter_program = fullscreen_program(METER_FRAGMENT_SHADER, {{"hdr", 0}});
    exposure_program = fullscreen_program(EXPOSURE_FRAGMENT_SHADER, {{"meter", 0}, {"previous", 1}});

    meter_target = texture_target(
        make_texture(METER_SIZE, METER_SIZE, GL_RGBA16F, GL_RGBA, GL_LINEAR_MIPMAP_LINEAR), METER_SIZE, METER_SIZE);
    glBindTexture(GL_TEXTURE_2D, meter_target.texture);
    glGenerateMipmap(GL_TEXTURE_2D);
    set_float(exposure_program, "meter_level", static_cast<float>(std::log2(METER_SIZE)));
    set_float(exposure_program, "reference", static_cast<float>(REFERENCE_EXPOSURE));
    set_vec2(exposure_program, "metered_range", EXPOSURE_RANGE[0], EXPOSURE_RANGE[1]);
    double centre_weight = 0.0;
    for (int i = 0; i < METER_SIZE; ++i) {
        double offset = (i + 0.5) / METER_SIZE - 0.5;
        centre_weight += std::exp(-offset * offset / (2.0 * METER_CENTRE_SIGMA * METER_CENTRE_SIGMA));
    }
    centre_weight /= METER_SIZE;
    set_float(exposure_program, "centre_weight", static_cast<float>(centre_weight * centre_weight));

    const float reference = static_cast<float>(REFERENCE_EXPOSURE);
    for (auto& target : exposure_targets)
        target = texture_target(make_texture(1, 1, GL_R32F, GL_RED, GL_NEAREST, &reference), 1, 1);
}

// Blur the scene through a mip chain and sum it back up; returns the half-size result.
static GLuint run_bloom() {
    const Target* source = &resolved;
    for (const Target& level : bloom_levels) {
        bind_texture(0, source->texture);
        set_vec2(bloom_down_program, "texel", 1.0f / source->width, 1.0f / source->height);
        run_fullscreen(bloom_down_program, level);
        source = &level;
    }

    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (size_t k = bloom_levels.size() - 1; k > 0; --k) {
        const Target& coarse = bloom_levels[k];
        bind_texture(0, coarse.texture);
        set_vec2(bloom_up_program, "texel", 1.0f / coarse.width, 1.0f / coarse.height);
        run_fullscreen(bloom_up_program, bloom_levels[k - 1]);
    }
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDisable(GL_BLEND);
    return bloom_levels[0].texture;
}

// Ease the exposure toward the key over the scene's metered mean luminance.
static void meter_exposure(double delta_time) {
    if (auto_exposure) {
        bind_texture(0, resolved.texture);
        run_fullscreen(meter_program, meter_target);
        glBindTexture(GL_TEXTURE_2D, meter_target.texture);
        glGenerateMipmap(GL_TEXTURE_2D);
    }
    bind_texture(0, meter_target.texture);
    bind_texture(1, exposure_targets[0].texture);
    set_int(exposure_program, "metered", auto_exposure ? 1 : 0);
    set_float(exposure_program, "compensation", std::exp2(exposure_ev));
    double blend = auto_exposure ? 1.0 - std::exp(-delta_time / EXPOSURE_ADAPT_SECONDS) : 1.0;
    set_float(exposure_program, "blend", static_cast<float>(blend));
    run_fullscreen(exposure_program, exposure_targets[1]);
    std::swap(exposure_targets[0], exposure_targets[1]);
}

static void draw_glare(int width, int height);

// Resolve the HDR frame, meter it, add the stars' glare and bloom, and tonemap it onto the screen.
static void post_process(int width, int height, double delta_time) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, hdr_fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolved.framebuffer);
    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    meter_exposure(delta_time);
    if (show_glare) {
        glBindFramebuffer(GL_FRAMEBUFFER, resolved.framebuffer);
        glViewport(0, 0, width, height);
        draw_glare(width, height);
    }
    GLuint bloom_texture = show_bloom ? run_bloom() : resolved.texture;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, width, height);
    bind_texture(0, resolved.texture);
    bind_texture(2, bloom_texture);
    bind_texture(EXPOSURE_TEXTURE_UNIT, exposure_targets[0].texture);
    set_float(tonemap_program, "bloom_strength", show_bloom ? BLOOM_STRENGTH : 0.0f);
    float tan_half = static_cast<float>(std::tan(FOV_DEGREES * PI / 180.0 * 0.5));
    set_vec2(tonemap_program, "field_tangent", tan_half * width / height, tan_half);
    set_int(tonemap_program, "use_vignette", show_vignette ? 1 : 0);
    glBindVertexArray(fullscreen_vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glActiveTexture(GL_TEXTURE0);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
}

static void release_post_processing() {
    release_render_targets();
    release_target(meter_target);
    for (auto& target : exposure_targets) release_target(target);
    glDeleteVertexArrays(1, &fullscreen_vao);
    for (GLuint p : {tonemap_program, bloom_down_program, bloom_up_program, meter_program, exposure_program})
        glDeleteProgram(p);
}

// ============================================================
// ATMOSPHERES
// A shell around each planet with air, drawn after the opaque bodies: it adds the
// scattered light and dims what lies behind by the transmittance.
// ============================================================

static GLuint atmosphere_program, atmosphere_vao, atmosphere_buffer, shell_buffer, shell_index_buffer;
static GLsizei shell_index_count = 0;
static int atmosphere_count = 0;

// Gas giants always; rocky worlds by the same seed rules as their ocean colouring.
static bool has_atmosphere(double seed, double is_gas) {
    auto fraction = [](float v) { return v - std::floor(v); };
    float s = static_cast<float>(seed);
    bool ocean_world = fraction(s * 3.7f) > 0.65f;
    return is_gas > 0.5 || ocean_world || fraction(s * 9.1f) > 0.45f;
}

static void init_atmospheres() {
    atmosphere_count = 0;
    std::vector<float> data;  // per shell: body, is_gas, haze rgb
    for (int i = NUM_STARS; i < NUM_STARS + NUM_PLANETS; ++i) {
        if (!body_active[i] || body_is_proxy[i]) continue;
        if (!has_atmosphere(body_seeds[i], body_is_gas[i])) continue;
        bool gas = body_is_gas[i] > 0.5;
        data.insert(data.end(), {static_cast<float>(i), static_cast<float>(body_is_gas[i]),
                                 gas ? linear_body_colors[i][0] : 1.0f, gas ? linear_body_colors[i][1] : 1.0f,
                                 gas ? linear_body_colors[i][2] : 1.0f});
        ++atmosphere_count;
    }

    atmosphere_program = make_program(ATMOSPHERE_VERTEX_SHADER, ATMOSPHERE_FRAGMENT_SHADER);
    set_int(atmosphere_program, "light_table", LIGHT_TABLE_UNIT);
    std::vector<float> shell_vertices;
    std::vector<uint32_t> shell_indices;
    create_sphere_mesh(shell_vertices, shell_indices);
    shell_index_count = static_cast<GLsizei>(shell_indices.size());
    glGenBuffers(1, &shell_buffer);
    glBindBuffer(GL_ARRAY_BUFFER, shell_buffer);
    glBufferData(GL_ARRAY_BUFFER, shell_vertices.size() * sizeof(float), shell_vertices.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &atmosphere_buffer);
    glBindBuffer(GL_ARRAY_BUFFER, atmosphere_buffer);
    glBufferData(GL_ARRAY_BUFFER, std::max<size_t>(data.size(), 1) * sizeof(float), data.data(), GL_STATIC_DRAW);
    glGenVertexArrays(1, &atmosphere_vao);
    bind_attribs(atmosphere_vao, atmosphere_program, shell_buffer, {{"in_unit_position", 3}});
    bind_attribs(atmosphere_vao, atmosphere_program, atmosphere_buffer,
                 {{"in_body", 1}, {"in_is_gas", 1}, {"in_haze", 3}}, 1);
    glGenBuffers(1, &shell_index_buffer);
    glBindVertexArray(atmosphere_vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, shell_index_buffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, shell_indices.size() * sizeof(uint32_t), shell_indices.data(),
                 GL_STATIC_DRAW);
    atmospheres_initialized = true;
}

static void draw_atmospheres(const Mat4& projection, const Mat4& view) {
    if (atmosphere_count == 0) return;
    set_mat4(atmosphere_program, "view", gl_matrix(view));
    set_mat4(atmosphere_program, "projection", gl_matrix(projection));
    set_vec3(atmosphere_program, "camera_position", camera_position);
    set_vec4_array(atmosphere_program, "star_lights", star_light_data.data(), MAX_STAR_LIGHTS);
    set_vec4_array(atmosphere_program, "star_light_colors", star_light_color_data.data(), MAX_STAR_LIGHTS);
    set_float_array(atmosphere_program, "star_radii", star_radius_data.data(), MAX_STAR_LIGHTS);
    set_int(atmosphere_program, "use_shadows", show_shadows ? 1 : 0);
    set_int(atmosphere_program, "use_bounce", show_planetshine ? 1 : 0);

    glEnable(GL_CULL_FACE);
    glDepthMask(GL_FALSE);
    glBlendFuncSeparate(GL_ONE, GL_SRC_ALPHA, GL_ZERO, GL_ONE);
    glBindVertexArray(atmosphere_vao);
    glDrawElementsInstanced(GL_TRIANGLES, shell_index_count, GL_UNSIGNED_INT, nullptr, atmosphere_count);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
}

static void release_atmospheres() {
    glDeleteVertexArrays(1, &atmosphere_vao);
    for (GLuint b : {atmosphere_buffer, shell_buffer, shell_index_buffer}) glDeleteBuffers(1, &b);
    glDeleteProgram(atmosphere_program);
    atmosphere_program = atmosphere_vao = atmosphere_buffer = shell_buffer = shell_index_buffer = 0;
    atmosphere_count = 0;
    atmospheres_initialized = false;
}

static void rebuild_atmospheres() {
    release_atmospheres();
    init_atmospheres();
}

// ============================================================
// TRAJECTORY RENDERING
// ============================================================

static std::vector<GLuint> trail_vaos, trail_buffers;
static std::vector<int> trail_vertex_counts;
static int MAX_TRAIL_VERTICES = 0;

// Stars come first, so hiding planets means drawing only the first NUM_STARS bodies.
static int visible_body_count() { return show_planets ? NUM_BODIES : NUM_STARS; }
static bool star_should_render(int star_index) { return body_active[star_index]; }

// Catmull-Rom resampling of a polyline.
static Vec3s smooth_trail_points(const Vec3s& points, int samples_per_segment = 2) {
    if (points.size() < 3) return points;
    size_t n = points.size();
    Vec3s out;
    out.reserve((n - 1) * static_cast<size_t>(samples_per_segment) + 1);
    for (size_t k = 0; k + 1 < n; ++k) {
        Vec3 p0 = k == 0 ? points[0] : points[k - 1];
        Vec3 p1 = points[k], p2 = points[k + 1];
        Vec3 p3 = k + 2 < n ? points[k + 2] : points[n - 1];
        for (int s = 0; s < samples_per_segment; ++s) {
            double t = static_cast<double>(s) / samples_per_segment;
            out.push_back(0.5 * (2.0 * p1 + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t * t) +
                                 (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t * t * t)));
        }
    }
    out.push_back(points.back());
    return out;
}

// Cut the trail where it enters the body's sphere, so it never pokes through.
static Vec3s trim_trail_at_body(const Vec3s& points, Vec3 center, double body_radius) {
    double trail_gap = body_radius * 1.03;
    long last_outside = -1;
    for (size_t i = 0; i < points.size(); ++i)
        if (norm(points[i] - center) >= trail_gap) last_outside = static_cast<long>(i);
    if (last_outside < 0) return {};

    if (last_outside == static_cast<long>(points.size()) - 1) return points;

    Vec3 segment_start = points[last_outside];
    Vec3 segment = points[last_outside + 1] - segment_start;
    Vec3 relative_start = segment_start - center;
    double quadratic_a = dot(segment, segment);
    if (quadratic_a < 1e-20) return Vec3s(points.begin(), points.begin() + last_outside + 1);

    double quadratic_b = 2.0 * dot(relative_start, segment);
    double quadratic_c = dot(relative_start, relative_start) - trail_gap * trail_gap;
    double discriminant = std::max(quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c, 0.0);
    double intersection_fraction = (-quadratic_b - std::sqrt(discriminant)) / (2.0 * quadratic_a);
    intersection_fraction = std::clamp(intersection_fraction, 0.0, 1.0);
    Vec3 intersection = segment_start + intersection_fraction * segment;
    intersection = center + (intersection - center) * 1.01;

    Vec3s out(points.begin(), points.begin() + last_outside + 1);
    out.push_back(intersection);
    return out;
}

// Rebuild trail vertex buffers from the light-delayed part of the history.
// Phase 1 builds each body's vertices (pure CPU work on read-only data), so it
// runs in parallel. Phase 2 uploads them; OpenGL calls must stay on this thread.
static int resolve_collision_follow_body(int body);

static void update_trails(const Vec3s& displayed_positions, const Doubles& displayed_radii) {
    Doubles delayed = light_delayed_times();
    if (collision_event_display) {
        for (int body : {collision_event_display->first_body, collision_event_display->second_body}) {
            const int resolved_body = resolve_collision_follow_body(body);
            if (resolved_body >= 0 && resolved_body < NUM_BODIES)
                delayed[resolved_body] = simulation_years;
        }
    }
    const auto first = history_times.begin();
    const auto last = history_times.begin() + history_length;
    const int count = visible_body_count();

    // Reused between refreshes so the per-body buffers keep their capacity.
    static std::vector<std::vector<float>> staged;
    staged.resize(NUM_BODIES);

    // Phase 1 (parallel). Trail lengths differ per body, so schedule dynamically.
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < count; ++i) {
        std::vector<float>& data = staged[i];
        data.clear();
        if (!body_active[i] || (i < NUM_STARS && !star_should_render(i))) continue;

        int cut = static_cast<int>(std::upper_bound(first, last, delayed[i]) - first);
        if (history_length < 2 || cut < 1) continue;

        int first_row = 0;
        const int moon_start = NUM_STARS + NUM_PLANETS;
        if (i >= moon_start) {
            int moon = i - moon_start;
            int parent = moon_parent_body_indices[moon];
            double orbit_radius = moon_orbit_radii[moon];
            double central_mass = masses[parent] + masses[i];
            if (orbit_radius > 0.0 && central_mass > 0.0) {
                double orbital_period =
                    2.0 * PI * std::sqrt(orbit_radius * orbit_radius * orbit_radius /
                                         (G * central_mass));
                auto recent = std::lower_bound(first, first + cut, delayed[i] - orbital_period);
                first_row = std::max(0, static_cast<int>(recent - first) - 1);
            }
        }

        Vec3s points;
        points.reserve(cut - first_row + 1);
        for (int r = first_row; r < cut; ++r) points.push_back(history_at(r, i));
        points.push_back(displayed_positions[i]);
        points = smooth_trail_points(points);
        points = trim_trail_at_body(points, displayed_positions[i], displayed_radii[i]);
        if (points.size() < 2) continue;

        data.resize(points.size() * 6);
        for (size_t k = 0; k < points.size(); ++k) {
            float* v = &data[k * 6];
            v[0] = static_cast<float>(points[k].x);
            v[1] = static_cast<float>(points[k].y);
            v[2] = static_cast<float>(points[k].z);
            v[3] = body_color_array[i * 3];
            v[4] = body_color_array[i * 3 + 1];
            v[5] = body_color_array[i * 3 + 2];
        }
    }

    // Phase 2 (serial): upload to the GPU.
    for (int i = 0; i < count; ++i) {
        trail_vertex_counts[i] = 0;
        const std::vector<float>& data = staged[i];
        if (data.empty()) continue;

        if (trail_buffers[i] == 0) {
            glGenBuffers(1, &trail_buffers[i]);
            glBindBuffer(GL_ARRAY_BUFFER, trail_buffers[i]);
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(MAX_TRAIL_VERTICES) * 6 * 4, nullptr, GL_DYNAMIC_DRAW);
            glGenVertexArrays(1, &trail_vaos[i]);
            bind_attribs(trail_vaos[i], line_program, trail_buffers[i], {{"in_position", 3}, {"in_color", 3}});
        }

        glBindBuffer(GL_ARRAY_BUFFER, trail_buffers[i]);
        glBufferSubData(GL_ARRAY_BUFFER, 0, data.size() * sizeof(float), data.data());
        trail_vertex_counts[i] = static_cast<int>(data.size() / 6);
    }
}

// ============================================================
// FREE-FLY CAMERA CONTROLS
// ============================================================

// Displayed bodies from the last frame; the camera must stay outside them.
static Vec3s camera_body_positions;
static Doubles camera_body_radii;


 
static bool mouse_down = false;  // left button pressed in the scene, not over the panel
static bool right_mouse_down = false;  // right button pressed in the scene, not over the panel
static double last_mouse_x = 0.0, last_mouse_y = 0.0, press_x = 0.0, press_y = 0.0;
static double last_escape_press = -std::numeric_limits<double>::infinity();
static int drag_candidate_body = -1;
static int dragged_body = -1;
static bool object_dragging = false;
static bool resume_simulation_after_drag = false;
static Vec3 drag_plane_center, drag_plane_normal, drag_grab_offset;
static double drag_reference_depth = 0.0;

// Follow camera: orbit a body, a system's centre of mass, or a collision pair.
enum class FollowMode { None, Body, System, Collision };
static FollowMode follow_mode = FollowMode::None;
static int follow_index = 0;
static int collision_follow_first = -1;
static int collision_follow_second = -1;
static double follow_distance = 1.0;
static std::vector<std::vector<int>> system_body_indices;

static void switch_generated_system(int system_index) {
    if (system_index < 0 || system_index >= static_cast<int>(system_planet_indices.size()))
        system_index = 0;
    for (size_t system = 1; system < system_planet_indices.size(); ++system)
        stream_system_planets(static_cast<int>(system), static_cast<int>(system) == system_index);
    if (active_generated_system != system_index) cached_acceleration.reset();
    active_generated_system = system_index;
    update_active_relativistic_system();
}

static void update_active_relativistic_system() {
    std::vector<int> relativistic_bodies;
    const int system = std::max(active_generated_system, 0);
    for (int body = 0; body < NUM_BODIES; ++body)
        if (body_active[body] && masses[body] > 0.0 && !body_is_proxy[body] &&
            body_system.size() == static_cast<size_t>(NUM_BODIES) && body_system[body] == system)
            relativistic_bodies.push_back(static_cast<int>(body));
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
        const int body = debris_body_index(slot);
        if (body_active[body] && masses[body] > 0.0 &&
            debris_thermal_state[static_cast<size_t>(slot)].system_index == system)
            relativistic_bodies.push_back(body);
    }
    if (relativistic_bodies != active_relativistic_bodies) {
        active_relativistic_bodies = std::move(relativistic_bodies);
        cached_acceleration.reset();
    }
}

static int selected_body = -1;  // -1 is None
static int listed_system = 0;
static const char* open_tab = nullptr;  // tab to bring forward on the next frame
static bool capture_requested = false;
static float ui_scale = 1.0f;  // extra scale on platforms whose window coordinates are pixels

static Vec3 get_camera_forward() {
    return {std::cos(camera_yaw) * std::cos(camera_pitch), std::sin(camera_pitch),
            std::sin(camera_yaw) * std::cos(camera_pitch)};
}

static bool key_held(int key) { return glfwGetKey(window, key) == GLFW_PRESS; }
static bool ui_wants_mouse() { return ImGui::GetIO().WantCaptureMouse; }
static bool ui_wants_keyboard() { return ImGui::GetIO().WantCaptureKeyboard; }

static std::pair<double, double> ui_layout();
static void select_body(int index);
static void toggle_pause();
static void cycle_ui_mode();
static void toggle_follow_selected();
static void stop_following();
static double follow_minimum_distance();

static void sync_mouse_down(GLFWwindow* w) {
    bool capture = !ui_wants_mouse();
    mouse_down = capture &&
                 glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    right_mouse_down = capture &&
                       glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    drag_candidate_body = -1;

    glfwGetCursorPos(w, &last_mouse_x, &last_mouse_y);
}

static Vec3 cursor_ray(double x, double y) {
    auto [scene_width, height] = ui_layout();
    double tan_half = std::tan(FOV_DEGREES * PI / 180.0 / 2.0);
    auto [forward, right, up] = camera_basis();
    double ndc_x = 2.0 * x / scene_width - 1.0;
    double ndc_y = 1.0 - 2.0 * y / height;
    Vec3 ray = forward + (right * ndc_x * scene_width / height + up * ndc_y) * tan_half;
    return ray / norm(ray);
}

static bool cursor_plane_intersection(double x, double y, const Vec3& plane_center,
                                     const Vec3& plane_normal, Vec3& intersection) {
    Vec3 ray = cursor_ray(x, y);
    double denominator = dot(ray, plane_normal);
    if (std::fabs(denominator) < 1e-8) return false;
    double distance = dot(plane_center - camera_position, plane_normal) / denominator;
    if (!(distance > 0.0)) return false;
    intersection = camera_position + ray * distance;
    return true;
}

static bool begin_object_drag(int body) {
    if (pending_collision || body < 0 || body >= visible_body_count() || !body_active[body] || body_is_proxy[body])
        return false;
    stop_following();
    drag_plane_center = camera_body_positions[body];
    drag_plane_normal = get_camera_forward();
    drag_reference_depth = std::max(dot(drag_plane_center - camera_position, drag_plane_normal),
                                    camera_body_radii[body]);
    Vec3 initial_intersection;
    if (!cursor_plane_intersection(press_x, press_y, drag_plane_center, drag_plane_normal,
                                   initial_intersection))
        return false;
    drag_grab_offset = drag_plane_center - initial_intersection;
    dragged_body = body;
    object_dragging = true;
    resume_simulation_after_drag = !paused;
    paused = true;
    select_body(body);
    return true;
}

static void move_dragged_body(double x, double y, double dy) {
    if (!object_dragging || dragged_body < 0) return;
    if (key_held(GLFW_KEY_LEFT_SHIFT) || key_held(GLFW_KEY_RIGHT_SHIFT)) {
        auto [scene_width, height] = ui_layout();
        (void)scene_width;
        const double world_per_pixel =
            2.0 * std::tan(FOV_DEGREES * PI / 180.0 / 2.0) * drag_reference_depth / height;
        drag_plane_center -= drag_plane_normal * (dy * world_per_pixel);
    }

    Vec3 intersection;
    if (!cursor_plane_intersection(x, y, drag_plane_center, drag_plane_normal, intersection))
        return;
    Vec3 position = intersection + drag_grab_offset;
    if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z))
        return;
    if (dot(position - positions[dragged_body], position - positions[dragged_body]) < 1e-28)
        return;

    positions[dragged_body] = position;
    forget_history(dragged_body);
    invalidate_physics_cache();
    streamed_state_changed = true;
    last_trail_update = 0.0;
}

static void end_object_drag() {
    if (!object_dragging) return;
    object_dragging = false;
    dragged_body = -1;
    drag_candidate_body = -1;
    mouse_down = false;
    paused = !resume_simulation_after_drag;
    streamed_state_changed = true;
    last_trail_update = 0.0;
    invalidate_physics_cache();
}

// Nearest visible body under the cursor (window coordinates), or -1.
static int pick_body(double x, double y) {
    auto [scene_width, height] = ui_layout();
    if (x >= scene_width) return -1;

    double tan_half = std::tan(FOV_DEGREES * PI / 180.0 / 2.0);
    Vec3 ray = cursor_ray(x, y);

    int count = visible_body_count();
    int best = -1;
    double best_along = std::numeric_limits<double>::infinity();
    for (int i = 0; i < count; ++i) {
        if (!body_active[i] || body_is_proxy[i]) continue;
        if (i < NUM_STARS && !star_should_render(i)) continue;
        Vec3 offset = camera_body_positions[i] - camera_position;
        double along = dot(offset, ray);
        double miss = norm(offset - along * ray);
        double reach = std::max(camera_body_radii[i], along * tan_half * 2.0 * PICK_PIXELS / height);
        if (along > 0.0 && miss <= reach && along < best_along) {
            best_along = along;
            best = i;
        }
    }
    return best;
}

// Drag a picked body; left-drag on empty space rotates the camera.
static void mouse_button_callback(GLFWwindow* w, int button, int action, int) {
    double x, y;
    glfwGetCursorPos(w, &x, &y);

    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        if (action == GLFW_PRESS) {
            mouse_down = !ui_wants_mouse();
            press_x = x;
            press_y = y;
            drag_candidate_body = mouse_down ? pick_body(x, y) : -1;
        } else if (action == GLFW_RELEASE && mouse_down) {
            if (object_dragging) {
                move_dragged_body(x, y, y - last_mouse_y);
                end_object_drag();
            } else if (drag_candidate_body >= 0 &&
                       std::hypot(x - press_x, y - press_y) >= CLICK_PIXELS) {
                if (begin_object_drag(drag_candidate_body)) {
                    move_dragged_body(x, y, y - last_mouse_y);
                    end_object_drag();
                } else {
                    select_body(pick_body(x, y));
                    mouse_down = false;
                    drag_candidate_body = -1;
                }
            } else {
                select_body(drag_candidate_body >= 0 ? drag_candidate_body : pick_body(x, y));
                mouse_down = false;
                drag_candidate_body = -1;
            }
        }
    } else if (button == GLFW_MOUSE_BUTTON_RIGHT) {
        if (action == GLFW_PRESS)
            right_mouse_down = !ui_wants_mouse();
        else if (action == GLFW_RELEASE)
            right_mouse_down = false;
    }

    last_mouse_x = x;
    last_mouse_y = y;
}

static void window_focus_callback(GLFWwindow* w, int focused) {
    if (focused) {
        sync_mouse_down(w);
    } else {
        end_object_drag();
        mouse_down = false;
        right_mouse_down = false;
    }
}

static void cursor_enter_callback(GLFWwindow* w, int entered) {
    if (entered) sync_mouse_down(w);
}

static void key_callback(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;
    if (key == GLFW_KEY_ESCAPE) {
        double now = glfwGetTime();
        if (now - last_escape_press < ESC_CONFIRM_SECONDS)
            glfwSetWindowShouldClose(w, GLFW_TRUE);
        else
            last_escape_press = now;
    } else if (object_dragging || ui_wants_keyboard()) {
        return;
    } else if (key == GLFW_KEY_P) {
        toggle_pause();
    } else if (key == GLFW_KEY_H) {
        cycle_ui_mode();
    } else if (key == GLFW_KEY_F) {
        toggle_follow_selected();
    } else if (key == GLFW_KEY_F12) {
        capture_requested = true;
    }
}

static double camera_navigation_scale();
static void stop_following();
static void move_camera_by(Vec3 displacement);

static void cursor_position_callback(GLFWwindow*, double x, double y) {
    double dx = x - last_mouse_x;
    double dy = y - last_mouse_y;

    if (mouse_down) {
        if (object_dragging) {
            move_dragged_body(x, y, dy);
        } else if (drag_candidate_body >= 0) {
            if (std::hypot(x - press_x, y - press_y) >= CLICK_PIXELS &&
                begin_object_drag(drag_candidate_body))
                move_dragged_body(x, y, dy);
        } else {
            camera_yaw += dx * MOUSE_SENSITIVITY;
            camera_pitch -= dy * MOUSE_SENSITIVITY;
            camera_pitch = std::clamp(camera_pitch, -1.5, 1.5);
        }
    } else if (right_mouse_down) {
        // Right-drag: translate relative to the current camera orientation.
        auto [forward, right, up] = camera_basis();

        double scale = camera_navigation_scale();
        Vec3 movement = right * (-dx * scale) + up * (dy * scale);

        stop_following();
        move_camera_by(movement);
    }

    last_mouse_x = x;
    last_mouse_y = y;
}

static double camera_clearance(double radius) { return radius + std::max(radius * 0.05, 1e-12); }

// Push the camera out of any visible body it ended up inside.
static void constrain_camera_to_bodies(const Vec3s& centers, const Doubles& radii) {
    int count = visible_body_count();
    for (int i = 0; i < count; ++i) {
        Vec3 offset = camera_position - centers[i];
        double distance = norm(offset);
        double minimum_distance = camera_clearance(radii[i]);
        if (distance >= minimum_distance) continue;

        if (distance < 1e-12)
            offset = -get_camera_forward();
        else
            offset /= distance;
        camera_position = centers[i] + offset * minimum_distance;
    }
}

// Clip the segment start->end at the first visible body sphere it hits.
static Vec3 resolve_camera_motion(Vec3 start, Vec3 end, const Vec3s& centers, const Doubles& radii) {
    Vec3 displacement = end - start;
    double displacement_squared = dot(displacement, displacement);
    if (displacement_squared < 1e-30) return end;

    double earliest_intersection = 1.0;
    double earliest_safe_radius = 0.0;
    double displacement_length = std::sqrt(displacement_squared);
    int count = visible_body_count();
    for (int i = 0; i < count; ++i) {
        double safe_radius = camera_clearance(radii[i]);
        Vec3 relative_start = start - centers[i];
        double quadratic_c = dot(relative_start, relative_start) - safe_radius * safe_radius;
        double quadratic_b = 2.0 * dot(relative_start, displacement);
        if (quadratic_c <= 0.0) {
            if (quadratic_b < 0.0) {
                earliest_intersection = 0.0;
                earliest_safe_radius = safe_radius;
            }
            continue;
        }

        double discriminant = quadratic_b * quadratic_b - 4.0 * displacement_squared * quadratic_c;
        if (discriminant < 0.0) continue;

        double intersection = (-quadratic_b - std::sqrt(discriminant)) / (2.0 * displacement_squared);
        if (0.0 <= intersection && intersection < earliest_intersection) {
            earliest_intersection = intersection;
            earliest_safe_radius = safe_radius;
        }
    }

    if (earliest_intersection < 1.0) {
        double safe_fraction =
            std::max(0.0, earliest_intersection - earliest_safe_radius * 1e-3 / displacement_length);
        return start + displacement * safe_fraction;
    }
    return end;
}

// Move the camera, stopping just short of the first body in the way.
static void move_camera_by(Vec3 displacement) {
    constrain_camera_to_bodies(camera_body_positions, camera_body_radii);
    Vec3 start = camera_position;
    camera_position = resolve_camera_motion(start, start + displacement, camera_body_positions, camera_body_radii);
}

static int resolve_collision_follow_body(int body) {
    if (body < 0 || body >= NUM_BODIES) return -1;
    for (int depth = 0; depth < NUM_BODIES; ++depth) {
        if (body < static_cast<int>(body_active.size()) && body_active[body] && !body_is_proxy[body])
            return body;
        if (body >= static_cast<int>(body_merged_into.size()) || body_merged_into[body] < 0)
            return -1;
        body = body_merged_into[body];
        if (body < 0 || body >= NUM_BODIES) return -1;
    }
    return -1;
}

static bool collision_follow_target(Vec3& target) {
    const int first = resolve_collision_follow_body(collision_follow_first);
    const int second = resolve_collision_follow_body(collision_follow_second);
    if (first < 0 && second < 0) return false;
    if (first < 0) {
        target = camera_body_positions[second];
        return true;
    }
    if (second < 0 || first == second) {
        target = camera_body_positions[first];
        return true;
    }
    const double total_mass = masses[first] + masses[second];
    target = total_mass > 0.0
                 ? (camera_body_positions[first] * masses[first] +
                    camera_body_positions[second] * masses[second]) / total_mass
                 : (camera_body_positions[first] + camera_body_positions[second]) * 0.5;
    return true;
}

static double collision_follow_radius() {
    const int first = resolve_collision_follow_body(collision_follow_first);
    const int second = resolve_collision_follow_body(collision_follow_second);
    if (first < 0 && second < 0) return 0.0;
    if (first < 0) return camera_body_radii[second];
    if (second < 0 || first == second) return camera_body_radii[first];
    return camera_body_radii[first] + camera_body_radii[second];
}

static double follow_minimum_distance() {
    if (follow_mode == FollowMode::Body) return camera_clearance(camera_body_radii[follow_index]) * 1.5;
    if (follow_mode == FollowMode::Collision) return camera_clearance(collision_follow_radius()) * 1.5;
    return 0.05;
}

static double camera_navigation_scale() {
    double nearest_surface_distance = std::numeric_limits<double>::infinity();

    int count = visible_body_count();
    for (int i = 0; i < count; ++i) {
        double distance = norm(camera_position - camera_body_positions[i]);
        double surface_distance = distance - camera_body_radii[i];

        nearest_surface_distance =
            std::min(nearest_surface_distance, surface_distance);
    }

    if (!std::isfinite(nearest_surface_distance))
        return 0.1;

    return std::clamp(nearest_surface_distance * 0.08, 1e-12, 0.5);
}

static void scroll_callback(GLFWwindow*, double, double y_offset) {
    if (ui_wants_mouse() || object_dragging) return;

    if (follow_mode == FollowMode::None) {
        double step = camera_navigation_scale();
        move_camera_by(get_camera_forward() * y_offset * step);
    } else {
        follow_distance = std::max(
            follow_distance * std::exp(-0.04 * y_offset),
            follow_minimum_distance()
        );
    }
}

static Vec3 follow_target() {
    if (follow_mode == FollowMode::Body) return camera_body_positions[follow_index];
    if (follow_mode == FollowMode::Collision) {
        Vec3 target;
        if (collision_follow_target(target)) return target;
        return {};
    }
    return weighted_average(camera_body_positions, masses, system_body_indices[follow_index]);
}

// Orbit a body or a system's centre of mass, looking at it from the current side.
static void start_following(FollowMode mode, int index) {
    follow_mode = mode;
    follow_index = index;
    Vec3 offset = follow_target() - camera_position;
    double distance = norm(offset);
    if (mode == FollowMode::Body) distance = std::min(distance, camera_body_radii[index] * 15.0);
    follow_distance = std::max(distance, follow_minimum_distance());
    if (distance > 1e-9) {
        Vec3 direction = offset / norm(offset);
        camera_yaw = std::atan2(direction.z, direction.x);
        camera_pitch = std::clamp(std::asin(direction.y), -1.5, 1.5);
    }
}

static void stop_following() { follow_mode = FollowMode::None; }

static std::pair<Vec3s, Doubles> displayed_state();

static void focus_on_collision(int first_body, int second_body) {
    collision_follow_first = first_body;
    collision_follow_second = second_body;
    auto [shown_positions, shown_radii] = displayed_state();
    camera_body_positions = std::move(shown_positions);
    camera_body_radii = std::move(shown_radii);

    follow_mode = FollowMode::Collision;
    Vec3 center;
    if (!collision_follow_target(center)) {
        stop_following();
        return;
    }
    const double pair_radius = collision_follow_radius();
    follow_distance = std::max(pair_radius * 8.0, camera_clearance(pair_radius) * 1.5);
    Vec3 direction = center - camera_position;
    double distance = norm(direction);
    if (distance < 1e-12) direction = {0.0, 0.0, -1.0};
    else direction /= distance;
    camera_yaw = std::atan2(direction.z, direction.x);
    camera_pitch = std::clamp(std::asin(direction.y), -1.5, 1.5);
    camera_position = center - get_camera_forward() * follow_distance;
}

static void clear_collision_focus() {
    if (follow_mode == FollowMode::Collision) stop_following();
    collision_follow_first = -1;
    collision_follow_second = -1;
}

static void start_following_collision() {
    if (collision_follow_first < 0 || collision_follow_second < 0) {
        show_status("No collision preset is active.");
        return;
    }
    focus_on_collision(collision_follow_first, collision_follow_second);
}

static void toggle_follow_selected() {
    if (follow_mode == FollowMode::Body && follow_index == selected_body)
        stop_following();
    else if (selected_body >= 0)
        start_following(FollowMode::Body, selected_body);
}

static void update_follow_camera() {
    if (follow_mode == FollowMode::None) return;
    if (follow_mode == FollowMode::Body &&
        (follow_index >= visible_body_count() || !body_active[follow_index] || body_is_proxy[follow_index])) {
        stop_following();
        return;
    }
    if (follow_mode == FollowMode::Collision) {
        Vec3 target;
        if (!collision_follow_target(target)) {
            stop_following();
            return;
        }
    }
    camera_position = follow_target() - get_camera_forward() * follow_distance;
}

// Jump the camera to a viewpoint above and in front of a system.
static void travel_to_system(int system_index) {
    stop_following();
    switch_generated_system(system_index);
    Vec3 center = weighted_average(positions, masses, system_star_indices[system_index]);

    double largest_orbit = 0.0;
    for (int p : system_planet_indices[system_index]) largest_orbit = std::max(largest_orbit, planet_orbit_radii[p]);
    double viewing_distance = std::max(12.0, largest_orbit * 5.0);
    camera_position = center + Vec3{0.0, viewing_distance * 0.25, viewing_distance};

    Vec3 direction = center - camera_position;
    direction /= norm(direction);
    camera_yaw = std::atan2(direction.z, direction.x);
    camera_pitch = std::asin(direction.y);
}

static void travel_to_body(int body_index) {
    if (body_index < 0 || body_index >= NUM_BODIES) return;

    if (body_merged_into[body_index] >= 0) {
        const int remnant = body_merged_into[body_index];
        travel_to_body(remnant);
        show_status(body_names[body_index] + "; travelling to " + body_names[remnant] + ".");
        return;
    }

    stop_following();
    int system_index = body_system[body_index];
    if (system_index > 0) switch_generated_system(system_index);
    if (!body_active[body_index] || body_is_proxy[body_index]) {
        show_status("That body is not currently available to travel to.");
        return;
    }

    if (body_index >= NUM_STARS) show_planets = true;
    auto [shown_positions, shown_radii] = displayed_state();
    camera_body_positions = std::move(shown_positions);
    camera_body_radii = std::move(shown_radii);
    select_body(body_index);
    start_following(FollowMode::Body, body_index);
    show_status("Travelling to " + body_names[body_index] + ".");
}

static void update_camera(double delta_time) {
    if (object_dragging) return;
    auto [forward, right, up] = camera_basis();
    Vec3 movement = forward * (key_held(GLFW_KEY_W) - key_held(GLFW_KEY_S)) +
                    right * (key_held(GLFW_KEY_D) - key_held(GLFW_KEY_A)) +
                    WORLD_UP * (key_held(GLFW_KEY_SPACE) - key_held(GLFW_KEY_LEFT_CONTROL));
    double length = norm(movement);
    if (length == 0.0 || ui_wants_keyboard()) {
        constrain_camera_to_bodies(camera_body_positions, camera_body_radii);
        return;
    }
    stop_following();

    bool boosted = key_held(GLFW_KEY_LEFT_SHIFT) || key_held(GLFW_KEY_RIGHT_SHIFT);
    double speed = CAMERA_SPEED * (boosted ? CAMERA_BOOST : 1.0);
    move_camera_by(movement / length * speed * delta_time);
}

static void update_streamed_system_for_camera() {
    if (system_star_indices.empty()) return;
    int nearest_system = 0;
    double nearest_distance = std::numeric_limits<double>::infinity();
    double active_distance = std::numeric_limits<double>::infinity();
    for (size_t system = 0; system < system_star_indices.size(); ++system) {
        const Vec3 center = weighted_average(positions, masses, system_star_indices[system]);
        const double distance = norm(camera_position - center);
        if (distance < nearest_distance) {
            nearest_distance = distance;
            nearest_system = static_cast<int>(system);
        }
        if (static_cast<int>(system) == active_generated_system) active_distance = distance;
    }
    if (nearest_system != active_generated_system &&
        (active_generated_system < 0 || nearest_distance < active_distance * 0.75))
        switch_generated_system(nearest_system);
}

// ============================================================
// STAR GLARE AND CORONA
// Glare: the camera's point spread function around each star, added to the resolved
// frame before bloom. Its flux is the star's irradiance at the camera, times the part
// of the disk no body covers. Corona: drawn beside each star in the scene itself.
// ============================================================

static GLuint glare_program, glare_vao, glare_buffer, corona_program, corona_vao;
static std::vector<float> glare_data;  // per star: centre x y (pixels), flux, colour rgb, disk radius (pixels)
static int glare_count = 0;

// Area where two disks of radius a and b, centres d apart, overlap.
static double disk_overlap(double a, double b, double d) {
    if (d >= a + b) return 0.0;
    if (d <= std::fabs(a - b)) return PI * std::min(a, b) * std::min(a, b);
    double x = (d * d + a * a - b * b) / (2.0 * d);
    return a * a * std::acos(std::clamp(x / a, -1.0, 1.0)) +
           b * b * std::acos(std::clamp((d - x) / b, -1.0, 1.0)) - d * std::sqrt(std::max(a * a - x * x, 0.0));
}

// Fraction of star i's disk, seen from the camera, that no nearer visible body covers.
static double star_visible_fraction(int i) {
    Vec3 to_star = camera_body_positions[i] - camera_position;
    double distance = norm(to_star);
    double star_angle = std::asin(std::min(camera_body_radii[i] / distance, 1.0));
    double visible = 1.0;
    for (int j = 0; j < visible_body_count(); ++j) {
        if (j == i || !body_active[j] || body_is_proxy[j] ||
            (j < NUM_STARS && !star_should_render(j)))
            continue;
        Vec3 to_body = camera_body_positions[j] - camera_position;
        double body_distance = norm(to_body);
        if (body_distance >= distance || body_distance <= camera_body_radii[j]) continue;
        double body_angle = std::asin(std::min(camera_body_radii[j] / body_distance, 1.0));
        double separation = std::acos(std::clamp(dot(to_star / distance, to_body / body_distance), -1.0, 1.0));
        visible *= 1.0 - disk_overlap(star_angle, body_angle, separation) / (PI * star_angle * star_angle);
    }
    return std::clamp(visible, 0.0, 1.0);
}

static void update_glare(const Mat4& projection, const Mat4& view, int width, int height) {
    glare_data.clear();
    glare_count = 0;
    Mat4 view_projection = mat_mul(projection, view);
    double pixel_angle = 2.0 * std::tan(FOV_DEGREES * PI / 180.0 * 0.5) / height;
    for (int i = 0; i < NUM_STARS; ++i) {
        if (!star_should_render(i)) continue;
        Vec3 c = camera_body_positions[i];
        double distance = norm(c - camera_position);
        if (distance <= camera_body_radii[i]) continue;
        auto clip = mat_vec(view_projection, {c.x, c.y, c.z, 1.0});
        if (clip[3] <= 0.0) continue;
        double x = (clip[0] / clip[3] + 1.0) * 0.5 * width, y = (clip[1] / clip[3] + 1.0) * 0.5 * height;
        if (std::fabs(x - width * 0.5) > width * 2.0 || std::fabs(y - height * 0.5) > height * 2.0) continue;
        double visible = star_visible_fraction(i);
        if (visible <= 0.0) continue;
        // Disk radiance L / (pi R^2) times its solid angle pi (R/d)^2 is the irradiance L / d^2.
        double irradiance = star_light_data[i * 4 + 3] / (distance * distance);
        double flux = irradiance * visible / (pixel_angle * pixel_angle);
        glare_data.insert(glare_data.end(), {static_cast<float>(x), static_cast<float>(y), static_cast<float>(flux),
                                             star_light_color_data[i * 4], star_light_color_data[i * 4 + 1],
                                             star_light_color_data[i * 4 + 2],
                                             static_cast<float>(std::asin(camera_body_radii[i] / distance) / pixel_angle)});
        ++glare_count;
    }
    glBindBuffer(GL_ARRAY_BUFFER, glare_buffer);
    glBufferSubData(GL_ARRAY_BUFFER, 0, glare_data.size() * sizeof(float), glare_data.data());
}

// Into the bound float target: colour adds up, alpha (the meter's mask) stays.
static void draw_glare(int width, int height) {
    if (glare_count == 0) return;
    set_vec2(glare_program, "resolution", static_cast<float>(width), static_cast<float>(height));
    bind_texture(EXPOSURE_TEXTURE_UNIT, exposure_targets[0].texture);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE);
    glBindVertexArray(glare_vao);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, glare_count);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    glDisable(GL_BLEND);
    glActiveTexture(GL_TEXTURE0);
}

static void draw_corona(const Mat4& projection, const Mat4& view, double current_time) {
    set_mat4(corona_program, "view", gl_matrix(view));
    set_mat4(corona_program, "projection", gl_matrix(projection));
    set_vec4_array(corona_program, "star_lights", star_light_data.data(), MAX_STAR_LIGHTS);
    set_vec4_array(corona_program, "star_light_colors", star_light_color_data.data(), MAX_STAR_LIGHTS);
    set_int_array(corona_program, "star_enabled", star_render_enabled.data(), MAX_STAR_LIGHTS);
    set_float(corona_program, "time", static_cast<float>(current_time));
    glDepthMask(GL_FALSE);
    glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE);
    glBindVertexArray(corona_vao);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, NUM_STARS);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    glDepthMask(GL_TRUE);
}

static void init_glare_and_corona(const std::vector<Attrib>& body_instance_attribs) {
    glare_program = make_program(GLARE_VERTEX_SHADER, GLARE_FRAGMENT_SHADER);
    set_int(glare_program, "exposure", EXPOSURE_TEXTURE_UNIT);
    glGenBuffers(1, &glare_buffer);
    glBindBuffer(GL_ARRAY_BUFFER, glare_buffer);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(NUM_STARS) * 7 * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glGenVertexArrays(1, &glare_vao);
    bind_attribs(glare_vao, glare_program, glare_buffer, {{"in_center", 2}, {"in_flux", 1}, {"in_color", 3}, {"in_disk", 1}}, 1);

    corona_program = make_program(CORONA_VERTEX_SHADER, CORONA_FRAGMENT_SHADER);
    glGenVertexArrays(1, &corona_vao);
    bind_attribs(corona_vao, corona_program, body_buffer, body_instance_attribs, 1);
}

static void release_glare_and_corona() {
    glDeleteVertexArrays(1, &glare_vao);
    glDeleteVertexArrays(1, &corona_vao);
    glDeleteBuffers(1, &glare_buffer);
    glDeleteProgram(glare_program);
    glDeleteProgram(corona_program);
}

// ============================================================
// INTERFACE
// Dear ImGui drawn into the simulation window: a glass panel docked to the
// right and a HUD slip over the scene. The UI is built each frame on the main
// thread before the physics steps, so edits never race the integrator.
// ============================================================

enum class UiMode { Panel, Hud, None };  // H cycles: panel and HUD, HUD only, scene only
static UiMode ui_mode = UiMode::Panel;
static std::map<std::string, ImFont*> ui_fonts;
static std::string status_message;
static std::vector<std::string> FOLLOW_OPTIONS;
static const std::vector<std::pair<const char*, const char*>> KEY_HELP = {
    {"Drag", "look, or orbit when following"},
    {"W A S D", "fly forward, left, back, right"},
    {"Space, Ctrl", "fly up, down"},
    {"Shift", "fly ten times faster"},
    {"Scroll", "zoom"},
    {"Click", "select a body"},
    {"F", "follow the selected body"},
    {"P", "pause or resume"},
    {"H", "panel, HUD only, scene only"},
    {"F12", "save a still to captures/"},
    {"Esc twice", "quit"},
};

static void set_paused(bool value) {
    paused = value;
}
static void toggle_pause() { set_paused(!paused); }

static void show_status(const std::string& message) {
    if (!message.empty()) std::printf("%s\n", message.c_str());
    status_message = message;
}

static void set_time_scale(double value) {
    if (std::isfinite(value))
        time_scale = std::clamp(value, 0.01, 10.0);
}

static void cycle_ui_mode() { ui_mode = static_cast<UiMode>((static_cast<int>(ui_mode) + 1) % 3); }

static void select_body(int index) {
    selected_body = index;
    if (index < 0) return;
    listed_system = body_system[index];
    open_tab = "Bodies";
    if (follow_mode == FollowMode::Body) start_following(FollowMode::Body, index);
}

// Logical window size minus the docked panel: (scene width, height).
static std::pair<double, double> ui_layout() {
    int width, height;
    glfwGetWindowSize(window, &width, &height);
    double panel_width = ui_mode == UiMode::Panel ? PANEL_WIDTH * ui_scale : 0.0;
    return {std::max(width - panel_width, 1.0), static_cast<double>(std::max(height, 1))};
}

static ImVec4 color(const Rgba& rgba, float alpha = -1.0f) {
    return ImVec4(rgba[0], rgba[1], rgba[2], alpha < 0.0f ? rgba[3] : alpha);
}
static ImU32 color_u32(const Rgba& rgba, float alpha = -1.0f) { return ImGui::GetColorU32(color(rgba, alpha)); }
static Rgba with_alpha(const Rgba& c, float a) { return {c[0], c[1], c[2], a}; }

static void apply_ui_style() {
    ImGuiStyle& style = ImGui::GetStyle();
    const std::vector<std::pair<ImGuiCol_, Rgba>> colors = {
        {ImGuiCol_Text, TEXT},
        {ImGuiCol_TextDisabled, TEXT_SOFT},
        {ImGuiCol_WindowBg, GLASS},
        {ImGuiCol_ChildBg, GLASS},
        {ImGuiCol_PopupBg, GLASS_RAISED},
        {ImGuiCol_Border, RULE_STRONG},
        {ImGuiCol_FrameBg, GLASS_RAISED},
        {ImGuiCol_FrameBgHovered, GLASS_HOVER},
        {ImGuiCol_FrameBgActive, GLASS_ACTIVE},
        {ImGuiCol_Button, GLASS_RAISED},
        {ImGuiCol_ButtonHovered, GLASS_HOVER},
        {ImGuiCol_ButtonActive, GLASS_ACTIVE},
        {ImGuiCol_Header, with_alpha(EDGE, 0.34f)},
        {ImGuiCol_HeaderHovered, with_alpha(EDGE, 0.18f)},
        {ImGuiCol_HeaderActive, with_alpha(EDGE, 0.45f)},
        {ImGuiCol_CheckMark, EDGE_LIGHT},
        // (the checkbox_selected_bg colour exists only in newer Dear ImGui releases)
        {ImGuiCol_SliderGrab, EDGE_LIGHT},
        {ImGuiCol_SliderGrabActive, MANILA},
        {ImGuiCol_Separator, RULE},
        {ImGuiCol_SeparatorHovered, RULE_STRONG},
        {ImGuiCol_SeparatorActive, EDGE_LIGHT},
        {ImGuiCol_Tab, GLASS},
        {ImGuiCol_TabHovered, GLASS_HOVER},
        {ImGuiCol_TabSelected, GLASS_ACTIVE},
        {ImGuiCol_TabSelectedOverline, EDGE_LIGHT},
        {ImGuiCol_TabDimmed, GLASS},
        {ImGuiCol_TabDimmedSelected, GLASS_ACTIVE},
        {ImGuiCol_TabDimmedSelectedOverline, EDGE_LIGHT},
        {ImGuiCol_TableHeaderBg, GLASS},
        {ImGuiCol_TableBorderLight, RULE},
        {ImGuiCol_TableBorderStrong, RULE_STRONG},
        {ImGuiCol_TableRowBg, {0.0f, 0.0f, 0.0f, 0.0f}},
        {ImGuiCol_TableRowBgAlt, {0.0f, 0.0f, 0.0f, 0.0f}},
        {ImGuiCol_ScrollbarBg, GLASS},
        {ImGuiCol_ScrollbarGrab, GLASS_ACTIVE},
        {ImGuiCol_ScrollbarGrabHovered, EDGE},
        {ImGuiCol_ScrollbarGrabActive, EDGE_LIGHT},
        {ImGuiCol_TextSelectedBg, with_alpha(EDGE, 0.40f)},
        {ImGuiCol_InputTextCursor, MANILA},
        {ImGuiCol_NavCursor, EDGE_LIGHT},
        {ImGuiCol_ResizeGrip, {0.0f, 0.0f, 0.0f, 0.0f}},
    };
    for (const auto& [index, rgba] : colors) style.Colors[index] = color(rgba);

    // One 8 px grid for panel and HUD.
    style.WindowPadding = ImVec2(16, 16);
    style.FramePadding = ImVec2(8, 6);
    style.ItemSpacing = ImVec2(8, 8);
    style.ItemInnerSpacing = ImVec2(8, 4);
    style.CellPadding = ImVec2(8, 6);
    style.ScrollbarSize = 8;
    style.GrabMinSize = 12;
    style.WindowBorderSize = 1;
    style.FrameBorderSize = 1;
    style.TabBorderSize = 0;
    style.TabBarBorderSize = 1;
    style.TabBarOverlineSize = 2;
    style.WindowRounding = style.ChildRounding = style.FrameRounding = style.PopupRounding = 0;
    style.GrabRounding = style.TabRounding = style.ScrollbarRounding = 0;
    style.ScaleAllSizes(ui_scale);
    style.FontScaleDpi = ui_scale;

    ImPlotStyle& plot_style = ImPlot::GetStyle();
    plot_style.Colors[ImPlotCol_FrameBg] = color(GLASS);
    plot_style.Colors[ImPlotCol_PlotBg] = color(GLASS_RAISED);
    plot_style.Colors[ImPlotCol_PlotBorder] = color(RULE_STRONG);
    plot_style.Colors[ImPlotCol_AxisText] = color(TEXT_SOFT);
    plot_style.Colors[ImPlotCol_AxisGrid] = color(RULE);
    plot_style.Colors[ImPlotCol_AxisTick] = color(RULE_STRONG);
    plot_style.Colors[ImPlotCol_TitleText] = color(TEXT);
    plot_style.Colors[ImPlotCol_LegendBg] = color(GLASS);
    plot_style.Colors[ImPlotCol_LegendBorder] = color(RULE);
    plot_style.Colors[ImPlotCol_LegendText] = color(TEXT);
}

static void setup_ui() {
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    for (const char* style_name : {"Regular", "SemiBold", "Bold"}) {
        fs::path path = FONT_DIR / (std::string("Chivo-") + style_name + ".ttf");
        ui_fonts[style_name] = io.Fonts->AddFontFromFileTTF(path.string().c_str(), FONT_SIZE);
    }

    // macOS window coordinates are already logical points; elsewhere scale by the DPI.
#ifndef __APPLE__
    float sx, sy;
    glfwGetWindowContentScale(window, &sx, &sy);
    ui_scale = std::max(sx, 1.0f);
#endif
    apply_ui_style();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
}

static void begin_ui_frame() {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

static void end_ui_frame() {
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

static void shutdown_ui() {
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
}

// ---------- small building blocks ----------

static std::string upper(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

// Section label in manila caps over an edge rule; more space above than below.
static void heading(const std::string& text) {
    ImGui::Dummy(ImVec2(0, 8 * ui_scale));
    ImGui::PushFont(ui_fonts["SemiBold"], LABEL_SIZE);
    ImGui::PushStyleColor(ImGuiCol_Text, color(MANILA));
    ImGui::TextUnformatted(upper(text).c_str());
    ImGui::PopStyleColor();
    ImGui::PopFont();
    ImVec2 p = ImGui::GetCursorScreenPos();
    float width = ImGui::GetContentRegionAvail().x;
    p.y -= 4 * ui_scale;
    ImGui::GetWindowDrawList()->AddLine(p, ImVec2(p.x + width, p.y), color_u32(RULE_STRONG), 1.0f);
}

static void note(const std::string& text, const Rgba& rgba = TEXT_SOFT) {
    ImGui::PushStyleColor(ImGuiCol_Text, color(rgba));
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}

static void colored_text(const Rgba& rgba, const std::string& text) {
    ImGui::PushStyleColor(ImGuiCol_Text, color(rgba));
    ImGui::TextUnformatted(text.c_str());
    ImGui::PopStyleColor();
}

// Right-align text in the current cell, so tabular figures line up.
static void text_right(const std::string& text, const Rgba& rgba = TEXT) {
    float offset = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text.c_str()).x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(offset, 0.0f));
    colored_text(rgba, text);
}

static void swatch(const Rgb& rgb) {
    float size = ImGui::GetTextLineHeight() * 0.62f;
    ImVec2 p = ImGui::GetCursorScreenPos();
    p.y += (ImGui::GetTextLineHeight() - size) * 0.5f;
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    Rgba c = {static_cast<float>(rgb[0]), static_cast<float>(rgb[1]), static_cast<float>(rgb[2]), 1.0f};
    draw_list->AddRectFilled(p, ImVec2(p.x + size, p.y + size), color_u32(c, 1.0f));
    draw_list->AddRect(p, ImVec2(p.x + size, p.y + size), color_u32(RULE_STRONG));
    ImGui::Dummy(ImVec2(size, ImGui::GetTextLineHeight()));
    ImGui::SameLine();
}

// Manila-filled button: the one reversed element on the panel.
static bool primary_button(const std::string& label, float width) {
    ImGui::PushStyleColor(ImGuiCol_Button, color(MANILA));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, color(MANILA_HOVER));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, color(EDGE_LIGHT));
    ImGui::PushStyleColor(ImGuiCol_Text, color(GLASS));
    ImGui::PushStyleColor(ImGuiCol_Border, color(MANILA));
    ImGui::PushFont(ui_fonts["SemiBold"], FONT_SIZE);
    bool pressed = ImGui::Button(label.c_str(), ImVec2(width, 0));
    ImGui::PopFont();
    ImGui::PopStyleColor(5);
    return pressed;
}

// Unfilled button for an action that discards state.
static bool outline_button(const std::string& label, float width) {
    ImGui::PushStyleColor(ImGuiCol_Button, color(GLASS, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_Border, color(EDGE));
    bool pressed = ImGui::Button(label.c_str(), ImVec2(width, 0));
    ImGui::PopStyleColor(2);
    return pressed;
}

// Two-column ruled table: label on the left, control filling the right.
static bool begin_form(const char* table_id, float label_width = 118) {
    ImGuiTableFlags flags = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit;
    if (!ImGui::BeginTable(table_id, 2, flags)) return false;
    ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthFixed, label_width * ui_scale);
    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

static void form_row(const std::string& label) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label.c_str());
    ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(-1);
}

// Float field that commits on Enter or a step click; returns the new value if committed.
static std::optional<double> edit_float(const std::string& widget_id, double value, const char* value_format,
                                        double step = 0.0) {
    bool changed = ImGui::InputDouble(widget_id.c_str(), &value, step, step * 10.0, value_format,
                                      ImGuiInputTextFlags_EnterReturnsTrue);
    return changed ? std::optional<double>(value) : std::nullopt;
}

static bool combo(const char* id, int& index, const std::vector<std::string>& items) {
    bool changed = false;
    if (ImGui::BeginCombo(id, items[index].c_str())) {
        for (int i = 0; i < static_cast<int>(items.size()); ++i) {
            bool is_selected = i == index;
            if (ImGui::Selectable(items[i].c_str(), is_selected)) {
                index = i;
                changed = true;
            }
            if (is_selected) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    return changed;
}

// ---------- panel ----------

static void draw_panel_head() {
    ImGui::PushFont(ui_fonts["Bold"], TITLE_SIZE);
    ImGui::TextUnformatted(WINDOW_TITLE);
    ImGui::PopFont();
    int loaded_planets = 0;
    for (int p = 0; p < NUM_PLANETS; ++p)
        if (body_active[NUM_STARS + p] && !body_is_proxy[NUM_STARS + p]) ++loaded_planets;
    note(fmt("%d stars, %d loaded planets, %d systems", NUM_STARS, loaded_planets,
             static_cast<int>(system_names.size())));
    ImGui::Dummy(ImVec2(0, 8 * ui_scale));

    // Reset discards the run, so it sits apart from Pause and stays unfilled.
    float avail = ImGui::GetContentRegionAvail().x;
    float reset_width = 96 * ui_scale;
    float gap = 24 * ui_scale;
    if (primary_button(paused ? "Resume  (P)" : "Pause  (P)", avail - reset_width - gap)) toggle_pause();
    ImGui::SameLine(0, gap);
    if (outline_button("Reset", reset_width)) reset_simulation();
    ImGui::Dummy(ImVec2(0, 8 * ui_scale));
}

static void draw_simulation_tab() {
    heading("Scenario");
    if (begin_form("scenario")) {
        form_row("Start");
        int index = static_cast<int>(std::find(SCENARIO_NAMES.begin(), SCENARIO_NAMES.end(), scenario_name) -
                                     SCENARIO_NAMES.begin());
        if (combo("##scenario", index, SCENARIO_NAMES)) apply_scenario(SCENARIO_NAMES[index]);
        ImGui::EndTable();
    }
    note(SCENARIO_NOTES.at(scenario_name));
    if (collision_preset_for(scenario_name))
        note("Collision playback uses a fine timestep and at most 0.5× speed so the approach and impact "
             "are visible. Contact deformation evolves automatically for about 1.25 seconds before "
             "the collision products continue under physics.");

    heading("Integration");
    if (begin_form("integration")) {
        form_row("Integrator");
        std::vector<std::string> names = integrator_names();
        names.erase(std::remove(names.begin(), names.end(), "Yoshida (4th order, symplectic)"), names.end());
        int index = static_cast<int>(std::find(names.begin(), names.end(), integrator_name) - names.begin());
        if (combo("##integrator", index, names)) set_integrator(names[index]);

        form_row("Timestep dt");
        std::string current = *std::min_element(TIMESTEP_OPTIONS.begin(), TIMESTEP_OPTIONS.end(),
                                                [](const std::string& a, const std::string& b) {
                                                    return std::fabs(std::stod(a) - DT) < std::fabs(std::stod(b) - DT);
                                                });
        std::vector<std::string> labels;
        for (const auto& option : TIMESTEP_OPTIONS) labels.push_back(option + " yr");
        index = static_cast<int>(std::find(TIMESTEP_OPTIONS.begin(), TIMESTEP_OPTIONS.end(), current) -
                                 TIMESTEP_OPTIONS.begin());
        if (combo("##dt", index, labels)) set_timestep(TIMESTEP_OPTIONS[index]);

        form_row("Time speed");
        float speed = static_cast<float>(time_scale);
        if (ImGui::SliderFloat("##speed", &speed, 0.01f, 10.0f, "×%.2f",
                               ImGuiSliderFlags_Logarithmic))
            set_time_scale(speed);
        ImGui::EndTable();
    }
    double nominal_steps = STEPS_PER_FRAME * time_scale;
    note(fmt("%.2f nominal steps of dt per frame (%.1e yr/frame on average).",
             nominal_steps, nominal_steps * DT));
}

static std::string short_body_name(int body_index) {
    // Body name without its system's name, which the system picker already shows.
    std::string name = body_names[body_index];
    std::string prefix = system_names[body_system[body_index]] + " ";
    if (name.rfind(prefix, 0) == 0) name = name.substr(prefix.size());
    bool all_digits = !name.empty() && std::all_of(name.begin(), name.end(), ::isdigit);
    return all_digits ? "Planet " + name : name;
}

static std::string planet_ui_name(int planet) {
    const int body_index = NUM_STARS + planet;
    const int system_index = body_system[body_index];
    std::string name = !body_names[body_index].empty() && !body_is_proxy[body_index]
                           ? short_body_name(body_index)
                           : planet_names[planet];
    const std::string prefix = system_names[system_index] + " ";
    if (name.rfind(prefix, 0) == 0) name = name.substr(prefix.size());

    if (body_merged_into[body_index] >= 0)
        return name + " (merged into " +
               short_body_name(body_merged_into[body_index]) + ")";
    if (body_is_proxy[body_index] && !system_generated[system_index])
        return name + " (dormant; represented by system proxy)";
    if (!body_active[body_index])
        return name + " (dormant)";
    return name;
}

static std::string body_ui_name(int body_index) {
    if (body_index < NUM_STARS) return short_body_name(body_index);
    if (body_index < NUM_STARS + NUM_PLANETS)
        return planet_ui_name(body_index - NUM_STARS);

    const int moon_start = NUM_STARS + NUM_PLANETS;
    int moon = body_index - moon_start;
    std::string name = body_names[body_index].empty()
                           ? moon_names[moon]
                           : short_body_name(body_index);
    const std::string prefix = system_names[body_system[body_index]] + " ";
    if (name.rfind(prefix, 0) == 0) name = name.substr(prefix.size());
    if (body_merged_into[body_index] >= 0)
        name += " (merged into " + short_body_name(body_merged_into[body_index]) + ")";
    else if (!body_active[body_index])
        name += " (dormant)";
    return name;
}

static void draw_ephemeris_table(int system_index) {
    const auto& members = system_body_indices[system_index];
    ImGuiTableFlags flags =
        ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_BordersOuterH | ImGuiTableFlags_ScrollY;
    float row_height = ImGui::GetFrameHeight();
    int visible_rows = std::min(static_cast<int>(members.size()), 7) + 1;
    if (!ImGui::BeginTable("ephemeris", 4, flags, ImVec2(0, visible_rows * row_height))) return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Body", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Mass (solar)", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("|v| (AU/yr)", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Camera", ImGuiTableColumnFlags_WidthFixed, 58 * ui_scale);
    ImGui::PushStyleColor(ImGuiCol_Text, color(TEXT_SOFT));
    ImGui::TableHeadersRow();
    ImGui::PopStyleColor();

    for (int body_index : members) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        bool active = body_active[body_index] != 0;
        bool proxy = active && body_is_proxy[body_index];
        ImGuiSelectableFlags select_flags = 0;
        if (proxy) select_flags |= ImGuiSelectableFlags_Disabled;
        ImGui::PushID(body_index);
        bool clicked = ImGui::Selectable("##body", body_index == selected_body, select_flags);
        if (clicked && !proxy) select_body(body_index);
        ImGui::SameLine();
        if (active && !proxy) swatch(body_colors[body_index]);
        ImGui::TextUnformatted(body_ui_name(body_index).c_str());
        ImGui::TableNextColumn();
        if (active && !proxy) text_right(fmt("%.3e", masses[body_index]));
        else text_right("--");
        ImGui::TableNextColumn();
        if (active && !proxy) text_right(fmt("%.3f", norm(velocities[body_index])));
        else text_right("--");
        ImGui::TableNextColumn();
        if (ImGui::Button("Travel", ImVec2(-1, 0))) travel_to_body(body_index);
        ImGui::PopID();
    }
    ImGui::EndTable();
}

// The selected body as a live ephemeris entry; every value can be edited.
static void draw_body_entry(int body_index) {
    if (body_merged_into[body_index] >= 0) {
        heading(body_ui_name(body_index));
        note("This body no longer exists independently; it merged into " +
             short_body_name(body_merged_into[body_index]) + ".");
        if (ImGui::Button("Travel to remnant", ImVec2(-1, 0))) travel_to_body(body_index);
        return;
    }

    heading(body_names[body_index].empty() ? body_ui_name(body_index) : body_names[body_index]);
    swatch(body_colors[body_index]);

    std::string kind;

    if (body_index < NUM_STARS) {
        kind = stellar_type_name(star_types[body_index]);
    } else if (body_index < NUM_STARS + NUM_PLANETS) {
        kind = "planet";
    } else {
        kind = "moon";
    }

    if (body_index >= NUM_STARS + NUM_PLANETS) {
        int moon = body_index - NUM_STARS - NUM_PLANETS;
        int parent = moon_parent_body_indices[moon];
        note(kind + " orbiting " + body_names[parent] + " in " + system_names[body_system[body_index]]);
    } else {
        note(kind + " in " + system_names[body_system[body_index]]);
    }

    ImGuiTableFlags flags = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_BordersOuterH;
    if (ImGui::BeginTable("entry", 3, flags)) {
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 18 * ui_scale);
        ImGui::TableSetupColumn("Position (AU)", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Velocity (AU/yr)", ImGuiTableColumnFlags_WidthStretch);
        ImGui::PushStyleColor(ImGuiCol_Text, color(TEXT_SOFT));
        ImGui::TableHeadersRow();
        ImGui::PopStyleColor();
        const char axes[] = "xyz";
        for (int component = 0; component < 3; ++component) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            colored_text(TEXT_SOFT, std::string(1, axes[component]));
            for (const char* property_name : {"position", "velocity"}) {
                ImGui::TableNextColumn();
                ImGui::SetNextItemWidth(-1);
                const Vec3s& values = std::string(property_name) == "position" ? positions : velocities;
                auto value = edit_float(fmt("##%s%d", property_name, component), values[body_index][component], "%.6f");
                if (value) set_body_value(property_name, body_index, component, *value);
            }
        }
        ImGui::EndTable();
    }

    if (begin_form("physical")) {
        struct Row {
            const char* property_name;
            const char* label;
            double step;
        };
        for (const Row& r : {Row{"mass", "Mass (solar)", body_value("mass", body_index) * 0.01},
                             Row{"volume", "Volume (km³)", body_value("volume", body_index) * 0.01}}) {
            form_row(r.label);
            auto value = edit_float(std::string("##") + r.property_name, body_value(r.property_name, body_index),
                                    "%.4e", r.step);
            if (value) set_body_value(r.property_name, body_index, 0, *value);
        }
        form_row("Density");
        ImGui::TextUnformatted(fmt("%.3f g/cm³", densities[body_index]).c_str());
        ImGui::EndTable();
    }

    heading("Display only");
    if (begin_form("display")) {
        double period = body_value("rotation_period", body_index);
        struct Row {
            const char* property_name;
            const char* label;
            const char* value_format;
            double step;
        };
        for (const Row& r : {Row{"rotation_period", "Spin (days)", "%.4f",
                                 std::max(period * 0.01, MIN_ROTATION_PERIOD_DAYS)}}) {
            form_row(r.label);
            auto value = edit_float(std::string("##") + r.property_name, body_value(r.property_name, body_index),
                                    r.value_format, r.step);
            if (value) set_body_value(r.property_name, body_index, 0, *value);
        }
        ImGui::EndTable();
    }

    bool following = follow_mode == FollowMode::Body && follow_index == body_index;
    float width = ImGui::GetContentRegionAvail().x;
    if (ImGui::Button("Travel to object", ImVec2(width, 0))) travel_to_body(body_index);
    if (ImGui::Button(following ? "Stop following  (F)" : "Follow  (F)", ImVec2(width, 0))) toggle_follow_selected();
}

static void draw_bodies_tab() {
    heading("Systems");
    if (begin_form("systems", 90)) {
        form_row("System");
        ImGui::SetNextItemWidth(-90 * ui_scale);
        combo("##system", listed_system, system_names);
        ImGui::SameLine();
        if (ImGui::Button("Travel", ImVec2(-1, 0))) travel_to_system(listed_system);
        ImGui::EndTable();
    }
    int debris_count = 0;
    int sph_fluid_count = 0;
    double debris_mass = 0.0;
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
        int body = debris_body_index(slot);
        if (!body_active[body]) continue;
        ++debris_count;
        debris_mass += masses[body];
        if (debris_thermal_state[static_cast<size_t>(slot)].vapor_fraction > 0.02) ++sph_fluid_count;
    }
    if (debris_count > 0) {
        note(fmt("Debris field: %d gravitating fragments; total mass %.3e solar masses.",
                 debris_count, debris_mass));
        note(fmt("SPH hydrodynamics active for %d vapor-rich fluid particles.", sph_fluid_count));
    }
    draw_ephemeris_table(listed_system);

    if (selected_body >= 0 && !body_active[selected_body]) {
        heading(body_ui_name(selected_body));
        note("This body is dormant. Use its Travel button to generate the system and inspect it.");
    } else if (selected_body < 0 || body_is_proxy[selected_body]) {
        heading("Entry");
        note("Click a body in the sky, or a row above, to open its entry.");
    } else {
        draw_body_entry(selected_body);
    }
}

static void draw_lighting_options() {
    heading("Lighting");
    if (begin_form("lighting")) {
        for (const auto& [label, id, value] : {std::tuple{"Shadows", "##shadows", &show_shadows},
                                               std::tuple{"Atmospheres", "##atmospheres", &show_atmospheres},
                                               std::tuple{"Planetshine", "##planetshine", &show_planetshine},
                                               std::tuple{"Star colour", "##star_colour", &show_star_colour},
                                               std::tuple{"Corona", "##corona", &show_corona},
                                               std::tuple{"Glare", "##glare", &show_glare},
                                               std::tuple{"Bloom", "##bloom", &show_bloom},
                                               std::tuple{"Vignette", "##vignette", &show_vignette},
                                               std::tuple{"Auto exposure", "##auto_exposure", &auto_exposure}}) {
            form_row(label);
            ImGui::Checkbox(id, value);
        }
        form_row("Exposure");
        ImGui::SliderFloat("##exposure", &exposure_ev, -10.0f, 4.0f, "%+.1f EV");
        ImGui::EndTable();
    }
}

static void draw_view_tab() {
    heading("Display");
    note("Meshes use physical collision radii. Travel to small bodies to view them up close.");
    note("Left-drag a body to move it; hold Shift and drag vertically to change its depth.");
    if (begin_form("display_options")) {
        form_row("Trajectories");
        ImGui::Checkbox("##trails", &show_trails);
        form_row("Planets");
        ImGui::Checkbox("##planets", &show_planets);
        ImGui::EndTable();
    }

    draw_lighting_options();

    heading("Camera");
    if (begin_form("camera")) {
        form_row("Follow");
        int current;
        if (follow_mode == FollowMode::Body)
            current = 1;
        else if (follow_mode == FollowMode::Collision)
            current = 2;
        else if (follow_mode == FollowMode::System)
            current = 3 + follow_index;
        else
            current = 0;
        if (combo("##follow", current, FOLLOW_OPTIONS)) {
            if (current == 0) {
                stop_following();
            } else if (current == 1) {
                if (selected_body < 0)
                    show_status("Select a body first: click it in the sky.");
                else
                    start_following(FollowMode::Body, selected_body);
            } else if (current == 2) {
                start_following_collision();
            } else {
                start_following(FollowMode::System, current - 3);
            }
        }
        ImGui::EndTable();
    }

    heading("Keys");
    if (begin_form("keys", 110)) {
        for (const auto& [key, action] : KEY_HELP) {
            form_row(key);
            colored_text(TEXT_SOFT, action);
        }
        ImGui::EndTable();
    }
}

static void draw_diagnostics_tab() {
    heading("Conservation");
    note("Drift since the baseline. The baseline resets after Reset, a body edit, "
         "or a change of integrator or dt.");
    note("Energy includes Newtonian orbit, spin, tracked internal heat, cooling and floor-energy "
         "accounting. Collision residual is separate; PN energy terms are omitted and 2.5PN radiation "
         "reaction removes energy.");
    auto [verdict, verdict_color] = energy_verdict(diagnostics.energy_error);
    if (begin_form("conservation", 250)) {
        struct Row {
            const char* label;
            std::string text;
            Rgba rgba;
        };
        for (const Row& r : {Row{"Energy E", fmt("%.6e", diagnostics.energy), TEXT},
                             Row{"Energy drift |ΔE/E₀|", fmt("%.2e", diagnostics.energy_error), TEXT},
                             Row{"Verdict", verdict, verdict_color},
                             Row{"Momentum |P|, ideal 0", fmt("%.2e", diagnostics.momentum), TEXT},
                             Row{"Spin drift |dL|/|L₀|", fmt("%.2e", diagnostics.angular_error), TEXT},
                             Row{"Radiated energy", fmt("%.3e", radiated_energy), TEXT},
                             Row{"Thermal floor input", fmt("%.3e", thermal_floor_energy_added), TEXT},
                             Row{"Collision energy residual", fmt("%.3e", collision_energy_residual), TEXT}}) {
            form_row(r.label);
            text_right(r.text, r.rgba);
        }
        ImGui::EndTable();
    }

    heading("Energy drift over time");
    ImPlotFlags plot_flags = ImPlotFlags_NoLegend | ImPlotFlags_NoMenus;
    if (ImPlot::BeginPlot("##energy", ImVec2(-1, 230 * ui_scale), plot_flags)) {
        ImPlot::SetupAxes("t (yr)", "log₁₀ |ΔE/E₀|", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_None);
        ImPlot::SetupAxisLimits(ImAxis_Y1, -16.0, 0.0, ImPlotCond_Always);
        ImPlotSpec thresholds;
        thresholds.Flags = ImPlotInfLinesFlags_Horizontal;
        thresholds.LineColor = color(MARK_RED, 0.9f);
        double limits[2] = {std::log10(ENERGY_ERROR_GOOD), std::log10(ENERGY_ERROR_POOR)};
        ImPlot::PlotInfLines("limits", limits, 2, thresholds);
        ImPlotSpec drift;
        drift.LineColor = color(TEXT);
        drift.LineWeight = 1.5f;
        ImPlot::PlotLine("|ΔE/E₀|", energy_error_times.data(), energy_error_values.data(),
                         static_cast<int>(energy_error_times.size()), drift);
        ImPlot::EndPlot();
    }
    note(fmt("Red rules: below %.0e good, above %.0e poor.", ENERGY_ERROR_GOOD, ENERGY_ERROR_POOR));
}

static const std::vector<std::pair<const char*, void (*)()>> PANEL_TABS = {
    {"Simulation", draw_simulation_tab},
    {"Bodies", draw_bodies_tab},
    {"View", draw_view_tab},
    {"Diagnostics", draw_diagnostics_tab},
};

static void draw_panel(double scene_width, double height) {
    ImGui::SetNextWindowPos(ImVec2(static_cast<float>(scene_width), 0));
    ImGui::SetNextWindowSize(ImVec2(PANEL_WIDTH * ui_scale, static_cast<float>(height)));
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings;
    ImGui::Begin("Panel", nullptr, flags);
    draw_panel_head();
    if (ImGui::BeginTabBar("tabs")) {
        for (const auto& [name, draw_tab] : PANEL_TABS) {
            ImGuiTabItemFlags tab_flags =
                (open_tab && std::string(open_tab) == name) ? ImGuiTabItemFlags_SetSelected : 0;
            if (ImGui::BeginTabItem(name, nullptr, tab_flags)) {
                draw_tab();
                ImGui::EndTabItem();
            }
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
}

// ---------- scene overlays ----------

// Manila caps label, dropped so its baseline meets a larger value beside it.
static void hud_label(const std::string& text, float raise_by = 0.0f) {
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + raise_by * ui_scale);
    ImGui::PushFont(ui_fonts["SemiBold"], LABEL_SIZE);
    colored_text(MANILA, text);
    ImGui::PopFont();
}

// A reversed state stamp: filled block, glass-dark bold caps.
static void stamp(const std::string& text, const Rgba& rgba = MARK_RED) {
    ImGui::PushFont(ui_fonts["Bold"], LABEL_SIZE);
    ImVec2 size = ImGui::CalcTextSize(text.c_str());
    ImVec2 pad(8 * ui_scale, 3 * ui_scale);
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddRectFilled(p, ImVec2(p.x + size.x + pad.x * 2, p.y + size.y + pad.y * 2),
                                              color_u32(rgba));
    ImGui::SetCursorScreenPos(ImVec2(p.x + pad.x, p.y + pad.y));
    colored_text(GLASS, text);
    ImGui::PopFont();
    ImGui::Dummy(ImVec2(0, pad.y));
}

// Running head on a glass slip: time, integration, energy verdict, stamps.
static void draw_hud() {
    float margin = 16 * ui_scale;
    ImGui::SetNextWindowPos(ImVec2(margin, margin));
    ImGui::SetNextWindowBgAlpha(0.88f);
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                             ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
    ImGui::Begin("HUD", nullptr, flags);
    auto [verdict, verdict_color] = energy_verdict(diagnostics.energy_error);
    ImGuiTableFlags table_flags = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("hud", 2, table_flags)) {
        ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthFixed, 72 * ui_scale);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthFixed, 232 * ui_scale);

        // Time leads by weight and size; the label drops to share its baseline.
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        hud_label("TIME", (TITLE_SIZE - LABEL_SIZE) * 0.72f);
        ImGui::TableNextColumn();
        ImGui::PushFont(ui_fonts["Bold"], TITLE_SIZE);
        text_right(fmt("%.5f yr", simulation_years));
        ImGui::PopFont();

        struct Row {
            const char* label;
            std::string text;
            Rgba rgba;
            const char* font;
        };
        for (const Row& r : {Row{"METHOD", integrator_name, TEXT, "Regular"},
                             Row{"STEP", fmt("dt %.0e yr   ×%.2f", DT, time_scale), TEXT, "Regular"},
                             Row{"|ΔE/E₀|", fmt("%.2e   %s", diagnostics.energy_error, verdict.c_str()),
                                 verdict_color, "SemiBold"},
                             Row{"FRAME", fmt("%4.0f fps", ImGui::GetIO().Framerate), TEXT_SOFT, "Regular"}}) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            hud_label(r.label, (FONT_SIZE - LABEL_SIZE) * 0.72f);
            ImGui::TableNextColumn();
            ImGui::PushFont(ui_fonts[r.font], FONT_SIZE);
            text_right(r.text, r.rgba);
            ImGui::PopFont();
        }
        ImGui::EndTable();
    }

    std::vector<std::string> alerts;
    if (!status_message.empty()) alerts.push_back(status_message);
    if (std::isfinite(last_escape_press)) alerts.push_back("Press Esc again to quit.");
    if (paused || !alerts.empty()) ImGui::Dummy(ImVec2(0, 2 * ui_scale));
    if (paused) stamp("PAUSED");
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 304 * ui_scale);
    for (const auto& alert : alerts) colored_text(MARK_RED, alert);
    ImGui::PopTextWrapPos();
    ImGui::End();
}

// Measuring mark and sleeve tag around the selected body in the scene.
static void draw_selection_marker(const Mat4& projection, const Mat4& view, double scene_width, double height) {
    if (selected_body < 0 || selected_body >= visible_body_count()) return;
    Vec3 center = camera_body_positions[selected_body];
    auto clip = mat_vec(mat_mul(projection, view), {center.x, center.y, center.z, 1.0});
    if (clip[3] <= 0.0) return;
    double ndc_x = clip[0] / clip[3], ndc_y = clip[1] / clip[3];
    double x = (ndc_x + 1.0) * 0.5 * scene_width;
    double y = (1.0 - ndc_y) * 0.5 * height;
    double distance = std::max(norm(center - camera_position), 1e-9);
    double pixel_radius = camera_body_radii[selected_body] / distance * projection.m[1][1] * height * 0.5;
    double ring = std::max(pixel_radius * 1.2 + 4.0, 10.0) * 1.0;

    // The plate measurer's mark: a circle with two ticks pointing in from left and below.
    ImDrawList* draw_list = ImGui::GetBackgroundDrawList();
    float line = 1.5f * ui_scale;
    float tick = 10.0f * ui_scale;
    ImVec2 c(static_cast<float>(x), static_cast<float>(y));
    draw_list->AddCircle(c, static_cast<float>(ring), color_u32(EDGE_LIGHT), 64, line);
    float gap = static_cast<float>(ring) + 4.0f * ui_scale;
    draw_list->AddLine(ImVec2(c.x - gap - tick, c.y), ImVec2(c.x - gap, c.y), color_u32(EDGE_LIGHT), line);
    draw_list->AddLine(ImVec2(c.x, c.y + gap), ImVec2(c.x, c.y + gap + tick), color_u32(EDGE_LIGHT), line);

    // Manila sleeve tag up and to the right, joined to the ring by a leader.
    const std::string& name = body_names[selected_body];
    ImGui::PushFont(ui_fonts["SemiBold"], FONT_SIZE);
    ImVec2 text_size = ImGui::CalcTextSize(name.c_str());
    ImVec2 pad(8.0f * ui_scale, 4.0f * ui_scale);
    ImVec2 corner(c.x + static_cast<float>(ring) * 0.71f, c.y - static_cast<float>(ring) * 0.71f);
    float left = corner.x + 14.0f * ui_scale;
    float bottom = corner.y - 14.0f * ui_scale;
    float top = bottom - text_size.y - pad.y * 2;
    draw_list->AddLine(corner, ImVec2(left, bottom), color_u32(EDGE_LIGHT), line);
    draw_list->AddRectFilled(ImVec2(left, top), ImVec2(left + text_size.x + pad.x * 2, bottom),
                             color_u32(MANILA, 0.94f));
    draw_list->AddText(ImVec2(left + pad.x, top + pad.y), color_u32(GLASS), name.c_str());
    ImGui::PopFont();
}

static void build_ui(double scene_width, double height) {
    if (ui_mode == UiMode::Panel) {
        draw_panel(scene_width, height);
        open_tab = nullptr;
    }
    if (ui_mode != UiMode::None) draw_hud();
}

// ============================================================
// FRAME STEPS
// ============================================================

// Run this frame's physics steps; returns the number of steps attempted.
static void advance_simulation() {
    if (paused || pending_collision) return;
    simulation_step_accumulator += STEPS_PER_FRAME * time_scale;
    const int steps = static_cast<int>(simulation_step_accumulator);
    if (steps == 0) return;
    simulation_step_accumulator -= steps;

    for (int i = 0; i < steps; ++i) {
        if (!physics_step()) {
            simulation_step_accumulator = 0.0;
            if (pending_collision) {
                simulation_years = pending_collision->simulation_time;
                record_history();
                if (pending_collision->event.first < NUM_BODIES &&
                    pending_collision->event.second < NUM_BODIES)
                    focus_on_collision(pending_collision->event.first, pending_collision->event.second);
            }
            break;
        }
        simulation_years += DT;
        record_history();
    }
}

// Light-delayed positions and physical radii for rendering.
static std::pair<Vec3s, Doubles> displayed_state() {
    Vec3s shown_positions = apparent_positions();
    if (collision_event_display) {
        const Doubles delayed_times = light_delayed_times();
        bool observer_caught_up = true;
        for (int body : {collision_event_display->first_body, collision_event_display->second_body}) {
            const int resolved_body = resolve_collision_follow_body(body);
            if (resolved_body < 0 || resolved_body >= static_cast<int>(shown_positions.size())) continue;
            shown_positions[resolved_body] = positions[resolved_body];
            if (delayed_times[resolved_body] < collision_event_display->simulation_time)
                observer_caught_up = false;
        }
        if (!pending_collision && observer_caught_up) collision_event_display.reset();
    }
    Doubles shown_radii(NUM_BODIES);

    for (int i = 0; i < NUM_BODIES; ++i) {
        if (!body_active[i]) continue;
        if (i < NUM_STARS && !star_should_render(i)) continue;
        shown_radii[i] = collision_radii[i];
    }

    return {shown_positions, shown_radii};
}

// Rebuild trails at a short wall-clock interval, trimming only at physical body radii.
static void refresh_trails(const Vec3s& shown_positions, const Doubles& shown_radii) {
    double now = perf_now();
    double interval = TRAIL_UPDATE_INTERVAL / std::max(time_scale, 1.0);
    if (!streamed_state_changed && now - last_trail_update < interval) return;

    update_trails(shown_positions, shown_radii);
    last_trail_update = now;
    streamed_state_changed = false;
}

// Star lights (blackbody colour from each star's temperature) and the per-body light table.
static void write_lights(const Vec3s& shown_positions, const Doubles& shown_radii) {
    Doubles star_luminosities(NUM_STARS);
    std::vector<Rgb3> star_colours(NUM_STARS, Rgb3{1.0, 1.0, 1.0});
    for (int i = 0; i < NUM_STARS; ++i) {
        star_luminosities[i] =
            STELLAR_LIGHT_GAIN * stellar_luminosity(star_types[i], masses[i], collision_radii[i]);
        star_type_ids[i] = static_cast<GLint>(star_types[i]);
        star_render_enabled[i] = star_should_render(i) ? 1 : 0;
        if (show_star_colour)
            star_colours[i] = blackbody_rgb(stellar_surface_temperature(star_types[i], masses[i]));
        for (int k = 0; k < 3; ++k) {
            star_light_data[i * 4 + k] = static_cast<float>(shown_positions[i][k]);
            star_light_color_data[i * 4 + k] = static_cast<float>(star_colours[i][k]);
        }
        star_light_data[i * 4 + 3] = static_cast<float>(star_luminosities[i]);
        star_radius_data[i] = static_cast<float>(collision_radii[i]);
    }
    std::vector<float> table = build_light_table(shown_positions, shown_radii, star_luminosities,
                                                 visible_body_count(),
                                                 show_planetshine ? &body_albedos : nullptr, star_colours);
    glBindTexture(GL_TEXTURE_2D, light_table_texture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, LIGHT_TABLE_WIDTH, NUM_BODIES, GL_RGBA, GL_FLOAT, table.data());
}

static void write_body_instances(const Vec3s& shown_positions, const Doubles& shown_radii) {
    write_lights(shown_positions, shown_radii);

    std::vector<float> body_data;
    body_data.reserve(static_cast<size_t>(NUM_BODIES) * BODY_INSTANCE_FLOATS);
    for (int i = 0; i < NUM_BODIES; ++i) {
        double rotation_angle = std::fmod(
            std::fmod(rotation_phases[i] + 2.0 * PI * simulation_years / rotation_period_years[i], 2.0 * PI) + 2.0 * PI,
            2.0 * PI);
        const float row[BODY_INSTANCE_FLOATS] = {
            static_cast<float>(shown_positions[i].x), static_cast<float>(shown_positions[i].y),
            static_cast<float>(shown_positions[i].z), body_color_array[i * 3], body_color_array[i * 3 + 1],
            body_color_array[i * 3 + 2], static_cast<float>(shown_radii[i]), static_cast<float>(body_is_star[i]),
            static_cast<float>(rotation_axes[i].x), static_cast<float>(rotation_axes[i].y),
            static_cast<float>(rotation_axes[i].z), static_cast<float>(rotation_angle),
            static_cast<float>(body_is_gas[i]), static_cast<float>(body_seeds[i]),
            static_cast<float>(body_oblateness[i]), static_cast<float>(body_roughness[i]),
            static_cast<float>(collision_visual_state[i].local_axis.x),
            static_cast<float>(collision_visual_state[i].local_axis.y),
            static_cast<float>(collision_visual_state[i].local_axis.z),
            static_cast<float>(collision_visual_state[i].deformation),
            static_cast<float>(collision_visual_state[i].heat)};
        body_data.insert(body_data.end(), row, row + BODY_INSTANCE_FLOATS);
    }
    glBindBuffer(GL_ARRAY_BUFFER, body_buffer);
    glBufferSubData(GL_ARRAY_BUFFER, 0, body_data.size() * sizeof(float), body_data.data());
}

struct CameraMatrices {
    Mat4 projection, view;
    double far_plane;
};

// Projection and view; the near plane shrinks as the camera nears a surface.
static CameraMatrices camera_matrices(const Vec3s& shown_positions, const Doubles& shown_radii, double aspect) {
    double far_extent = -std::numeric_limits<double>::infinity();
    double nearest_surface = std::numeric_limits<double>::infinity();
    int count = visible_body_count();
    for (int i = 0; i < NUM_BODIES; ++i) {
        if (!body_active[i] || (i < NUM_STARS && !star_should_render(i))) continue;
        double d = norm(shown_positions[i] - camera_position);
        far_extent = std::max(far_extent, d + shown_radii[i]);
        if (i < count) nearest_surface = std::min(nearest_surface, d - shown_radii[i] * GAS_SHELL);
    }
    nearest_surface = std::max(nearest_surface, 1e-12);
    double far_plane = std::max(200.0, far_extent + 100.0);
    far_plane = std::min(far_plane, std::max(1e-4, nearest_surface * 1e6));
    double near_plane = std::max(1e-12, std::min(0.01, nearest_surface * 0.25));

    Mat4 projection = perspective(FOV_DEGREES, aspect, near_plane, far_plane);
    Mat4 view = look_at(camera_position, camera_position + get_camera_forward(), WORLD_UP);
    return {projection, view, far_plane};
}

static void draw_background(const Mat4& projection, const Mat4& view, int width, int height, double far_plane) {
    glUseProgram(nebula_program);
    set_vec2(nebula_program, "resolution", static_cast<float>(width), static_cast<float>(height));
    set_mat4(nebula_program, "inverse_projection", gl_matrix(mat_inverse(projection)));
    set_mat4(nebula_program, "inverse_view", gl_matrix(mat_inverse(view)));
    set_vec3(nebula_program, "camera_position", camera_position);
    glBindVertexArray(nebula_vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    ChunkKey current_chunk = {static_cast<int>(std::floor(camera_position.x / BACKGROUND_CHUNK_SIZE)),
                              static_cast<int>(std::floor(camera_position.y / BACKGROUND_CHUNK_SIZE)),
                              static_cast<int>(std::floor(camera_position.z / BACKGROUND_CHUNK_SIZE))};
    load_background_chunks(current_chunk);
    auto [forward, right, camera_up] = camera_basis();
    glUseProgram(point_program);
    for (const auto& [chunk_key, chunk] : background_chunks) {
        if (chunk_is_visible(chunk_key, forward, right, camera_up, static_cast<double>(width) / height, far_plane)) {
            glBindVertexArray(chunk.vao);
            glDrawArrays(GL_POINTS, 0, chunk.count);
        }
    }
}

static void set_scene_uniforms(const Mat4& projection, const Mat4& view) {
    auto mvp = gl_matrix(mat_mul(projection, view));
    set_mat4(point_program, "mvp", mvp);
    set_mat4(line_program, "mvp", mvp);
    set_mat4(body_program, "view", gl_matrix(view));
    set_mat4(body_program, "projection", gl_matrix(projection));
    set_vec4_array(body_program, "star_lights", star_light_data.data(), MAX_STAR_LIGHTS);
    set_vec4_array(body_program, "star_light_colors", star_light_color_data.data(), MAX_STAR_LIGHTS);
    set_float_array(body_program, "star_radii", star_radius_data.data(), MAX_STAR_LIGHTS);
    set_int(body_program, "use_shadows", show_shadows ? 1 : 0);
    set_int(body_program, "use_bounce", show_planetshine ? 1 : 0);
    set_vec3(body_program, "camera_position", camera_position);
    // The background and trails keep their display colour at the reference exposure.
    set_float(point_program, "exposure", static_cast<float>(REFERENCE_EXPOSURE));
    set_float(nebula_program, "exposure", static_cast<float>(REFERENCE_EXPOSURE));
    set_int(line_program, "exposure", EXPOSURE_TEXTURE_UNIT);
    bind_texture(LIGHT_TABLE_UNIT, light_table_texture);
    bind_texture(EXPOSURE_TEXTURE_UNIT, exposure_targets[0].texture);
    glActiveTexture(GL_TEXTURE0);
}

static void init_debris_renderer() {
    debris_program = make_program(DEBRIS_VERTEX_SHADER, DEBRIS_FRAGMENT_SHADER);
    std::vector<float> mesh_vertices;
    std::vector<uint32_t> mesh_indices;
    create_sphere_mesh(mesh_vertices, mesh_indices, 12, 18);
    debris_index_count = static_cast<GLsizei>(mesh_indices.size());
    glGenBuffers(1, &debris_mesh_buffer);
    glBindBuffer(GL_ARRAY_BUFFER, debris_mesh_buffer);
    glBufferData(GL_ARRAY_BUFFER, mesh_vertices.size() * sizeof(float), mesh_vertices.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &debris_index_buffer);
    glGenVertexArrays(1, &debris_vao);
    glGenBuffers(1, &debris_buffer);
    glBindVertexArray(debris_vao);
    bind_attribs(debris_vao, debris_program, debris_mesh_buffer, {{"in_unit_position", 3}});
    glBindBuffer(GL_ARRAY_BUFFER, debris_buffer);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(MAX_DEBRIS_BODIES * 17 * sizeof(float)), nullptr,
                 GL_STREAM_DRAW);
    bind_attribs(debris_vao, debris_program, debris_buffer,
                 {{"in_center", 3}, {"in_radius", 1}, {"in_temperature", 1}, {"in_vapor_fraction", 1},
                  {"in_compression", 1}, {"in_color", 3}, {"in_seed", 1}, {"in_spin_axis", 3},
                  {"in_spin_angle", 1}, {"in_spin_rate", 1}, {"in_roughness", 1}}, 1);
    glBindVertexArray(debris_vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, debris_index_buffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, mesh_indices.size() * sizeof(uint32_t), mesh_indices.data(), GL_STATIC_DRAW);
}

static void draw_debris(const Mat4& projection, const Mat4& view, double current_time) {
    if (!show_planets) return;
    const SphResult sph = evaluate_debris_sph(positions, velocities);
    std::vector<float> instances;
    instances.reserve(static_cast<size_t>(MAX_DEBRIS_BODIES) * 17);
    for (int slot = 0; slot < MAX_DEBRIS_BODIES; ++slot) {
        const int body = debris_body_index(slot);
        if (!body_active[body]) continue;
        const auto& thermal = debris_thermal_state[static_cast<size_t>(slot)];
        const double smoothing_length =
            std::max({thermal.smoothing_length_au, 2.0 * collision_radii[body], 1e-12});
        const double self_density = masses[body] * wendland_c2_kernel(0.0, smoothing_length);
        const double compression = thermal.vapor_fraction > 0.02 && self_density > 0.0
                                       ? std::clamp(sph.density[body] / self_density, 0.0, 100.0)
                                       : 1.0;
        instances.push_back(static_cast<float>(positions[body].x));
        instances.push_back(static_cast<float>(positions[body].y));
        instances.push_back(static_cast<float>(positions[body].z));
        instances.push_back(static_cast<float>(collision_radii[body]));
        instances.push_back(static_cast<float>(thermal.temperature_kelvin));
        instances.push_back(static_cast<float>(thermal.vapor_fraction));
        instances.push_back(static_cast<float>(compression));
        for (double component : thermal.surface_color)
            instances.push_back(static_cast<float>(component));
        instances.push_back(static_cast<float>(thermal.surface_seed));
        instances.push_back(static_cast<float>(thermal.spin_axis.x));
        instances.push_back(static_cast<float>(thermal.spin_axis.y));
        instances.push_back(static_cast<float>(thermal.spin_axis.z));
        instances.push_back(static_cast<float>(thermal.spin_phase + current_time * thermal.spin_rate));
        instances.push_back(static_cast<float>(thermal.spin_rate));
        instances.push_back(static_cast<float>(thermal.roughness));
    }
    const GLsizei count = static_cast<GLsizei>(instances.size() / 17);
    if (count == 0) return;

    glBindBuffer(GL_ARRAY_BUFFER, debris_buffer);
    glBufferData(GL_ARRAY_BUFFER, instances.size() * sizeof(float), instances.data(), GL_STREAM_DRAW);
    glUseProgram(debris_program);
    set_mat4(debris_program, "mvp", gl_matrix(mat_mul(projection, view)));
    set_float(debris_program, "time", static_cast<float>(current_time));
    set_int(debris_program, "star_count", NUM_STARS);
    set_vec4_array(debris_program, "star_lights", star_light_data.data(), MAX_STAR_LIGHTS);
    set_vec4_array(debris_program, "star_light_colors", star_light_color_data.data(), MAX_STAR_LIGHTS);
    glBindVertexArray(debris_vao);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glDrawElementsInstanced(GL_TRIANGLES, debris_index_count, GL_UNSIGNED_INT, nullptr, count);
    glEnable(GL_BLEND);
}

static GLuint ensure_star_program(StellarType type) {
    size_t index = static_cast<size_t>(type);
    if (star_programs[index] != 0) return star_programs[index];

    std::string fragment = STAR_FRAGMENT_SHADER;
    size_t version_end = fragment.find('\n');
    if (version_end == std::string::npos) throw std::runtime_error("Star shader is missing its version line.");
    fragment.insert(version_end + 1, "#define STAR_TYPE " + std::to_string(index) + "\n");
    GLuint program = make_program(STAR_VERTEX_SHADER, fragment);
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    bind_attribs(vao, program, sphere_buffer, {{"in_unit_position", 3}});
    bind_attribs(vao, program, body_buffer, body_instance_attribs, 1);
    glBindVertexArray(vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, sphere_index_buffer);
    star_programs[index] = program;
    star_vaos[index] = vao;
    return program;
}

static void draw_scene(const Mat4& projection, const Mat4& view, double far_plane, int width, int height,
                       double current_time, double delta_time) {
    set_scene_uniforms(projection, view);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDepthMask(GL_TRUE);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    ensure_render_targets(width, height);
    glBindFramebuffer(GL_FRAMEBUFFER, hdr_fbo);
    glViewport(0, 0, width, height);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    // Blended draws leave alpha alone; bodies write +1 (planet) or -1 (star) for the meter.
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    draw_background(projection, view, width, height, far_plane);

    int count = visible_body_count();
    glDisable(GL_BLEND);
    if (count > NUM_STARS) {
        glUseProgram(body_program);
        set_float(body_program, "time", static_cast<float>(current_time));
        const auto draw_active_runs = [&](const std::vector<int>& bodies, GLuint vao, GLsizei index_count) {
            size_t cursor = 0;
            while (cursor < bodies.size()) {
                if (!body_active[bodies[cursor]]) {
                    ++cursor;
                    continue;
                }
                const int first = bodies[cursor];
                size_t end = cursor + 1;
                while (end < bodies.size() && bodies[end] == bodies[end - 1] + 1 &&
                       body_active[bodies[end]])
                    ++end;
                set_int(body_program, "first_body", first);
                glBindVertexArray(vao);
                glDrawElementsInstanced(GL_TRIANGLES, index_count, GL_UNSIGNED_INT, nullptr,
                                        static_cast<GLsizei>(end - cursor));
                cursor = end;
            }
        };
        std::vector<int> planet_bodies, moon_bodies;
        for (size_t system = 0; system < system_planet_indices.size(); ++system) {
            if (system == 0 || system_generated[system]) {
                for (int planet : system_planet_indices[system]) {
                    planet_bodies.push_back(NUM_STARS + planet);
                    for (int moon : planet_moon_indices[planet])
                        moon_bodies.push_back(NUM_STARS + NUM_PLANETS + moon);
                }
            } else {
                planet_bodies.push_back(NUM_STARS + system_proxy_planet_indices[system]);
            }
        }
        draw_active_runs(planet_bodies, planet_vao, static_cast<GLsizei>(sphere_indices.size()));
        draw_active_runs(moon_bodies, moon_vao, static_cast<GLsizei>(moon_sphere_indices.size()));
    }

    for (int type = 0; type < STAR_TYPE_COUNT; ++type) {
        bool has_stars = false;
        for (int star = 0; star < NUM_STARS; ++star)
            if (star_render_enabled[star] && star_type_ids[star] == type) {
                has_stars = true;
                break;
            }
        if (!has_stars) continue;

        GLuint program = ensure_star_program(static_cast<StellarType>(type));
        set_mat4(program, "view", gl_matrix(view));
        set_mat4(program, "projection", gl_matrix(projection));
        set_vec4_array(program, "star_lights", star_light_data.data(), MAX_STAR_LIGHTS);
        set_vec4_array(program, "star_light_colors", star_light_color_data.data(), MAX_STAR_LIGHTS);
        set_int_array(program, "star_types", star_type_ids.data(), MAX_STAR_LIGHTS);
        set_int_array(program, "star_enabled", star_render_enabled.data(), MAX_STAR_LIGHTS);
        set_vec3(program, "camera_position", camera_position);
        set_float(program, "time", static_cast<float>(current_time));
        glUseProgram(program);
        glBindVertexArray(star_vaos[static_cast<size_t>(type)]);
        glDrawElementsInstanced(GL_TRIANGLES, static_cast<GLsizei>(sphere_indices.size()), GL_UNSIGNED_INT, nullptr,
                                NUM_STARS);
    }
    glEnable(GL_BLEND);
    draw_debris(projection, view, current_time);
    if (show_corona) draw_corona(projection, view, current_time);
    if (show_atmospheres && show_planets) draw_atmospheres(projection, view);

    // Trails test against the finished body depth buffer without writing to it.
    if (show_trails) {
        glDepthMask(GL_FALSE);
        glUseProgram(line_program);
        for (int i = 0; i < count; ++i) {
            if (body_active[i] && !body_is_proxy[i] && (i >= NUM_STARS || star_should_render(i)) &&
                trail_vaos[i] != 0 && trail_vertex_counts[i] > 1) {
                glBindVertexArray(trail_vaos[i]);
                glDrawArrays(GL_LINE_STRIP, 0, trail_vertex_counts[i]);
            }
        }
        glDepthMask(GL_TRUE);
    }

    if (show_glare) update_glare(projection, view, width, height);
    post_process(width, height, delta_time);
    draw_system_labels(projection, view, width, height);
}

static void expire_escape_hint(double now) {
    if (now - last_escape_press >= ESC_CONFIRM_SECONDS) last_escape_press = -std::numeric_limits<double>::infinity();
}

// Write the finished frame, panel and HUD included, to captures/ as a PNG.
static void save_capture(int width, int height) {
    capture_requested = false;
    fs::create_directories(CAPTURE_DIR);
    std::vector<unsigned char> data(static_cast<size_t>(width) * height * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, data.data());
    char stamp_text[64];
    std::time_t t = std::time(nullptr);
    std::strftime(stamp_text, sizeof stamp_text, "still-%Y%m%d-%H%M%S.png", std::localtime(&t));
    fs::path path = CAPTURE_DIR / stamp_text;
    stbi_flip_vertically_on_write(1);
    stbi_write_png(path.string().c_str(), width, height, 3, data.data(), width * 3);
    std::printf("Saved %s\n", path.string().c_str());
}

static void release_gl_resources() {
    for (const auto& t : system_label_textures) glDeleteTextures(1, &t.id);
    for (GLuint v : trail_vaos)
        if (v) glDeleteVertexArrays(1, &v);
    for (GLuint b : trail_buffers)
        if (b) glDeleteBuffers(1, &b);
    for (const auto& [key, chunk] : background_chunks) release_chunk(chunk);
    glDeleteVertexArrays(1, &label_vao);
    glDeleteVertexArrays(1, &nebula_vao);
    glDeleteVertexArrays(1, &planet_vao);
    glDeleteVertexArrays(1, &moon_vao);
    glDeleteBuffers(1, &body_buffer);
    glDeleteBuffers(1, &sphere_index_buffer);
    glDeleteBuffers(1, &sphere_buffer);
    glDeleteBuffers(1, &moon_sphere_index_buffer);
    glDeleteBuffers(1, &moon_sphere_buffer);
    for (int type = 0; type < STAR_TYPE_COUNT; ++type) {
        if (star_vaos[type]) glDeleteVertexArrays(1, &star_vaos[type]);
        if (star_programs[type]) glDeleteProgram(star_programs[type]);
    }
    for (GLuint p : {label_program, nebula_program, point_program, line_program, body_program})
        glDeleteProgram(p);
    if (debris_vao) glDeleteVertexArrays(1, &debris_vao);
    if (debris_buffer) glDeleteBuffers(1, &debris_buffer);
    if (debris_mesh_buffer) glDeleteBuffers(1, &debris_mesh_buffer);
    if (debris_index_buffer) glDeleteBuffers(1, &debris_index_buffer);
    if (debris_program) glDeleteProgram(debris_program);
    glDeleteTextures(1, &light_table_texture);
    release_atmospheres();
    release_glare_and_corona();
    release_post_processing();
}

// ============================================================
// MAIN
// ============================================================

int main() {
#ifdef _OPENMP
    const int openmp_threads = std::clamp(omp_get_max_threads(), 1, 8);
    omp_set_num_threads(openmp_threads);
    std::printf("OpenMP threads: %d\n", omp_get_max_threads());
#endif
    // ---- world ----
    init_world();
    history_times.assign(HISTORY_CAPACITY, 0.0);
    history_positions.assign(static_cast<size_t>(HISTORY_CAPACITY) * NUM_BODIES, Vec3{});
    reset_history();
    capture_initial_state();
    reset_history();

    TRINARY_STARS = system_star_indices[0];
    TRINARY_PLANETS = system_planet_indices[0];
    TRINARY_BODIES = TRINARY_STARS;
    for (int p : TRINARY_PLANETS) {
        TRINARY_BODIES.push_back(NUM_STARS + p);
        for (int moon : planet_moon_indices[p])
            TRINARY_BODIES.push_back(NUM_STARS + NUM_PLANETS + moon);
    }

    SCENARIO_NAMES = {"Original (chaotic)"};
    for (const auto& b : SCENARIO_BUILDERS) SCENARIO_NAMES.push_back(b.name);
    initialize_collision_presets();
    for (const auto& preset : COLLISION_PRESETS) SCENARIO_NAMES.push_back(preset.name);
    for (const auto& name : SCENARIO_NAMES) scenarios[name] = build_scenario(name);
    scenario_name = SCENARIO_NAMES[0];

    FOLLOW_OPTIONS = {"Free flight", "Selected body", "Collision pair"};
    for (const auto& n : system_names) FOLLOW_OPTIONS.push_back("Centre of " + n);

    for (int x : {-1, 0, 1})
        for (int y : {-1, 0, 1})
            for (int z : {-1, 0, 1}) BACKGROUND_CHUNK_OFFSETS.push_back({x, y, z});

    init_nebulae();

    camera_body_positions = positions;
    camera_body_radii = collision_radii;

        system_body_indices.clear();

    for (size_t s = 0; s < system_star_indices.size(); ++s) {
        std::vector<int> members = system_star_indices[s];

        // Add planets and their moons.
        for (int p : system_planet_indices[s]) {
            members.push_back(NUM_STARS + p);

            for (int moon : planet_moon_indices[p]) {
                members.push_back(NUM_STARS + NUM_PLANETS + moon);
            }
        }

        system_body_indices.push_back(std::move(members));
    }

    body_system.assign(NUM_BODIES, 0);

    for (size_t s = 0; s < system_body_indices.size(); ++s) {
        for (int body : system_body_indices[s]) {
            body_system[body] = static_cast<int>(s);
        }
    }
    switch_generated_system(0);

    // ---- OpenGL initialization ----
#ifdef __linux__
    glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
#endif

    if (!glfwInit()) {
    throw std::runtime_error("Could not initialize GLFW.");
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 0);

#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif

    window = glfwCreateWindow(WIDTH, HEIGHT, WINDOW_TITLE, nullptr, nullptr);
    if (!window) {
      glfwTerminate();
      throw std::runtime_error("Could not create OpenGL window.");
}

    // The context must be current before glad loads the OpenGL functions.
    glfwMakeContextCurrent(window);
    glfwSwapInterval(0);
    if (!gladLoadGL(glfwGetProcAddress)) throw std::runtime_error("Could not load OpenGL 3.3 functions.");
    std::printf("OpenGL version: %s\n", reinterpret_cast<const char*>(glGetString(GL_VERSION)));

    glGetError();
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    load_all_shaders();
    init_debris_renderer();
    point_program = make_program(POINT_VERTEX_SHADER, POINT_FRAGMENT_SHADER);
    body_program = make_program(BODY_VERTEX_SHADER, BODY_FRAGMENT_SHADER);
    line_program = make_program(LINE_VERTEX_SHADER, LINE_FRAGMENT_SHADER);
    nebula_program = make_program(FULLSCREEN_VERTEX_SHADER, NEBULA_FRAGMENT_SHADER);
    label_program = make_program(LABEL_VERTEX_SHADER, LABEL_FRAGMENT_SHADER);

    set_vec4_array(nebula_program, "nebula_centers", nebula_centers_data.data(), NUM_NEBULAE);
    set_vec4_array(nebula_program, "nebula_colors", nebula_colors_data.data(), NUM_NEBULAE);
    glGenVertexArrays(1, &nebula_vao);
    set_int(label_program, "label_texture", 0);
    glGenVertexArrays(1, &label_vao);

    body_color_array.clear();
    for (const auto& c : body_colors)
        for (double v : c) body_color_array.push_back(static_cast<float>(v));
    star_light_data.assign(MAX_STAR_LIGHTS * 4, 0.0f);
    star_light_color_data.assign(MAX_STAR_LIGHTS * 4, 0.0f);
    star_radius_data.assign(MAX_STAR_LIGHTS, 0.0f);
    body_albedos.assign(NUM_BODIES, 0.0);
    for (int i = 0; i < NUM_BODIES; ++i) {
        std::array<float, 3> linear;
        for (int k = 0; k < 3; ++k) {
            float c = body_color_array[i * 3 + k];
            linear[k] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        linear_body_colors.push_back(linear);
        if (i >= NUM_STARS) body_albedos[i] = (linear[0] + linear[1] + linear[2]) / 3.0;
    }
    initial_body_color_array = body_color_array;
    initial_linear_body_colors = linear_body_colors;
    initial_body_albedos = body_albedos;
    light_table_texture = make_texture(LIGHT_TABLE_WIDTH, NUM_BODIES, GL_RGBA32F, GL_RGBA, GL_NEAREST);
    set_int(body_program, "light_table", LIGHT_TABLE_UNIT);
    init_post_processing();
    init_atmospheres();

    // Tags are rasterised in framebuffer pixels, so scale them by the display's content scale.
    {
        float sx, sy;
        glfwGetWindowContentScale(window, &sx, &sy);
        label_scale = std::max(sx, 1.0f);
        std::vector<unsigned char> font_data;
        {
            std::string raw = read_text(FONT_DIR / "Chivo-SemiBold.ttf");
            font_data.assign(raw.begin(), raw.end());
        }
        for (const auto& name : system_names)
            system_label_textures.push_back(
                make_label_texture(upper(name), font_data, std::nearbyint(13 * label_scale)));
    }

    std::printf("OpenGL renderer: %s\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
    std::printf("Bodies: %d stars, %d planets in %d systems\n", NUM_STARS, NUM_PLANETS,
                static_cast<int>(system_names.size()));
    std::printf("Drag mouse to rotate; scroll to zoom; Esc twice to exit.\n");

    // Body mesh
    std::vector<float> sphere_vertices;
    create_sphere_mesh(sphere_vertices, sphere_indices);
    std::vector<float> moon_sphere_vertices;
    create_sphere_mesh(moon_sphere_vertices, moon_sphere_indices);
    glGenBuffers(1, &sphere_buffer);
    glBindBuffer(GL_ARRAY_BUFFER, sphere_buffer);
    glBufferData(GL_ARRAY_BUFFER, sphere_vertices.size() * sizeof(float), sphere_vertices.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &moon_sphere_buffer);
    glBindBuffer(GL_ARRAY_BUFFER, moon_sphere_buffer);
    glBufferData(GL_ARRAY_BUFFER, moon_sphere_vertices.size() * sizeof(float), moon_sphere_vertices.data(),
                 GL_STATIC_DRAW);
    glGenBuffers(1, &body_buffer);
    glBindBuffer(GL_ARRAY_BUFFER, body_buffer);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(NUM_BODIES) * BODY_INSTANCE_FLOATS * 4, nullptr,
                 GL_DYNAMIC_DRAW);
    body_instance_attribs = {{"in_center", 3},
                             {"in_color", 3},
                             {"in_radius", 1},
                             {"in_is_star", 1},
                             {"in_rotation_axis", 3},
                             {"in_rotation_angle", 1},
                             {"in_is_gas", 1},
                             {"in_seed", 1},
                             {"in_oblateness", 1},
                             {"in_roughness", 1},
                             {"in_impact_axis", 3},
                             {"in_impact_strength", 1},
                             {"in_impact_heat", 1}};
    glGenBuffers(1, &sphere_index_buffer);
    glGenVertexArrays(1, &planet_vao);
    bind_attribs(planet_vao, body_program, sphere_buffer, {{"in_unit_position", 3}});
    bind_attribs(planet_vao, body_program, body_buffer, body_instance_attribs, 1,
                 NUM_STARS * BODY_INSTANCE_FLOATS);
    glBindVertexArray(planet_vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, sphere_index_buffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sphere_indices.size() * sizeof(uint32_t), sphere_indices.data(),
                 GL_STATIC_DRAW);
    glGenVertexArrays(1, &moon_vao);
    bind_attribs(moon_vao, body_program, moon_sphere_buffer, {{"in_unit_position", 3}});
    bind_attribs(moon_vao, body_program, body_buffer, body_instance_attribs, 1,
                 (NUM_STARS + NUM_PLANETS) * BODY_INSTANCE_FLOATS);
    glBindVertexArray(moon_vao);
    glGenBuffers(1, &moon_sphere_index_buffer);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, moon_sphere_index_buffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, moon_sphere_indices.size() * sizeof(uint32_t), moon_sphere_indices.data(),
                 GL_STATIC_DRAW);
    init_glare_and_corona(body_instance_attribs);

    // Trajectories
    trail_vaos.assign(NUM_BODIES, 0);
    trail_buffers.assign(NUM_BODIES, 0);
    trail_vertex_counts.assign(NUM_BODIES, 0);
    MAX_TRAIL_VERTICES = 2 * HISTORY_CAPACITY + 1;

    glfwSetMouseButtonCallback(window, mouse_button_callback);
    glfwSetCursorPosCallback(window, cursor_position_callback);
    glfwSetScrollCallback(window, scroll_callback);
    glfwSetWindowFocusCallback(window, window_focus_callback);
    glfwSetCursorEnterCallback(window, cursor_enter_callback);
    glfwSetKeyCallback(window, key_callback);

    // ============================================================
    // MAIN LOOP
    // ============================================================

    setup_ui();
    double last_frame_time = glfwGetTime();

    try {
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            double current_time = glfwGetTime();
            double delta_time = std::max(current_time - last_frame_time, 1e-6);
            last_frame_time = current_time;
            expire_escape_hint(current_time);

            auto [scene_width, window_height] = ui_layout();
            begin_ui_frame();
            build_ui(scene_width, window_height);

            advance_pending_collision_event(delta_time);
            update_streamed_system_for_camera();
            advance_simulation();
            update_diagnostics();

            auto [shown_positions, shown_radii] = displayed_state();
            camera_body_positions = shown_positions;
            camera_body_radii = shown_radii;
            refresh_trails(shown_positions, shown_radii);
            write_body_instances(shown_positions, shown_radii);

            update_camera(delta_time);
            update_follow_camera();
            constrain_camera_to_bodies(shown_positions, shown_radii);

            // The scene fills the window left of the panel, in framebuffer pixels.
            int fb_w, fb_h, win_w, win_h;
            glfwGetFramebufferSize(window, &fb_w, &fb_h);
            glfwGetWindowSize(window, &win_w, &win_h);
            int width = std::max(fb_w, 1), height = std::max(fb_h, 1);
            double pixels_per_point = static_cast<double>(width) / std::max(win_w, 1);
            int scene_pixels = std::max(1, std::min(width, static_cast<int>(std::nearbyint(scene_width * pixels_per_point))));
            CameraMatrices cam = camera_matrices(shown_positions, shown_radii, static_cast<double>(scene_pixels) / height);
            draw_scene(cam.projection, cam.view, cam.far_plane, scene_pixels, height, current_time, delta_time);
            if (ui_mode != UiMode::None) draw_selection_marker(cam.projection, cam.view, scene_width, window_height);
            end_ui_frame();
            if (capture_requested) save_capture(width, height);
            glfwSwapBuffers(window);
        }
    } catch (...) {
        shutdown_ui();
        release_gl_resources();
        glfwDestroyWindow(window);
        glfwTerminate();
        throw;
    }
    shutdown_ui();
    release_gl_resources();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
