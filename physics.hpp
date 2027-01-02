// Pure N-body physics shared by the simulator and the study scripts.
//
// Units: AU, solar masses, years (G = 4 pi^2). Nothing here holds state.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace physics {

constexpr double PI = 3.14159265358979323846;
constexpr double G = 4.0 * PI * PI;  // AU^3 / (solar mass * year^2)
constexpr double C_AU_PER_YEAR = 63241.077;
constexpr double DAYS_PER_YEAR = 365.25;
constexpr double SOLAR_MASS_KG = 1.98847e30;
constexpr double AU_METERS = 1.495978707e11;

// The O(N^2) loops below run in parallel (OpenMP) only when there are at least
// this many bodies; with fewer, thread fork/join costs more than it saves.
constexpr size_t OMP_MIN_BODIES = 32;

// ---------- small vector types ----------

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    double& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(double s, Vec3 a) { return a * s; }
inline Vec3 operator/(Vec3 a, double s) { return {a.x / s, a.y / s, a.z / s}; }
inline Vec3& operator+=(Vec3& a, Vec3 b) { a = a + b; return a; }
inline Vec3& operator-=(Vec3& a, Vec3 b) { a = a - b; return a; }
inline Vec3& operator*=(Vec3& a, double s) { a = a * s; return a; }
inline Vec3& operator/=(Vec3& a, double s) { a = a / s; return a; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(Vec3 a) { return std::sqrt(dot(a, a)); }

struct PreimpactCollisionApproach {
    Vec3 first_position;
    Vec3 second_position;
    Vec3 first_velocity;
    Vec3 second_velocity;
};

// Set up a radial encounter whose two-body Newtonian contact speed is prescribed.
inline PreimpactCollisionApproach preimpact_collision_approach(
    Vec3 center_of_mass, Vec3 center_of_mass_velocity, double first_mass, double second_mass,
    double first_radius, double second_radius, Vec3 approach_axis = {0.0, 0.0, 1.0},
    double separation_in_contact_radii = 2.2, double contact_speed_in_escape_speeds = 1.2) {
    const double axis_length = norm(approach_axis);
    const double total_mass = first_mass + second_mass;
    const double contact_radius = first_radius + second_radius;
    if (!std::isfinite(axis_length) || !(axis_length > 0.0) ||
        !std::isfinite(center_of_mass.x) || !std::isfinite(center_of_mass.y) ||
        !std::isfinite(center_of_mass.z) || !std::isfinite(center_of_mass_velocity.x) ||
        !std::isfinite(center_of_mass_velocity.y) || !std::isfinite(center_of_mass_velocity.z) ||
        !(first_mass > 0.0) || !(second_mass > 0.0) || !std::isfinite(total_mass) ||
        !(first_radius > 0.0) || !(second_radius > 0.0) || !std::isfinite(contact_radius) ||
        !(separation_in_contact_radii > 1.0) || !std::isfinite(separation_in_contact_radii) ||
        !(contact_speed_in_escape_speeds > 0.0) || !std::isfinite(contact_speed_in_escape_speeds)) {
        throw std::invalid_argument("Pre-impact collision parameters must be finite and positive.");
    }

    const double start_distance = separation_in_contact_radii * contact_radius;
    const double escape_speed_squared = 2.0 * G * total_mass / contact_radius;
    const double contact_speed_squared =
        contact_speed_in_escape_speeds * contact_speed_in_escape_speeds * escape_speed_squared;
    const double gravitational_speed_gain =
        2.0 * G * total_mass * (1.0 / contact_radius - 1.0 / start_distance);
    const double start_speed_squared = contact_speed_squared - gravitational_speed_gain;
    if (!(start_speed_squared > 0.0) || !std::isfinite(start_speed_squared)) {
        throw std::invalid_argument("Requested contact speed cannot be reached from the chosen separation.");
    }

    const Vec3 axis = approach_axis / axis_length;
    const double first_fraction = first_mass / total_mass;
    const double second_fraction = second_mass / total_mass;
    const Vec3 separation = axis * start_distance;
    const Vec3 relative_velocity = axis * std::sqrt(start_speed_squared);
    return {
        center_of_mass - separation * second_fraction,
        center_of_mass + separation * first_fraction,
        center_of_mass_velocity + relative_velocity * second_fraction,
        center_of_mass_velocity - relative_velocity * first_fraction,
    };
}

using Vec3s = std::vector<Vec3>;
using Doubles = std::vector<double>;

inline Vec3s operator+(const Vec3s& a, const Vec3s& b) {
    Vec3s r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i];
    return r;
}
inline Vec3s operator*(double s, const Vec3s& a) {
    Vec3s r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s;
    return r;
}
inline Vec3s& operator+=(Vec3s& a, const Vec3s& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
    return a;
}

inline double sphere_radius_au(double mass, double density) {
    // Radius of a uniform sphere; mass in solar masses, density in g/cm^3.
    double mass_kg = mass * SOLAR_MASS_KG;
    double density_kg_m3 = density * 1000.0;
    return std::cbrt(3.0 * mass_kg / (4.0 * PI * density_kg_m3)) / AU_METERS;
}

inline double luminosity(double mass) {
    // Main-sequence luminosity in solar units, L ~ M^3.5.
    return std::pow(mass, 3.5);
}
inline Doubles luminosity(const Doubles& masses) {
    Doubles r(masses.size());
    for (size_t i = 0; i < masses.size(); ++i) r[i] = luminosity(masses[i]);
    return r;
}

// ============================================================
// STARLIGHT
// ============================================================

constexpr double SUN_TEMPERATURE_K = 5772.0;
constexpr double SUN_RADIUS_AU = 0.00465047;
constexpr double PLANCK_C2 = 1.4387769e-2;  // hc/k in m K
constexpr std::array<double, 3> REC709_LUMA = {0.2126, 0.7152, 0.0722};
constexpr double XYZ_TO_LINEAR_SRGB[3][3] = {
    {3.2406, -1.5372, -0.4986},
    {-0.9689, 1.8758, 0.0415},
    {0.0557, -0.2040, 1.0570},
};

using Rgb3 = std::array<double, 3>;

inline double luma(const Rgb3& c) {
    return c[0] * REC709_LUMA[0] + c[1] * REC709_LUMA[1] + c[2] * REC709_LUMA[2];
}

// Effective temperature in K from L = 4 pi R^2 sigma T^4, relative to the Sun.
inline double star_temperature(double mass, double radius_au) {
    double radius = std::max(radius_au / SUN_RADIUS_AU, 1e-12);
    return SUN_TEMPERATURE_K * std::pow(luminosity(mass) / (radius * radius), 0.25);
}

inline double cie_lobe(double wavelength, double mean, double left, double right) {
    double t = (wavelength - mean) / (wavelength < mean ? left : right);
    return std::exp(-0.5 * t * t);
}

// Colour matching functions, multi-lobe fit of Wyman, Sloan and Shirley (2013).
inline Rgb3 cie_1931(double w) {
    return {1.056 * cie_lobe(w, 599.8, 37.9, 31.0) + 0.362 * cie_lobe(w, 442.0, 16.0, 26.7) -
                0.065 * cie_lobe(w, 501.1, 20.4, 26.2),
            0.821 * cie_lobe(w, 568.8, 46.9, 40.5) + 0.286 * cie_lobe(w, 530.9, 16.3, 31.1),
            1.217 * cie_lobe(w, 437.0, 11.8, 36.0) + 0.681 * cie_lobe(w, 459.0, 26.0, 13.8)};
}

// Linear Rec. 709 colour of a blackbody, scaled to unit luminance. Below 500 K the
// visible spectrum underflows, so colder bodies get the 500 K colour.
inline Rgb3 blackbody_rgb(double temperature) {
    temperature = std::max(temperature, 500.0);
    Rgb3 xyz{};
    for (double wavelength = 380.0; wavelength < 781.0; wavelength += 5.0) {
        double metres = wavelength * 1e-9;
        double planck = std::pow(metres, -5.0) / std::expm1(PLANCK_C2 / (metres * temperature));
        Rgb3 cmf = cie_1931(wavelength);
        for (int k = 0; k < 3; ++k) xyz[k] += planck * cmf[k];
    }
    Rgb3 rgb{};
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) rgb[r] += XYZ_TO_LINEAR_SRGB[r][k] * xyz[k];
        rgb[r] = std::max(rgb[r], 0.0);
    }
    double y = luma(rgb);
    for (double& v : rgb) v /= y;
    return rgb;
}

// Per-body rows of the renderer's light table (RGBA texels):
//   texel 0: centre xyz, radius
//   star slot k, texels 1+3k..3+3k: star, occluder count, occluders 0..7, 0, 0
//   bounce slot b, texels 13+2b and 14+2b: source body, 0, 0, 0 / irradiance rgb, 0
constexpr int STARS_PER_RECEIVER = 4;
constexpr int OCCLUDERS_PER_STAR = 8;
constexpr int BOUNCES_PER_RECEIVER = 4;
constexpr int STAR_SLOT_TEXEL = 1;
constexpr int BOUNCE_SLOT_TEXEL = STAR_SLOT_TEXEL + 3 * STARS_PER_RECEIVER;
constexpr int LIGHT_TABLE_WIDTH = BOUNCE_SLOT_TEXEL + 2 * BOUNCES_PER_RECEIVER;

// Indices of the k largest values, largest first; only values > 0 count.
inline std::vector<int> strongest(const Doubles& values, int k) {
    std::vector<int> order(values.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return values[a] > values[b]; });
    std::vector<int> out;
    for (int i : order) {
        if (static_cast<int>(out.size()) == k || !(values[i] > 0.0)) break;
        out.push_back(i);
    }
    return out;
}

// Bodies that may cut the line from the receiver to the star, nearest the line first,
// at most OCCLUDERS_PER_STAR of them.
inline std::vector<int> shadow_casters(const Vec3s& pos, const Doubles& radii, int receiver, int star,
                                       int count) {
    Vec3 start = pos[receiver];
    Vec3 axis = pos[star] - start;
    double length2 = std::max(dot(axis, axis), 1e-30);
    double reach = std::max(radii[receiver], radii[star]);
    std::vector<std::pair<double, int>> found;
    for (int j = 0; j < count; ++j) {
        if (j == receiver || j == star || !(radii[j] > 0.0)) continue;
        Vec3 relative = pos[j] - start;
        double t = dot(relative, axis) / length2;
        double gap = norm(relative - t * axis) - radii[j];
        if (t > 0.0 && t < 1.0 && gap < reach) found.push_back({gap, j});
    }
    std::stable_sort(found.begin(), found.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<int> out;
    for (size_t k = 0; k < found.size() && k < static_cast<size_t>(OCCLUDERS_PER_STAR); ++k)
        out.push_back(found[k].second);
    return out;
}

// Fraction of a finite source disk covered by an occluding disk.
// All radii are angular radii in radians.
inline double disk_overlap_fraction(double source_angle,
                                    double occluder_angle,
                                    double separation) {
    const double r = source_angle;
    const double R = occluder_angle;
    const double d = separation;

    if (!(r > 0.0)) return 0.0;

    // No overlap.
    if (d >= r + R) return 0.0;

    // Occluder completely covers the source.
    if (R >= d + r) return 1.0;

    // Source completely covers the occluder.
    if (r >= d + R) return (R * R) / (r * r);

    // Partial overlap of two disks.
    const double r2 = r * r;
    const double R2 = R * R;
    const double d2 = d * d;

    const double a = std::acos(std::clamp(
        (d2 + r2 - R2) / (2.0 * d * r), -1.0, 1.0));

    const double b = std::acos(std::clamp(
        (d2 + R2 - r2) / (2.0 * d * R), -1.0, 1.0));

    const double area =
        r2 * a + R2 * b -
        0.5 * std::sqrt(std::max(
            0.0,
            (-d + r + R) * (d + r - R) *
            (d - r + R) * (d + r + R)));

    return std::clamp(area / (PI * r2), 0.0, 1.0);
}


// Visibility of a finite spherical source as seen from a receiver.
// Checks every body between receiver and source.
inline double body_visibility(const Vec3s& pos,
                              const Doubles& radii,
                              int source,
                              int receiver,
                              int count) {
    Vec3 to_source = pos[source] - pos[receiver];
    double source_distance2 = dot(to_source, to_source);

    if (source_distance2 <= 1e-30) return 0.0;

    double source_distance = std::sqrt(source_distance2);
    Vec3 source_dir = to_source / source_distance;

    // Angular radius of the finite source disk.
    double source_angle = std::asin(std::clamp(
        radii[source] / source_distance, 0.0, 1.0));

    if (!(source_angle > 0.0)) return 1.0;

    double visibility = 1.0;

    for (int j = 0; j < count; ++j) {
        if (j == source || j == receiver || !(radii[j] > 0.0))
            continue;

        Vec3 to_occluder = pos[j] - pos[receiver];
        double distance2 = dot(to_occluder, to_occluder);

        if (distance2 <= 1e-30) return 0.0;

        double distance = std::sqrt(distance2);

        // Only bodies between receiver and source can block the path.
        double t = dot(to_occluder, to_source) / source_distance2;

        if (t <= 0.0 || t >= 1.0)
            continue;

        // Angular radius and angular separation of the occluder.
        double occluder_angle = std::asin(std::clamp(
            radii[j] / distance, 0.0, 1.0));

        Vec3 occluder_dir = to_occluder / distance;

        double separation = std::acos(std::clamp(
            dot(source_dir, occluder_dir), -1.0, 1.0));

        double covered = disk_overlap_fraction(
            source_angle, occluder_angle, separation);

        visibility *= (1.0 - covered);

        if (visibility <= 1e-8)
            return 0.0;
    }

    return std::clamp(visibility, 0.0, 1.0);
}

// Brightness of a Lambert sphere at phase angle alpha, relative to full phase.
inline double lambert_phase(double alpha) {
    return (std::sin(alpha) + (PI - alpha) * std::cos(alpha)) / PI;
}



// Starlight reflected by body `source` onto body `receiver`.
// Accounts for eclipses on both the incoming and outgoing light paths.
inline Rgb3 reflected_irradiance(
    const Vec3s& pos,
    const Doubles& radii,
    double albedo,
    int source,
    int receiver,
    const Doubles& star_luminosities,
    const std::vector<Rgb3>& star_colours,
    int count) {

    Vec3 to_receiver = pos[receiver] - pos[source];

    double receiver_distance2 = std::max(
        dot(to_receiver, to_receiver), 1e-30);

    Vec3 receiver_dir =
        to_receiver / std::sqrt(receiver_distance2);

    double scale =
        2.0 * albedo / 3.0 *
        radii[source] * radii[source] /
        receiver_distance2;

    // Outgoing visibility: reflected light from source to receiver.
    double outgoing_visibility = body_visibility(
        pos, radii, source, receiver, count);

    if (outgoing_visibility <= 1e-8)
        return Rgb3{};

    Rgb3 out{};

    for (size_t s = 0; s < star_luminosities.size(); ++s) {
        if (!(star_luminosities[s] > 0.0))
            continue;

        Vec3 to_star = pos[s] - pos[source];

        double star_distance2 = std::max(
            dot(to_star, to_star), 1e-30);

        Vec3 star_dir =
            to_star / std::sqrt(star_distance2);

        // Lambert sphere phase angle.
        double phase = lambert_phase(std::acos(std::clamp(
            dot(star_dir, receiver_dir), -1.0, 1.0)));

        if (!(phase > 0.0))
            continue;

        // Incoming visibility: star light reaching the reflector.
        double incoming_visibility = body_visibility(
            pos, radii, static_cast<int>(s), source, count);

        if (incoming_visibility <= 1e-8)
            continue;

        double irradiance =
            phase *
            star_luminosities[s] / star_distance2 *
            scale *
            incoming_visibility *
            outgoing_visibility;

        for (int c = 0; c < 3; ++c)
            out[c] += irradiance * star_colours[s][c];
    }

    return out;
}

// Per-body light and shadow-caster lists for the renderer, LIGHT_TABLE_WIDTH RGBA texels a
// row; bodies past count take no part. Without albedos there is no planetshine.
inline std::vector<float> build_light_table(const Vec3s& pos, const Doubles& radii,
                                            const Doubles& star_luminosities, int count,
                                            const Doubles* albedos,
                                            const std::vector<Rgb3>& star_colours) {
    const int n = static_cast<int>(pos.size());
    if (radii.size() != pos.size() || star_colours.size() != star_luminosities.size() || count < 0 ||
        count > n || star_luminosities.size() > pos.size() ||
        (albedos && albedos->size() != pos.size()))
        throw std::invalid_argument("light table requires consistent body and star arrays");
    const int row = LIGHT_TABLE_WIDTH * 4;
    std::vector<float> table(static_cast<size_t>(n) * row, 0.0f);
    auto texel = [&](int body, int t) { return &table[static_cast<size_t>(body) * row + t * 4]; };
    for (int i = 0; i < n; ++i) {
        float* centre = texel(i, 0);
        centre[0] = static_cast<float>(pos[i].x);
        centre[1] = static_cast<float>(pos[i].y);
        centre[2] = static_cast<float>(pos[i].z);
        centre[3] = static_cast<float>(radii[i]);
        for (int k = 0; k < STARS_PER_RECEIVER; ++k) texel(i, STAR_SLOT_TEXEL + 3 * k)[0] = -1.0f;
        for (int b = 0; b < BOUNCES_PER_RECEIVER; ++b) texel(i, BOUNCE_SLOT_TEXEL + 2 * b)[0] = -1.0f;
    }

    const int n_stars = std::min(static_cast<int>(star_luminosities.size()), count);
    for (int r = 0; r < count; ++r) {
        Doubles irradiance(n_stars, 0.0);
        for (int s = 0; s < n_stars; ++s) {
            Vec3 to_star = pos[s] - pos[r];
            if (s != r) irradiance[s] = star_luminosities[s] / std::max(dot(to_star, to_star), 1e-30);
        }
        std::vector<int> stars = strongest(irradiance, STARS_PER_RECEIVER);
        for (int k = 0; k < STARS_PER_RECEIVER; ++k) {
            float slot[12];
            std::fill(slot, slot + 12, -1.0f);
            slot[1] = slot[10] = slot[11] = 0.0f;
            if (k < static_cast<int>(stars.size())) {
                std::vector<int> casters = shadow_casters(pos, radii, r, stars[k], count);
                slot[0] = static_cast<float>(stars[k]);
                slot[1] = static_cast<float>(casters.size());
                for (size_t c = 0; c < casters.size(); ++c) slot[2 + c] = static_cast<float>(casters[c]);
            }
            std::copy(slot, slot + 12, texel(r, STAR_SLOT_TEXEL + 3 * k));
        }
    }

    if (albedos == nullptr)
    return table;

// Every non-star body can receive reflected light.
// Star bodies occupy slots [0, n_stars).
for (int r = n_stars; r < count; ++r) {
    std::vector<Rgb3> bounce(count, Rgb3{});
    Doubles brightness(count, 0.0);

    for (int j = n_stars; j < count; ++j) {
        if (j == r || !((*albedos)[j] > 0.0))
            continue;

        bounce[j] = reflected_irradiance(
            pos, radii, (*albedos)[j], j, r,
            star_luminosities, star_colours, count);

        // Rank sources by the luminance of their reflected irradiance.
        brightness[j] = luma(bounce[j]);
    }

    std::vector<int> sources =
        strongest(brightness, BOUNCES_PER_RECEIVER);

    for (size_t b = 0; b < sources.size(); ++b) {
        int source = sources[b];

        texel(r, BOUNCE_SLOT_TEXEL + 2 * static_cast<int>(b))[0] =
            static_cast<float>(source);

        float* irradiance =
            texel(r, BOUNCE_SLOT_TEXEL + 2 * static_cast<int>(b) + 1);

        for (int c = 0; c < 3; ++c)
            irradiance[c] = static_cast<float>(bounce[source][c]);
    }
}
    return table;
}

// ============================================================
// GRAVITY
// ============================================================

// ---------------------------------------------------------------------------
// 3PN two-body correction.
//
// Source: Blanchet & Iyer, Class. Quantum Grav. 20, 755 (2003), eqs. 3.9-3.10,
// arXiv:gr-qc/0209089 -- relative acceleration of a binary in the centre-of-mass
// frame, harmonic coordinates:
//
//     a = -(G m / r^2) [ (1 + A) n + B v ]
//
// Below, with c restored: u = rdot/c, w = v^2/c^2, g = G m /(r c^2), eta = m1 m2/m^2.
// A and B are expansions in u, w, g.  We return only the post-Newtonian part
// (the "1 +" Newtonian term is handled by acceleration()).
// ---------------------------------------------------------------------------

// Hadamard-regularisation constant of the 3PN equations. The dimensional-
// regularisation value is the accepted one.
constexpr double PN_LAMBDA = -1987.0 / 3080.0;

// The 3PN terms contain ln(r / r0'). r0' is a coordinate (gauge) constant with the
// dimension of a length; it has no physical meaning and drops out of every
// gauge-invariant result. Changing it only shifts the coordinates by a tiny amount.
constexpr double PN_GAUGE_LENGTH_AU = 1.0;

// Which post-Newtonian orders to include. All on = full 3PN with 2.5PN radiation reaction.
struct PnTerms {
    bool pn1 = true;
    bool pn2 = true;
    bool radiation_reaction = true;  // 2.5PN: dissipative, so energy is no longer conserved
    bool pn3 = true;
};

inline Vec3s three_pn_correction(const Vec3s& pos, const Vec3s& vel, const Doubles& masses,
                                 const Doubles& radii,
                                 const std::vector<int>& relativistic_bodies,
                                 const PnTerms& terms = PnTerms{}) {
    // Apply isolated two-body PN terms per pair; cross-coupled many-body PN terms are omitted.
    const size_t n = pos.size();
    if (vel.size() != n || masses.size() != n || radii.size() != n)
        throw std::invalid_argument("3PN gravity requires matching position, velocity, mass, and radius arrays");

    std::vector<unsigned char> included(n, 0);
    for (int body : relativistic_bodies) {
        if (body < 0 || static_cast<size_t>(body) >= n)
            throw std::out_of_range("3PN gravity body index out of range");
        if (included[static_cast<size_t>(body)])
            throw std::invalid_argument("3PN gravity body indices must be unique");
        included[static_cast<size_t>(body)] = 1;
    }

    Vec3s correction(n);
    const double c = C_AU_PER_YEAR;
    const double c2 = c * c;
    const double pi2 = PI * PI;
    for (size_t i = 0; i < relativistic_bodies.size(); ++i) {
        int a = relativistic_bodies[i];
        for (size_t j = i + 1; j < relativistic_bodies.size(); ++j) {
            int b = relativistic_bodies[j];
            Vec3 separation = pos[a] - pos[b];
            double distance = norm(separation);
            if (distance <= radii[a] + radii[b] || distance < 1e-12) continue;

            double mass_sum = masses[a] + masses[b];
            if (!(masses[a] > 0.0) || !(masses[b] > 0.0) || !(mass_sum > 0.0))
                throw std::invalid_argument("3PN gravity requires positive body masses");

            Vec3 n_hat = separation / distance;
            Vec3 relative_velocity = vel[a] - vel[b];
            const double u = dot(n_hat, relative_velocity) / c;                    // rdot / c
            const double w = dot(relative_velocity, relative_velocity) / c2;       // v^2 / c^2
            const double g = G * mass_sum / (distance * c2);                       // G m / (r c^2)
            const double eta = masses[a] * masses[b] / (mass_sum * mass_sum);
            const double eta2 = eta * eta;
            const double eta3 = eta2 * eta;
            const double L = std::log(distance / PN_GAUGE_LENGTH_AU);              // ln(r / r0')

            const double u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u, u6 = u4 * u2;
            const double w2 = w * w, w3 = w2 * w;
            const double g2 = g * g, g3 = g2 * g;

            double A = 0.0;  // post-Newtonian part of the radial coefficient
            double B = 0.0;  // coefficient of v/c (already includes the factor u or g where needed)

            if (terms.pn1) {
                A += -1.5 * eta * u2 + (1.0 + 3.0 * eta) * w - (4.0 + 2.0 * eta) * g;
                B += (-4.0 + 2.0 * eta) * u;
            }

            if (terms.pn2) {
                A += eta * u4 * (15.0 / 8.0 - 45.0 / 8.0 * eta)
                     + u2 * w * eta * (-4.5 + 6.0 * eta)
                     + w2 * eta * (3.0 - 4.0 * eta)
                     + g * (u2 * (-2.0 - 25.0 * eta - 2.0 * eta2) + w * eta * (-6.5 + 2.0 * eta))
                     + g2 * (9.0 + 87.0 / 4.0 * eta);
                B += u3 * eta * (4.5 + 3.0 * eta)
                     + u * w * eta * (-7.5 - 2.0 * eta)
                     + g * u * (2.0 + 41.0 / 2.0 * eta + 4.0 * eta2);
            }

            if (terms.radiation_reaction) {
                A += -1.6 * eta * g * u * (3.0 * w + 17.0 / 3.0 * g);
                B += 1.6 * eta * g * (w + 3.0 * g);
            }

            if (terms.pn3) {
                A += u6 * eta * (-35.0 / 16.0 + 175.0 / 16.0 * eta - 175.0 / 16.0 * eta2)
                     + u4 * w * eta * (15.0 / 2.0 - 135.0 / 4.0 * eta + 255.0 / 8.0 * eta2)
                     + u2 * w2 * eta * (-15.0 / 2.0 + 237.0 / 8.0 * eta - 45.0 / 2.0 * eta2)
                     + w3 * eta * (11.0 / 4.0 - 49.0 / 4.0 * eta + 13.0 * eta2)
                     + g * eta * (u4 * (79.0 - 69.0 / 2.0 * eta - 30.0 * eta2)
                                  + u2 * w * (-121.0 + 16.0 * eta + 20.0 * eta2)
                                  + w2 * (75.0 / 4.0 + 8.0 * eta - 10.0 * eta2))
                     + g2 * (u2 * (1.0 + eta * (32573.0 / 168.0 + 615.0 * pi2 / 64.0 - 110.0 * L)
                                   + 11.0 / 8.0 * eta2 - 7.0 * eta3)
                             + w * eta * (-26987.0 / 840.0 - 123.0 * pi2 / 64.0 + 22.0 * L + eta2))
                     + g3 * (-16.0 + eta * (-41911.0 / 420.0 + 44.0 / 3.0 * PN_LAMBDA + 41.0 * pi2 / 16.0)
                             - 71.0 / 2.0 * eta2);
                B += u5 * eta * (-45.0 / 8.0 + 15.0 * eta + 15.0 / 4.0 * eta2)
                     + u3 * w * eta * (12.0 - 111.0 / 4.0 * eta - 12.0 * eta2)
                     + u * w2 * eta * (-65.0 / 8.0 + 19.0 * eta + 6.0 * eta2)
                     + g * eta * (u3 * (329.0 / 6.0 + 59.0 / 2.0 * eta + 18.0 * eta2)
                                  + u * w * (-15.0 - 27.0 * eta - 10.0 * eta2))
                     + g2 * u * (-4.0 + eta * (-18169.0 / 840.0 - 123.0 * pi2 / 32.0 + 44.0 * L)
                                 + 25.0 * eta2 + 8.0 * eta3);
            }

            double pair_scale = -G * mass_sum / (distance * distance);
            Vec3 pair_correction = pair_scale * (A * n_hat + B * (relative_velocity / c));
            correction[a] += pair_correction * (masses[b] / mass_sum);
            correction[b] -= pair_correction * (masses[a] / mass_sum);
        }
    }
    return correction;
}

inline Vec3s acceleration(const Vec3s& pos, const Vec3s& vel, const Doubles& masses,
                          const Doubles& radii, const std::vector<int>& relativistic_bodies,
                          const std::vector<unsigned char>* active_bodies = nullptr) {
    // Newtonian gravity remains global; pairwise 3PN corrections are limited to the active system.
    const size_t n = pos.size();
    Vec3s out(n);
    if (vel.size() != n || masses.size() != n || radii.size() != n ||
        (active_bodies && active_bodies->size() != n))
        throw std::invalid_argument("gravity requires matching position, velocity, mass, and radius arrays");

    // Each iteration writes only out[i] and sums over j in a fixed order, so the
    // result is bit-identical to the serial loop regardless of thread count.
    #pragma omp parallel for schedule(static) if (n >= OMP_MIN_BODIES)
    for (size_t i = 0; i < n; ++i) {
        if (active_bodies && !(*active_bodies)[i]) continue;
        Vec3 sum;
        for (size_t j = 0; j < n; ++j) {
            if (i == j || masses[j] == 0.0 || (active_bodies && !(*active_bodies)[j])) continue;
            // delta points from body i toward body j.
            Vec3 delta = pos[j] - pos[i];
            double distance = norm(delta);
            bool valid = distance >= 1e-12;
            double safe_distance = std::max(distance, 1e-12);
            double source_radius = std::max({radii[i], radii[j], 1e-12});
            double point_mass_factor = G * masses[j] / (safe_distance * safe_distance * safe_distance);
            double inside_sphere_factor = G * masses[j] / (source_radius * source_radius * source_radius);
            double factor = distance >= source_radius ? point_mass_factor : inside_sphere_factor;
            if (!valid) factor = 0.0;
            sum += delta * factor;
        }
        out[i] = sum;
    }

    if (!relativistic_bodies.empty()) {
        Vec3s correction = three_pn_correction(pos, vel, masses, radii, relativistic_bodies);
        for (int body : relativistic_bodies) out[static_cast<size_t>(body)] += correction[static_cast<size_t>(body)];
    }
    return out;
}

inline Vec3s acceleration(const Vec3s& pos, const Doubles& masses, const Doubles& radii) {
    return acceleration(pos, Vec3s(pos.size()), masses, radii, {});
}

// ============================================================
// INTEGRATORS
// Each advances pos/vel in place by dt. a_start is the acceleration at the
// incoming state and accel(pos, vel) computes it; the return value is the
// acceleration at the outgoing positions, or nullopt when the method does not
// produce it.
// ============================================================

using AccelFn = std::function<Vec3s(const Vec3s&, const Vec3s&)>;
using StepFn = std::optional<Vec3s> (*)(Vec3s&, Vec3s&, double, const Vec3s&, const AccelFn&);

inline std::optional<Vec3s> step_euler(Vec3s& pos, Vec3s& vel, double dt, const Vec3s& a_start,
                                       const AccelFn&) {
    // Explicit Euler: 1st order, energy grows without bound.
    for (size_t i = 0; i < pos.size(); ++i) pos[i] += vel[i] * dt;
    for (size_t i = 0; i < vel.size(); ++i) vel[i] += a_start[i] * dt;
    return std::nullopt;
}

inline std::optional<Vec3s> step_symplectic_euler(Vec3s& pos, Vec3s& vel, double dt,
                                                  const Vec3s& a_start, const AccelFn&) {
    // Kick then drift: 1st order but symplectic, so energy error stays bounded.
    for (size_t i = 0; i < vel.size(); ++i) vel[i] += a_start[i] * dt;
    for (size_t i = 0; i < pos.size(); ++i) pos[i] += vel[i] * dt;
    return std::nullopt;
}

inline std::optional<Vec3s> step_verlet(Vec3s& pos, Vec3s& vel, double dt, const Vec3s& a_start,
                                        const AccelFn& accel) {
    // Velocity Verlet (kick-drift-kick), with a predicted endpoint velocity for velocity-dependent forces.
    for (size_t i = 0; i < vel.size(); ++i) vel[i] += a_start[i] * (0.5 * dt);
    for (size_t i = 0; i < pos.size(); ++i) pos[i] += vel[i] * dt;

    // 3PN and radiation-reaction terms depend on velocity. Iterate the implicit
    // endpoint kick so the acceleration and the velocity it produces agree.
    Vec3s endpoint_velocity = vel;
    Vec3s a_end = a_start;
    for (int iteration = 0; iteration < 8; ++iteration) {
        a_end = accel(pos, endpoint_velocity);
        Vec3s corrected = vel;
        for (size_t i = 0; i < corrected.size(); ++i)
            corrected[i] += a_end[i] * (0.5 * dt);
        double difference = 0.0;
        for (size_t i = 0; i < corrected.size(); ++i)
            difference = std::max(difference, norm(corrected[i] - endpoint_velocity[i]));
        endpoint_velocity = corrected;
        if (difference < 1e-12) break;
    }
    vel = endpoint_velocity;
    return a_end;
}

inline std::optional<Vec3s> step_rk4(Vec3s& pos, Vec3s& vel, double dt, const Vec3s& a_start,
                                     const AccelFn& accel) {
    // Classic Runge-Kutta: 4th order, but not symplectic -> slow secular energy drift.
    Vec3s x0 = pos, v0 = vel;
    Vec3s k1x = v0, k1v = a_start;
    Vec3s k2x = v0 + (0.5 * dt) * k1v;
    Vec3s k2v = accel(x0 + (0.5 * dt) * k1x, v0 + (0.5 * dt) * k1v);
    Vec3s k3x = v0 + (0.5 * dt) * k2v;
    Vec3s k3v = accel(x0 + (0.5 * dt) * k2x, v0 + (0.5 * dt) * k2v);
    Vec3s k4x = v0 + dt * k3v, k4v = accel(x0 + dt * k3x, v0 + dt * k3v);
    pos = x0 + (dt / 6.0) * (v0 + 2.0 * k2x + 2.0 * k3x + k4x);
    vel = v0 + (dt / 6.0) * (a_start + 2.0 * k2v + 2.0 * k3v + k4v);
    return std::nullopt;
}

inline const double YOSHIDA_W1 = 1.0 / (2.0 - std::pow(2.0, 1.0 / 3.0));
inline const double YOSHIDA_W0 = 1.0 - 2.0 * YOSHIDA_W1;

inline std::optional<Vec3s> step_yoshida4(Vec3s& pos, Vec3s& vel, double dt, const Vec3s& a_start,
                                          const AccelFn& accel) {
    // Yoshida (1990): three Verlet sub-steps (one backwards) give 4th order for position-only forces.
    Vec3s a = a_start;
    for (double weight : {YOSHIDA_W1, YOSHIDA_W0, YOSHIDA_W1}) {
        a = *step_verlet(pos, vel, weight * dt, a, accel);
    }
    return a;
}

inline const std::vector<std::pair<std::string, StepFn>>& integrators() {
    static const std::vector<std::pair<std::string, StepFn>> table = {
        {"Euler (1st order)", step_euler},
        {"Symplectic Euler (1st order)", step_symplectic_euler},
        {"Velocity Verlet (2nd order)", step_verlet},
        {"RK4 (4th order, non-symplectic)", step_rk4},
        {"Yoshida (4th order, symplectic)", step_yoshida4},
    };
    return table;
}

inline std::vector<std::string> integrator_names() {
    std::vector<std::string> names;
    for (const auto& entry : integrators()) names.push_back(entry.first);
    return names;
}

inline StepFn find_integrator(const std::string& name) {
    for (const auto& entry : integrators())
        if (entry.first == name) return entry.second;
    throw std::out_of_range("unknown integrator: " + name);
}

struct Trajectory {
    Doubles times;
    std::vector<Vec3s> positions, velocities;
};

using StopFn = std::function<bool(const Vec3s&, const Vec3s&)>;

inline Trajectory integrate(Vec3s pos, Vec3s vel, const Doubles& masses, const Doubles& radii,
                            double dt, long steps, const std::string& method,
                            long record_every = 1, const StopFn& stop = nullptr,
                            const std::vector<int>& relativistic_bodies = {}) {
    // Integrate copies of pos/vel for `steps` steps of dt.
    //
    // Returns (times, positions, velocities) sampled every `record_every` steps, the
    // start included. `stop(pos, vel)` is checked at each sample and ends the run early.
    if (!std::isfinite(dt) || dt <= 0.0)
        throw std::invalid_argument("trajectory timestep must be finite and positive");
    if (steps < 0)
        throw std::invalid_argument("trajectory step count must be non-negative");
    if (record_every <= 0)
        throw std::invalid_argument("trajectory record_every must be positive");
    if (pos.size() != vel.size() || pos.size() != masses.size() || pos.size() != radii.size())
        throw std::invalid_argument("trajectory requires matching position, velocity, mass, and radius arrays");

    StepFn step = find_integrator(method);
    AccelFn accel = [&](const Vec3s& p, const Vec3s& v) {
        return acceleration(p, v, masses, radii, relativistic_bodies);
    };

    Trajectory out;
    size_t samples = static_cast<size_t>(steps / record_every + 1);
    out.times.reserve(samples);
    out.positions.reserve(samples);
    out.velocities.reserve(samples);
    out.times.push_back(0.0);
    out.positions.push_back(pos);
    out.velocities.push_back(vel);

    Vec3s a = accel(pos, vel);
    for (long i = 1; i <= steps; ++i) {
        std::optional<Vec3s> a_end = step(pos, vel, dt, a, accel);
        a = a_end ? *a_end : accel(pos, vel);
        if (i % record_every == 0) {
            out.times.push_back(static_cast<double>(i) * dt);
            out.positions.push_back(pos);
            out.velocities.push_back(vel);
            if (stop && stop(pos, vel)) break;
        }
    }
    return out;
}

// ============================================================
// CONSERVATION AND COLLISIONS
// ============================================================

struct Conserved {
    double energy;
    Vec3 momentum;
    Vec3 angular_momentum;
};
// Potential energy of one pair, the exact integral of the force in acceleration():
//   d >= R: -G mi mj / d                      (point mass)
//   d <  R: -G mi mj (3R^2 - d^2) / (2R^3)    (uniform sphere, linear force)
inline double pair_potential(double mi, double mj, double distance, double pair_radius) {
    double d = std::max(distance, 1e-12);
    double R = std::max(pair_radius, 1e-12);
    if (d >= R) return -G * mi * mj / d;
    return -G * mi * mj * (3.0 * R * R - d * d) / (2.0 * R * R * R);
}

inline Conserved conserved_quantities(const Vec3s& pos, const Vec3s& vel, const Doubles& masses,
                                      const Doubles& radii) {
    // Return total energy (M_sun AU^2/yr^2), linear and angular momentum vectors.
    const size_t n = masses.size();
    if (pos.size() != n || vel.size() != n || radii.size() != n)
        throw std::invalid_argument("conserved quantities require matching body arrays");

    double kinetic = 0.0;
    for (size_t i = 0; i < n; ++i) kinetic += masses[i] * dot(vel[i], vel[i]);
    kinetic *= 0.5;

    double potential = 0.0;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            potential += pair_potential(masses[i], masses[j], norm(pos[i] - pos[j]),
                                        std::max(radii[i], radii[j]));

    Vec3 momentum, angular;
    for (size_t i = 0; i < n; ++i) {
        momentum += masses[i] * vel[i];
        angular += masses[i] * cross(pos[i], vel[i]);
    }
    return {kinetic + potential, momentum, angular};
}

struct CollisionEvent {
    int first, second;
    double time_fraction;
    double impact_parameter;
    double impact_angle;
    Vec3 relative_velocity;
};

enum class CollisionOutcome { Merge, HitAndRun, Fragmentation, Vaporization };
enum class CollisionMaterial { Rocky, Gas, Stellar };

inline double collision_disruption_scale(CollisionMaterial first, CollisionMaterial second) {
    // Approximate Q* multipliers: gaseous bodies are easier to strip; stars are strongly bound.
    if (first == CollisionMaterial::Stellar || second == CollisionMaterial::Stellar) return 8.0;
    if (first == CollisionMaterial::Gas && second == CollisionMaterial::Gas) return 0.45;
    if (first == CollisionMaterial::Gas || second == CollisionMaterial::Gas) return 0.72;
    return 1.0;
}

struct CollisionAssessment {
    CollisionOutcome outcome;
    double specific_energy;
    double disruption_energy;
    double energy_ratio;
    double largest_remnant_fraction;
    double vaporized_fraction;
    int debris_count;
};

// Uses a simple gravity-regime Q_R/Q* proxy; thresholds are approximate, not a calibrated hydrocode law.
inline CollisionAssessment assess_collision(double first_mass, double second_mass, double first_radius,
                                             double second_radius, double relative_speed,
                                             double impact_parameter, double disruption_scale = 1.0) {
    if (!(first_mass > 0.0) || !std::isfinite(first_mass) || !(second_mass > 0.0) ||
        !std::isfinite(second_mass) || !(first_radius > 0.0) || !std::isfinite(first_radius) ||
        !(second_radius > 0.0) || !std::isfinite(second_radius) || !(relative_speed >= 0.0) ||
        !std::isfinite(relative_speed) || !std::isfinite(impact_parameter) ||
        impact_parameter < 0.0 || impact_parameter > 1.0 || !(disruption_scale > 0.0) ||
        !std::isfinite(disruption_scale))
        throw std::invalid_argument("collision assessment requires finite positive masses and radii");

    const double total_mass = first_mass + second_mass;
    const double reduced_mass = first_mass * second_mass / total_mass;
    const double specific_energy = 0.5 * reduced_mass / total_mass * relative_speed * relative_speed;
    const double disruption_energy = disruption_scale * G * total_mass / (first_radius + second_radius);
    const double energy_ratio = specific_energy / disruption_energy;
    if (!std::isfinite(specific_energy) || !std::isfinite(disruption_energy) || !(disruption_energy > 0.0) ||
        !std::isfinite(energy_ratio))
        throw std::invalid_argument("collision energy is outside the supported numeric range");

    CollisionOutcome outcome = CollisionOutcome::Merge;
    if (energy_ratio >= 0.25 && impact_parameter >= 0.72 && energy_ratio < 3.0)
        outcome = CollisionOutcome::HitAndRun;
    else if (energy_ratio >= 0.25)
        outcome = energy_ratio >= 4.0 ? CollisionOutcome::Vaporization : CollisionOutcome::Fragmentation;

    const double largest_remnant_fraction =
        outcome == CollisionOutcome::Fragmentation || outcome == CollisionOutcome::Vaporization
            ? std::clamp(0.5 * std::pow(1.0 / energy_ratio, 0.5), 0.08, 0.95)
            : 1.0;
    const double vaporized_fraction =
        outcome == CollisionOutcome::Vaporization ? std::clamp((energy_ratio - 3.0) / 8.0, 0.0, 0.75) : 0.0;
    const int debris_count =
        outcome == CollisionOutcome::Fragmentation || outcome == CollisionOutcome::Vaporization
            ? 8 + static_cast<int>(std::floor(2.0 * std::sqrt(std::min(energy_ratio, 16.0))))
            : 0;
    return {outcome, specific_energy, disruption_energy, energy_ratio, largest_remnant_fraction,
            vaporized_fraction, debris_count};
}

struct PairVelocity {
    Vec3 first;
    Vec3 second;
};

inline PairVelocity hit_and_run_response(double first_mass, double second_mass, Vec3 first_velocity,
                                         Vec3 second_velocity, Vec3 contact_normal, double restitution) {
    if (!(first_mass > 0.0) || !(second_mass > 0.0) || !(restitution >= 0.0 && restitution <= 1.0))
        throw std::invalid_argument("hit-and-run response requires positive masses and restitution in [0, 1]");
    const double normal_length = norm(contact_normal);
    if (!(normal_length > 0.0) || !std::isfinite(normal_length))
        throw std::invalid_argument("hit-and-run response requires a finite contact normal");
    const Vec3 normal = contact_normal / normal_length;
    const double incoming_normal_speed = dot(first_velocity - second_velocity, normal);
    if (incoming_normal_speed >= 0.0) return {first_velocity, second_velocity};
    const double impulse = -(1.0 + restitution) * incoming_normal_speed /
                           (1.0 / first_mass + 1.0 / second_mass);
    return {first_velocity + normal * (impulse / first_mass),
            second_velocity - normal * (impulse / second_mass)};
}

struct FragmentKinematics {
    Vec3 remnant_offset;
    Vec3 remnant_velocity_offset;
    double velocity_scale;
    Vec3 orbital_angular_momentum;
};

inline FragmentKinematics conserve_fragment_kinematics(double remnant_mass, const Doubles& fragment_masses,
                                                        const Vec3s& offsets, const Vec3s& velocity_offsets,
                                                        double available_kinetic_energy) {
    if (!(remnant_mass > 0.0) || !(available_kinetic_energy >= 0.0) ||
        !std::isfinite(available_kinetic_energy) ||
        fragment_masses.empty() || fragment_masses.size() != offsets.size() ||
        fragment_masses.size() != velocity_offsets.size())
        throw std::invalid_argument("fragment kinematics requires matching nonempty fragments and positive mass");
    Vec3 weighted_offset, weighted_velocity;
    for (size_t i = 0; i < fragment_masses.size(); ++i) {
        if (!(fragment_masses[i] > 0.0))
            throw std::invalid_argument("fragment masses must be positive");
        weighted_offset += fragment_masses[i] * offsets[i];
        weighted_velocity += fragment_masses[i] * velocity_offsets[i];
    }

    const Vec3 remnant_offset = -weighted_offset / remnant_mass;
    const Vec3 remnant_velocity_offset = -weighted_velocity / remnant_mass;
    double kinetic_energy = 0.5 * remnant_mass * dot(remnant_velocity_offset, remnant_velocity_offset);
    for (size_t i = 0; i < fragment_masses.size(); ++i)
        kinetic_energy += 0.5 * fragment_masses[i] * dot(velocity_offsets[i], velocity_offsets[i]);
    const double velocity_scale =
        kinetic_energy > available_kinetic_energy && kinetic_energy > 0.0
            ? std::sqrt(available_kinetic_energy / kinetic_energy)
            : 1.0;

    Vec3 angular_momentum = remnant_mass * cross(remnant_offset, velocity_scale * remnant_velocity_offset);
    for (size_t i = 0; i < fragment_masses.size(); ++i)
        angular_momentum += fragment_masses[i] * cross(offsets[i], velocity_scale * velocity_offsets[i]);
    return {remnant_offset, remnant_velocity_offset, velocity_scale, angular_momentum};
}

inline std::optional<CollisionEvent> detect_collision_event(
    const Vec3s& pos, const Vec3s& previous_pos, const Vec3s& vel, const Vec3s& previous_vel,
    const Doubles& radii, const std::vector<unsigned char>* active_bodies = nullptr,
    const std::vector<unsigned char>* proxy_bodies = nullptr) {
    // Swept-sphere contact along each relative linear segment; return the earliest event.
    const size_t n = pos.size();
    if (previous_pos.size() != n || vel.size() != n || previous_vel.size() != n || radii.size() != n ||
        (active_bodies && active_bodies->size() != n) || (proxy_bodies && proxy_bodies->size() != n))
        throw std::invalid_argument("collision detection requires matching body arrays");
    Doubles step_lengths(n);
    for (size_t i = 0; i < n; ++i)
        if ((!active_bodies || (*active_bodies)[i]) && (!proxy_bodies || !(*proxy_bodies)[i]))
            step_lengths[i] = norm(pos[i] - previous_pos[i]);

    // Cheap rejection: the gap can shrink by at most both bodies' step lengths.
    double min_gap = std::numeric_limits<double>::infinity();
    #pragma omp parallel for schedule(static) reduction(min : min_gap) if (n >= OMP_MIN_BODIES)
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            if (i == j || (active_bodies && !(*active_bodies)[i]) ||
                (active_bodies && !(*active_bodies)[j]) || (proxy_bodies && (*proxy_bodies)[i]) ||
                (proxy_bodies && (*proxy_bodies)[j]))
                continue;
            double gap = norm(previous_pos[i] - previous_pos[j]) - step_lengths[i] -
                         step_lengths[j] - (radii[i] + radii[j]);
            min_gap = std::min(min_gap, gap);
        }
    if (min_gap > 1e-9) return std::nullopt;

    std::optional<CollisionEvent> earliest;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            if ((active_bodies && !(*active_bodies)[i]) || (active_bodies && !(*active_bodies)[j]) ||
                (proxy_bodies && (*proxy_bodies)[i]) || (proxy_bodies && (*proxy_bodies)[j]))
                continue;
            const double combined_radius = radii[i] + radii[j];
            if (!(combined_radius > 0.0)) continue;
            Vec3 offset = previous_pos[i] - previous_pos[j];
            Vec3 motion = (pos[i] - previous_pos[i]) - (pos[j] - previous_pos[j]);
            double motion_squared = dot(motion, motion);
            const double c = dot(offset, offset) - combined_radius * combined_radius;
            double contact_time = 0.0;
            if (c > 0.0) {
                if (motion_squared <= 1e-20) continue;
                const double b = 2.0 * dot(offset, motion);
                const double discriminant = b * b - 4.0 * motion_squared * c;
                if (discriminant < 0.0) continue;
                contact_time = (-b - std::sqrt(discriminant)) / (2.0 * motion_squared);
                if (contact_time < 0.0 || contact_time > 1.0) continue;
            }

            if (earliest && contact_time >= earliest->time_fraction) continue;
            double closest_time = motion_squared > 1e-20
                                      ? std::clamp(-dot(offset, motion) / motion_squared, 0.0, 1.0)
                                      : 0.0;
            double impact_parameter =
                std::clamp(norm(offset + closest_time * motion) / combined_radius, 0.0, 1.0);
            Vec3 relative_velocity =
                (previous_vel[i] + contact_time * (vel[i] - previous_vel[i])) -
                (previous_vel[j] + contact_time * (vel[j] - previous_vel[j]));
            earliest = CollisionEvent{static_cast<int>(i), static_cast<int>(j), contact_time,
                                      impact_parameter, std::asin(impact_parameter), relative_velocity};
        }
    return earliest;
}

inline std::optional<std::pair<int, int>> detect_collision(
    const Vec3s& pos, const Vec3s& previous_pos, const Doubles& radii,
    const std::vector<unsigned char>* active_bodies = nullptr,
    const std::vector<unsigned char>* proxy_bodies = nullptr) {
    Vec3s stationary_velocities(pos.size());
    auto event = detect_collision_event(pos, previous_pos, stationary_velocities, stationary_velocities, radii,
                                        active_bodies, proxy_bodies);
    if (!event) return std::nullopt;
    return std::make_pair(event->first, event->second);
}

// ============================================================
// CLASSIC THREE-BODY STARTS
// Values from the literature use G = 1; in G = 4 pi^2 units the same positions
// and masses need velocities scaled by 2 pi (and times divided by 2 pi).
// Each returns (positions, velocities, masses) of three stars.
// ============================================================

constexpr double SQRT_G = 2.0 * PI;
constexpr double FIGURE_EIGHT_PERIOD = 6.32591398 / SQRT_G;  // years

struct Stars {
    Vec3s pos, vel;
    Doubles masses;
};

inline Stars figure_eight_stars() {
    // Chenciner & Montgomery (2000); period 6.32591398 (G = 1) = 1.00680 yr here.
    Vec3 x1{0.97000436, -0.24308753, 0.0};
    Vec3 v3 = SQRT_G * Vec3{-0.93240737, -0.86473146, 0.0};
    return {{x1, -x1, Vec3{}}, {-v3 / 2.0, -v3 / 2.0, v3}, {1.0, 1.0, 1.0}};
}

inline Stars lagrange_triangle_stars(double side = 1.5) {
    // Equilateral rigid rotation, omega^2 = G M_total / side^3. Unstable for equal masses.
    Doubles masses_ = {1.0, 1.0, 1.0};
    double radius = side / std::sqrt(3.0);
    double omega = std::sqrt(G * 3.0 / (side * side * side));
    Stars s;
    s.masses = masses_;
    for (double deg : {90.0, 210.0, 330.0}) {
        double a = deg * PI / 180.0;
        s.pos.push_back(radius * Vec3{std::cos(a), std::sin(a), 0.0});
        s.vel.push_back(omega * radius * Vec3{-std::sin(a), std::cos(a), 0.0});
    }
    return s;
}

inline Stars hierarchical_triple_stars(double inner = 0.4, double outer = 5.0,
                                       double inclination_deg = 20.0) {
    // Tight 1.0 + 0.8 binary orbited by a 1.2 star; stable (outer/inner ratio 12.5).
    Doubles m = {1.0, 0.8, 1.2};
    double m_in = m[0] + m[1], m_tot = m[0] + m[1] + m[2];
    Vec3 x_hat{1.0, 0.0, 0.0}, y_hat{0.0, 1.0, 0.0};
    double tilt = inclination_deg * PI / 180.0;
    Vec3 outer_dir{0.0, std::cos(tilt), std::sin(tilt)};

    double v_in = std::sqrt(G * m_in / inner);
    double v_out = std::sqrt(G * m_tot / outer);
    Vec3 binary_pos = -(m[2] / m_tot) * outer * x_hat;
    Vec3 binary_vel = -(m[2] / m_tot) * v_out * outer_dir;

    Stars s;
    s.masses = m;
    s.pos = {binary_pos - (m[1] / m_in) * inner * x_hat, binary_pos + (m[0] / m_in) * inner * x_hat,
             (m_in / m_tot) * outer * x_hat};
    s.vel = {binary_vel - (m[1] / m_in) * v_in * y_hat, binary_vel + (m[0] / m_in) * v_in * y_hat,
             (m_in / m_tot) * v_out * outer_dir};
    return s;
}

inline Stars pythagorean_stars() {
    // Burrau (1913): masses 3:4:5 at rest on a 3-4-5 triangle (scaled to 0.6:0.8:1.0).
    // Very close encounters: a fixed timestep fails here (watch |dE/E0|).
    return {{{1.0, 3.0, 0.0}, {-2.0, -1.0, 0.0}, {1.0, -1.0, 0.0}},
            {Vec3{}, Vec3{}, Vec3{}},
            {0.6, 0.8, 1.0}};
}

}  // namespace physics