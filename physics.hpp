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

// ---------- small vector types (stand-ins for the numpy arrays) ----------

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
// GRAVITY
// ============================================================

inline Vec3s acceleration(const Vec3s& pos, const Doubles& masses, const Doubles& radii) {
    // Point-mass gravity, and a uniform sphere's linear force inside its radius.
    const size_t n = pos.size();
    Vec3s out(n);
    // Each iteration writes only out[i] and sums over j in a fixed order, so the
    // result is bit-identical to the serial loop regardless of thread count.
    #pragma omp parallel for schedule(static) if (n >= OMP_MIN_BODIES)
    for (size_t i = 0; i < n; ++i) {
        Vec3 sum;
        for (size_t j = 0; j < n; ++j) {
            // delta points from body i toward body j.
            Vec3 delta = pos[j] - pos[i];
            double distance = norm(delta);
            bool valid = distance >= 1e-12;
            double safe_distance = std::max(distance, 1e-12);
            double source_radius = std::max(radii[j], 1e-12);
            double point_mass_factor = G * masses[j] / (safe_distance * safe_distance * safe_distance);
            double inside_sphere_factor = G * masses[j] / (source_radius * source_radius * source_radius);
            double factor = distance >= source_radius ? point_mass_factor : inside_sphere_factor;
            if (!valid) factor = 0.0;
            sum += delta * factor;
        }
        out[i] = sum;
    }
    return out;
}

// ============================================================
// INTEGRATORS
// Each advances pos/vel in place by dt. a_start is the acceleration at the
// incoming positions and accel(pos) computes it; the return value is the
// acceleration at the outgoing positions, or nullopt when the method does not
// produce it.
// ============================================================

using AccelFn = std::function<Vec3s(const Vec3s&)>;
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
    // Velocity Verlet (kick-drift-kick): 2nd order, symplectic, time-reversible.
    for (size_t i = 0; i < vel.size(); ++i) vel[i] += a_start[i] * (0.5 * dt);
    for (size_t i = 0; i < pos.size(); ++i) pos[i] += vel[i] * dt;
    Vec3s a_end = accel(pos);
    for (size_t i = 0; i < vel.size(); ++i) vel[i] += a_end[i] * (0.5 * dt);
    return a_end;
}

inline std::optional<Vec3s> step_rk4(Vec3s& pos, Vec3s& vel, double dt, const Vec3s& a_start,
                                     const AccelFn& accel) {
    // Classic Runge-Kutta: 4th order, but not symplectic -> slow secular energy drift.
    Vec3s x0 = pos, v0 = vel;
    Vec3s k2x = v0 + (0.5 * dt) * a_start, k2v = accel(x0 + (0.5 * dt) * v0);
    Vec3s k3x = v0 + (0.5 * dt) * k2v, k3v = accel(x0 + (0.5 * dt) * k2x);
    Vec3s k4x = v0 + dt * k3v, k4v = accel(x0 + dt * k3x);
    pos = x0 + (dt / 6.0) * (v0 + 2.0 * k2x + 2.0 * k3x + k4x);
    vel = v0 + (dt / 6.0) * (a_start + 2.0 * k2v + 2.0 * k3v + k4v);
    return std::nullopt;
}

inline const double YOSHIDA_W1 = 1.0 / (2.0 - std::pow(2.0, 1.0 / 3.0));
inline const double YOSHIDA_W0 = 1.0 - 2.0 * YOSHIDA_W1;

inline std::optional<Vec3s> step_yoshida4(Vec3s& pos, Vec3s& vel, double dt, const Vec3s& a_start,
                                          const AccelFn& accel) {
    // Yoshida (1990): three Verlet sub-steps (one backwards) give 4th order, still symplectic.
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
                            long record_every = 1, const StopFn& stop = nullptr) {
    // Integrate copies of pos/vel for `steps` steps of dt.
    //
    // Returns (times, positions, velocities) sampled every `record_every` steps, the
    // start included. `stop(pos, vel)` is checked at each sample and ends the run early.
    StepFn step = find_integrator(method);
    AccelFn accel = [&](const Vec3s& p) { return acceleration(p, masses, radii); };

    Trajectory out;
    size_t samples = static_cast<size_t>(steps / record_every + 1);
    out.times.reserve(samples);
    out.positions.reserve(samples);
    out.velocities.reserve(samples);
    out.times.push_back(0.0);
    out.positions.push_back(pos);
    out.velocities.push_back(vel);

    Vec3s a = accel(pos);
    for (long i = 1; i <= steps; ++i) {
        std::optional<Vec3s> a_end = step(pos, vel, dt, a, accel);
        a = a_end ? *a_end : accel(pos);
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

inline Conserved conserved_quantities(const Vec3s& pos, const Vec3s& vel, const Doubles& masses) {
    // Return total energy (M_sun AU^2/yr^2), linear and angular momentum vectors.
    const size_t n = masses.size();
    double kinetic = 0.0;
    for (size_t i = 0; i < n; ++i) kinetic += masses[i] * dot(vel[i], vel[i]);
    kinetic *= 0.5;

    double potential = 0.0;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            potential += masses[i] * masses[j] / std::max(norm(pos[i] - pos[j]), 1e-12);
    potential *= -G;

    Vec3 momentum, angular;
    for (size_t i = 0; i < n; ++i) {
        momentum += masses[i] * vel[i];
        angular += masses[i] * cross(pos[i], vel[i]);
    }
    return {kinetic + potential, momentum, angular};
}

inline std::optional<std::pair<int, int>> detect_collision(const Vec3s& pos, const Vec3s& previous_pos,
                                                           const Doubles& radii) {
    // First pair (i, j) whose spheres touch while moving linearly from previous_pos to pos.
    const size_t n = pos.size();
    Doubles step_lengths(n);
    for (size_t i = 0; i < n; ++i) step_lengths[i] = norm(pos[i] - previous_pos[i]);

    // Cheap rejection: the gap can shrink by at most both bodies' step lengths.
    double min_gap = std::numeric_limits<double>::infinity();
    #pragma omp parallel for schedule(static) reduction(min : min_gap) if (n >= OMP_MIN_BODIES)
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            double gap = norm(previous_pos[i] - previous_pos[j]) - step_lengths[i] -
                         step_lengths[j] - (radii[i] + radii[j]);
            min_gap = std::min(min_gap, gap);
        }
    if (min_gap > 1e-9) return std::nullopt;

    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            Vec3 offset = previous_pos[i] - previous_pos[j];
            Vec3 motion = (pos[i] - previous_pos[i]) - (pos[j] - previous_pos[j]);
            double motion_squared = dot(motion, motion);
            double closest_time = 0.0;
            if (motion_squared > 1e-20)
                closest_time = std::clamp(-dot(offset, motion) / motion_squared, 0.0, 1.0);
            double distance = norm(offset + closest_time * motion);
            if (distance <= radii[i] + radii[j])
                return std::make_pair(static_cast<int>(i), static_cast<int>(j));
        }
    return std::nullopt;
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
