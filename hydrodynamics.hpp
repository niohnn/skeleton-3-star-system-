// Bounded, ideal-gas SPH helpers in AU, solar masses, and years.
#pragma once

#include "physics.hpp"

namespace physics {

struct SphResult {
    Vec3s acceleration;
    Doubles specific_energy_rate;
    Doubles density;
    Doubles pressure;
};

inline double wendland_c2_kernel(double distance, double smoothing_length) {
    if (!(smoothing_length > 0.0) || !std::isfinite(smoothing_length) ||
        !(distance >= 0.0) || !std::isfinite(distance))
        throw std::invalid_argument("SPH kernel requires finite nonnegative distance and positive smoothing length");
    const double q = distance / smoothing_length;
    if (q >= 2.0) return 0.0;
    const double alpha = 21.0 / (16.0 * PI * smoothing_length * smoothing_length * smoothing_length);
    const double taper = 1.0 - 0.5 * q;
    return alpha * taper * taper * taper * taper * (1.0 + 2.0 * q);
}

inline Vec3 wendland_c2_gradient(Vec3 separation, double smoothing_length) {
    const double distance = norm(separation);
    if (!(smoothing_length > 0.0) || !std::isfinite(smoothing_length) ||
        !std::isfinite(distance))
        throw std::invalid_argument("SPH gradient requires a finite separation and positive smoothing length");
    const double q = distance / smoothing_length;
    if (distance <= 1e-14 || q >= 2.0) return {};
    const double alpha = 21.0 / (16.0 * PI * smoothing_length * smoothing_length * smoothing_length);
    const double taper = 1.0 - 0.5 * q;
    const double derivative = -5.0 * q * taper * taper * taper * alpha / smoothing_length;
    return separation * (derivative / distance);
}

inline SphResult evaluate_sph(const Vec3s& positions, const Vec3s& velocities, const Doubles& masses,
                              const Doubles& specific_internal_energy, const Doubles& smoothing_lengths,
                              const std::vector<unsigned char>& fluid, double gamma = 5.0 / 3.0,
                              double viscosity_alpha = 1.0, const Doubles& vapor_fraction = {}) {
    // This one-velocity mixture model scales gas pressure and viscosity by vapor mass fraction.
    const size_t count = positions.size();
    if (velocities.size() != count || masses.size() != count || specific_internal_energy.size() != count ||
        smoothing_lengths.size() != count || fluid.size() != count ||
        (!vapor_fraction.empty() && vapor_fraction.size() != count))
        throw std::invalid_argument("SPH requires matching particle arrays");
    if (!(gamma > 1.0) || !std::isfinite(gamma) || !(viscosity_alpha >= 0.0) ||
        !std::isfinite(viscosity_alpha))
        throw std::invalid_argument("SPH requires gamma > 1 and nonnegative finite viscosity");

    SphResult result{Vec3s(count), Doubles(count, 0.0), Doubles(count, 0.0), Doubles(count, 0.0)};
    std::vector<size_t> particles;
    for (size_t i = 0; i < count; ++i) {
        if (!fluid[i]) continue;
        const double vapor = vapor_fraction.empty() ? 1.0 : vapor_fraction[i];
        if (!(masses[i] > 0.0) || !std::isfinite(masses[i]) ||
            !(specific_internal_energy[i] >= 0.0) || !std::isfinite(specific_internal_energy[i]) ||
            !(smoothing_lengths[i] > 0.0) || !std::isfinite(smoothing_lengths[i]) ||
            !(vapor > 0.0 && vapor <= 1.0) || !std::isfinite(vapor) ||
            !std::isfinite(positions[i].x) || !std::isfinite(positions[i].y) || !std::isfinite(positions[i].z) ||
            !std::isfinite(velocities[i].x) || !std::isfinite(velocities[i].y) || !std::isfinite(velocities[i].z))
            throw std::invalid_argument("Active SPH particles require finite state, positive mass, and smoothing length");
        particles.push_back(i);
    }

    for (size_t i : particles) {
        for (size_t j : particles) {
            result.density[i] += masses[j] *
                                 wendland_c2_kernel(norm(positions[i] - positions[j]), smoothing_lengths[i]);
        }
        if (!(result.density[i] > 0.0) || !std::isfinite(result.density[i]))
            throw std::runtime_error("SPH density estimate is invalid");
        const double vapor = vapor_fraction.empty() ? 1.0 : vapor_fraction[i];
        result.pressure[i] = vapor * (gamma - 1.0) * result.density[i] * specific_internal_energy[i];
    }

    for (size_t i_index = 0; i_index < particles.size(); ++i_index) {
        const size_t i = particles[i_index];
        for (size_t j_index = i_index + 1; j_index < particles.size(); ++j_index) {
            const size_t j = particles[j_index];
            const double vapor_i = vapor_fraction.empty() ? 1.0 : vapor_fraction[i];
            const double vapor_j = vapor_fraction.empty() ? 1.0 : vapor_fraction[j];
            const double h = 0.5 * (smoothing_lengths[i] + smoothing_lengths[j]);
            const Vec3 separation = positions[i] - positions[j];
            const Vec3 gradient = wendland_c2_gradient(separation, h);
            if (norm(gradient) == 0.0) continue;

            const Vec3 relative_velocity = velocities[i] - velocities[j];
            const double relative_radial_velocity = dot(relative_velocity, separation);
            double artificial_viscosity = 0.0;
            if (relative_radial_velocity < 0.0 && viscosity_alpha > 0.0) {
                const double mu = h * relative_radial_velocity /
                                  (dot(separation, separation) + 0.01 * h * h);
                const double sound_i =
                    std::sqrt(std::max(0.0, gamma * result.pressure[i] / result.density[i]));
                const double sound_j =
                    std::sqrt(std::max(0.0, gamma * result.pressure[j] / result.density[j]));
                const double mean_density = 0.5 * (result.density[i] + result.density[j]);
                artificial_viscosity =
                    (-viscosity_alpha * 0.5 * (sound_i + sound_j) * mu +
                     2.0 * viscosity_alpha * mu * mu) /
                    mean_density * std::sqrt(vapor_i * vapor_j);
            }

            const double pressure_term =
                result.pressure[i] / (result.density[i] * result.density[i]) +
                result.pressure[j] / (result.density[j] * result.density[j]) + artificial_viscosity;
            result.acceleration[i] -= masses[j] * pressure_term * gradient;
            result.acceleration[j] += masses[i] * pressure_term * gradient;
            const double work = 0.5 * pressure_term * dot(relative_velocity, gradient);
            result.specific_energy_rate[i] += masses[j] * work;
            result.specific_energy_rate[j] += masses[i] * work;
        }
    }
    return result;
}

}  // namespace physics
