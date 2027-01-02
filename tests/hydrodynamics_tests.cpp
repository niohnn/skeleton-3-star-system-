#include "hydrodynamics.hpp"

#include <cmath>
#include <iostream>

using namespace physics;

int main() {
    if (!(wendland_c2_kernel(0.0, 1.0) > wendland_c2_kernel(1.0, 1.0)) ||
        wendland_c2_kernel(2.0, 1.0) != 0.0) {
        std::cerr << "Wendland C2 kernel should be finite, peaked, and compactly supported.\n";
        return 1;
    }

    const Vec3s positions = {{-0.5, 0.0, 0.0}, {0.5, 0.0, 0.0}};
    const Doubles masses = {1.0, 1.0};
    const Doubles internal_energy = {1.0, 1.0};
    const Doubles smoothing_lengths = {1.0, 1.0};
    const std::vector<unsigned char> fluid = {1, 1};
    const Vec3s stationary_velocities(2);
    const SphResult pressure =
        evaluate_sph(positions, stationary_velocities, masses, internal_energy, smoothing_lengths, fluid);
    if (!(pressure.density[0] > 0.0) || !(pressure.pressure[0] > 0.0) ||
        !(pressure.acceleration[0].x < 0.0) || !(pressure.acceleration[1].x > 0.0) ||
        norm(pressure.acceleration[0] + pressure.acceleration[1]) > 1e-12) {
        std::cerr << "SPH pressure should push particles apart while conserving pair momentum.\n";
        return 1;
    }

    const Doubles half_vapor = {0.5, 0.5};
    const SphResult mixed_phase =
        evaluate_sph(positions, stationary_velocities, masses, internal_energy, smoothing_lengths,
                     fluid, 5.0 / 3.0, 0.0, half_vapor);
    if (std::fabs(mixed_phase.pressure[0] - 0.5 * pressure.pressure[0]) > 1e-12 ||
        std::fabs(mixed_phase.acceleration[0].x - 0.5 * pressure.acceleration[0].x) > 1e-12) {
        std::cerr << "Partial vapor fractions should smoothly scale mixture pressure and acceleration.\n";
        return 1;
    }

    const Vec3s approaching_velocities = {{0.1, 0.0, 0.0}, {-0.1, 0.0, 0.0}};
    const SphResult work =
        evaluate_sph(positions, approaching_velocities, masses, internal_energy, smoothing_lengths, fluid, 5.0 / 3.0,
                     0.0);
    double total_energy_rate = 0.0;
    for (size_t i = 0; i < masses.size(); ++i)
        total_energy_rate += masses[i] *
                             (dot(approaching_velocities[i], work.acceleration[i]) +
                              work.specific_energy_rate[i]);
    if (std::fabs(total_energy_rate) > 1e-12) {
        std::cerr << "Pressure work should exchange kinetic and internal energy conservatively.\n";
        return 1;
    }

    const Doubles unequal_vapor = {0.25, 0.8};
    const SphResult unequal_mixture =
        evaluate_sph(positions, approaching_velocities, masses, internal_energy, smoothing_lengths,
                     fluid, 5.0 / 3.0, 1.0, unequal_vapor);
    double unequal_energy_rate = 0.0;
    for (size_t i = 0; i < masses.size(); ++i)
        unequal_energy_rate += masses[i] *
                               (dot(approaching_velocities[i], unequal_mixture.acceleration[i]) +
                                unequal_mixture.specific_energy_rate[i]);
    if (std::fabs(unequal_energy_rate) > 1e-12) {
        std::cerr << "Unequal vapor fractions should preserve pair kinetic-plus-internal energy.\n";
        return 1;
    }

    const SphResult viscous =
        evaluate_sph(positions, approaching_velocities, masses, internal_energy, smoothing_lengths, fluid);
    if (!(viscous.specific_energy_rate[0] > 0.0) || !(viscous.specific_energy_rate[1] > 0.0)) {
        std::cerr << "Artificial viscosity should convert convergent motion into internal energy.\n";
        return 1;
    }

    return 0;
}
