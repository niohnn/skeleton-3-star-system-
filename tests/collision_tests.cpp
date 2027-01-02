#include "physics.hpp"

#include <cmath>
#include <iostream>

using namespace physics;

int main() {
    const Vec3s previous_positions = {
        {-4.0, 0.0, 0.0}, {4.0, 0.0, 0.0},
        {-1.5, 10.0, 0.0}, {1.5, 10.0, 0.0},
    };
    const Vec3s positions = {
        {1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0},
        {1.5, 10.0, 0.0}, {-1.5, 10.0, 0.0},
    };
    const Vec3s velocities = {
        {5.0, 0.0, 0.0}, {-5.0, 0.0, 0.0},
        {3.0, 0.0, 0.0}, {-3.0, 0.0, 0.0},
    };
    const Doubles radii = {0.25, 0.25, 0.25, 0.25};

    const auto event = detect_collision_event(positions, previous_positions, velocities, velocities, radii);
    if (!event || event->first != 2 || event->second != 3 ||
        std::fabs(event->time_fraction - (2.5 / 6.0)) > 1e-12 ||
        event->impact_parameter != 0.0 || event->impact_angle != 0.0) {
        std::cerr << "Expected earliest swept contact for bodies 2 and 3.\n";
        return 1;
    }

    const Vec3 encounter_center{1.0, -2.0, 0.5};
    const Vec3 encounter_velocity{0.25, 0.5, -0.75};
    const auto approach = preimpact_collision_approach(
        encounter_center, encounter_velocity, 2.0, 3.0, 0.1, 0.2, {0.0, 3.0, 4.0});
    const double approach_distance = norm(approach.second_position - approach.first_position);
    const double contact_radius = 0.3;
    const Vec3 pair_center =
        (2.0 * approach.first_position + 3.0 * approach.second_position) / 5.0;
    const Vec3 pair_velocity =
        (2.0 * approach.first_velocity + 3.0 * approach.second_velocity) / 5.0;
    const Vec3 approach_axis = (approach.second_position - approach.first_position) / approach_distance;
    const double closing_speed = -dot(approach.second_velocity - approach.first_velocity, approach_axis);
    const double expected_start_speed = std::sqrt(
        2.0 * G * 5.0 / contact_radius *
        (1.2 * 1.2 - (1.0 - 1.0 / 2.2)));
    if (std::fabs(approach_distance / contact_radius - 2.2) > 1e-12 ||
        norm(pair_center - encounter_center) > 1e-12 ||
        norm(pair_velocity - encounter_velocity) > 1e-12 ||
        !(closing_speed > 0.0) || std::fabs(closing_speed - expected_start_speed) > 1e-12) {
        std::cerr << "Pre-impact setup should be inbound and preserve the pair's centre of mass and momentum.\n";
        return 1;
    }

    const auto grazing = assess_collision(1.0, 1.0, 1.0, 1.0, 2.0 * std::sqrt(G), 0.9);
    if (grazing.outcome != CollisionOutcome::HitAndRun) {
        std::cerr << "Expected a grazing collision to classify as hit-and-run.\n";
        return 1;
    }

    const auto stochastic_fragment = assess_collision(1.0, 1.0, 1.0, 1.0, std::sqrt(2.0 * G), 0.0, 0.9);
    const auto stochastic_merge = assess_collision(1.0, 1.0, 1.0, 1.0, std::sqrt(2.0 * G), 0.0, 1.1);
    if (stochastic_fragment.outcome != CollisionOutcome::Fragmentation ||
        stochastic_merge.outcome != CollisionOutcome::Merge) {
        std::cerr << "Disruption-threshold variation should allow stochastic outcomes near the boundary.\n";
        return 1;
    }

    const double material_test_speed = std::sqrt(1.2 * G);
    const auto rocky_impact =
        assess_collision(1.0, 1.0, 1.0, 1.0, material_test_speed, 0.0,
                         collision_disruption_scale(CollisionMaterial::Rocky, CollisionMaterial::Rocky));
    const auto gas_impact =
        assess_collision(1.0, 1.0, 1.0, 1.0, material_test_speed, 0.0,
                         collision_disruption_scale(CollisionMaterial::Gas, CollisionMaterial::Gas));
    const auto stellar_impact =
        assess_collision(1.0, 1.0, 1.0, 1.0, material_test_speed, 0.0,
                         collision_disruption_scale(CollisionMaterial::Stellar, CollisionMaterial::Rocky));
    if (rocky_impact.outcome != CollisionOutcome::Merge ||
        gas_impact.outcome != CollisionOutcome::Fragmentation ||
        stellar_impact.outcome != CollisionOutcome::Merge) {
        std::cerr << "Collision disruption thresholds should vary for rocky, gaseous, and stellar material.\n";
        return 1;
    }

    const auto disruptive = assess_collision(1.0, 1.0, 1.0, 1.0, 2.0 * std::sqrt(G), 0.0);
    if (disruptive.outcome != CollisionOutcome::Fragmentation || disruptive.debris_count < 8 ||
        disruptive.debris_count > 16 || !(disruptive.largest_remnant_fraction > 0.0 &&
                                         disruptive.largest_remnant_fraction < 1.0)) {
        std::cerr << "Expected a head-on disruptive collision to fragment.\n";
        return 1;
    }

    const auto vaporizing = assess_collision(1.0, 1.0, 1.0, 1.0, std::sqrt(32.0 * G), 0.0);
    if (vaporizing.outcome != CollisionOutcome::Vaporization || vaporizing.vaporized_fraction <= 0.0) {
        std::cerr << "Expected a high-energy collision to vaporize some ejecta.\n";
        return 1;
    }

    const Vec3 first_velocity{-1.0, 2.0, 0.0};
    const Vec3 second_velocity{1.0, -3.0, 0.0};
    const PairVelocity response =
        hit_and_run_response(2.0, 3.0, first_velocity, second_velocity, {5.0, 0.0, 0.0}, 0.5);
    const Vec3 momentum_before = 2.0 * first_velocity + 3.0 * second_velocity;
    const Vec3 momentum_after = 2.0 * response.first + 3.0 * response.second;
    if (norm(momentum_after - momentum_before) > 1e-12 ||
        dot(response.first - response.second, Vec3{1.0, 0.0, 0.0}) <= 0.0) {
        std::cerr << "Hit-and-run response should conserve momentum and reverse the approaching normal speed.\n";
        return 1;
    }

    const Doubles fragment_masses = {1.0, 2.0};
    const Vec3s offsets = {{2.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    const Vec3s ejecta_velocities = {{0.0, 2.0, 0.0}, {-1.0, 0.0, 1.0}};
    const FragmentKinematics fragments =
        conserve_fragment_kinematics(2.0, fragment_masses, offsets, ejecta_velocities, 0.5);
    const Vec3 center_of_mass_offset =
        2.0 * fragments.remnant_offset + fragment_masses[0] * offsets[0] + fragment_masses[1] * offsets[1];
    const Vec3 center_of_mass_velocity =
        fragments.velocity_scale *
        (2.0 * fragments.remnant_velocity_offset +
         fragment_masses[0] * ejecta_velocities[0] + fragment_masses[1] * ejecta_velocities[1]);
    const double fragment_kinetic =
        0.5 * 2.0 * dot(fragments.velocity_scale * fragments.remnant_velocity_offset,
                       fragments.velocity_scale * fragments.remnant_velocity_offset) +
        0.5 * fragment_masses[0] *
            dot(fragments.velocity_scale * ejecta_velocities[0], fragments.velocity_scale * ejecta_velocities[0]) +
        0.5 * fragment_masses[1] *
            dot(fragments.velocity_scale * ejecta_velocities[1], fragments.velocity_scale * ejecta_velocities[1]);
    const Vec3 expected_fragment_angular_momentum =
        2.0 * cross(fragments.remnant_offset, fragments.velocity_scale * fragments.remnant_velocity_offset) +
        fragment_masses[0] * cross(offsets[0], fragments.velocity_scale * ejecta_velocities[0]) +
        fragment_masses[1] * cross(offsets[1], fragments.velocity_scale * ejecta_velocities[1]);
    if (norm(center_of_mass_offset) > 1e-12 || norm(center_of_mass_velocity) > 1e-12 ||
        fragments.velocity_scale > 1.0 || fragment_kinetic > 0.5 + 1e-12 ||
        norm(fragments.orbital_angular_momentum - expected_fragment_angular_momentum) > 1e-12) {
        std::cerr << "Fragment kinematics should preserve mass moments and angular momentum within its energy budget.\n";
        return 1;
    }

    return 0;
}
