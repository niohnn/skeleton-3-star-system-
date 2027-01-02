#include "physics.hpp"

#include <cmath>
#include <iostream>

using namespace physics;

static const float* table_texel(const std::vector<float>& table, int body, int texel) {
    return table.data() + (static_cast<size_t>(body) * LIGHT_TABLE_WIDTH + texel) * 4;
}

int main() {
    const Doubles star_luminosities = {1.0};
    const std::vector<Rgb3> star_colours = {{1.0, 1.0, 1.0}};

    const Vec3s eclipse_positions = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}};
    const Doubles eclipse_radii = {0.01, 0.15, 0.02};
    if (body_visibility(eclipse_positions, eclipse_radii, 0, 2, 3) > 1e-8) {
        std::cerr << "A planet between a star and its moon should eclipse the star.\n";
        return 1;
    }

    const Doubles eclipse_albedos = {0.0, 0.4, 0.5};
    const auto eclipse_table =
        build_light_table(eclipse_positions, eclipse_radii, star_luminosities, 3,
                          &eclipse_albedos, star_colours);
    const float* moon_star_slot = table_texel(eclipse_table, 2, STAR_SLOT_TEXEL);
    if (moon_star_slot[0] != 0.0f || moon_star_slot[1] < 1.0f ||
        moon_star_slot[2] != 1.0f) {
        std::cerr << "The moon's light-table entry should retain the planetary eclipse caster.\n";
        return 1;
    }

    const Vec3s reflection_positions = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.9, 0.2, 0.0}};
    const Doubles reflection_radii = {0.01, 0.1, 0.02};
    const Doubles reflection_albedos = {0.0, 0.4, 0.5};
    const auto reflection_table =
        build_light_table(reflection_positions, reflection_radii, star_luminosities, 3,
                          &reflection_albedos, star_colours);
    const float* moon_bounce = table_texel(reflection_table, 2, BOUNCE_SLOT_TEXEL);
    const float* reflected_irradiance = table_texel(reflection_table, 2, BOUNCE_SLOT_TEXEL + 1);
    if (moon_bounce[0] != 1.0f ||
        !(reflected_irradiance[0] > 0.0f || reflected_irradiance[1] > 0.0f ||
          reflected_irradiance[2] > 0.0f)) {
        std::cerr << "A nearby illuminated planet should contribute planetshine to its moon.\n";
        return 1;
    }

    return 0;
}
