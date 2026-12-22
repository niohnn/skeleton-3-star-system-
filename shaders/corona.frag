#version 330
// The outer atmosphere of a star, seen beside its disk: the chromosphere and prominences
// glowing in H-alpha right at the limb, and the white K-corona (photospheric light scattered
// by free electrons) with Baumbach's radial profile, combed into streamers. Both are far
// fainter than the disk; they show when a planet covers it.
// MAX_STAR_LIGHTS, CORONA_EXTENT, CORONA_GAIN and CHROMOSPHERE_BRIGHTNESS are defined by
// load_shader(); body_noise is included.

in vec2 plane;
in vec3 world_direction;
flat in int star;
flat in float seed;
flat in float radius;

uniform vec4 star_lights[MAX_STAR_LIGHTS];
uniform vec4 star_light_colors[MAX_STAR_LIGHTS];
uniform int star_enabled[MAX_STAR_LIGHTS];
uniform float time;

out vec4 frag_color;

const float PI = 3.14159265;
const vec3 H_ALPHA = vec3(1.0, 0.16, 0.32);  // 656 nm with a little H-beta, linear

void main() {
    if (star_enabled[star] == 0) discard;
    float r = length(plane);
    if (r < 1.0 || r > CORONA_EXTENT) discard;
    vec3 direction = normalize(world_direction);

    float surface = star_lights[star].w / (PI * radius * radius);

    // Baumbach (1937): K-corona brightness over the mean disk brightness.
    float k_corona = 1e-8 * (0.0532 * pow(r, -2.5) + 1.425 * pow(r, -7.0) + 2.565 * pow(r, -17.0));
    float comb = fbm3(direction * 3.0 + vec3(seed) + vec3(0.0, 0.0, r * 0.35));
    float streamers = 0.35 + 1.6 * pow(clamp(comb, 0.0, 1.0), 2.0);
    float fade = 1.0 - smoothstep(0.75 * CORONA_EXTENT, CORONA_EXTENT, r);
    vec3 corona = star_light_colors[star].rgb * k_corona * streamers * fade;

    // Chromosphere: a thin rim; prominences: loops of it lifted off the limb.
    float rim = exp(-(r - 1.0) / 0.006);
    float loops = smoothstep(0.62, 0.8, value_noise3(direction * 9.0 + vec3(seed, time * 0.02, 0.0)));
    float lift = exp(-(r - 1.0) / (0.012 + 0.05 * loops)) * loops;
    vec3 chromosphere = H_ALPHA * CHROMOSPHERE_BRIGHTNESS * (rim + 0.6 * lift);

    frag_color = vec4((corona * CORONA_GAIN + chromosphere) * surface, 0.0);
}
