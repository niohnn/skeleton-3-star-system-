#version 330
// MAX_STAR_LIGHTS is defined by load_shader(); body_noise is included.
#ifndef STAR_TYPE
#define STAR_TYPE 0
#endif

in vec3 world_position;
in vec3 world_normal;
in vec3 surface_coordinates;
flat in float body_seed;
flat in vec3 body_rotation_axis;
flat in float star_radius;
flat in float impact_strength;
flat in float impact_heat;
flat in int body_index;

uniform vec4 star_lights[MAX_STAR_LIGHTS];         // centre xyz, luminosity (L_sun)
uniform vec4 star_light_colors[MAX_STAR_LIGHTS];   // unit luminance colour
uniform int star_types[MAX_STAR_LIGHTS];
uniform int star_enabled[MAX_STAR_LIGHTS];
uniform vec3 camera_position;
uniform float time;

out vec4 frag_color;

const float PI = 3.14159265;
const vec3 LIMB_DARKENING = vec3(0.5, 0.62, 0.78);  // linear law per channel, I = 1 - u (1 - mu)
const float GRANULE_SCALE = 48.0;
const float GRANULE_TURNOVER = 0.08;   // granule generations per second
const float DIFFERENTIAL_ROTATION = 0.03;  // radians per second the poles lag the equator

// Distances to the nearest and second-nearest feature point of a jittered grid (Worley),
// and a random value per nearest cell.
vec3 worley3(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    vec2 nearest = vec2(8.0);
    float id = 0.0;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            for (int z = -1; z <= 1; z++) {
                vec3 o = vec3(x, y, z);
                vec3 jitter = vec3(hash3(cell + o), hash3(cell + o + 17.3), hash3(cell + o + 41.7));
                float d = length(o + jitter - f);
                if (d < nearest.x) {
                    nearest = vec2(d, nearest.x);
                    id = hash3(cell + o + 91.1);
                } else if (d < nearest.y) {
                    nearest.y = d;
                }
            }
        }
    }
    return vec3(nearest, id);
}

// Convection cells: hot rising granules, each a little different, with cool sinking lanes.
float granules(vec3 p) {
    vec3 d = worley3(p);
    float lane = 1.0 - smoothstep(0.02, 0.3, d.y - d.x);
    float cell = (0.94 + 0.12 * d.z) * (1.06 - 0.12 * d.x * d.x);
    return mix(cell, 0.82, lane);
}

// Granules live for minutes: blend two generations so the surface slowly boils.
float granulation(vec3 s) {
    float phase = time * GRANULE_TURNOVER;
    float generation = floor(phase);
    vec3 a = vec3(13.1, 7.7, 3.3) * generation;
    vec3 b = a + vec3(13.1, 7.7, 3.3);
    vec3 p = s * GRANULE_SCALE + 0.35 * vec3(value_noise3(s * 9.0), value_noise3(s * 9.0 + 5.2),
                                             value_noise3(s * 9.0 + 9.7));
    float fine = mix(granules(p + a), granules(p + b),
                     smoothstep(0.0, 1.0, fract(phase)));
    float cells_per_pixel = length(fwidth(s)) * GRANULE_SCALE;
    fine = mix(fine, 0.95, smoothstep(0.2, 0.6, cells_per_pixel));
    float coarse = 0.9 + 0.2 * fbm3(s * 5.0 + vec3(body_seed));  // supergranulation
    return fine * coarse;
}

// Star surface: luminosity spread over the shown disk, with granulation, sunspots in two
// activity belts, faculae near the limb and limb darkening that is stronger in blue light.
vec3 star_radiance(vec3 s, vec3 axis, float mu) {
    float lat = dot(s, axis);
    s = rotate_around_axis(s, axis, -DIFFERENTIAL_ROTATION * time * lat * lat);

    float activity = 0.66 + 0.12 * fract(body_seed * 3.17);
    float belt = smoothstep(0.1, 0.2, abs(lat)) * (1.0 - smoothstep(0.42, 0.58, abs(lat)));
    float field = value_noise3(s * 5.0 + vec3(body_seed)) * 0.65
                + value_noise3(s * 11.0 - vec3(body_seed)) * 0.35;
    float penumbra = smoothstep(activity, activity + 0.05, field) * belt;
    float umbra = smoothstep(activity + 0.07, activity + 0.1, field) * belt;
    float filaments = 0.85 + 0.3 * value_noise3(s * 90.0);
    float spots = 1.0 - penumbra * 0.45 * filaments - umbra * 0.4;
    float faculae = smoothstep(activity - 0.12, activity - 0.02, field) * belt * (1.0 - penumbra);
    faculae *= 0.8 * pow(1.0 - mu, 1.5);

    float cells = mix(granulation(s), 1.0, umbra);
    vec3 temperature_tint = 1.0 + (cells - 1.0) * vec3(-0.25, 0.0, 0.3);

    vec3 limb = (1.0 - LIMB_DARKENING * (1.0 - mu)) / (1.0 - LIMB_DARKENING / 3.0);
    float radius = star_radius;
    float surface = star_lights[body_index].w / (PI * radius * radius);
    vec3 color = star_light_colors[body_index].rgb * temperature_tint;
#if STAR_TYPE == 1
    float cloud = fbm3(s * 5.0 + vec3(body_seed));
    float bands = 0.82 + 0.18 * sin(s.y * 28.0 + cloud * 4.0);
    color = vec3(0.58, 0.19, 0.055) * (0.55 + 0.7 * cloud) * bands;
#elif STAR_TYPE == 2
    float convection = fbm3(s * 8.0 + vec3(body_seed)) * 0.35 + granulation(s) * 0.65;
    color = vec3(1.0, 0.20, 0.035) * (0.7 + 0.5 * convection);
#elif STAR_TYPE == 3
    float cap = pow(max(abs(dot(s, axis)), 0.0), 10.0);
    color = vec3(0.52, 0.72, 1.0) * (0.55 + 2.4 * cap);
#elif STAR_TYPE == 4
    float cap = pow(max(abs(dot(s, axis)), 0.0), 18.0);
    float pulse = 0.78 + 0.22 * sin(time * 32.0 + body_seed);
    color = vec3(0.48, 0.78, 1.0) * (0.45 + 3.2 * cap * pulse);
#endif
    return color * surface * limb * cells * spots * (1.0 + faculae);
}

// Alpha -1 marks star pixels for the exposure meter.
void main() {
    if (star_enabled[body_index] == 0 || star_types[body_index] != STAR_TYPE) discard;
    vec3 n = normalize(world_normal);
    vec3 view_dir = normalize(camera_position - world_position);
    float mu = max(dot(n, view_dir), 0.0);
    vec3 surface = star_radiance(normalize(surface_coordinates), body_rotation_axis, mu);
    float turbulent_glow = 0.6 + 0.4 * fbm3(surface_coordinates * 22.0 + vec3(body_seed + time * 0.12));
    turbulent_glow *= 0.75 + 0.25 * sin(time * 16.0 + body_seed);
    vec3 plasma = mix(vec3(0.90, 0.055, 0.008), vec3(1.0, 0.42, 0.08),
                      smoothstep(0.25, 0.85, impact_heat));
    float source_surface = star_lights[body_index].w / (PI * star_radius * star_radius);
    surface += plasma * source_surface * impact_strength * impact_heat * turbulent_glow * 0.55;
    frag_color = vec4(surface, -1.0);
}
