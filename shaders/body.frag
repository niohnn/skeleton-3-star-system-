#version 330
// MAX_STAR_LIGHTS is defined by load_shader(); body_noise, display and lighting are included.

in vec3 vertex_color;
in vec3 world_position;
in vec3 world_normal;
in vec3 surface_coordinates;
flat in float body_is_star;
flat in float body_is_gas;
flat in float body_seed;
flat in float body_angle;
flat in vec3 body_rotation_axis;
flat in int body_index;

uniform vec3 camera_position;
uniform float time;

out vec4 frag_color;

const float LIMB_DARKENING = 0.6;   // linear law, I(mu) = 1 - u (1 - mu)
const float OCEAN_ROUGHNESS = 0.08; // GGX alpha
const float WATER_F0 = 0.02;

vec3 hue_shift(vec3 c, float a) {
    const vec3 k = vec3(0.57735027);
    float ca = cos(a);
    float sa = sin(a);
    return c * ca + cross(k, c) * sa + k * dot(k, c) * (1.0 - ca);
}

// Cheap bump mapping from the noise gradient. Tune `strength` to taste.
vec3 bump_normal(vec3 n, vec3 s, float scale, float strength) {
    float e = 0.01;
    vec3 sp = s * scale;
    vec3 g = vec3(
        value_noise3(sp + vec3(e, 0.0, 0.0)) - value_noise3(sp - vec3(e, 0.0, 0.0)),
        value_noise3(sp + vec3(0.0, e, 0.0)) - value_noise3(sp - vec3(0.0, e, 0.0)),
        value_noise3(sp + vec3(0.0, 0.0, e)) - value_noise3(sp - vec3(0.0, 0.0, e))
    ) / (2.0 * e);
    g = rotate_around_axis(g, body_rotation_axis, body_angle);
    g -= n * dot(g, n);
    return normalize(n - g * strength);
}

// Star surface: luminosity spread over the shown disk, limb-darkened.
vec3 star_radiance(vec3 s, float mu) {
    float t = time * 0.15;
    float gran = 0.6 * value_noise3(s * 30.0 + vec3(t))
               + 0.4 * value_noise3(s * 70.0 - vec3(t * 1.7));
    float spots = smoothstep(0.72, 0.88, value_noise3(s * 7.0 + vec3(body_seed)));
    float texture_ = (0.85 + 0.3 * gran) * (1.0 - 0.3 * spots);

    float radius = body_sphere(body_index).w;
    float surface = star_lights[body_index].w / (PI * radius * radius);
    float limb = (1.0 - LIMB_DARKENING * (1.0 - mu)) / (1.0 - LIMB_DARKENING / 3.0);
    return star_light_colors[body_index].rgb * surface * limb * texture_;
}

// GGX microfacet specular with Schlick Fresnel; returns BRDF * cos(theta_l).
float ocean_glint(vec3 n, vec3 v, vec3 l) {
    float nl = max(dot(n, l), 0.0);
    float nv = max(dot(n, v), 1e-4);
    vec3 h = normalize(l + v);
    float nh = max(dot(n, h), 0.0);
    float a2 = OCEAN_ROUGHNESS * OCEAN_ROUGHNESS;
    float d = a2 / (PI * pow(nh * nh * (a2 - 1.0) + 1.0, 2.0));
    float k = OCEAN_ROUGHNESS * 0.5;
    float g = nl / (nl * (1.0 - k) + k) * nv / (nv * (1.0 - k) + k);
    float f = WATER_F0 + (1.0 - WATER_F0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    return d * g * f / (4.0 * nv);
}

void main() {
    vec3 n = normalize(world_normal);
    vec3 s = normalize(surface_coordinates);
    vec3 axis = normalize(body_rotation_axis);
    vec3 view_dir = normalize(camera_position - world_position);
    float mu = max(dot(n, view_dir), 0.0);
    float seed = body_seed;
    vec3 albedo = vertex_color;

    if (body_is_star > 0.5) {
        frag_color = vec4(star_radiance(s, mu), 0.0);
        return;
    }

    // Per-planet hue jitter on top of the base colour (about +/-40 degrees).
    float shift = fract(seed * 12.9898) - 0.5;
    albedo = hue_shift(albedo, (fract(seed * 2.31) - 0.5) * 1.4);

    vec3 bn = n;
    float water = 0.0;

    if (body_is_gas > 0.5) {
        // ---------------- GAS GIANTS ----------------
        float lat = dot(s, axis);
        float warp = fbm3(s * 3.0 + vec3(seed));
        float coarse = value_noise3(vec3(lat * 6.0 + warp * 1.4, seed, 1.0));
        float fine = value_noise3(vec3(lat * 17.0 + warp * 2.2, seed + 4.0, 2.0));

        vec3 band_a = albedo;
        vec3 band_b = hue_shift(albedo, 0.45 + fract(seed * 5.1) * 0.6) * 0.65;
        vec3 band_c = mix(albedo, vec3(1.0), 0.45);

        vec3 gas = mix(band_a, band_b, smoothstep(0.35, 0.65, coarse));
        gas = mix(gas, band_c, smoothstep(0.55, 0.85, fine) * 0.7);

        float storm = smoothstep(0.66, 0.80, value_noise3(s * vec3(4.0, 8.0, 4.0) + vec3(seed)));
        storm *= 1.0 - abs(lat);
        gas = mix(gas, hue_shift(albedo, 2.6) * 1.15, storm * 0.6);

        albedo = gas;
    } else {
        // ---------------- ROCKY PLANETS ----------------
        float h = terrain_height(s, seed);
        float detail = fbm3(s * 14.0 + vec3(seed * 1.7));

        vec3 lowland = hue_shift(albedo, shift * 1.2) * 0.45;
        vec3 highland = hue_shift(albedo, -shift * 0.8) * 1.35 + 0.05;
        vec3 land = mix(lowland, albedo, smoothstep(0.34, 0.50, h));
        land = mix(land, highland, smoothstep(0.54, 0.66, h));
        land *= 0.8 + 0.4 * detail;

        bool ocean_world = fract(seed * 3.7) > 0.65;
        water = ocean_world ? 1.0 - smoothstep(0.455, 0.485, h) : 0.0;
        vec3 water_color = hue_shift(vec3(0.02, 0.10, 0.26), shift * 0.6);
        albedo = mix(land, water_color, water);

        // Polar caps on some worlds.
        float lat = abs(dot(s, axis));
        float cap = smoothstep(0.80, 0.90, lat + (detail - 0.5) * 0.18);
        cap *= step(0.35, fract(seed * 7.31));
        albedo = mix(albedo, vec3(0.92, 0.96, 1.0), cap);
        water *= 1.0 - cap;

        bn = normalize(mix(bump_normal(n, s, 16.0, 0.10), n, water));
    }

    // The palette above is in display colour; reflectance is linear.
    albedo = srgb_to_linear(clamp(albedo, 0.0, 1.0));

    vec3 diffuse = vec3(0.0);
    vec3 glint = vec3(0.0);
    for (int slot = 0; slot < 4; slot++) {
        vec3 l;
        vec3 irradiance;
        if (!star_light(world_position, body_index, slot, l, irradiance)) break;
        float facing = step(0.0, dot(n, l));
        diffuse += irradiance * max(dot(bn, l), 0.0) * facing;
        if (water > 0.0) glint += irradiance * ocean_glint(bn, view_dir, l) * facing;
    }
    diffuse += bounce_irradiance(world_position, bn, body_index);

    frag_color = vec4(albedo / PI * diffuse + glint * water, 1.0);
}
