#version 330
// MAX_STAR_LIGHTS is defined by load_shader(); body_noise, display and lighting are included.

in vec3 vertex_color;
in vec3 world_position;
in vec3 world_normal;
in vec3 surface_coordinates;
flat in float body_is_gas;
flat in float body_seed;
flat in float body_angle;
flat in vec3 body_rotation_axis;
flat in float impact_strength;
flat in float impact_heat;
flat in vec3 body_impact_axis;
flat in int body_index;

uniform vec3 camera_position;
uniform float time;

out vec4 frag_color;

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

// Procedural lunar surface: broad mineral regions and crater-like depressions.
    // Procedural lunar terrain with impact craters.
vec3 moon_surface(vec3 s, float seed) {
    float broad = fbm3(s * 5.0 + vec3(seed * 1.3));
    float medium = fbm3(s * 17.0 + vec3(seed * 2.7));
    float fine = value_noise3(s * 65.0 + vec3(seed * 4.1));

    // Broad mineral regions.
    float maria = smoothstep(0.43, 0.58, broad);

    vec3 color = mix(
        vec3(0.30, 0.29, 0.27),
        vec3(0.68, 0.66, 0.61),
        maria
    );

    color *= 0.88 + 0.24 * medium;
    color *= 0.94 + 0.12 * fine;

    // Cellular crater distribution.
    vec3 p = s * 35.0;
    vec3 cell = floor(p);
    vec3 local = fract(p);

    float crater_bowl = 0.0;
    float crater_rim = 0.0;

    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            for (int z = -1; z <= 1; z++) {
                vec3 neighbor = vec3(float(x), float(y), float(z));
                vec3 id = cell + neighbor;

                float h = fract(sin(dot(
                    id + vec3(seed),
                    vec3(127.1, 311.7, 74.7)
                )) * 43758.5453);

                vec3 random_offset = vec3(
                    fract(h * 17.13),
                    fract(h * 31.71),
                    fract(h * 47.23)
                ) * 0.65 + 0.175;

                float radius = 0.12 + 0.16 * fract(h * 13.7);

                float d = length(local - neighbor - random_offset);
                float r = d / radius;

                // Depressed crater interior.
                float bowl = 1.0 - smoothstep(0.0, 0.85, r);
                crater_bowl = max(crater_bowl, bowl);

                // Raised crater rim.
                float rim = exp(-pow((r - 1.0) / 0.16, 2.0));
                crater_rim = max(crater_rim, rim);
            }
        }
    }

    // Darken crater interiors and brighten their raised rims.
    color *= 1.0 - 0.28 * crater_bowl;
    color += vec3(0.10) * crater_rim;

    return clamp(color, 0.0, 1.0);
}

void main() {
    vec3 n = normalize(world_normal);
    vec3 s = normalize(surface_coordinates);
    vec3 axis = normalize(body_rotation_axis);
    vec3 view_dir = normalize(camera_position - world_position);
    float seed = body_seed;
    vec3 albedo = vertex_color;

    // Moon bodies occupy all indices starting at MOON_START.
     bool is_moon = body_index >= MOON_START;

// Planet hue variation.
     float shift = fract(seed * 12.9898) - 0.5;

    vec3 bn = n;
   float water = 0.0;

    if (is_moon) {
    // ---------------- MOONS ----------------
    albedo = moon_surface(s, seed);
    vec3 broad_relief = bump_normal(n, s, 28.0, 0.10);
    vec3 crater_relief = bump_normal(n, s, 70.0, 0.06);
    bn = normalize(mix(broad_relief, crater_relief, 0.35));

  } else {
    // Per-planet hue jitter on top of the base colour.
    albedo = hue_shift(albedo, (fract(seed * 2.31) - 0.5) * 1.4);


    if (body_is_gas > 0.5) {
        // ---------------- GAS GIANTS ----------------
        float lat = dot(s, axis);
        float warp = fbm3(s * 3.0 + vec3(seed));
        float coarse = value_noise3(vec3(lat * 6.0 + warp * 1.4, seed, 1.0));
        float fine = value_noise3(vec3(lat * 17.0 + warp * 2.2, seed + 4.0, 2.0));

        vec3 band_a = albedo;
        vec3 band_b = hue_shift(albedo, 0.45 + fract(seed * 5.1) * 0.6) * 0.65;
        vec3 band_c = mix(albedo, vec3(1.0), 0.25);

        vec3 gas = mix(band_a, band_b, smoothstep(0.35, 0.65, coarse));
        gas = mix(gas, band_c, smoothstep(0.55, 0.85, fine) * 0.7);

        float storm = smoothstep(0.66, 0.80, value_noise3(s * vec3(4.0, 8.0, 4.0) + vec3(seed)));
        storm *= 1.0 - abs(lat);
        gas = mix(gas, hue_shift(albedo, 2.6) * 1.15, storm * 0.6);

        albedo = mix(albedo, gas, smoothstep(0.35, 0.95, body_is_gas));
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

        float gas_content = clamp(body_is_gas, 0.0, 1.0);
        if (gas_content > 0.0) {
            float warp = fbm3(s * 5.0 + vec3(seed + body_angle * 0.08));
            float bands = 0.5 + 0.5 * sin((dot(s, axis) * 13.0 + warp * 1.8) * PI);
            vec3 cloud_tint = mix(albedo * 0.72, hue_shift(albedo, 0.55), smoothstep(0.35, 0.7, bands));
            albedo = mix(albedo, cloud_tint, gas_content * 0.4);
        }

        bn = normalize(mix(bump_normal(n, s, 16.0, 0.10), n, water));
     }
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

    float plasma_phase = time * 18.0 + body_angle * 3.0 + seed;
    float plasma_noise = 0.55 + 0.45 * fbm3(s * 18.0 + vec3(seed + time * 0.14));
    float plasma_flicker = 0.65 + 0.35 * sin(plasma_phase + fbm3(s * 7.0 + vec3(seed)) * 4.0);
    float impact_face = 0.35 + 0.65 * smoothstep(-0.25, 0.75, dot(s, normalize(body_impact_axis)));
    vec3 plasma_color = mix(vec3(0.85, 0.055, 0.008), vec3(1.0, 0.38, 0.055),
                            smoothstep(0.25, 0.85, impact_heat));
    vec3 impact_emission = plasma_color * impact_strength * impact_heat * plasma_noise *
                           plasma_flicker * impact_face * 0.65;
    frag_color = vec4(albedo / PI * diffuse + glint * water + impact_emission, 1.0);
}
