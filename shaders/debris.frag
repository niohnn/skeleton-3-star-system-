#version 330

in vec3 chunk_position;
in vec3 chunk_normal;
in vec3 chunk_coordinates;
flat in vec3 chunk_color;
flat in float temperature;
flat in float vapor_fraction;
flat in float compression;
flat in float surface_seed;

uniform int star_count;
uniform vec4 star_lights[MAX_STAR_LIGHTS];
uniform vec4 star_light_colors[MAX_STAR_LIGHTS];
uniform float time;

out vec4 frag_color;

void main() {
    vec3 n = normalize(chunk_normal);
    float grain = sin(dot(chunk_coordinates, vec3(37.1, 21.7, 45.3)) + surface_seed * 4.1);
    float ridges = sin((chunk_coordinates.x * 17.0 + chunk_coordinates.y * 11.0
                        + chunk_coordinates.z * 23.0) + surface_seed * 2.7);
    float fine_detail = sin(chunk_coordinates.x * 61.0 + sin(chunk_coordinates.z * 47.0 + surface_seed));
    float albedo_variation = clamp(0.79 + 0.11 * grain + 0.07 * ridges + 0.025 * fine_detail, 0.45, 1.08);
    vec3 albedo = srgb_to_linear(clamp(chunk_color * albedo_variation, vec3(0.0), vec3(1.0)));

    vec3 lighting = vec3(0.002);
    for (int i = 0; i < MAX_STAR_LIGHTS; ++i) {
        if (i >= star_count) break;
        vec3 to_light = star_lights[i].xyz - chunk_position;
        float distance_squared = max(dot(to_light, to_light), 1.0e-8);
        vec3 light_direction = to_light * inversesqrt(distance_squared);
        float diffuse = max(dot(n, light_direction), 0.0);
        float attenuation = star_lights[i].w / distance_squared;
        lighting += star_light_colors[i].rgb * diffuse * attenuation;
    }

    float heat = clamp((temperature - 700.0) / 18000.0, 0.0, 1.0);
    float hot_ridge = pow(max(0.0, 0.5 + 0.5 * sin(ridges * 5.0 + time * 3.2)), 5.0);
    vec3 thermal_color = srgb_to_linear(mix(vec3(1.0, 0.12, 0.018), vec3(1.0, 0.64, 0.18),
                                            clamp(heat * 1.7, 0.0, 1.0)));
    float thermal_emission = heat * (0.12 + 0.48 * hot_ridge) * (1.0 - clamp(vapor_fraction, 0.0, 1.0) * 0.55);
    float compression_darkening = 1.0 - clamp(compression - 1.0, 0.0, 2.0) * 0.035;
    vec3 radiance = albedo / 3.14159265 * lighting * compression_darkening
                  + thermal_color * thermal_emission;

    frag_color = vec4(radiance, 1.0);
}
