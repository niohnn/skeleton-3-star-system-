// Shared by the background and trail shaders: the scene radiance that the tonemap
// turns back into the given display colour at the given exposure.
vec3 srgb_to_linear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}

vec3 aces_inverse(vec3 y) {
    y = clamp(y, 0.0, 0.99);
    vec3 a = 2.43 * y - 2.51;
    vec3 b = 0.59 * y - 0.03;
    vec3 c = 0.14 * y;
    return (-b - sqrt(b * b - 4.0 * a * c)) / (2.0 * a);
}

vec3 scene_radiance(vec3 display_color, float exposure) {
    return aces_inverse(srgb_to_linear(clamp(display_color, 0.0, 1.0))) / exposure;
}
