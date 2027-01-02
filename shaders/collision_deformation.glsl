vec3 collision_deform_position(vec3 p, vec3 impact_axis, float strength, float seed) {
    vec3 axis = normalize(impact_axis);
    float axial = dot(p, axis);
    vec3 transverse = p - axis * axial;
    float stretch = 1.0 + 0.85 * strength;
    float turbulence = 2.0 * fbm3(p * 8.0 + vec3(seed)) - 1.0;
    float ripple = strength * turbulence * 0.045;
    return axis * (axial * stretch + ripple * 0.25) +
           transverse * inversesqrt(stretch) * (1.0 + ripple);
}

vec3 collision_deform_normal(vec3 n, vec3 impact_axis, float strength) {
    vec3 axis = normalize(impact_axis);
    float stretch = 1.0 + 0.85 * strength;
    return normalize(n + axis * dot(axis, n) * (1.0 / stretch - 1.0));
}
