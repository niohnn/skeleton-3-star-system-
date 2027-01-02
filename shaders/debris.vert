#version 330

in vec3 in_unit_position;
in vec3 in_center;
in float in_radius;
in float in_temperature;
in float in_vapor_fraction;
in float in_compression;
in vec3 in_color;
in float in_seed;
in vec3 in_spin_axis;
in float in_spin_angle;
in float in_spin_rate;
in float in_roughness;

uniform mat4 mvp;
uniform float time;

out vec3 chunk_position;
out vec3 chunk_normal;
out vec3 chunk_coordinates;
flat out vec3 chunk_color;
flat out float temperature;
flat out float vapor_fraction;
flat out float compression;
flat out float surface_seed;

vec3 rotate_axis(vec3 v, vec3 axis, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

void main() {
    vec3 unit = normalize(in_unit_position);
    float broad = sin(unit.x * 7.0 + in_seed) * sin(unit.y * 8.0 - in_seed * 0.7);
    float facets = sin((unit.x + unit.y * 1.7 + unit.z * 0.8) * 13.0 + in_seed * 2.3);
    float dents = sin(unit.z * 19.0 - unit.x * 11.0 + in_seed * 0.31);
    float rough = clamp(in_roughness, 0.0, 0.8);
    float radius_scale = 1.0 + rough * (0.12 * broad + 0.075 * facets + 0.035 * dents);
    float compression_scale = 1.0 - min(max(in_compression - 1.0, 0.0), 2.0) * 0.018;
    vec3 local_position = unit * radius_scale * compression_scale;
    vec3 spin_axis = normalize(in_spin_axis);
    float tumble = in_spin_angle + 0.045 * sin(time * in_spin_rate + in_seed);
    vec3 rotated_position = rotate_axis(local_position, spin_axis, tumble);
    vec3 rotated_normal = normalize(rotate_axis(unit, spin_axis, tumble));

    chunk_position = in_center + rotated_position * in_radius;
    chunk_normal = rotated_normal;
    chunk_coordinates = unit;
    chunk_color = in_color;
    temperature = in_temperature;
    vapor_fraction = in_vapor_fraction;
    compression = in_compression;
    surface_seed = in_seed;
    gl_Position = mvp * vec4(chunk_position, 1.0);
}
