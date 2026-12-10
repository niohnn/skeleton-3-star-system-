#version 330

in vec3 in_unit_position;
in vec3 in_center;
in float in_radius;
in vec3 in_rotation_axis;
in float in_rotation_angle;
in float in_seed;
in float in_oblateness;

uniform mat4 view;
uniform mat4 projection;

out vec3 world_position;
out vec3 world_normal;
out vec3 surface_coordinates;
flat out float body_seed;
flat out vec3 body_rotation_axis;
flat out float star_radius;
flat out int body_index;

vec3 rotate_around_axis(vec3 v, vec3 axis, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

void main() {
    vec3 axis = normalize(in_rotation_axis);
    vec3 position = rotate_around_axis(in_unit_position, axis, in_rotation_angle);
    vec3 normal = position;

    float flattening = in_oblateness;
    position -= axis * dot(axis, position) * flattening;
    normal = normalize(normal + axis * dot(axis, normal) * (1.0 / (1.0 - flattening) - 1.0));

    world_position = in_center + position * in_radius;
    world_normal = normal;
    surface_coordinates = in_unit_position;
    body_seed = in_seed;
    body_rotation_axis = axis;
    star_radius = in_radius;
    body_index = gl_InstanceID;

    gl_Position = projection * view * vec4(world_position, 1.0);
}
