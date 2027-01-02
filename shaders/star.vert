#version 330

in vec3 in_unit_position;
in vec3 in_center;
in float in_radius;
in vec3 in_rotation_axis;
in float in_rotation_angle;
in float in_seed;
in float in_oblateness;
in vec3 in_impact_axis;
in float in_impact_strength;
in float in_impact_heat;

uniform mat4 view;
uniform mat4 projection;
uniform float time;

out vec3 world_position;
out vec3 world_normal;
out vec3 surface_coordinates;
flat out float body_seed;
flat out vec3 body_rotation_axis;
flat out float star_radius;
flat out float impact_strength;
flat out float impact_heat;
flat out int body_index;

void main() {
    vec3 axis = normalize(in_rotation_axis);
    vec3 local_position = in_unit_position;
    vec3 local_normal = in_unit_position;
    if (in_impact_strength > 0.0) {
        local_normal = collision_deform_normal(local_normal, in_impact_axis, in_impact_strength);
        local_position =
            collision_deform_position(local_position, in_impact_axis, in_impact_strength, in_seed);
        local_position += normalize(in_impact_axis) *
                          (sin(time * 13.0 + in_seed) * in_impact_strength * 0.012);
    }
    vec3 position = rotate_around_axis(local_position, axis, in_rotation_angle);
    vec3 normal = rotate_around_axis(local_normal, axis, in_rotation_angle);

    float flattening = in_oblateness;
    position -= axis * dot(axis, position) * flattening;
    normal = normalize(normal + axis * dot(axis, normal) * (1.0 / (1.0 - flattening) - 1.0));

    world_position = in_center + position * in_radius;
    world_normal = normal;
    surface_coordinates = in_unit_position;
    body_seed = in_seed;
    body_rotation_axis = axis;
    star_radius = in_radius;
    impact_strength = in_impact_strength;
    impact_heat = in_impact_heat;
    body_index = gl_InstanceID;

    gl_Position = projection * view * vec4(world_position, 1.0);
}
