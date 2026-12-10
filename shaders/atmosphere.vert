#version 330
// ROCKY_SHELL and GAS_SHELL are defined by load_shader().

in vec3 in_unit_position;
in float in_body;
in float in_is_gas;
in vec3 in_haze;

uniform sampler2D light_table;
uniform mat4 view;
uniform mat4 projection;

out vec3 world_position;
flat out int body;
flat out float is_gas;
flat out vec3 haze;

void main() {
    body = int(in_body);
    vec4 planet = texelFetch(light_table, ivec2(0, body), 0);
    float shell = planet.w * (in_is_gas > 0.5 ? GAS_SHELL : ROCKY_SHELL);
    world_position = planet.xyz + in_unit_position * shell;
    is_gas = in_is_gas;
    haze = in_haze;
    gl_Position = projection * view * vec4(world_position, 1.0);
}
