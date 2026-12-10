#version 330
// A camera-facing square around each star, at the star's depth, for its corona.

in vec3 in_center;
in float in_radius;
in float in_seed;

uniform mat4 view;
uniform mat4 projection;

out vec2 plane;          // position in the square, in star radii
out vec3 world_direction;
flat out int star;
flat out float seed;
flat out float radius;

void main() {
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    vec3 right = vec3(view[0][0], view[1][0], view[2][0]);
    vec3 up = vec3(view[0][1], view[1][1], view[2][1]);
    plane = corner * CORONA_EXTENT;
    world_direction = right * plane.x + up * plane.y;
    star = gl_InstanceID;
    seed = in_seed;
    radius = in_radius;
    vec3 position = in_center + world_direction * in_radius;
    gl_Position = projection * view * vec4(position, 1.0);
}
