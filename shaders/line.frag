#version 330
in vec3 vertex_color;
uniform sampler2D exposure;
out vec4 frag_color;
void main() {
    frag_color = vec4(scene_radiance(vertex_color, texelFetch(exposure, ivec2(0), 0).r), 1.0);
}
