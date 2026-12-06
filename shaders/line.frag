#version 330
in vec3 vertex_color;
uniform float exposure;
out vec4 frag_color;
void main() {
    frag_color = vec4(scene_radiance(vertex_color, exposure), 1.0);
}
