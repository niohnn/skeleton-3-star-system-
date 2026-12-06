#version 330

in vec2 uv;

uniform sampler2D hdr;

out vec4 frag_color;

// Log luminance; its mipmap average gives the geometric mean scene luminance.
void main() {
    float luminance = dot(texture(hdr, uv).rgb, vec3(0.2126, 0.7152, 0.0722));
    frag_color = vec4(log(max(luminance, 0.002)), 0.0, 0.0, 1.0);
}
