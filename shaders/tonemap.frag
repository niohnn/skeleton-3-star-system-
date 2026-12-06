#version 330

in vec2 uv;

uniform sampler2D hdr;
uniform sampler2D bloom;
uniform float bloom_strength;
uniform float exposure;

out vec4 frag_color;

// ACES filmic fit (Narkowicz 2015).
vec3 aces(vec3 x) {
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 linear_to_srgb(vec3 c) {
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

void main() {
    vec3 color = mix(texture(hdr, uv).rgb, texture(bloom, uv).rgb, bloom_strength);
    frag_color = vec4(linear_to_srgb(aces(max(color, 0.0) * exposure)), 1.0);
}
