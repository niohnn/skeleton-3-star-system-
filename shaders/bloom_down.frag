#version 330

in vec2 uv;

uniform sampler2D source;
uniform vec2 texel;

out vec4 frag_color;

vec3 tap(float x, float y) {
    return texture(source, uv + vec2(x, y) * texel).rgb;
}

// 13-tap downsample (Jimenez 2014): weights sum to one, so energy is kept.
void main() {
    vec3 color = tap(0.0, 0.0) * 0.125;
    color += (tap(-2.0, 2.0) + tap(2.0, 2.0) + tap(-2.0, -2.0) + tap(2.0, -2.0)) * 0.03125;
    color += (tap(0.0, 2.0) + tap(-2.0, 0.0) + tap(2.0, 0.0) + tap(0.0, -2.0)) * 0.0625;
    color += (tap(-1.0, 1.0) + tap(1.0, 1.0) + tap(-1.0, -1.0) + tap(1.0, -1.0)) * 0.125;
    frag_color = vec4(color, 1.0);
}
