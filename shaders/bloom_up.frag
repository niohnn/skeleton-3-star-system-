#version 330

in vec2 uv;

uniform sampler2D source;
uniform vec2 texel;

out vec4 frag_color;

vec3 tap(float x, float y) {
    return texture(source, uv + vec2(x, y) * texel).rgb;
}

// 3x3 tent upsample; additive blending sums it onto the finer level.
void main() {
    vec3 color = tap(0.0, 0.0) * 4.0;
    color += (tap(0.0, 1.0) + tap(-1.0, 0.0) + tap(1.0, 0.0) + tap(0.0, -1.0)) * 2.0;
    color += tap(-1.0, 1.0) + tap(1.0, 1.0) + tap(-1.0, -1.0) + tap(1.0, -1.0);
    frag_color = vec4(color / 16.0, 1.0);
}
