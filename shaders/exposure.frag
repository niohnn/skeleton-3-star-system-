#version 330

uniform sampler2D meter;
uniform sampler2D previous;
uniform float meter_level;
uniform int metered;
uniform float reference;
uniform vec2 metered_range;
uniform float compensation;
uniform float blend;

out vec4 frag_color;

// One texel: the exposure, eased toward middle grey over the metered mean luminance.
void main() {
    float target = reference;
    vec2 subject = textureLod(meter, vec2(0.5), meter_level).rg;
    if (metered == 1 && subject.g > 1e-5) {
        float mean_log = subject.r / subject.g;
        target *= clamp(0.18 / exp(mean_log) / reference, metered_range.x, metered_range.y);
    }
    target *= compensation;
    float last = texelFetch(previous, ivec2(0), 0).r;
    frag_color = vec4(exp(mix(log(last), log(target), blend)), 0.0, 0.0, 1.0);
}
