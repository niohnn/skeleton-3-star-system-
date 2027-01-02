#version 330

uniform sampler2D meter;
uniform sampler2D previous;
uniform float meter_level;
uniform int metered;
uniform float reference;
uniform vec2 metered_range;
uniform float compensation;
uniform float blend;
uniform float centre_weight;  // mean of the meter's centre weighting over the frame

out vec4 frag_color;

const float PLANET_KEY = 0.18;  // middle grey
const float STAR_KEY = 0.50;    // keep a resolved star noticeably brighter than a middle-grey subject

// One texel: the exposure, eased toward the key over the metered mean luminance. The subject
// is the planets, or a star once it fills the centre of the frame.
void main() {
    float target = reference;
    vec4 subject = textureLod(meter, vec2(0.5), meter_level);
    float star_weight = smoothstep(0.2, 0.6, subject.a / centre_weight);
    if (subject.g <= 1e-5 && subject.a > 1e-5) star_weight = 1.0;
    if (metered == 1 && (subject.g > 1e-5 || subject.a > 1e-5)) {
        float planet_log = subject.g > 1e-5 ? subject.r / subject.g : 0.0;
        float star_log = subject.a > 1e-5 ? subject.b / subject.a : 0.0;
        float mean_log = mix(planet_log, star_log, star_weight);
        float key = mix(PLANET_KEY, STAR_KEY, star_weight);
        target *= clamp(key / exp(mean_log) / reference, metered_range.x, metered_range.y);
    }
    target *= compensation;
    float last = texelFetch(previous, ivec2(0), 0).r;
    frag_color = vec4(exp(mix(log(last), log(target), blend)), 0.0, 0.0, 1.0);
}
