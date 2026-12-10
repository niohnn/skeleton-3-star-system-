#version 330

in vec2 uv;

uniform sampler2D hdr;
uniform sampler2D bloom;
uniform float bloom_strength;
uniform sampler2D exposure;
uniform vec2 field_tangent;  // tan of the half field of view, x and y
uniform int use_vignette;

out vec4 frag_color;

// ACES filmic fit (Narkowicz 2015).
vec3 aces(vec3 x) {
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 linear_to_srgb(vec3 c) {
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

// Tone curve on luminance, so colour keeps its hue; very bright light fades toward white
// instead of every channel clipping to white at once.
vec3 film(vec3 x) {
    float luminance = dot(x, vec3(0.2126, 0.7152, 0.0722));
    if (luminance <= 0.0) return vec3(0.0);
    vec3 color = x * (aces(vec3(luminance)).r / luminance);
    float peak = max(color.r, max(color.g, color.b));
    if (peak > 1.0) color /= peak;
    float whiteness = smoothstep(2.0, 60.0, luminance) * 0.5;
    return mix(color, vec3(1.0), whiteness);
}

void main() {
    vec3 glare = texture(bloom, uv).rgb / float(BLOOM_LEVELS);
    vec3 color = mix(texture(hdr, uv).rgb, glare, bloom_strength);
    // Natural vignetting of a lens: the image falls off as cos^4 of the field angle.
    if (use_vignette == 1) {
        vec2 tangent = (uv * 2.0 - 1.0) * field_tangent;
        float cos2 = 1.0 / (1.0 + dot(tangent, tangent));
        color *= cos2 * cos2;
    }
    vec3 display = linear_to_srgb(film(max(color, 0.0) * texelFetch(exposure, ivec2(0), 0).r));
    // Half a step of noise hides 8-bit banding in the faint glare.
    float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    frag_color = vec4(display + (noise - 0.5) / 255.0, 1.0);
}
