#version 330

in vec2 uv;

uniform sampler2D hdr;

out vec4 frag_color;

// Alpha marks what a pixel shows: +1 planet, -1 star, 0 sky. Per group, the weighted log
// luminance and the weight, centre-weighted like a camera meter; their mipmap averages give
// each group's geometric mean and its share of the frame centre.
void main() {
    vec4 pixel = texture(hdr, uv);
    float luminance = max(dot(pixel.rgb, vec3(0.2126, 0.7152, 0.0722)), SUBJECT_LUMINANCE);
    vec2 offset = uv - 0.5;
    float centre = exp(-dot(offset, offset) / (2.0 * CENTRE_SIGMA * CENTRE_SIGMA));
    float planet = centre * max(pixel.a, 0.0) * step(SUBJECT_LUMINANCE, luminance - 1e-6);
    float star = centre * max(-pixel.a, 0.0);
    float log_luminance = log(luminance);
    frag_color = vec4(log_luminance * planet, planet, log_luminance * star, star);
}
