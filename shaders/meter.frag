#version 330

in vec2 uv;

uniform sampler2D hdr;

out vec4 frag_color;

// Lit planet pixels only (alpha is the planet coverage), so empty sky and clipped stars do
// not set the exposure: (log luminance, weight). Their mipmap average gives the geometric mean.
void main() {
    vec4 pixel = texture(hdr, uv);
    float luminance = dot(pixel.rgb, vec3(0.2126, 0.7152, 0.0722));
    float lit = pixel.a * step(SUBJECT_LUMINANCE, luminance);
    frag_color = vec4(log(max(luminance, SUBJECT_LUMINANCE)) * lit, lit, 0.0, 1.0);
}
