#version 330
// Lens glare of one star: a quad around its image, sized to where the glare fades out.

in vec2 in_center;     // star image centre, in pixels
in float in_flux;      // radiance x pixels: the star's light on the sensor, times its visible fraction
in vec3 in_color;
in float in_disk;      // radius of the star's disk, in pixels

uniform vec2 resolution;
uniform sampler2D exposure;

out vec2 offset;       // from the star image, in pixels
flat out float flux;
flat out vec3 color;
flat out float disk;

void main() {
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    // Radiance that still shows on screen; spikes reach to where they drop below it.
    float visible = 7e-4 / texelFetch(exposure, ivec2(0), 0).r;
    float reach = sqrt(in_flux * SPIKE_FRACTION * SPIKE_SCALE / (visible * 6.0));
    float size = clamp(reach + in_disk, 16.0, min(1.5 * max(resolution.x, resolution.y), 6.0 * SPIKE_LENGTH));
    offset = corner * size;
    flux = in_flux;
    color = in_color;
    disk = in_disk;
    gl_Position = vec4((in_center + offset) / resolution * 2.0 - 1.0, 0.0, 1.0);
}
