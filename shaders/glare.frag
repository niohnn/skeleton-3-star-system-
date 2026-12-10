#version 330
// The camera's point spread function around a star: a scattering halo and the diffraction
// spikes of a six-bladed aperture. Diffraction spreads with wavelength, so red reaches
// further than blue and the spikes show colour fringes. Each part integrates to its fraction.
// A resolved disk smears the pattern over its own size: distances get a soft core of the disk
// radius, which keeps the far field and flattens the peak a point source would have there.

in vec2 offset;
flat in float flux;
flat in vec3 color;
flat in float disk;

out vec4 frag_color;

const float PI = 3.14159265;
const vec3 WAVELENGTH = vec3(1.0, 0.88, 0.75);  // R, G, B relative to red
const float SPIKE_WIDTH = 0.7;                  // pixels
const float FRINGE_PERIOD = 9.0;                // pixels along a spike, for red

// Moffat-like halo, integrates to 1 over the plane.
float halo(float rho, float core) {
    float q = 1.0 + rho * rho / (core * core);
    return 1.0 / (PI * core * core * q * q);
}

// Three lines through the star (six spikes); each line integrates to 1, their sum to 1.
float spikes(vec2 p, float scale, float period, float core) {
    float total = 0.0;
    for (int k = 0; k < 3; k++) {
        float angle = SPIKE_ANGLE + float(k) * PI / 3.0;
        vec2 axis = vec2(cos(angle), sin(angle));
        float along = sqrt(dot(p, axis) * dot(p, axis) + 0.25 * core * core);
        float across = abs(p.x * axis.y - p.y * axis.x);
        float width = SPIKE_WIDTH * (1.0 + along / (0.5 * SPIKE_LENGTH));
        float profile = exp(-0.5 * across * across / (width * width)) / (width * 2.5066283);
        float falloff = 0.5 * scale / ((along + scale) * (along + scale)) * exp(-along / (SPIKE_LENGTH * scale / SPIKE_SCALE));
        float fringe = 0.75 + 0.25 * cos(2.0 * PI * along / period);
        total += profile * falloff * fringe * fringe / 0.594;
    }
    return total / 3.0;
}

void main() {
    float rho = sqrt(dot(offset, offset) + disk * disk);
    vec3 psf;
    for (int c = 0; c < 3; c++) {
        float k = WAVELENGTH[c];
        psf[c] = HALO_FRACTION * halo(rho, HALO_CORE * k)
               + SPIKE_FRACTION * spikes(offset, SPIKE_SCALE * k, FRINGE_PERIOD * k, disk);
    }
    frag_color = vec4(color * flux * psf, 0.0);
}
