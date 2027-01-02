#version 330
// Single scattering in an exponential atmosphere, ray-marched through the shell.
// MAX_STAR_LIGHTS, ROCKY_SHELL and GAS_SHELL are defined by load_shader(); lighting is included.

in vec3 world_position;
flat in int body;
flat in float is_gas;
flat in vec3 haze;

uniform vec3 camera_position;

out vec4 frag_color;

const int VIEW_STEPS = 8;
const int LIGHT_STEPS = 4;
const vec3 RAYLEIGH_DEPTH = vec3(0.05, 0.12, 0.29);  // vertical optical depth, ~ 1/lambda^4
const float MIE_G = 0.76;

// Distances along the ray to where it enters and leaves the sphere; (1, -1) on a miss.
vec2 sphere_hits(vec3 origin, vec3 direction, vec3 centre, float radius) {
    vec3 offset = origin - centre;
    float b = dot(offset, direction);
    float c = dot(offset, offset) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0) return vec2(1.0, -1.0);
    float root = sqrt(disc);
    return vec2(-b - root, -b + root);
}

float rayleigh_phase(float mu) {
    return 3.0 / (16.0 * PI) * (1.0 + mu * mu);
}

float mie_phase(float mu) {
    float g2 = MIE_G * MIE_G;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * MIE_G * mu, 1.5));
}

void main() {
    vec4 planet = body_sphere(body);
    bool gas = is_gas > 0.5;
    float top = planet.w * (gas ? GAS_SHELL : ROCKY_SHELL);
    float scale_height = (top - planet.w) * (gas ? 0.35 : 0.25);

    vec3 beta_rayleigh = RAYLEIGH_DEPTH * (gas ? 0.3 : 1.0) / scale_height;
    float beta_mie = (gas ? 0.25 : 0.02) / scale_height;
    vec3 mie_albedo = gas ? haze : vec3(1.0);

    vec3 direction = normalize(world_position - camera_position);
    vec2 shell = sphere_hits(camera_position, direction, planet.xyz, top);
    vec2 ground = sphere_hits(camera_position, direction, planet.xyz, planet.w);
    float start = max(shell.x, 0.0);
    float stop = ground.x > 0.0 ? min(shell.y, ground.x) : shell.y;
    if (stop <= start) discard;

    float step_length = (stop - start) / float(VIEW_STEPS);
    vec3 view_depth = vec3(0.0);
    vec3 scattered = vec3(0.0);
    for (int i = 0; i < VIEW_STEPS; i++) {
        vec3 p = camera_position + direction * (start + (float(i) + 0.5) * step_length);
        float height = length(p - planet.xyz) - planet.w;
        float density = exp(-height / scale_height) * step_length;
        vec3 sample_depth = (beta_rayleigh + beta_mie) * density;
        view_depth += 0.5 * sample_depth;

        // Direct illumination from stars.
for (int slot = 0; slot < 4; slot++) {
    vec3 l;
    vec3 irradiance;
    if (!star_light(p, body, slot, l, irradiance)) break;
    if (sphere_hits(p, l, planet.xyz, planet.w).x > 0.0) continue;

    float light_length = sphere_hits(p, l, planet.xyz, top).y / float(LIGHT_STEPS);
    float light_density = 0.0;

    for (int k = 0; k < LIGHT_STEPS; k++) {
        vec3 q = p + l * (float(k) + 0.5) * light_length;
        light_density += exp(-(length(q - planet.xyz) - planet.w) / scale_height);
    }

    vec3 light_depth = (beta_rayleigh + beta_mie) * light_density * light_length;
    float mu = dot(direction, l);
    vec3 phase = beta_rayleigh * rayleigh_phase(mu)
               + beta_mie * mie_albedo * mie_phase(mu);

    scattered += irradiance * exp(-view_depth - light_depth) * phase * density;
}

// Reflected illumination from nearby bodies.
if (use_bounce != 0) {
    vec3 bounce = bounce_irradiance(p, normalize(p - planet.xyz), body);

    float mu = dot(direction, normalize(p - planet.xyz));
    vec3 phase = beta_rayleigh * rayleigh_phase(mu)
               + beta_mie * mie_albedo * mie_phase(mu);

    scattered += bounce * exp(-view_depth) * phase * density;
}
        view_depth += 0.5 * sample_depth;
    }

    vec3 transmittance = exp(-view_depth);
    frag_color = vec4(scattered, dot(transmittance, vec3(1.0 / 3.0)));
}
