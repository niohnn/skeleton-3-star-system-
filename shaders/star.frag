#version 330

in vec3 vertex_color;
in vec3 world_position;
in vec3 world_normal;
in vec3 surface_coordinates;
flat in float star_seed;

uniform vec3 camera_position;
uniform float time;

out vec4 frag_color;

float star_hash(vec3 p) {
    vec3 q = fract(p * 0.1031);
    q += dot(q, q.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

float star_noise(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float x00 = mix(star_hash(cell), star_hash(cell + vec3(1.0, 0.0, 0.0)), f.x);
    float x10 = mix(star_hash(cell + vec3(0.0, 1.0, 0.0)), star_hash(cell + vec3(1.0, 1.0, 0.0)), f.x);
    float x01 = mix(star_hash(cell + vec3(0.0, 0.0, 1.0)), star_hash(cell + vec3(1.0, 0.0, 1.0)), f.x);
    float x11 = mix(star_hash(cell + vec3(0.0, 1.0, 1.0)), star_hash(cell + vec3(1.0, 1.0, 1.0)), f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

void main() {
    vec3 n = normalize(world_normal);
    vec3 s = normalize(surface_coordinates);
    vec3 view_dir = normalize(camera_position - world_position);
    float seed = star_seed * 13.7;
    float phase = time * 0.12 + seed;

    vec3 flow_a = s * 12.0 + vec3(phase, -phase * 0.7, phase * 0.45);
    vec3 flow_b = s.yzx * 19.0 + vec3(8.3, 2.1, 5.7) - vec3(phase * 0.8, phase * 0.55, -phase * 0.65);
    float field_a = star_noise(flow_a);
    float field_b = star_noise(flow_b);
    float threads_a = 1.0 - smoothstep(0.0, 0.13, abs(field_a - 0.5));
    float threads_b = 1.0 - smoothstep(0.0, 0.13, abs(field_b - 0.5));
    float mesh = clamp(threads_a * 0.65 + threads_b * 0.55, 0.0, 1.0);
    float convection = mix(field_a, field_b, 0.4);
    float hot_spots = smoothstep(0.7, 0.9, convection);

    float limb = mix(0.64, 1.0, sqrt(max(dot(n, view_dir), 0.0)));
    vec3 plasma_color = mix(vertex_color * 0.7, vec3(1.0), clamp(0.08 + convection * 0.25
                                                                + mesh * 0.55 + hot_spots * 0.22, 0.0, 1.0));
    float brightness = 0.55 + convection * 0.45 + mesh * 0.55 + hot_spots * 0.7;

    frag_color = vec4(plasma_color * brightness * limb, 1.0);
}
