// Shared by body.frag and atmosphere.frag. Light arrives from finite-size stars along
// rays that are traced against the shadow casters the CPU listed per body
// (light table layout: see physics.build_light_table).
const float PI = 3.14159265;

uniform sampler2D light_table;
uniform vec4 star_lights[MAX_STAR_LIGHTS];         // centre xyz, luminosity (L_sun)
uniform vec4 star_light_colors[MAX_STAR_LIGHTS];   // unit luminance colour
uniform float star_radii[MAX_STAR_LIGHTS];         // physical radius: the emitting disk
uniform int use_shadows;
uniform int use_bounce;

vec4 table_texel(int body, int texel) {
    return texelFetch(light_table, ivec2(texel, body), 0);
}

vec4 body_sphere(int body) {
    return table_texel(body, 0);
}

// Area where two disks of radius a and b, centres d apart, overlap.
float disk_overlap(float a, float b, float d) {
    if (d >= a + b) return 0.0;
    if (d <= abs(a - b)) return PI * min(a, b) * min(a, b);
    float a2 = a * a;
    float b2 = b * b;
    float x = (d * d + a2 - b2) / (2.0 * d);
    return a2 * acos(clamp(x / a, -1.0, 1.0)) + b2 * acos(clamp((d - x) / b, -1.0, 1.0))
         - d * sqrt(max(a2 - x * x, 0.0));
}

float angle_between(vec3 u, vec3 v) {
    return 2.0 * asin(min(length(u - v) * 0.5, 1.0));
}

// Fraction of the star's disk, seen from p, that the occluder leaves uncovered.
float uncovered(vec3 p, vec3 star_dir, float star_distance, float star_angle, int occluder) {
    vec4 sphere = body_sphere(occluder);
    vec3 to_occluder = sphere.xyz - p;
    float distance = length(to_occluder);
    if (distance >= star_distance || distance <= sphere.w) return 1.0;
    float occluder_angle = asin(sphere.w / distance);
    float separation = angle_between(to_occluder / distance, star_dir);
    float covered = disk_overlap(star_angle, occluder_angle, separation);
    return 1.0 - covered / (PI * star_angle * star_angle);
}

float star_visibility(vec3 p, int receiver, int slot, vec3 star_dir, float star_distance) {
    if (use_shadows == 0) return 1.0;
    int base = 1 + 3 * slot;
    vec4 a = table_texel(receiver, base);
    vec4 b = table_texel(receiver, base + 1);
    vec4 c = table_texel(receiver, base + 2);
    float casters[8] = float[8](a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y);
    int count = int(a.y);
    float star_angle = asin(min(star_radii[int(a.x)] / star_distance, 1.0));
    float visible = 1.0;
    for (int k = 0; k < 8; k++) {
        if (k >= count) break;
        visible *= uncovered(p, star_dir, star_distance, star_angle, int(casters[k]));
    }
    return clamp(visible, 0.0, 1.0);
}

// Direction to the star in light slot `slot` and the irradiance it delivers at p
// (shadowed, before the cosine). Returns false for an empty slot.
bool star_light(vec3 p, int receiver, int slot, out vec3 direction, out vec3 irradiance) {
    int star = int(table_texel(receiver, 1 + 3 * slot).x);
    if (star < 0) return false;
    vec3 to_star = star_lights[star].xyz - p;
    float distance = length(to_star);
    direction = to_star / distance;
    irradiance = star_light_colors[star].rgb * star_lights[star].w / (distance * distance)
               * star_visibility(p, receiver, slot, direction, distance);
    return true;
}

// Starlight reflected by nearby planets (one bounce), arriving at p with normal n.
vec3 bounce_irradiance(vec3 p, vec3 n, int receiver) {
    vec3 total = vec3(0.0);
    if (use_bounce == 0) return total;
    for (int b = 0; b < 4; b++) {
        vec4 source = table_texel(receiver, 13 + 2 * b);
        if (source.x < 0.0) break;
        vec4 sphere = body_sphere(int(source.x));
        vec3 to_source = sphere.xyz - p;
        float distance2 = dot(to_source, to_source);
        if (distance2 <= 1e-12) continue;
        vec3 at_centre = table_texel(receiver, 14 + 2 * b).rgb;
        vec3 receiver_centre = body_sphere(receiver).xyz;
        vec3 centre_offset = sphere.xyz - receiver_centre;
        float falloff = dot(centre_offset, centre_offset) / distance2;
        total += at_centre * falloff * max(dot(n, to_source * inversesqrt(distance2)), 0.0);
    }
    return total;
}
