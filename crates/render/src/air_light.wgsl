// Light in the air; what it models is in air_light.rs. The `Frame`
// declarations and the sun's shadow maps come before this
// (`air_light_source`), with `air_lit` after them.
//
// `fs_gather` walks each view ray at half the frame's size, `fs_spread`
// smooths that and adds it to the frame.

struct Air {
    // To positions around the eye.
    inv_view_proj: mat4x4<f32>,
    color: vec4<f32>,
};
@group(1) @binding(0) var<uniform> air: Air;
@group(1) @binding(1) var t_depth: texture_depth_2d;
// r: the light of the ray, g: `air_share` of its length.
@group(1) @binding(2) var t_gathered: texture_2d<f32>;

const AIR_START: f32 = 250.0;
const AIR_REACH: f32 = 1150.0;
const AIR_FORWARD: f32 = 0.15;
const AIR_STEPS: u32 = 12u;
// How unlike in `air_share` a neighbour may be to be smoothed with.
const AIR_ALIKE: f32 = 0.1;

struct AirOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_air(@builtin(vertex_index) i: u32) -> AirOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: AirOut;
    o.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

struct Ray {
    dir: vec3<f32>,
    // Twin of `air_share` in air_light.rs, of the ray's length.
    share: f32,
};

// The view ray through pixel `at` of the frame, up to what it meets.
fn view_ray(at: vec2<i32>) -> Ray {
    let size = vec2<i32>(textureDimensions(t_depth));
    let px = clamp(at, vec2<i32>(0), size - 1);
    let depth = textureLoad(t_depth, px, 0);
    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near = air.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    var r: Ray;
    r.dir = normalize(near.xyz / near.w);
    r.share = 1.0;
    // Reverse-Z: 0 where nothing was drawn.
    if depth > 0.0 {
        let p = air.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
        let d = length(p.xyz / p.w);
        r.share = 1.0 - exp(-max(d - AIR_START, 0.0) / AIR_REACH);
    }
    return r;
}

// 0..1, each sixteenth once in every 4x4 pixels, so that `fs_spread`'s
// 4x4 mean takes the pattern out again.
fn dither(p: vec2<u32>) -> f32 {
    var rows = array<vec4<f32>, 4>(
        vec4<f32>(0.0, 8.0, 2.0, 10.0),
        vec4<f32>(12.0, 4.0, 14.0, 6.0),
        vec4<f32>(3.0, 11.0, 1.0, 9.0),
        vec4<f32>(15.0, 7.0, 13.0, 5.0),
    );
    return (rows[p.y & 3u][p.x & 3u] + 0.5) / 16.0;
}

@fragment
fn fs_gather(in: AirOut) -> @location(0) vec4<f32> {
    let at = vec2<u32>(in.clip.xy);
    let ray = view_ray(vec2<i32>(at) * 2);
    if ray.share <= 0.0 {
        return vec4<f32>(0.0);
    }
    // Steps of equal light: close together near the eye, where the air
    // still sends most of its own.
    let first = dither(at);
    var lit = 0.0;
    for (var i = 0u; i < AIR_STEPS; i++) {
        let part = (f32(i) + first) / f32(AIR_STEPS) * ray.share;
        let d = AIR_START - AIR_REACH * log(1.0 - part);
        lit += air_lit(frame.eye.xyz + ray.dir * d, d);
    }
    return vec4<f32>(lit / f32(AIR_STEPS) * ray.share, ray.share, 0.0, 0.0);
}

// Twin of `air_phase` in air_light.rs.
fn air_phase(c: f32) -> f32 {
    let g2 = AIR_FORWARD * AIR_FORWARD;
    return pow((1.0 + g2) / (1.0 + g2 - 2.0 * AIR_FORWARD * c), 1.5);
}

@fragment
fn fs_spread(in: AirOut) -> @location(0) vec4<f32> {
    let ray = view_ray(vec2<i32>(in.clip.xy));
    if ray.share <= 0.0 {
        discard;
    }
    let last = vec2<i32>(textureDimensions(t_gathered)) - 1;
    let corner = vec2<i32>(floor(in.clip.xy * 0.5 - 0.5)) - 1;
    var sum = 0.0;
    var weight = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let g = textureLoad(t_gathered, clamp(corner + vec2<i32>(x, y), vec2<i32>(0), last), 0);
            // The lit share of a neighbour's ray, on this ray's length: a
            // neighbour of another length only counts where none is alike.
            let w = max(1.0 - abs(g.g - ray.share) / AIR_ALIKE, 0.001) * step(0.0001, g.g);
            sum += w * g.r / max(g.g, 0.0001);
            weight += w;
        }
    }
    if weight <= 0.0 {
        discard;
    }
    let light = sum / weight * ray.share * air_phase(dot(ray.dir, frame.to_sun.xyz));
    return vec4<f32>(air.color.rgb * light, 0.0);
}
