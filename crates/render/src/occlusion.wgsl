// Ambient occlusion; what it models is in occlusion.rs. The `Frame`
// declaration and `apply_fog` come before this (`occlusion_source`).
//
// `fs_occlude` looks around each pixel in the depth buffer, `fs_darken`
// smooths that and darkens the frame by it, all but the fog in it.

struct Occlusion {
    // x: tangent of half the vertical field of view, y: aspect ratio, z: near
    // plane.
    view: vec4<f32>,
    // x: reach, y: strength, z: how much steeper than its surface something
    // has to stand to count.
    values: vec4<f32>,
    // How much of the world's up is in the view's x, y and z.
    rise: vec4<f32>,
};
@group(1) @binding(0) var<uniform> occlusion: Occlusion;
@group(1) @binding(1) var t_depth: texture_depth_2d;
@group(1) @binding(2) var t_occluded: texture_2d<f32>;

const LOOKS: u32 = 12u;
// How far apart in depth, by share, pixels may be to be smoothed together.
const ALIKE: f32 = 0.02;
// The widest look around, as a share of the frame's height.
const WIDEST: f32 = 0.25;

struct OccOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_occlusion(@builtin(vertex_index) i: u32) -> OccOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: OccOut;
    o.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

fn depth_at(p: vec2<i32>, size: vec2<i32>) -> f32 {
    return textureLoad(t_depth, clamp(p, vec2<i32>(0), size - 1), 0);
}

// Where pixel `p` is, seen from the eye: x right, y up, z toward the viewer.
// Reverse-Z without a far plane: the distance ahead is near / depth.
fn seen_at(p: vec2<i32>, size: vec2<i32>) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), size - 1);
    let ahead = occlusion.view.z / max(depth_at(q, size), 1e-7);
    let ndc = (vec2<f32>(q) + 0.5) / vec2<f32>(size) * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    let t = occlusion.view.x;
    return vec3<f32>(ndc.x * t * occlusion.view.y, ndc.y * t, -1.0) * ahead;
}

// 0..1, each sixteenth once in every 4x4 pixels, so that `fs_darken`'s 4x4
// mean takes the pattern out again.
fn dither(p: vec2<i32>) -> f32 {
    var rows = array<vec4<f32>, 4>(
        vec4<f32>(0.0, 8.0, 2.0, 10.0),
        vec4<f32>(12.0, 4.0, 14.0, 6.0),
        vec4<f32>(3.0, 11.0, 1.0, 9.0),
        vec4<f32>(15.0, 7.0, 13.0, 5.0),
    );
    return (rows[u32(p.y) & 3u][u32(p.x) & 3u] + 0.5) / 16.0;
}

// The step from pixel `p`, seen at `at`, by `one` to the neighbour that is
// nearer in depth: across an edge it stays on the surface. At the frame's
// border there is only the one inside.
fn along(p: vec2<i32>, at: vec3<f32>, one: vec2<i32>, size: vec2<i32>) -> vec3<f32> {
    let a = at - seen_at(p - one, size);
    let b = seen_at(p + one, size) - at;
    let first = any(p - one < vec2<i32>(0));
    let last = any(p + one >= size);
    return select(b, a, last || (!first && abs(a.z) < abs(b.z)));
}

@fragment
fn fs_occlude(in: OccOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(t_depth));
    let p = vec2<i32>(in.clip.xy);
    if depth_at(p, size) <= 0.0 {
        return vec4<f32>(0.0);
    }
    let at = seen_at(p, size);
    let right = along(p, at, vec2<i32>(1, 0), size);
    let down = along(p, at, vec2<i32>(0, 1), size);
    let crossed = cross(down, right);
    let n = crossed / max(length(crossed), 1e-9);
    let reach = occlusion.values.x;
    let high = f32(size.y);
    // The reach on the screen, in pixels.
    let wide = min(reach * high * 0.5 / (occlusion.view.x * -at.z), high * WIDEST);
    if wide < 1.0 {
        return vec4<f32>(0.0);
    }
    let turn = dither(p);
    var sum = 0.0;
    for (var i = 0u; i < LOOKS; i++) {
        // A spiral out to the reach, evenly in distance.
        let a = 6.2831853 * (f32(i) * 0.618034 + turn);
        let r = wide * (f32(i) + 0.5) / f32(LOOKS);
        let q = p + vec2<i32>(round(vec2<f32>(cos(a), sin(a)) * max(r, 1.0)));
        let v = seen_at(q, size) - at;
        let d2 = dot(v, v);
        let steep = dot(v, n) / sqrt(d2 + 1e-3) - occlusion.values.z;
        sum += max(steep, 0.0) * max(1.0 - d2 / (reach * reach), 0.0);
    }
    return vec4<f32>(min(occlusion.values.y * sum / f32(LOOKS), 1.0), 0.0, 0.0, 0.0);
}

@fragment
fn fs_darken(in: OccOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(t_depth));
    let p = vec2<i32>(in.clip.xy);
    let depth = depth_at(p, size);
    if depth <= 0.0 {
        discard;
    }
    var sum = 0.0;
    var weight = 0.0;
    for (var y = -2; y < 2; y++) {
        for (var x = -2; x < 2; x++) {
            let q = clamp(p + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            let w = max(1.0 - abs(depth_at(q, size) / depth - 1.0) / ALIKE, 0.0);
            sum += w * textureLoad(t_occluded, q, 0).r;
            weight += w;
        }
    }
    var left = 1.0 - sum / max(weight, 1e-3);
    // Measured on the colours of the screen.
    if frame.counts.y == 1u {
        left = pow(left, 2.2);
    }
    // The blend is this colour plus the frame times this alpha. The fog before
    // the surface is not darkened: its part of the frame is given back.
    // It goes by the distance and, from under water, the height.
    let at = seen_at(p, size);
    let up = dot(at, occlusion.rise.xyz);
    let level = sqrt(max(dot(at, at) - up * up, 0.0));
    let world = frame.eye.xyz + vec3<f32>(level, 0.0, up);
    return vec4<f32>(apply_fog(vec3<f32>(0.0), world) * (1.0 - left), left);
}
