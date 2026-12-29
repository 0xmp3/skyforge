// Colour grade of the finished frame (`grade.rs` is the CPU twin): the
// frame, drawn into a texture, is copied to the target with the image
// space's saturation, tint, contrast, brightness and fade.

struct Grade {
    // Saturation, brightness, contrast, tint amount.
    grade: vec4<f32>,
    // rgb tint colour.
    tint: vec4<f32>,
    // rgb fade colour, a its share.
    fade: vec4<f32>,
    // x: exposure, y: 1 when contrast scales around the frame's mean, z: 1
    // when the frame is linear and graded gamma-encoded, w: how much of this
    // frame's mean the eye takes over.
    eye: vec4<f32>,
};

@group(0) @binding(0) var<uniform> grade: Grade;
@group(0) @binding(1) var t_frame: texture_2d<f32>;
// The brightness of the patches for `fs_mean`; for `fs_grade` one pixel, the
// frame's mean as the eye has it by now.
@group(0) @binding(2) var t_mean: texture_2d<f32>;
// The mean the eye had in the last frame.
@group(0) @binding(3) var t_last: texture_2d<f32>;

const LUMINANCE: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
// Pixels looked at for the frame's mean brightness: a grid of PATCH×PATCH in
// each of the PATCHES. In two steps, for one pixel looking at all of them
// keeps the whole frame waiting.
const PATCHES: vec2<u32> = vec2<u32>(16u, 9u);
const PATCH: u32 = 6u;

struct GradeOut {
    @builtin(position) clip: vec4<f32>,
};

fn encoded(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

fn decoded(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// The pixel of the frame the grade works on.
fn frame_at(at: vec2<i32>) -> vec4<f32> {
    let c = textureLoad(t_frame, at, 0);
    return vec4<f32>(select(c.rgb, encoded(c.rgb), grade.eye.z > 0.5), c.a);
}

// The mean luminance of one patch of the frame, from an even grid of pixels.
@fragment
fn fs_patch(in: GradeOut) -> @location(0) vec4<f32> {
    let size = textureDimensions(t_frame);
    let first = vec2<u32>(in.clip.xy) * PATCH;
    var sum = 0.0;
    for (var y = 0u; y < PATCH; y++) {
        for (var x = 0u; x < PATCH; x++) {
            let look = first + vec2<u32>(x, y);
            let at = (look * 2u + 1u) * size / (PATCHES * PATCH * 2u);
            sum += dot(frame_at(vec2<i32>(at)).rgb, LUMINANCE);
        }
    }
    return vec4<f32>(sum / f32(PATCH * PATCH), 0.0, 0.0, 1.0);
}

@vertex
fn vs_grade(@builtin(vertex_index) i: u32) -> GradeOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: GradeOut;
    o.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

// The mean the eye has after this frame.
@fragment
fn fs_mean() -> @location(0) vec4<f32> {
    var sum = 0.0;
    for (var y = 0u; y < PATCHES.y; y++) {
        for (var x = 0u; x < PATCHES.x; x++) {
            sum += textureLoad(t_mean, vec2<u32>(x, y), 0).r;
        }
    }
    let mean = sum / f32(PATCHES.x * PATCHES.y);
    let last = textureLoad(t_last, vec2<i32>(0), 0).r;
    return vec4<f32>(mix(last, mean, grade.eye.w), 0.0, 0.0, 1.0);
}

// What contrast scales around: the saturation keeps the mean, the tint
// scales it.
fn contrast_around() -> f32 {
    if grade.eye.y < 0.5 {
        return 0.5;
    }
    let tinted = mix(1.0, dot(grade.tint.rgb, LUMINANCE), grade.grade.w);
    return textureLoad(t_mean, vec2<i32>(0), 0).r * tinted * grade.eye.x;
}

@fragment
fn fs_grade(in: GradeOut) -> @location(0) vec4<f32> {
    let src = frame_at(vec2<i32>(in.clip.xy));
    var c = src.rgb;
    let grey = dot(c, LUMINANCE);
    c = mix(vec3<f32>(grey), c, grade.grade.x);
    // The tint: a share of the pixel becomes its luminance in the tint's
    // colour.
    c = mix(c, grey * grade.tint.rgb, grade.grade.w);
    c *= grade.eye.x;
    let around = contrast_around();
    c = ((c - around) * grade.grade.z + around) * grade.grade.y;
    c = mix(max(c, vec3<f32>(0.0)), grade.fade.rgb, grade.fade.a);
    return vec4<f32>(select(c, decoded(c), grade.eye.z > 0.5), src.a);
}
