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
    // x: exposure, y: 1 when contrast scales around the frame's mean.
    eye: vec4<f32>,
};

@group(0) @binding(0) var<uniform> grade: Grade;
@group(0) @binding(1) var t_frame: texture_2d<f32>;

const LUMINANCE: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
// Pixels looked at for the frame's mean brightness, across and down.
const LOOKS: vec2<u32> = vec2<u32>(96u, 54u);

struct GradeOut {
    @builtin(position) clip: vec4<f32>,
    // What contrast scales around.
    @location(0) @interpolate(flat) around: f32,
};

// The mean luminance of the frame, from an even grid of its pixels.
fn frame_mean() -> f32 {
    let size = textureDimensions(t_frame);
    var sum = 0.0;
    for (var y = 0u; y < LOOKS.y; y++) {
        for (var x = 0u; x < LOOKS.x; x++) {
            let at = (vec2<u32>(x, y) * 2u + 1u) * size / (LOOKS * 2u);
            sum += dot(textureLoad(t_frame, at, 0).rgb, LUMINANCE);
        }
    }
    return sum / f32(LOOKS.x * LOOKS.y);
}

@vertex
fn vs_grade(@builtin(vertex_index) i: u32) -> GradeOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: GradeOut;
    o.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    o.around = 0.5;
    if grade.eye.y > 0.5 {
        // The saturation keeps the mean, the tint scales it.
        let tinted = mix(1.0, dot(grade.tint.rgb, LUMINANCE), grade.grade.w);
        o.around = frame_mean() * tinted * grade.eye.x;
    }
    return o;
}

@fragment
fn fs_grade(in: GradeOut) -> @location(0) vec4<f32> {
    let src = textureLoad(t_frame, vec2<i32>(in.clip.xy), 0);
    var c = src.rgb;
    let grey = dot(c, LUMINANCE);
    c = mix(vec3<f32>(grey), c, grade.grade.x);
    // The tint: a share of the pixel becomes its luminance in the tint's
    // colour.
    c = mix(c, grey * grade.tint.rgb, grade.grade.w);
    c *= grade.eye.x;
    c = ((c - in.around) * grade.grade.z + in.around) * grade.grade.y;
    c = mix(max(c, vec3<f32>(0.0)), grade.fade.rgb, grade.fade.a);
    return vec4<f32>(c, src.a);
}
