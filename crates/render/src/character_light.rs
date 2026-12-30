//! The character light: a white light of its own on creatures and on what they
//! wear, their weapons too, by day, at night and indoors, which nothing else gets.
//! What an idle has them hold (a mug) does not: photographed.
//!
//! ```text
//! strength = min(PER_BRIGHTNESS * brightness, MOST)
//! light    = strength * (max(dot(n, eye), 0) + BELOW * max(dot(n, FROM_BELOW), 0))
//! ```
//!
//! `n` is the surface's normal, `eye` points from it to the eye, `brightness`
//! is the mean of the frame before its image space, gamma encoded, as the
//! contrast's eye has it by now ([`crate::grade`]). `light` joins the
//! sun, the ambient and the lamps before the surface's colour; it has no
//! highlight and no shadow.
//!
//! **Where it is from** (rule 1a of this fork, not for upstream): that there
//! are two halves, the way of the second, and a strength with a ceiling that
//! is read from a texture are facts from Community Shaders
//! (`doodlum/skyrim-community-shaders`, `Lighting.hlsl`, GPL-3.0), the names of
//! its four numbers from CommonLibSSE-NG. No code of either is here.
//!
//! **Measured:** photographs of the original in frozen time with the light on
//! and off (console `cl on`, `cl off`), 24 views: a place at eleven hours, in
//! clouds and snow, looks all around it, and two halls. The strength (0.2 to 0.6)
//! follows the brightness of our own frame with a mean error of 0.042; one
//! strength for all of them has 0.102. The second half comes out at 0.2 to 0.6 of
//! the first in 19 fits, never below 0, and each fits better with it. As drawn,
//! the light is 0.89 to 1.27 times the original's in eight views, and the figure
//! is nearer the photograph with it in every one.
//!
//! TODO(unverified): what the original's texture holds (the mean brightness is
//! what fits); [`MOST`], about the strongest seen; whether the second half
//! turns with the camera; the first person's arms, which get it here.
//!
//! `shader.wgsl` has the light, `grade_gpu.rs` the brightness.

use glam::Vec3;

/// The light's strength for a frame of brightness 1.
pub const PER_BRIGHTNESS: f32 = 1.2;
/// The strongest it gets.
pub const MOST: f32 = 0.6;
/// The second half's strength, in the first's.
pub const BELOW: f32 = 0.35;
/// The way the second half comes from: below, a little from the north.
pub const FROM_BELOW: Vec3 = Vec3::new(0.0, 0.1644, -0.9864);
/// The brightness taken where no frame's is: a place without an image space,
/// and the first frame. About the middle of those measured.
pub const UNSEEN: f32 = 0.3;

/// The light on a surface with the unit normal `n`, `eye` toward the eye, in a
/// frame of mean `brightness`. The shader's twin.
pub fn light(n: Vec3, eye: Vec3, brightness: f32) -> f32 {
    let share = n.dot(eye).clamp(0.0, 1.0) + BELOW * n.dot(FROM_BELOW).clamp(0.0, 1.0);
    share * (brightness * PER_BRIGHTNESS).min(MOST)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_has_the_same_numbers() {
        let shader = include_str!("shader.wgsl");
        for (name, value) in [
            ("CREATURE_PER_BRIGHTNESS", PER_BRIGHTNESS),
            ("CREATURE_MOST", MOST),
            ("CREATURE_BELOW", BELOW),
        ] {
            let line = format!("const {name}: f32 = {value};");
            assert!(shader.contains(&line), "{line}");
        }
        let v = FROM_BELOW;
        let way = format!("vec3<f32>({:?}, {}, {});", v.x, v.y, v.z);
        assert!(shader.contains(&way), "{way}");
    }

    #[test]
    fn it_follows_the_brightness_up_to_a_ceiling() {
        let facing = |b| light(Vec3::X, Vec3::X, b);
        assert!((facing(0.1) - 0.12).abs() < 1e-6);
        assert_eq!(facing(0.9), MOST);
        // From the side nothing, from below the second half.
        assert_eq!(light(Vec3::Y, Vec3::X, 0.9), MOST * BELOW * FROM_BELOW.y);
        assert!(light(Vec3::NEG_Z, Vec3::X, 0.9) > 0.3 * MOST);
        assert_eq!(light(Vec3::Z, Vec3::X, 0.9), 0.0);
    }
}
