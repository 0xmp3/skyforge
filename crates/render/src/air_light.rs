//! Light in the air ("volumetric lighting"): the sunlight or moonlight that
//! the air between the eye and what it sees sends toward the eye.
//!
//! Single scattering in even air: of a view ray `d` units long, the air
//! sends `T = 1 - exp(-(d - AIR_START) / AIR_REACH)` of all it can send, less what
//! lies in the sun's shadow. Times the colour of the light, the weather's
//! intensity and a phase function (Henyey and Greenstein's)
//! this is added to the frame before the image space grades it.
//!
//! The start, the reach, the strength and the forward share are measured:
//! photographs of the original from two places at five hours each, with
//! `bVolumetricLightingEnable` on and off. The weather's intensity (2 by
//! day, 4 at sunrise and sunset, 3 at night in clear weather) holds between
//! them: far off, the light added comes to 0.75 to 1.2 of the original's,
//! depending on the place and the hour. TODO(unverified): other weathers, what the record's phase function
//! fields do (they differ little), its density, wind and range (the same in
//! every shipped record).
//!
//! The frame clips at 1 before the grade, so a sky the air makes brighter
//! than that loses some of its hue (toward the sun at dusk).
//!
//! `air_light.wgsl` has the shader, `air_light_gpu.rs` the passes.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::camera::FlyCamera;
use crate::lights::ShadingSpace;

/// Units from the eye before the air sends any light.
pub const AIR_START: f32 = 250.0;
/// Units over which the air sends 1 - 1/e of what is left to send.
pub const AIR_REACH: f32 = 1150.0;
/// What an endless ray across the light sends, for an intensity of 1.
pub const AIR_STRENGTH: f32 = 0.135;
/// Henyey-Greenstein's g: a little more light comes from around the sun
/// than from the other side.
pub const AIR_FORWARD: f32 = 0.15;

/// The share of all the light of its ray that the air sends over the first
/// `distance` units, in the open. Twin of `air_share` in `air_light.wgsl`.
pub fn air_share(distance: f32) -> f32 {
    1.0 - (-(distance - AIR_START).max(0.0) / AIR_REACH).exp()
}

/// How much more the air sends when the view is at an angle of cosine
/// `cos` to the light than when it is across it. Twin of `air_phase`.
pub fn air_phase(cos: f32) -> f32 {
    let g = AIR_FORWARD;
    ((1.0 + g * g) / (1.0 + g * g - 2.0 * g * cos)).powf(1.5)
}

/// The passes' uniform, mirrored by `Air` in `air_light.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct AirUniform {
    /// From the frame to positions around the eye, not in the world: far
    /// from the world's middle those would be too coarse for a direction.
    pub inv_view_proj: [[f32; 4]; 4],
    /// rgb the light an endless ray across the sun sends.
    pub color: [f32; 4],
}

impl AirUniform {
    /// `light`: the light's colour times the intensity.
    pub fn new(camera: &FlyCamera, aspect: f32, light: Vec3, space: ShadingSpace) -> AirUniform {
        let at_the_middle = FlyCamera {
            position: Vec3::ZERO,
            ..*camera
        };
        let view_proj = at_the_middle.view_projection(aspect);
        AirUniform {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            // What is added is a colour on the screen, so the strength goes
            // in before a linear frame converts it.
            color: space.color(light * AIR_STRENGTH).extend(0.0).to_array(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Photographed: the red the air adds by distance, as a share of what
    /// it adds far off (the road at 15:00).
    #[test]
    fn the_air_fills_with_light_as_photographed() {
        assert_eq!(air_share(200.0), 0.0);
        for (d, seen) in [
            (374.0, 7.0),
            (533.0, 15.0),
            (731.0, 20.0),
            (1067.0, 30.0),
            (2577.0, 54.0),
            (2781.0, 57.0),
            (8321.0, 63.0),
        ] {
            let (ours, seen) = (air_share(d), seen / 63.0);
            assert!((ours - seen).abs() < 0.07, "{ours} against {seen} at {d}");
        }
        assert_eq!(air_share(f32::INFINITY), 1.0);
    }

    #[test]
    fn the_air_is_a_little_brighter_toward_the_light() {
        assert_eq!(air_phase(0.0), 1.0);
        let at = |deg: f32| air_phase(deg.to_radians().cos());
        let toward = at(20.0) / at(68.0);
        assert!((1.25..1.45).contains(&toward), "{toward}");
        assert!(at(0.0) > at(20.0) && at(180.0) < 1.0 && at(180.0) > 0.6);
    }

    /// Where the camera stands does not change the rays, however far out.
    #[test]
    fn the_rays_do_not_depend_on_the_place() {
        let at = |position| {
            let camera = FlyCamera {
                position,
                yaw: 1.0,
                pitch: -0.3,
                ..FlyCamera::default()
            };
            AirUniform::new(&camera, 1.5, Vec3::ONE, ShadingSpace::Gamma)
        };
        assert_eq!(at(Vec3::ZERO), at(Vec3::new(-229_376.0, 200_704.0, 9000.0)));
    }

    /// Over black and at full strength (a ray without end), a linear frame
    /// shows the same light as a gamma one; along the way it shows more.
    #[test]
    fn linear_shading_adds_the_same_light() {
        let light = Vec3::new(4.0, 2.0, 1.0);
        let color = |space| AirUniform::new(&FlyCamera::default(), 1.0, light, space).color[0];
        let (gamma, linear) = (color(ShadingSpace::Gamma), color(ShadingSpace::Linear));
        assert_eq!(gamma, 4.0 * AIR_STRENGTH);
        let shown = 1.055 * linear.powf(1.0 / 2.4) - 0.055;
        assert!((shown - gamma).abs() < 1e-3, "{shown} against {gamma}");
    }

    #[test]
    fn the_shader_has_the_same_numbers() {
        let src = include_str!("air_light.wgsl");
        for (name, v) in [
            ("AIR_START", AIR_START),
            ("AIR_REACH", AIR_REACH),
            ("AIR_FORWARD", AIR_FORWARD),
        ] {
            let line = format!("const {name}: f32 = {v:?};");
            assert!(src.contains(&line), "{line}");
        }
    }
}
