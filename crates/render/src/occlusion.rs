//! Ambient occlusion: corners, gaps and the inside of plants are darker,
//! since less light finds its way in.
//!
//! In screen space, from the depth buffer alone (the family of "scalable
//! ambient obscurance", McGuire and others, 2012): around each pixel other
//! pixels within [`OCCLUSION_REACH`] are looked at, and each one that stands
//! above the pixel's own surface takes light away, the steeper and the
//! nearer the more. What is farther off than the reach takes none, so a
//! person before a wall has no dark rim. Fog before a corner stays as it is.
//!
//! Measured on 17 pairs of photographs of the original with `bSAOEnable` on
//! and off (the Bannered Mare, Riverwood, Whiterun's stables): it darkens
//! the lit surface as a whole, sunlight and lamplight included, before the
//! weather's contrast. TODO(unverified): on the very brightest surfaces the
//! original's is weaker.
//!
//! `occlusion.wgsl` has the shader, `occlusion_gpu.rs` the passes.

use bytemuck::{Pod, Zeroable};

use crate::camera::FlyCamera;

/// Units around a point that can take its light.
pub const OCCLUSION_REACH: f32 = 50.0;
/// How strongly they do.
pub const OCCLUSION_STRENGTH: f32 = 2.6;
/// The sine by which something has to rise above a surface to count: bumps
/// and the edges between flat triangles do not.
pub const OCCLUSION_BIAS: f32 = 0.2;

/// The passes' uniform, mirrored by `Occlusion` in `occlusion.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct OcclusionUniform {
    /// Tangent of half the vertical field of view, aspect ratio, near plane.
    pub view: [f32; 4],
    /// Reach, strength, bias.
    pub values: [f32; 4],
    /// How much of the world's up is in the view's right, up and backward.
    pub rise: [f32; 4],
}

impl OcclusionUniform {
    pub fn new(camera: &FlyCamera, aspect: f32) -> OcclusionUniform {
        let (up, forward) = (camera.up(), camera.forward());
        OcclusionUniform {
            view: [(camera.fov_y / 2.0).tan(), aspect, camera.near, 0.0],
            values: [OCCLUSION_REACH, OCCLUSION_STRENGTH, OCCLUSION_BIAS, 0.0],
            rise: [forward.cross(up).z, up.z, -forward.z, 0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    /// The height of what is seen above the eye, from where it is in the
    /// view, however the head is turned.
    #[test]
    fn the_rise_gives_back_the_height() {
        let camera = FlyCamera {
            position: Vec3::new(10.0, -20.0, 30.0),
            yaw: 0.8,
            pitch: -0.6,
            roll: 0.7,
            ..FlyCamera::default()
        };
        let rise = Vec3::from_slice(&OcclusionUniform::new(&camera, 1.5).rise);
        for way in [Vec3::X * 70.0, Vec3::Y * 80.0, Vec3::new(5.0, -9.0, 60.0)] {
            let seen = camera.view().transform_point3(camera.position + way);
            assert!((seen.dot(rise) - way.z).abs() < 1e-3, "{way}");
        }
    }
}
