//! Headless GPU check of the landscape's textures: how layers add up, and
//! which way the textures and their bumps lie. Needs a GPU (or a software
//! adapter); no game data:
//! `cargo test -p sky-render --test it terrain_gpu:: -- --ignored`

use glam::{Vec2, Vec3};
use sky_render::batch::FramePlan;
use sky_render::terrain::{
    CELL_GRID, QUAD_GRID, TILES_PER_CELL, TerrainInput, TerrainLayer, TerrainQuadInput,
    TerrainTexture, build_terrain,
};
use sky_render::{FlyCamera, Gpu, Lighting, Offscreen, Renderer, ShadingSpace};

use crate::materials_gpu::image;

const SIZE: u32 = 16;
/// The ambient light from below and from above, the south and the north.
const UP: f32 = 0.3;
const SOUTH: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const NORTH: Vec3 = Vec3::new(0.0, 0.0, 1.0);

/// The pixel straight below the eye over `at` on a flat cell whose four
/// quadrants have `base` and `layers` of it at full strength.
fn below(at: Vec2, base: &TerrainTexture, layers: usize) -> [u8; 3] {
    let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
    let mut r = Renderer::new(&gpu, Offscreen::FORMAT, ShadingSpace::Gamma);
    // The top half red, the bottom half blue.
    let halves = image(8, 8, |_, y| {
        if y < 4 {
            [255, 0, 0, 255]
        } else {
            [0, 0, 255, 255]
        }
    });
    r.upload_texture("halves", &halves).expect("upload");
    // Every bump leans toward +v, the bottom of the texture.
    r.upload_texture("bumps", &image(4, 4, |_, _| [128, 255, 128, 255]))
        .expect("upload");
    r.upload_texture("white", &image(4, 4, |_, _| [255; 4]))
        .expect("upload");
    let layer = TerrainLayer {
        texture: base.clone(),
        opacity: vec![1.0; QUAD_GRID * QUAD_GRID],
    };
    let mesh = build_terrain(&TerrainInput {
        origin: Vec2::ZERO,
        heights: vec![0.0; CELL_GRID * CELL_GRID],
        normals: None,
        colors: None,
        quadrants: std::array::from_fn(|_| TerrainQuadInput {
            base: base.clone(),
            layers: vec![layer.clone(); layers],
            hidden: false,
        }),
    });
    for q in &mesh.quads {
        r.upload_terrain(q);
    }
    let up = Vec3::splat(UP);
    let lighting = Lighting {
        sun_color: Vec3::ZERO,
        ambient_cube: Some([SOUTH, SOUTH, SOUTH, NORTH, up, up]),
        ..Lighting::default()
    };
    let camera = FlyCamera {
        position: at.extend(100.0),
        pitch: -89f32.to_radians(),
        ..FlyCamera::default()
    };
    let target = Offscreen::new(&gpu.device, SIZE, SIZE, r.color_format());
    let (size, black) = ((SIZE, SIZE), wgpu::Color::BLACK);
    let plan = FramePlan::default();
    r.render(&target.view, size, &camera, &lighting, &plan, black);
    let px = target
        .read_rgba8(&gpu.device, &gpu.queue)
        .expect("readback");
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    [px[i], px[i + 1], px[i + 2]]
}

fn texture(diffuse: &str, normal: Option<&str>) -> TerrainTexture {
    TerrainTexture {
        diffuse: diffuse.to_owned(),
        normal: normal.map(str::to_owned),
    }
}

/// Two layers at full strength are twice as bright as one, and as flat: the
/// ambient light from the sides has none of the colour from above.
#[test]
#[ignore = "needs a GPU"]
fn full_layers_add_up_and_stay_flat() {
    let at = Vec2::new(1000.0, 1000.0);
    for (layers, times) in [(0, 1.0), (1, 1.0), (2, 2.0)] {
        let want = (255.0 * UP * times).round() as u8;
        let got = below(at, &texture("white", None), layers);
        assert!(
            got.iter().all(|v| v.abs_diff(want) <= 3),
            "{layers}: {got:?}"
        );
    }
}

/// A texture's top half lies in the south of its square.
#[test]
#[ignore = "needs a GPU"]
fn the_top_of_a_texture_faces_south() {
    let side = 4096.0 / TILES_PER_CELL;
    let halves = texture("halves", None);
    let [red, _, blue] = below(Vec2::new(1000.0, side * 0.25), &halves, 0);
    assert!(red > 60 && blue < 10, "south: {red} {blue}");
    let [red, _, blue] = below(Vec2::new(1000.0, side * 0.75), &halves, 0);
    assert!(red < 10 && blue > 60, "north: {red} {blue}");
}

/// Bumps that lean toward the bottom of the texture lean north.
#[test]
#[ignore = "needs a GPU"]
fn bumps_turn_with_their_texture() {
    let at = Vec2::new(1000.0, 1000.0);
    for layers in [0, 2] {
        let [red, _, blue] = below(at, &texture("white", Some("bumps")), layers);
        assert!(blue > 200 && red < 60, "{layers}: {red} {blue}");
    }
}
