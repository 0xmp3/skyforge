//! Headless GPU check of the directional ambient: which of its six colours
//! lights a surface by the way it faces (#379). Needs a GPU (or a software
//! adapter); no game data:
//! `cargo test -p sky-render --test it ambient_gpu:: -- --ignored`

use glam::{Mat4, Vec3};
use sky_render::batch::{Batch, FramePlan, InstanceRaw};
use sky_render::material::Material;
use sky_render::{
    Aabb, FlyCamera, Gpu, GrassBatch, GrassInstance, Indices, Lighting, Model, Offscreen,
    PackedMesh, Renderer, ShadingSpace, Vertex,
};

const SIZE: u32 = 16;

/// A white square under the camera whose vertices all carry `normal`,
/// whatever the way it is laid out; the centre pixel.
fn lit(r: &mut Renderer, gpu: &Gpu, lighting: &Lighting, normal: Vec3) -> [u8; 3] {
    let t = normal.any_orthonormal_vector();
    let v = |x: f32, y: f32| Vertex {
        position: [x, y, 0.0],
        normal: normal.to_array(),
        tangent: [t.x, t.y, t.z, 1.0],
        uv: [0.0, 0.0],
        color: [255; 4],
    };
    let mesh = r.upload_mesh(&PackedMesh {
        vertices: vec![
            v(-500.0, -500.0),
            v(500.0, -500.0),
            v(500.0, 500.0),
            v(-500.0, 500.0),
        ],
        indices: Indices::new([0, 1, 2, 0, 2, 3], 4),
        bounds: None,
        transform: Mat4::IDENTITY,
    });
    let material = r.add_material(&Material {
        vertex_colors: true,
        two_sided: true,
        ..Material::default()
    });
    let plan = FramePlan {
        instances: vec![InstanceRaw::new(Mat4::IDENTITY)],
        opaque: vec![Batch {
            mesh,
            material,
            instances: 0..1,
            water: None,
        }],
        ..FramePlan::default()
    };
    let camera = FlyCamera {
        position: Vec3::new(0.0, 0.0, 100.0),
        pitch: -89f32.to_radians(),
        ..FlyCamera::default()
    };
    shoot(r, gpu, lighting, &camera, &plan)
}

/// The centre pixel of `plan` seen by `camera`.
fn shoot(
    r: &mut Renderer,
    gpu: &Gpu,
    lighting: &Lighting,
    camera: &FlyCamera,
    plan: &FramePlan,
) -> [u8; 3] {
    let target = Offscreen::new(&gpu.device, SIZE, SIZE, r.color_format());
    r.render(
        &target.view,
        (SIZE, SIZE),
        camera,
        lighting,
        plan,
        wgpu::Color::BLACK,
    );
    let px = target
        .read_rgba8(&gpu.device, &gpu.queue)
        .expect("readback");
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    [px[i], px[i + 1], px[i + 2]]
}

/// Each colour is named for the way its light travels, so it lights the
/// faces turned the other way: `Z-`, the light from the sky, the floors.
#[test]
#[ignore = "needs a GPU"]
fn a_face_takes_the_ambient_colour_travelling_toward_it() {
    let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
    let mut r = Renderer::new(&gpu, Offscreen::FORMAT, ShadingSpace::Gamma);
    // In the file's order: X+, X-, Y+, Y-, Z+, Z-.
    let cube = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
    ];
    let lighting = Lighting {
        sun_color: Vec3::ZERO,
        ambient_cube: Some(cube),
        ..Lighting::default()
    };
    for (normal, face) in [
        (Vec3::X, 1),
        (Vec3::NEG_X, 0),
        (Vec3::Y, 3),
        (Vec3::NEG_Y, 2),
        (Vec3::Z, 5),
        (Vec3::NEG_Z, 4),
    ] {
        let px = lit(&mut r, &gpu, &lighting, normal);
        let want = cube[face].to_array().map(|c| c > 0.5);
        assert_eq!(px.map(|c| c > 64), want, "{normal}: {px:?}");
    }
    assert_eq!(lighting.ambient_up(), cube[5]);
}

/// Grass takes the ambient light its model's normals ask for, turned with
/// the plant, and not the sky's from above.
#[test]
#[ignore = "needs a GPU"]
fn a_blade_takes_the_ambient_of_its_own_normal() {
    let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
    let cube = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
    ];
    let lighting = Lighting {
        sun_color: Vec3::ZERO,
        ambient_cube: Some(cube),
        ..Lighting::default()
    };
    // The model's normal, the plant's turn and the face of the cube.
    let quarter = std::f32::consts::FRAC_PI_2;
    for (normal, yaw, face) in [
        ([0.0, 0.0, -1.0], 0.0, 4),
        ([1.0, 0.0, 0.0], 0.0, 1),
        ([1.0, 0.0, 0.0], quarter, 3),
    ] {
        let mut r = Renderer::new(&gpu, Offscreen::FORMAT, ShadingSpace::Gamma);
        let p = |x: f32, y: f32| [x, y, 0.0];
        let mesh = sky_nif::Mesh {
            positions: vec![p(-2e3, -2e3), p(2e3, -2e3), p(2e3, 2e3), p(-2e3, 2e3)],
            normals: vec![normal; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Default::default()
        };
        let model = Model::from_meshes([(mesh, Material::default())]).expect("model");
        r.add_grass_model("g.nif", &model);
        let up = [0.0, 0.0, 1.0];
        let one = GrassInstance::new([0.0; 3], yaw, [1.0; 2], 0.0, up, 0.0, [1.0; 3]);
        let batch = GrassBatch {
            model: "g.nif".into(),
            instances: vec![one],
        };
        let bounds = Aabb {
            min: Vec3::splat(-5e3),
            max: Vec3::splat(5e3),
        };
        r.upload_grass(&batch, bounds);
        let camera = FlyCamera {
            position: Vec3::new(0.0, 0.0, 100.0),
            pitch: -89f32.to_radians(),
            ..FlyCamera::default()
        };
        let px = shoot(&mut r, &gpu, &lighting, &camera, &FramePlan::default());
        let want = cube[face].to_array().map(|c| c > 0.5);
        assert_eq!(px.map(|c| c > 64), want, "{normal:?} at {yaw}: {px:?}");
    }
}
