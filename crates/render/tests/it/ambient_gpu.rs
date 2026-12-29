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

/// The ambient of `a_face_takes_the_ambient_colour_travelling_toward_it`, for
/// the blade below.
fn six_colours() -> Lighting {
    Lighting {
        sun_color: Vec3::ZERO,
        ambient_cube: Some([
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
        ]),
        ..Lighting::default()
    }
}

/// A plant: a big square under the camera whose corners have `normal`.
struct Plant {
    normal: [f32; 3],
    node: [[f32; 3]; 3],
    yaw: f32,
    scale: [f32; 2],
    up: [f32; 3],
}

impl Plant {
    fn new(normal: [f32; 3]) -> Plant {
        Plant {
            normal,
            node: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            yaw: 0.0,
            scale: [1.0; 2],
            up: [0.0, 0.0, 1.0],
        }
    }

    fn seen(&self) -> [u8; 3] {
        let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
        let mut r = Renderer::new(&gpu, Offscreen::FORMAT, ShadingSpace::Gamma);
        let p = |x: f32, y: f32| [x, y, 0.0];
        let mesh = sky_nif::Mesh {
            positions: vec![p(-2e3, -2e3), p(2e3, -2e3), p(2e3, 2e3), p(-2e3, 2e3)],
            normals: vec![self.normal; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Default::default()
        };
        let mut model = Model::from_meshes([(mesh, Material::default())]).expect("model");
        model.shapes[0].mesh.transform =
            Mat4::from_mat3(glam::Mat3::from_cols_array_2d(&self.node));
        r.add_grass_model("g.nif", &model);
        let white = [1.0; 3];
        let one = GrassInstance::new([0.0; 3], self.yaw, self.scale, 0.0, self.up, 0.0, white);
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
        shoot(&mut r, &gpu, &six_colours(), &camera, &FramePlan::default())
    }
}

/// What a surface facing `n` takes: the colours by the squared normal.
fn ambient(n: Vec3) -> [u8; 3] {
    let cube = six_colours().ambient_cube.expect("cube");
    let n = n.normalize();
    let side = |v: f32, minus: usize| if v >= 0.0 { minus + 1 } else { minus };
    let c = cube[side(n.x, 0)] * n.x * n.x
        + cube[side(n.y, 2)] * n.y * n.y
        + cube[side(n.z, 4)] * n.z * n.z;
    c.to_array().map(|c| (c * 255.0).round() as u8)
}

fn takes(plant: &Plant, n: Vec3) {
    let (got, want) = (plant.seen(), ambient(n));
    let off = got.iter().zip(want).map(|(a, b)| a.abs_diff(b)).max();
    assert!(off <= Some(3), "{n}: {got:?}, not {want:?}");
}

/// Grass takes the ambient light its model's normals ask for, turned, leaned
/// and stretched with the plant, and not the sky's from above.
#[test]
#[ignore = "needs a GPU"]
fn a_blade_takes_the_ambient_of_its_own_normal() {
    takes(&Plant::new([0.0, 0.0, -1.0]), Vec3::NEG_Z);
    let blade = [0.0, 0.86, -0.51];
    takes(&Plant::new(blade), Vec3::from_array(blade));
    let turned = Plant {
        yaw: std::f32::consts::FRAC_PI_2,
        ..Plant::new([0.8, 0.0, -0.6])
    };
    takes(&turned, Vec3::new(0.0, 0.8, -0.6));
    // Half as high again: the normal turns to the side.
    let tall = Plant {
        scale: [1.0, 1.5],
        ..Plant::new(blade)
    };
    takes(&tall, Vec3::new(0.0, 0.86, -0.51 / 1.5));
    // Leaning to the east by about 37 degrees, its up is the slope's.
    let leaning = Plant {
        up: [0.6, 0.0, 0.8],
        ..Plant::new([0.0, 0.0, 1.0])
    };
    takes(&leaning, Vec3::new(0.6, 0.0, 0.8));
    // A shape its node turns a quarter about the up axis.
    let node = Plant {
        node: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ..Plant::new([1.0, 0.0, 0.0])
    };
    takes(&node, Vec3::Y);
}
