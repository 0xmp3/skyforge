//! Headless GPU check of the sun's shadows: what is shaded, by what, and
//! that the edges stay put when the camera moves. Needs a GPU (or a
//! software adapter); no game data:
//! `cargo test -p sky-render --test it shadows_gpu:: -- --ignored`

use glam::{Mat4, Vec3};
use sky_render::batch::{Batch, DrawItem, FramePlan, InstanceRaw, MaterialId, MeshId};
use sky_render::material::{AlphaCompare, AlphaTest, Material};
use sky_render::shadow::ShadowSettings;
use sky_render::{
    FlyCamera, Gpu, Indices, Lighting, Offscreen, PackedMesh, Renderer, ShadingSpace, SunShadows,
    Vertex,
};

const SIZE: u32 = 128;

/// A renderer, the ground (a white square, lit by the sun alone) and a
/// wall 200 units wide and high across the x axis, its foot at its origin.
struct Stage {
    gpu: Gpu,
    r: Renderer,
    ground: MeshId,
    wall: MeshId,
    white: MaterialId,
}

fn quad(corners: [Vec3; 4], normal: Vec3, alpha: u8) -> PackedMesh {
    let t = normal.any_orthonormal_vector();
    PackedMesh {
        vertices: corners
            .map(|p| Vertex {
                position: p.to_array(),
                normal: normal.to_array(),
                tangent: [t.x, t.y, t.z, 1.0],
                uv: [0.0; 2],
                color: [255, 255, 255, alpha],
            })
            .to_vec(),
        indices: Indices::new([0, 1, 2, 0, 2, 3], 4),
        bounds: None,
        transform: Mat4::IDENTITY,
    }
}

fn wall(alpha: u8) -> PackedMesh {
    let p = |y, z| Vec3::new(0.0, y, z);
    let corners = [
        p(-100.0, 0.0),
        p(100.0, 0.0),
        p(100.0, 200.0),
        p(-100.0, 200.0),
    ];
    quad(corners, Vec3::X, alpha)
}

/// The sun in the west (-X), 45 degrees up: the wall's shadow is as long
/// as it is high, toward +X.
fn to_sun() -> Vec3 {
    Vec3::new(-1.0, 0.0, 1.0).normalize()
}

impl Stage {
    fn new() -> Stage {
        let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
        let mut r = Renderer::new(&gpu, Offscreen::FORMAT, ShadingSpace::Gamma);
        assert!(r.shadows_supported());
        let p = |x: f32, y: f32| Vec3::new(x, y, 0.0) * 20_000.0;
        let corners = [p(-1.0, -1.0), p(1.0, -1.0), p(1.0, 1.0), p(-1.0, 1.0)];
        let ground = r.upload_mesh(&quad(corners, Vec3::Z, 255));
        let wall = r.upload_mesh(&wall(255));
        let white = r.add_material(&Material {
            two_sided: true,
            ..Material::default()
        });
        Stage {
            gpu,
            r,
            ground,
            wall,
            white,
        }
    }

    /// The red channel of the ground seen by `camera`, with `mesh` standing
    /// at `at`: in the shadow maps only, so that it covers nothing.
    fn see(
        &mut self,
        camera: &FlyCamera,
        (mesh, material): (MeshId, MaterialId),
        at: Vec3,
    ) -> Vec<u8> {
        let mut plan = FramePlan {
            instances: vec![InstanceRaw::new(Mat4::IDENTITY)],
            opaque: vec![Batch {
                mesh: self.ground,
                material: self.white,
                instances: 0..1,
                water: None,
            }],
            ..FramePlan::default()
        };
        let sun = SunShadows {
            settings: ShadowSettings::default(),
            to_sun: to_sun(),
        };
        plan.shadows.settings = sun.settings;
        let item = DrawItem {
            mesh,
            material,
            transform: Mat4::from_translation(at),
            blended: false,
            center: at,
            no_sort: false,
            emittance: None,
            water: None,
        };
        for cascade in sun.cascades(camera, 1.0) {
            plan.add_shadow_map(cascade, &[item], &[]);
        }
        let lighting = Lighting {
            sun_direction: -to_sun(),
            sun_color: Vec3::ONE,
            ambient: Vec3::splat(0.2),
            ..Lighting::default()
        };
        let target = Offscreen::new(&self.gpu.device, SIZE, SIZE, self.r.color_format());
        let view = (SIZE, SIZE);
        self.r.render(
            &target.view,
            view,
            camera,
            &lighting,
            &plan,
            wgpu::Color::BLACK,
        );
        let px = target
            .read_rgba8(&self.gpu.device, &self.gpu.queue)
            .expect("readback");
        px.chunks_exact(4).map(|p| p[0]).collect()
    }
}

fn centre(px: &[u8]) -> u8 {
    px[(SIZE / 2 * SIZE + SIZE / 2) as usize]
}

/// Straight down on `at` from `height` above it (as near as the pitch
/// goes).
fn over(at: Vec3, height: f32) -> FlyCamera {
    let mut c = FlyCamera::default();
    c.pitch = -FlyCamera::PITCH_LIMIT;
    c.position = at - c.forward() * height;
    c
}

/// Ambient 0.2 alone, and with the sun at 45 degrees on top.
const SHADED: u8 = 51;
const LIT: u8 = 231;

#[test]
#[ignore = "needs a GPU"]
fn the_wall_shades_the_ground_behind_it() {
    let mut s = Stage::new();
    let solid = (s.wall, s.white);
    let mut at = |x: f32| centre(&s.see(&over(Vec3::X * x, 300.0), solid, Vec3::ZERO));
    for (x, want) in [(-50.0, LIT), (100.0, SHADED), (180.0, SHADED), (230.0, LIT)] {
        let got = at(x);
        assert!(got.abs_diff(want) <= 2, "at {x}: {got}, not {want}");
    }
}

/// The wall stands behind the eye, out of view; its shadow falls before
/// it. And far off, seen by the wide map, but not past the distance.
#[test]
#[ignore = "needs a GPU"]
fn a_shadow_comes_from_out_of_view_and_ends_at_the_distance() {
    let mut s = Stage::new();
    let solid = (s.wall, s.white);
    let ahead = FlyCamera {
        position: Vec3::new(20.0, 0.0, 60.0),
        pitch: -45f32.to_radians(),
        ..FlyCamera::default()
    };
    assert!(centre(&s.see(&ahead, solid, Vec3::ZERO)).abs_diff(SHADED) <= 2);
    let mut from = |height| centre(&s.see(&over(Vec3::X * 100.0, height), solid, Vec3::ZERO));
    assert!(from(5000.0).abs_diff(SHADED) <= 2, "the wide map");
    let fading = from(7600.0);
    assert!(fading > SHADED + 20 && fading < LIT - 20, "{fading}");
    assert_eq!(from(9000.0), LIT);
}

/// What an alpha test cuts out lets the sun through, and a material that
/// casts nothing shades nothing.
#[test]
#[ignore = "needs a GPU"]
fn holes_and_shapes_that_cast_none_let_the_sun_through() {
    let mut s = Stage::new();
    let cut = Material {
        vertex_alpha: true,
        alpha: sky_render::material::AlphaState {
            test: Some(AlphaTest {
                func: AlphaCompare::Greater,
                threshold: 0.5,
            }),
            ..Default::default()
        },
        ..Material::default()
    };
    let leaves = s.r.add_material(&cut);
    let none = s.r.add_material(&Material {
        casts_shadows: false,
        ..Material::default()
    });
    let gone = s.r.upload_mesh(&wall(40));
    let camera = over(Vec3::X * 100.0, 300.0);
    let full = s.wall;
    let mut see = |mesh, material| centre(&s.see(&camera, (mesh, material), Vec3::ZERO));
    assert!(see(full, leaves).abs_diff(SHADED) <= 2);
    assert_eq!(see(gone, leaves), LIT);
    assert_eq!(see(full, none), LIT);
}

/// The camera moves by whole pixels of the ground: the picture moves with
/// it and the shadow's edges stay as they were.
#[test]
#[ignore = "needs a GPU"]
fn the_edges_stay_put_as_the_camera_moves() {
    let mut s = Stage::new();
    let solid = (s.wall, s.white);
    let at = Vec3::new(0.37, 0.21, 0.0);
    let height = 200.0;
    let base = over(Vec3::X * 100.0, height);
    // A step sideways moves the middle rows by whole pixels; the others not
    // quite, since the camera cannot look straight down.
    let pixel = 2.0 * height * (base.fov_y * 0.5).tan() / SIZE as f32;
    let first = s.see(&base, solid, at);
    let edge = first.iter().any(|&v| v == SHADED) && first.iter().any(|&v| v == LIT);
    assert!(edge, "the edge is in the picture");
    for steps in [1usize, 3, 10] {
        let mut c = base;
        c.position += c.right() * pixel * steps as f32;
        let now = s.see(&c, solid, at);
        let size = SIZE as usize;
        let rows = first.chunks(size).zip(now.chunks(size));
        let rows = rows.skip(size / 2 - 4).take(8);
        let most = rows
            .flat_map(|(a, b)| a[steps..].iter().zip(&b[..size - steps]))
            .map(|(a, b)| a.abs_diff(*b))
            .max();
        assert!(most <= Some(3), "{steps} pixels on: {most:?} levels off");
    }
}
