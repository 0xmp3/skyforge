//! Headless GPU check of the directional ambient: which of its six colours
//! lights a surface by the way it faces (#379). Needs a GPU (or a software
//! adapter); no game data:
//! `cargo test -p sky-render --test it ambient_gpu:: -- --ignored`

use glam::{Mat4, Vec3};
use sky_render::batch::{Batch, FramePlan, InstanceRaw};
use sky_render::material::{AlphaBlend, AlphaState, BlendFactor, Material};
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
    yaw: f32,
    up: [f32; 3],
    tint: f32,
}

impl Plant {
    fn new(normal: [f32; 3]) -> Plant {
        Plant {
            normal,
            yaw: 0.0,
            up: [0.0, 0.0, 1.0],
            tint: 1.0,
        }
    }

    fn seen(&self, lighting: &Lighting) -> [u8; 3] {
        let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
        let mut r = Renderer::new(&gpu, Offscreen::FORMAT, ShadingSpace::Gamma);
        let p = |x: f32, y: f32| [x, y, 0.0];
        let mesh = sky_nif::Mesh {
            positions: vec![p(-2e3, -2e3), p(2e3, -2e3), p(2e3, 2e3), p(-2e3, 2e3)],
            normals: vec![self.normal; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Default::default()
        };
        let model = Model::from_meshes([(mesh, Material::default())]).expect("model");
        r.add_grass_model("g.nif", &model);
        let tint = [self.tint; 3];
        let one = GrassInstance::new([0.0; 3], self.yaw, [1.0; 2], 0.0, self.up, 0.0, tint);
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
        shoot(&mut r, &gpu, lighting, &camera, &FramePlan::default())
    }
}

fn near(got: [u8; 3], want: Vec3) {
    let want = want.to_array().map(|c| (c * 255.0).round() as u8);
    let off = got.iter().zip(want).map(|(a, b)| a.abs_diff(b)).max();
    assert!(off <= Some(3), "{got:?}, not {want:?}");
}

/// Grass takes the mean of the ambient light from all sides, whatever way its
/// model's normals point and the plant is turned or leans.
#[test]
#[ignore = "needs a GPU"]
fn a_blade_takes_the_ambient_from_all_sides() {
    let light = six_colours();
    let mean = light.ambient_cube.expect("cube").iter().sum::<Vec3>() / 6.0;
    let want = mean * sky_render::grass::GRASS_AMBIENT;
    for normal in [[0.0, 0.0, -1.0], [0.0, 0.86, -0.51], [1.0, 0.0, 0.0]] {
        near(Plant::new(normal).seen(&light), want);
    }
    let turned = Plant {
        yaw: 1.0,
        up: [0.6, 0.0, 0.8],
        ..Plant::new([0.8, 0.0, -0.6])
    };
    near(turned.seen(&light), want);
    // Without the six sides, the one ambient colour.
    let flat = Lighting {
        ambient: Vec3::new(0.2, 0.4, 0.6),
        ambient_cube: None,
        ..light
    };
    let want = flat.ambient * sky_render::grass::GRASS_AMBIENT;
    near(Plant::new([0.0, 0.0, 1.0]).seen(&flat), want);
}

/// A blade is never lit brighter than its own colour, each channel by itself.
#[test]
#[ignore = "needs a GPU"]
fn grass_is_lit_with_at_most_its_own_colour() {
    let light = Lighting {
        sun_direction: Vec3::NEG_Z,
        sun_color: Vec3::new(3.0, 1.0, 0.0),
        ambient: Vec3::splat(0.5),
        ..Lighting::default()
    };
    let plant = Plant {
        tint: 0.5,
        ..Plant::new([0.0, 0.0, 1.0])
    };
    let sun = light.sun_color * sky_render::grass::GRASS_SUN;
    let all = light.ambient * sky_render::grass::GRASS_AMBIENT + sun;
    assert!(all.x > 1.1 && all.y < 0.9);
    near(plant.seen(&light), all.min(Vec3::ONE) * 0.5);
}

/// The sun counts by the slope the plant stands on, and one below it takes no
/// light away.
#[test]
#[ignore = "needs a GPU"]
fn grass_takes_the_sun_of_its_slope() {
    let light = |to_sun: Vec3| Lighting {
        sun_direction: -to_sun,
        sun_color: Vec3::splat(2.5),
        ambient: Vec3::splat(0.2),
        ..Lighting::default()
    };
    let shade = Vec3::splat(0.2) * sky_render::grass::GRASS_AMBIENT;
    let full = shade + 2.5 * sky_render::grass::GRASS_SUN;
    let leaning = Plant {
        up: [0.6, 0.0, 0.8],
        ..Plant::new([0.0, 0.0, 1.0])
    };
    near(leaning.seen(&light(Vec3::new(0.6, 0.0, 0.8))), full);
    let level = Plant::new([0.0, 0.0, 1.0]);
    near(level.seen(&light(Vec3::NEG_Z)), shade);
}

/// A square of `size` around `at` spanned by `u` and `v`.
fn card(at: Vec3, u: Vec3, v: Vec3) -> PackedMesh {
    let n = u.cross(v).normalize();
    let corner = |a: f32, b: f32| Vertex {
        position: (at + u * a + v * b).to_array(),
        normal: n.to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
        color: [255; 4],
    };
    PackedMesh {
        vertices: vec![
            corner(-1.0, -1.0),
            corner(1.0, -1.0),
            corner(1.0, 1.0),
            corner(-1.0, 1.0),
        ],
        indices: Indices::new([0, 1, 2, 0, 2, 3], 4),
        bounds: None,
        transform: Mat4::IDENTITY,
    }
}

const WIDE: u32 = 256;

/// The red along the middle column, from the top, of [`corner_frame`].
fn corner(extra: &[PackedMesh], change: impl Fn(&mut Renderer, &mut Lighting)) -> Vec<u8> {
    let px = corner_frame(ShadingSpace::Gamma, extra, &[], change);
    px.chunks(WIDE as usize)
        .map(|row| row[WIDE as usize / 2])
        .collect()
}

/// The red of a floor that meets a wall 400 units ahead of the eye, with
/// `extra` cards before it and the `blended` ones drawn as blended surfaces.
fn corner_frame(
    space: ShadingSpace,
    extra: &[PackedMesh],
    blended: &[PackedMesh],
    change: impl Fn(&mut Renderer, &mut Lighting),
) -> Vec<u8> {
    let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
    let mut r = Renderer::new(&gpu, Offscreen::FORMAT, space);
    let far = 4000.0;
    let mut cards = vec![
        card(Vec3::ZERO, Vec3::X * far, Vec3::Y * far),
        card(Vec3::X * 400.0, Vec3::Y * far, Vec3::Z * far),
    ];
    cards.extend_from_slice(extra);
    let material = r.add_material(&Material {
        vertex_colors: true,
        two_sided: true,
        ..Material::default()
    });
    let glass = r.add_material(&Material {
        vertex_colors: true,
        two_sided: true,
        z_write: false,
        alpha: AlphaState {
            blend: Some(AlphaBlend {
                src: BlendFactor::SrcAlpha,
                dst: BlendFactor::OneMinusSrcAlpha,
            }),
            ..AlphaState::default()
        },
        ..Material::default()
    });
    let mut batches = |meshes: &[PackedMesh], material| -> Vec<Batch> {
        let one = |m| Batch {
            mesh: r.upload_mesh(m),
            material,
            instances: 0..1,
            water: None,
        };
        meshes.iter().map(one).collect()
    };
    let opaque = batches(&cards, material);
    let blended = batches(blended, glass);
    let plan = FramePlan {
        instances: vec![InstanceRaw::new(Mat4::IDENTITY)],
        opaque,
        blended,
        ..FramePlan::default()
    };
    let mut lighting = Lighting {
        sun_color: Vec3::ZERO,
        ambient: Vec3::splat(0.8),
        ..Lighting::default()
    };
    change(&mut r, &mut lighting);
    let camera = FlyCamera {
        position: Vec3::new(0.0, 0.0, 100.0),
        pitch: -0.25,
        ..FlyCamera::default()
    };
    let target = Offscreen::new(&gpu.device, WIDE, WIDE, r.color_format());
    let clear = wgpu::Color::BLACK;
    r.render(&target.view, (WIDE, WIDE), &camera, &lighting, &plan, clear);
    let px = target
        .read_rgba8(&gpu.device, &gpu.queue)
        .expect("readback");
    px.chunks(4).map(|c| c[0]).collect()
}

const PLAIN: u8 = 204;

/// Where a floor meets a wall both are darker; open floor and open wall keep
/// all their light, and turned off so does the corner.
#[test]
#[ignore = "needs a GPU"]
fn a_corner_is_darker_and_open_ground_is_not() {
    let line = corner(&[], |_, _| {});
    let (dark, at) = line.iter().zip(0..).min().expect("pixels");
    assert!((110..185).contains(dark), "the corner: {dark}");
    let edge = at as usize;
    assert!(line[edge - 60].abs_diff(PLAIN) <= 1, "the wall: {line:?}");
    assert!(line[edge + 60].abs_diff(PLAIN) <= 1, "the floor: {line:?}");
    let off = corner(&[], |r, _| r.set_occlusion_off(true));
    assert!(off.iter().all(|v| v.abs_diff(PLAIN) <= 1), "{off:?}");
}

/// Something farther before the wall than the reach leaves no rim on it.
#[test]
#[ignore = "needs a GPU"]
fn what_stands_well_before_a_wall_does_not_darken_it() {
    let u = Vec3::Y * 200.0;
    let before = |x: f32| card(Vec3::new(x, 0.0, 180.0), u, Vec3::Z * 20.0);
    // Above the card there is only the wall.
    let line = corner(&[before(250.0)], |_, _| {});
    let edge = line.iter().zip(0..).min().expect("pixels").1 as usize;
    let above = &line[..edge - 30];
    assert!(above.iter().all(|v| v.abs_diff(PLAIN) <= 2), "{above:?}");
    let near = corner(&[before(385.0)], |_, _| {});
    let above = &near[..edge - 30];
    assert!(above.iter().any(|v| *v < PLAIN - 10), "{above:?}");
}

/// The fog before a corner is not darkened with it.
#[test]
#[ignore = "needs a GPU"]
fn thick_fog_hides_the_dark_of_a_corner() {
    let fog = |_: &mut Renderer, l: &mut Lighting| {
        l.fog = Some(sky_render::Fog {
            near: 0.0,
            far: 100.0,
            near_color: Vec3::splat(0.5),
            far_color: Vec3::splat(0.5),
            power: 1.0,
            max: 1.0,
        });
    };
    let line = corner(&[], fog);
    let edge = &line[..200];
    assert!(edge.iter().all(|v| v.abs_diff(128) <= 1), "{edge:?}");
}

/// Half fogged, only the surface's half of the light is darkened.
#[test]
#[ignore = "needs a GPU"]
fn a_half_fogged_corner_loses_only_the_surface_s_light() {
    const FOG: f32 = 0.8;
    const DARK: f32 = 0.3;
    let look = |fog: bool, off: bool| {
        corner(&[], |r, l| {
            r.set_occlusion_off(off);
            l.ambient = Vec3::splat(DARK);
            l.fog = fog.then_some(sky_render::Fog {
                near: 0.0,
                far: 800.0,
                near_color: Vec3::splat(FOG),
                far_color: Vec3::splat(FOG),
                power: 1.0,
                max: 1.0,
            });
        })
    };
    let (clear, foggy, bare) = (look(false, false), look(true, false), look(true, true));
    let dark = 255.0 * DARK;
    let mut most = 0.0f32;
    for y in 0..200 {
        let left = 1.0 - (f32::from(bare[y]) - dark) / (255.0 * FOG - dark);
        let lost = (dark - f32::from(clear[y])) * left;
        most = most.max(lost);
        let want = f32::from(bare[y]) - lost;
        assert!((f32::from(foggy[y]) - want).abs() <= 2.0, "{y}: {want}");
    }
    assert!(most > 6.0, "nothing to see: {most}");
}

/// A blended surface before a corner is drawn after the darkening.
#[test]
#[ignore = "needs a GPU"]
fn a_blended_surface_before_a_corner_is_not_darkened() {
    let glass = card(Vec3::X * 300.0, Vec3::Y * 900.0, Vec3::Z * 900.0);
    let px = corner_frame(ShadingSpace::Gamma, &[], &[glass], |_, _| {});
    let line = &px[..WIDE as usize * 150];
    assert!(line.iter().all(|v| v.abs_diff(PLAIN) <= 1));
}

/// A menu's own scene (the world hidden) has no ambient occlusion.
#[test]
#[ignore = "needs a GPU"]
fn a_corner_in_a_menu_s_scene_is_not_darkened() {
    let line = corner(&[], |r, _| r.set_world_hidden(true));
    assert!(line.iter().all(|v| v.abs_diff(PLAIN) <= 1), "{line:?}");
}

/// The pattern of the looks is smoothed out along the corner, and the dark
/// of the wall behind a card does not run over the card's edge.
#[test]
#[ignore = "needs a GPU"]
fn the_dark_is_smooth_and_stops_at_edges() {
    let wide = WIDE as usize;
    let px = corner_frame(ShadingSpace::Gamma, &[], &[], |_, _| {});
    let (_, at) = px.iter().zip(0..).min().expect("pixels");
    let row = &px[at / wide * wide..][40..wide - 40];
    let ends = (row.iter().min(), row.iter().max());
    let spread = ends.1.zip(ends.0).map(|(a, b)| a - b);
    assert!(spread <= Some(3), "{row:?}");

    let near = card(
        Vec3::new(385.0, 0.0, 180.0),
        Vec3::Y * 200.0,
        Vec3::Z * 20.0,
    );
    let line = corner(&[near], |_, _| {});
    // The row where a height on the card is seen.
    let row = |z: f32| {
        let up = ((z - 100.0) / 385.0).atan() + 0.25;
        let half = (FlyCamera::default().fov_y / 2.0).tan();
        ((1.0 - up.tan() / half) / 2.0 * WIDE as f32) as usize
    };
    let (top, bottom) = (row(200.0), row(160.0));
    let face = &line[top + 1..bottom - 1];
    assert!(face.iter().all(|v| v.abs_diff(PLAIN) <= 1), "{face:?}");
    assert!(line[top - 2] < PLAIN - 10, "{}", line[top - 2]);
}

/// With linear lighting the screen's colours are darkened as much.
#[test]
#[ignore = "needs a GPU"]
fn linear_lighting_darkens_a_corner_as_much() {
    let share = |space| {
        let px = corner_frame(space, &[], &[], |_, _| {});
        let most = px.iter().max().expect("pixels");
        f32::from(*px.iter().min().expect("pixels")) / f32::from(*most)
    };
    let (gamma, linear) = (share(ShadingSpace::Gamma), share(ShadingSpace::Linear));
    assert!((gamma - linear).abs() < 0.03, "{gamma} {linear}");
}

/// From under water a corner above it is only darker: the water's fog is
/// given back for the way through the water alone.
#[test]
#[ignore = "needs a GPU"]
fn from_under_water_a_corner_above_it_takes_no_colour() {
    let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
    let mut r = Renderer::new(&gpu, Offscreen::FORMAT, ShadingSpace::Gamma);
    let mut cards = [
        card(Vec3::Z * 150.0, Vec3::X * 900.0, Vec3::Y * 900.0),
        card(Vec3::new(50.0, 0.0, 85.0), Vec3::Y * 900.0, Vec3::Z * 65.0),
    ];
    for v in cards.iter_mut().flat_map(|c| &mut c.vertices) {
        v.color = [60, 60, 60, 255];
    }
    let material = r.add_material(&Material {
        vertex_colors: true,
        two_sided: true,
        ..Material::default()
    });
    let mut opaque = Vec::new();
    for c in &cards {
        opaque.push(Batch {
            mesh: r.upload_mesh(c),
            material,
            instances: 0..1,
            water: None,
        });
    }
    let plan = FramePlan {
        instances: vec![InstanceRaw::new(Mat4::IDENTITY)],
        opaque,
        ..FramePlan::default()
    };
    r.add_water_plane(&crate::water_gpu::blue_water());
    let lighting = Lighting {
        sun_color: Vec3::ZERO,
        ambient: Vec3::splat(0.6),
        ..Lighting::default()
    };
    for roll in [0.0, 0.7] {
        let camera = FlyCamera {
            position: Vec3::new(0.0, 0.0, -100.0),
            pitch: 85f32.to_radians(),
            roll,
            ..FlyCamera::default()
        };
        let mut look = |off| {
            r.set_occlusion_off(off);
            let target = Offscreen::new(&gpu.device, WIDE, WIDE, r.color_format());
            let clear = wgpu::Color::BLACK;
            r.render(&target.view, (WIDE, WIDE), &camera, &lighting, &plan, clear);
            target
                .read_rgba8(&gpu.device, &gpu.queue)
                .expect("readback")
        };
        let (with, without) = (look(false), look(true));
        let brighter = with.iter().zip(&without).map(|(a, b)| a.saturating_sub(*b));
        let most = brighter.max();
        assert!(most <= Some(1), "roll {roll}: {most:?} brighter");
        let darker = with.iter().zip(&without).map(|(a, b)| b.saturating_sub(*a));
        assert!(darker.max() >= Some(4), "nothing to see: roll {roll}");
    }
}
