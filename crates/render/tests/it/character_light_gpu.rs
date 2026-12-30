//! Headless GPU checks of the light creatures have of their own: what gets it,
//! which way it comes from and that it follows the brightness of the frame.
//! Needs a GPU (or a software adapter); no game data:
//! `cargo test -p sky-render --test it character_light_gpu:: -- --ignored`

use glam::{Mat4, Vec3};
use sky_render::batch::{
    Batch, BloodDraw, BloodInstanceRaw, FramePlan, InstanceRaw, SkinnedBatch, SkinnedInstanceRaw,
};
use sky_render::character_light::{UNSEEN, light};
use sky_render::material::{Material, TextureSlots};
use sky_render::skin::SkinVertex;
use sky_render::{
    ColorGrade, FlyCamera, Gpu, Indices, Lighting, Offscreen, PackedMesh, Renderer, ShadingSpace,
    Vertex,
};

const SIZE: u32 = 64;

/// What the white square before the eye is.
#[derive(Clone, Copy, PartialEq)]
enum What {
    Thing,
    /// Worn by a creature.
    Worn,
    /// The same glowing, with an emittance colour and without one.
    WornGlowing,
    WornPlainGlow,
    /// Its skin, half as bright as the rest, and white blood over it.
    Skin,
    Bloody,
    /// On bones, but no creature.
    Book,
    /// The first person's.
    Arms,
}

impl What {
    fn skinned(self) -> bool {
        matches!(self, What::Skin | What::Bloody | What::Book | What::Arms)
    }
}

/// How bright the skin's own colour is.
const SKIN: f32 = 128.0 / 255.0;

struct Dark {
    gpu: Gpu,
    r: Renderer,
    /// A normal map of one colour.
    bumps: Option<&'static str>,
}

impl Dark {
    fn new() -> Dark {
        Dark::shaded(ShadingSpace::Gamma)
    }

    fn shaded(space: ShadingSpace) -> Dark {
        let gpu = pollster::block_on(Gpu::headless()).expect("gpu");
        let r = Renderer::new(&gpu, Offscreen::FORMAT, space);
        let bumps = None;
        Dark { gpu, r, bumps }
    }

    /// The middle of the square (`normal`, in the way of a look along `look`)
    /// in a world without any light, whose sky is `sky`.
    fn see(
        &mut self,
        what: What,
        normal: Vec3,
        look: Vec3,
        sky: f64,
        space: Option<ColorGrade>,
    ) -> f32 {
        let (side, up) = look.any_orthonormal_pair();
        let v = |x: f32, y: f32| Vertex {
            position: (look * 100.0 + side * x + up * y).to_array(),
            normal: normal.to_array(),
            tangent: normal.any_orthonormal_vector().extend(1.0).to_array(),
            uv: [0.0, 0.0],
            color: if what.skinned() {
                [128, 128, 128, 255]
            } else {
                [255; 4]
            },
        };
        let mesh = PackedMesh {
            vertices: vec![v(-9.0, -9.0), v(9.0, -9.0), v(9.0, 9.0), v(-9.0, 9.0)],
            indices: Indices::new([0, 1, 2, 0, 2, 3], 4),
            bounds: None,
            transform: Mat4::IDENTITY,
        };
        let r = &mut self.r;
        let material = r.add_material(&Material {
            two_sided: true,
            vertex_colors: true,
            textures: TextureSlots {
                normal: self.bumps.map(Into::into),
                ..TextureSlots::default()
            },
            external_emittance: true,
            own_emit: true,
            emissive_color: [0.25; 3],
            emissive_multiple: f32::from(u8::from(matches!(
                what,
                What::WornGlowing | What::WornPlainGlow
            ))),
            ..Material::default()
        });
        let mut plan = FramePlan::default();
        if what.skinned() {
            let vertex = SkinVertex {
                bones: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                morph: [0.0; 3],
                morph_dirs: [0; 3],
            };
            let mesh = r.upload_skinned_mesh(&mesh, &[vertex; 4]);
            r.set_palette(&[Mat4::IDENTITY]);
            plan.skinned_instances.push(SkinnedInstanceRaw {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                palette: 0,
                morph: 0.0,
                skin: 0,
                hair: 0,
                creature: u32::from(what != What::Book),
            });
            let ranges: Vec<_> = std::iter::once(0..6).collect();
            if what == What::Bloody {
                // The box: 40 units each way about the square.
                let row = |way: Vec3| (way / 40.0).extend(-way.dot(look * 100.0) / 40.0);
                plan.blood.push(BloodDraw {
                    mesh,
                    material: r.add_material(&Material {
                        two_sided: true,
                        ..Material::default()
                    }),
                    ranges: ranges.clone(),
                    instance: BloodInstanceRaw {
                        model: Mat4::IDENTITY.to_cols_array_2d(),
                        rows: [side, up, normal].map(|w| row(w).to_array()),
                        palette: 0,
                        morph: 0.0,
                    },
                });
            }
            let batch = SkinnedBatch {
                mesh,
                material,
                instance: 0,
                ranges,
            };
            if what == What::Arms {
                plan.view_model.skinned.push(batch);
            } else {
                plan.skinned.push(batch);
            }
        } else {
            let mut instance = InstanceRaw::new(Mat4::IDENTITY);
            instance.emittance = match what {
                What::Worn | What::WornPlainGlow => [0.0, 0.0, 0.0, 2.0],
                What::WornGlowing => [1.0, 1.0, 1.0, 3.0],
                _ => [0.0; 4],
            };
            plan.instances.push(instance);
            plan.opaque.push(Batch {
                mesh: r.upload_mesh(&mesh),
                material,
                instances: 0..1,
                water: None,
            });
        }
        let lighting = Lighting {
            sun_color: Vec3::ZERO,
            ambient: Vec3::ZERO,
            ambient_cube: None,
            image_space: space,
            ..Lighting::default()
        };
        let camera = FlyCamera {
            position: Vec3::ZERO,
            yaw: look.y.atan2(look.x),
            pitch: look.z.asin(),
            ..FlyCamera::default()
        };
        let clear = wgpu::Color {
            r: sky,
            g: sky,
            b: sky,
            a: 1.0,
        };
        let target = Offscreen::new(&self.gpu.device, SIZE, SIZE, r.color_format());
        r.render(&target.view, (SIZE, SIZE), &camera, &lighting, &plan, clear);
        let px = target
            .read_rgba8(&self.gpu.device, &self.gpu.queue)
            .expect("readback");
        f32::from(px[((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize]) / 255.0
    }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 0.012
}

#[test]
#[ignore = "needs a GPU"]
fn creatures_and_what_they_wear_get_it_and_nothing_else() {
    let mut d = Dark::new();
    let mut facing = |what| d.see(what, Vec3::NEG_X, Vec3::X, 0.0, None);
    let want = light(Vec3::X, Vec3::X, UNSEEN);
    assert!(want > 0.3);
    assert_eq!(facing(What::Thing), 0.0);
    assert_eq!(facing(What::Book), 0.0);
    for (what, want) in [
        (What::Worn, want),
        (What::WornGlowing, want + 0.25),
        (What::WornPlainGlow, want + 0.25),
        (What::Skin, want * SKIN),
        (What::Bloody, want),
        (What::Arms, want * SKIN),
    ] {
        let got = facing(what);
        assert!(close(got, want), "{got} for {want}");
    }
    assert!(d.r.character_light());
    d.r.set_character_light(false);
    assert_eq!(d.see(What::Skin, Vec3::NEG_X, Vec3::X, 0.0, None), 0.0);
    d.r.set_character_light(true);
    d.r.set_world_hidden(true);
    let menu = d.see(What::Skin, Vec3::NEG_X, Vec3::X, 0.0, None);
    assert_eq!(menu, 0.0, "a menu's own scene");
}

/// The eye looks level, up and down at faces turned every way: the shader and
/// its twin agree, and what faces down is lit with no eye before it.
#[test]
#[ignore = "needs a GPU"]
fn it_comes_from_the_eye_and_from_below() {
    let mut d = Dark::new();
    let slant = Vec3::new(1.0, 0.0, 0.5).normalize();
    for look in [Vec3::X, Vec3::Y, slant] {
        for normal in [
            -look,
            Vec3::NEG_Z,
            Vec3::Z,
            Vec3::new(-0.6, 0.0, -0.8),
            Vec3::new(0.0, 0.8, -0.6),
        ] {
            let got = d.see(What::Skin, normal, look, 0.0, None);
            let want = light(normal, -look, UNSEEN) * SKIN;
            assert!(close(got, want), "{look} {normal}: {got} for {want}");
        }
    }
    assert!(d.see(What::Skin, Vec3::NEG_Z, Vec3::X, 0.0, None) > 0.05);
}

/// The second frame knows the first's brightness; one without an image space
/// forgets it.
#[test]
#[ignore = "needs a GPU"]
fn it_follows_the_brightness_of_the_frame() {
    let mut d = Dark::new();
    // Changes nothing on the screen but by its exposure.
    let space = ColorGrade {
        exposure: Some(0.8),
        ..ColorGrade::default()
    };
    let mut second = |sky| {
        for _ in 0..3 {
            d.see(What::Thing, Vec3::X, Vec3::X, sky, Some(space));
        }
        d.see(What::Worn, Vec3::NEG_X, Vec3::X, sky, Some(space)) / 0.8
    };
    let (bright, dim) = (second(0.35), second(0.1));
    // The square is black in the frames before, a small part of them.
    assert!((0.08..0.15).contains(&dim), "{dim}");
    assert!((0.35..0.5).contains(&bright), "{bright}");
    d.see(What::Thing, Vec3::X, Vec3::X, 0.1, None);
    let plain = d.see(What::Worn, Vec3::NEG_X, Vec3::X, 0.1, None);
    assert!(close(plain, light(Vec3::X, Vec3::X, UNSEEN)), "{plain}");
}

/// The normal is the bumped one: a map that leans every normal over takes light
/// from a square that faces the eye.
#[test]
#[ignore = "needs a GPU"]
fn a_normal_map_turns_the_surface_away_from_it() {
    let mut d = Dark::new();
    let lean = (Vec3::new(0.8, 0.0, 0.6) * 127.5 + 127.5).round();
    let texel = [lean.x as u8, lean.y as u8, lean.z as u8, 255];
    let map = super::materials_gpu::image(4, 4, |_, _| texel);
    d.r.upload_texture("lean", &map).expect("upload");
    // Level, so that no lean the map can give turns it down.
    let flat = d.see(What::Worn, Vec3::NEG_X, Vec3::X, 0.0, None);
    d.bumps = Some("lean");
    let leant = d.see(What::Worn, Vec3::NEG_X, Vec3::X, 0.0, None);
    assert!(leant < flat * 0.9, "{leant} of {flat}");
}

/// Shaded in linear light it is as bright on the screen.
#[test]
#[ignore = "needs a GPU"]
fn it_is_as_bright_in_linear_shading() {
    let mut d = Dark::shaded(ShadingSpace::Linear);
    let got = d.see(What::Worn, Vec3::NEG_X, Vec3::X, 0.0, None);
    let want = light(Vec3::X, Vec3::X, UNSEEN);
    assert!(close(got, want), "{got} for {want}");
}
