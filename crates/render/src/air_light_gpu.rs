//! GPU side of the light in the air (`air_light.rs`): one pass at half the
//! frame's size that walks the view rays through the sun's shadow maps,
//! and one that smooths it and adds it to the frame. A child of `gpu`.

use crate::air_light::AirUniform;

/// The air's look-up of the shadow maps: one filtered tap, and lit past
/// the shadow distance.
const LIT: &str = "
fn air_lit(world: vec3<f32>, from_eye: f32) -> f32 {
    let maps = min(u32(sun_maps.params.x), MAX_CASCADES);
    let fade = clamp((sun_maps.params.y - from_eye) / max(sun_maps.params.z, 1.0), 0.0, 1.0);
    if maps == 0u || fade <= 0.0 {
        return 1.0;
    }
    for (var i = 0u; i < maps; i++) {
        let at = sun_map_at(i, world);
        let edge = abs(at.xy * 2.0 - 1.0);
        if max(edge.x, edge.y) < 1.0 - 2.0 * sun_maps.params.w {
            let lit = textureSampleCompareLevel(t_sun_depth, s_sun_depth, at.xy, i, at.z);
            return mix(1.0, lit, fade);
        }
    }
    return 1.0;
}
";

const ALL_LIT: &str = "
fn air_lit(world: vec3<f32>, from_eye: f32) -> f32 {
    return 1.0;
}
";

/// The passes' shader, with or without the sun's shadow maps.
pub(super) fn air_light_source(shadows: bool) -> String {
    format!(
        "{}\n{}\n{}\n{}",
        super::terrain::shared_prelude(),
        super::shadow_pass::shadow_source(shadows),
        if shadows { LIT } else { ALL_LIT },
        include_str!("air_light.wgsl"),
    )
}

const GATHERED: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

struct Sized {
    size: (u32, u32),
    gathered: wgpu::TextureView,
}

pub(super) struct AirLightPass {
    gather_layout: wgpu::BindGroupLayout,
    spread_layout: wgpu::BindGroupLayout,
    gather: wgpu::RenderPipeline,
    spread: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    sized: Option<Sized>,
}

impl AirLightPass {
    pub(super) fn new(
        device: &wgpu::Device,
        frame: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
        shadows: bool,
    ) -> AirLightPass {
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let uniform = super::uniform_entry(0, wgpu::ShaderStages::FRAGMENT);
        let depth = texture(1, wgpu::TextureSampleType::Depth);
        let gathered = texture(2, wgpu::TextureSampleType::Float { filterable: false });
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("air light"),
                entries,
            })
        };
        let gather_layout = layout(&[uniform, depth]);
        let spread_layout = layout(&[uniform, depth, gathered]);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("air light"),
            source: wgpu::ShaderSource::Wgsl(air_light_source(shadows).into()),
        });
        let pipeline = |group: &wgpu::BindGroupLayout, entry, format, blend| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("air light"),
                bind_group_layouts: &[Some(frame), Some(group)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("air light"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_air"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let add = wgpu::BlendState {
            color: add,
            alpha: add,
        };
        AirLightPass {
            gather: pipeline(&gather_layout, "fs_gather", GATHERED, None),
            spread: pipeline(&spread_layout, "fs_spread", format, Some(add)),
            gather_layout,
            spread_layout,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("air light"),
                size: size_of::<AirUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sized: None,
        }
    }

    /// The half-size texture for a frame of `size`, made again when that
    /// changes.
    fn gathered(&mut self, device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
        if let Some(s) = self.sized.as_ref().filter(|s| s.size == size) {
            return s.gathered.clone();
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("air light"),
            size: wgpu::Extent3d {
                width: size.0.div_ceil(2).max(1),
                height: size.1.div_ceil(2).max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: GATHERED,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let gathered = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.sized = Some(Sized {
            size,
            gathered: gathered.clone(),
        });
        gathered
    }

    /// Records the light in the air over `target` (`size` pixels), whose
    /// depth is `depth`. `frame` is the frame's bind group.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        frame: &wgpu::BindGroup,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        size: (u32, u32),
        uniform: &AirUniform,
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
        let gathered = self.gathered(device, size);
        let texture = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let values = wgpu::BindGroupEntry {
            binding: 0,
            resource: self.uniform.as_entire_binding(),
        };
        let group = |layout, entries: &[wgpu::BindGroupEntry<'_>]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("air light"),
                layout,
                entries,
            })
        };
        let mut pass = |view, load, pipeline, group: &wgpu::BindGroup| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("air light"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, frame, &[]);
            pass.set_bind_group(1, group, &[]);
            pass.draw(0..3, 0..1);
        };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        let first = group(&self.gather_layout, &[values.clone(), texture(1, depth)]);
        pass(&gathered, clear, &self.gather, &first);
        let second = [values, texture(1, depth), texture(2, &gathered)];
        let second = group(&self.spread_layout, &second);
        pass(target, wgpu::LoadOp::Load, &self.spread, &second);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_holds_together_with_and_without_the_maps() {
        for shadows in [true, false] {
            let src = air_light_source(shadows);
            let module = naga::front::wgsl::parse_str(&src).expect("parse");
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .expect("validate");
            let mut layouter = naga::proc::Layouter::default();
            layouter.update(module.to_ctx()).expect("layout");
            let size = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some("Air"))
                .map(|(h, _)| layouter[h].size as usize);
            assert_eq!(size, Some(size_of::<AirUniform>()));
        }
    }
}
