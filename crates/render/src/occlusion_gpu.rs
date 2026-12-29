//! GPU side of the ambient occlusion (`occlusion.rs`): one pass that looks
//! around each pixel in the depth buffer, and one that smooths it and
//! multiplies the frame by it. A child of `gpu`.

use crate::occlusion::OcclusionUniform;

/// The passes' shader.
pub(super) fn occlusion_source() -> String {
    format!(
        "{}\n{}",
        super::terrain::shared_prelude(),
        include_str!("occlusion.wgsl"),
    )
}

const OCCLUDED: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

struct Sized {
    size: (u32, u32),
    occluded: wgpu::TextureView,
}

pub(super) struct OcclusionPass {
    occlude_layout: wgpu::BindGroupLayout,
    darken_layout: wgpu::BindGroupLayout,
    occlude: wgpu::RenderPipeline,
    darken: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    sized: Option<Sized>,
}

impl OcclusionPass {
    pub(super) fn new(
        device: &wgpu::Device,
        frame: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
    ) -> OcclusionPass {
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
        let occluded = texture(2, wgpu::TextureSampleType::Float { filterable: false });
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ambient occlusion"),
                entries,
            })
        };
        let occlude_layout = layout(&[uniform, depth]);
        let darken_layout = layout(&[uniform, depth, occluded]);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ambient occlusion"),
            source: wgpu::ShaderSource::Wgsl(occlusion_source().into()),
        });
        let pipeline = |group: &wgpu::BindGroupLayout, entry, format, blend| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ambient occlusion"),
                bind_group_layouts: &[Some(frame), Some(group)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ambient occlusion"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_occlusion"),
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
        // The frame times what is left of its light (the shader's alpha),
        // plus the fog's part back; the frame's alpha stays.
        let dim = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::SrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        OcclusionPass {
            occlude: pipeline(&occlude_layout, "fs_occlude", OCCLUDED, None),
            darken: pipeline(&darken_layout, "fs_darken", format, Some(dim)),
            occlude_layout,
            darken_layout,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ambient occlusion"),
                size: size_of::<OcclusionUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sized: None,
        }
    }

    /// The texture for a frame of `size`, made again when that changes.
    fn occluded(&mut self, device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
        if let Some(s) = self.sized.as_ref().filter(|s| s.size == size) {
            return s.occluded.clone();
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ambient occlusion"),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OCCLUDED,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let occluded = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.sized = Some(Sized {
            size,
            occluded: occluded.clone(),
        });
        occluded
    }

    /// Darkens the corners of `target` (`size` pixels), whose depth is
    /// `depth`. `frame` is the frame's bind group.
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
        uniform: &OcclusionUniform,
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
        let occluded = self.occluded(device, size);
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
                label: Some("ambient occlusion"),
                layout,
                entries,
            })
        };
        let mut pass = |view, load, pipeline, group: &wgpu::BindGroup| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ambient occlusion"),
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
        let first = group(&self.occlude_layout, &[values.clone(), texture(1, depth)]);
        pass(&occluded, clear, &self.occlude, &first);
        let second = [values, texture(1, depth), texture(2, &occluded)];
        let second = group(&self.darken_layout, &second);
        pass(target, wgpu::LoadOp::Load, &self.darken, &second);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_holds_together_and_its_uniform_matches() {
        let module = naga::front::wgsl::parse_str(&occlusion_source()).expect("parse");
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
            .find(|(_, t)| t.name.as_deref() == Some("Occlusion"))
            .map(|(h, _)| layouter[h].size as usize);
        assert_eq!(size, Some(size_of::<OcclusionUniform>()));
    }
}
