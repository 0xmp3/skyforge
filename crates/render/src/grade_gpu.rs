//! GPU side of the colour grade: while a grade shows, the frame is drawn
//! into a texture of the pass's own and copied to the target with the
//! grade applied (a full-screen triangle). A child of `gpu`.

use wgpu::util::DeviceExt;

use crate::grade::{ColorGrade, GradeUniform};
use crate::lights::ShadingSpace;

/// WGSL of the grade pass.
pub const GRADE_SHADER: &str = include_str!("grade.wgsl");

pub(super) struct GradePass {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    pipeline: Option<(wgpu::RenderPipeline, wgpu::TextureFormat)>,
    uniform: wgpu::Buffer,
    frame: Option<(wgpu::TextureView, (u32, u32), wgpu::TextureFormat)>,
    patch_layout: wgpu::BindGroupLayout,
    patch_pipeline: wgpu::RenderPipeline,
    mean_layout: wgpu::BindGroupLayout,
    mean_pipeline: wgpu::RenderPipeline,
    /// The brightness of the frame's patches.
    patches: wgpu::TextureView,
    /// One pixel each: the frame's mean brightness as the eye has it by now,
    /// and the one to draw the next into.
    means: [wgpu::TextureView; 2],
    /// What was drawn last of `means`, for the character light.
    eye: wgpu::Texture,
    pub(super) eye_view: wgpu::TextureView,
    /// Whether `means` holds the last frame's.
    adapted: bool,
}

/// Whole floats: in half ones the small steps of a fast frame rate round
/// away, and the eye stops short of a brighter view.
const MEAN: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// `PATCHES` in `grade.wgsl`.
const PATCHES: (u32, u32) = (16, 9);

/// A texture of brightnesses, which cannot be filtered.
fn brightness_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        ..super::texture_entry(binding)
    }
}

/// Draws `entry`'s brightness.
fn mean_pipeline(
    device: &wgpu::Device,
    group: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("grade mean"),
        bind_group_layouts: &[Some(group)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("grade mean"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_grade"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: MEAN,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl GradePass {
    /// The next frame that adapts starts anew: this one shows no such grade.
    pub(super) fn forget_mean(&mut self, queue: &wgpu::Queue) {
        if self.adapted {
            self.unsee(queue);
        }
        self.adapted = false;
    }

    /// The character light's brightness while no frame's is known.
    fn unsee(&self, queue: &wgpu::Queue) {
        queue.write_texture(
            self.eye.as_image_copy(),
            bytemuck::bytes_of(&crate::character_light::UNSEEN),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: None,
            },
            self.eye.size(),
        );
    }

    /// Draws the mean the eye has after this frame: `uniform.eye[3]` of the
    /// frame texture's in the last one's.
    fn take_mean(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        frame: &wgpu::TextureView,
    ) {
        let group = |layout, entries: &[wgpu::BindGroupEntry<'_>]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grade mean"),
                layout,
                entries,
            })
        };
        let texture = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let uniform = wgpu::BindGroupEntry {
            binding: 0,
            resource: self.uniform.as_entire_binding(),
        };
        let mut pass = |view, pipeline, group: &wgpu::BindGroup| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("grade mean"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };
        let of_frame = group(&self.patch_layout, &[uniform.clone(), texture(1, frame)]);
        pass(&self.patches, &self.patch_pipeline, &of_frame);
        let [last, next] = &self.means;
        let entries = [uniform, texture(2, &self.patches), texture(3, last)];
        let of_patches = group(&self.mean_layout, &entries);
        pass(next, &self.mean_pipeline, &of_patches);
        // What was drawn is the last one from here on.
        self.means.swap(0, 1);
        enc.copy_texture_to_texture(
            self.means[0].texture().as_image_copy(),
            self.eye.as_image_copy(),
            self.eye.size(),
        );
        self.adapted = true;
    }

    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> GradePass {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grade"),
            entries: &[
                super::uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                super::texture_entry(1),
                brightness_entry(2),
            ],
        });
        let read = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("grade mean"),
                entries,
            })
        };
        let patch_layout = read(&[
            super::uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
            super::texture_entry(1),
        ]);
        let mean_layout = read(&[
            super::uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
            brightness_entry(2),
            brightness_entry(3),
        ]);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grade"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grade"),
            source: wgpu::ShaderSource::Wgsl(GRADE_SHADER.into()),
        });
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grade"),
            contents: bytemuck::bytes_of(&ColorGrade::default().uniform(ShadingSpace::Gamma)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let brightness = |width, height| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("grade mean"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: MEAN,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            texture.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let eye_view = brightness(1, 1);
        let pass = GradePass {
            patch_pipeline: mean_pipeline(device, &patch_layout, &shader, "fs_patch"),
            mean_pipeline: mean_pipeline(device, &mean_layout, &shader, "fs_mean"),
            patch_layout,
            mean_layout,
            patches: brightness(PATCHES.0, PATCHES.1),
            means: [brightness(1, 1), brightness(1, 1)],
            eye: eye_view.texture().clone(),
            eye_view,
            adapted: false,
            layout,
            pipeline_layout,
            shader,
            pipeline: None,
            uniform,
            frame: None,
        };
        pass.unsee(queue);
        pass
    }

    /// The texture the frame is drawn into (`size`, `format`); made again
    /// when either changes.
    pub(super) fn frame_view(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        size: (u32, u32),
    ) -> wgpu::TextureView {
        if let Some((v, s, f)) = &self.frame
            && *s == size
            && *f == format
        {
            return v.clone();
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("grade frame"),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.frame = Some((view.clone(), size, format));
        view
    }

    /// Records the copy of the frame texture into `target` with `grade`. The
    /// eye takes over `eye` (0..1) of the frame's mean first.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        uniform: &GradeUniform,
        eye: f32,
    ) {
        let Some((frame, _, _)) = self.frame.clone() else {
            return;
        };
        if self.pipeline.as_ref().is_none_or(|(_, f)| *f != format) {
            let p = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("grade"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_grade"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_grade"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            self.pipeline = Some((p, format));
        }
        // All of the frame's mean when there is none before it.
        let mut uniform = *uniform;
        uniform.eye[3] = if self.adapted {
            eye.clamp(0.0, 1.0)
        } else {
            1.0
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        if uniform.eye[1] > 0.5 {
            self.take_mean(device, enc, &frame);
        } else {
            self.forget_mean(queue);
        }
        let Some((pipeline, _)) = &self.pipeline else {
            return;
        };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grade"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&frame),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.means[0]),
                },
            ],
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("grade"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grade_shader_parses_and_its_uniform_matches_the_rust_block() {
        let module = naga::front::wgsl::parse_str(GRADE_SHADER).expect("parse");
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
            .find(|(_, t)| t.name.as_deref() == Some("Grade"))
            .map(|(h, _)| layouter[h].size as usize);
        assert_eq!(size, Some(size_of::<GradeUniform>()));
    }
}
