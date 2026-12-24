use crate::backend::RenderTargetMode;
use crate::buffer_pool::{TexturePool, bucket_filter_dim};
use crate::descriptors::Descriptors;
use crate::filters::{FilterSource, FilterVertex, VERTEX_BUFFERS_DESCRIPTION_FILTERS};
use crate::surface::target::CommandTarget;
use crate::utils::SampleCountMap;
use bytemuck::{Pod, Zeroable};
use std::sync::OnceLock;
use swf::BlurFilter as BlurFilterArgs;
use wgpu::util::StagingBelt;
use wgpu::{BufferSlice, CommandEncoder, RenderPipeline, TextureView};

/// A blurred result stored in the top-left `logical_size` subregion of a
/// potentially larger bucketed pooled `CommandTarget`.
pub struct BlurredSubregion {
    pub target: CommandTarget,
    pub logical_size: (u32, u32),
}

/// This is a 1:1 match of `struct Filter` in `blur.wgsl`. See that, and the usage below, for more info.
/// Since WebGL requires 16 byte struct size (alignment), some of these fields (namely m2 and last_weight)
/// are passed in precomputed, even though they are trivial to get (addition/multiplication by constant).
/// The struct would have to be padded with dummy data otherwise anyway - these are at least useful.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, PartialEq)]
struct BlurUniform {
    direction: [f32; 2],
    full_size: f32,
    m: f32,
    m2: f32,
    first_weight: f32,
    last_offset: f32,
    last_weight: f32,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
}

pub struct BlurFilter {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    vertex_buffer: wgpu::Buffer,
    subregion_vertex_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    vertices_size: wgpu::BufferSize,
    uniform_size: wgpu::BufferSize,
    pipelines: SampleCountMap<OnceLock<wgpu::RenderPipeline>>,
}

impl BlurFilter {
    pub fn new(device: &wgpu::Device) -> Self {
        let texture = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                multisampled: false,
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let sampling = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let uniform_size = std::mem::size_of::<BlurUniform>() as u64;
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            entries: &[
                texture,
                sampling,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(uniform_size),
                    },
                    count: None,
                },
            ],
            label: create_debug_label!("Blur filter binds (with buffer)").as_deref(),
        });

        let vertices_size = std::mem::size_of::<[FilterVertex; 4]>() as u64;
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: vertices_size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let subregion_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: vertices_size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        Self {
            pipelines: Default::default(),
            pipeline_layout,
            vertex_buffer,
            subregion_vertex_buffer,
            uniform_buffer,
            bind_group_layout,
            vertices_size: wgpu::BufferSize::new(vertices_size).expect("Definitely not zero."),
            uniform_size: wgpu::BufferSize::new(uniform_size).expect("Definitely not zero."),
        }
    }

    fn pipeline(&self, descriptors: &Descriptors, msaa_sample_count: u32) -> &wgpu::RenderPipeline {
        self.pipelines.get_or_init(msaa_sample_count, || {
            let label = create_debug_label!("Blur Filter ({} msaa)", msaa_sample_count);
            descriptors
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: label.as_deref(),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &descriptors.shaders.blur_filter,
                        entry_point: Some("main_vertex"),
                        buffers: &VERTEX_BUFFERS_DESCRIPTION_FILTERS,
                        compilation_options: Default::default(),
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None,
                        polygon_mode: wgpu::PolygonMode::default(),
                        unclipped_depth: false,
                        conservative: false,
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState {
                        count: msaa_sample_count,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &descriptors.shaders.blur_filter,
                        entry_point: Some("main_fragment"),
                        targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
                        compilation_options: Default::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }

    /// Runs the blur filter, reusing bucketed scratch textures for all
    /// intermediate passes and returning an exact-sized `CommandTarget` for
    /// callers expecting full-texture UV coverage.
    pub fn apply(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        staging_belt: &mut StagingBelt,
        source: &FilterSource,
        filter: &BlurFilterArgs,
    ) -> Option<CommandTarget> {
        self.apply_internal(
            descriptors,
            texture_pool,
            draw_encoder,
            staging_belt,
            source,
            filter,
            1.0,
            true,
        )
        .map(|res| res.target)
    }

    /// Runs the blur filter into a bucketed scratch texture at an optional
    /// downscale factor (`0.5`, `0.75`, or `1.0`), returning both the bucketed
    /// target and the active top-left `logical_size`.
    #[expect(clippy::too_many_arguments)]
    pub fn apply_bucketed(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        staging_belt: &mut StagingBelt,
        source: &FilterSource,
        filter: &BlurFilterArgs,
        scale: f32,
    ) -> Option<BlurredSubregion> {
        self.apply_internal(
            descriptors,
            texture_pool,
            draw_encoder,
            staging_belt,
            source,
            filter,
            scale,
            false,
        )
    }

    #[expect(clippy::too_many_arguments)]
    fn apply_internal(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        staging_belt: &mut StagingBelt,
        source: &FilterSource,
        filter: &BlurFilterArgs,
        requested_scale: f32,
        exact_final_target: bool,
    ) -> Option<BlurredSubregion> {
        let num_passes = filter.num_passes() as usize;
        let orig_blur_x = filter.blur_x.to_f32();
        let orig_blur_y = filter.blur_y.to_f32();

        // Only downscale if the scaled blur remains active (avoids vanishing thin outlines).
        let (logical_w, logical_h) = if requested_scale < 0.999
            && source.size.0 >= 4
            && source.size.1 >= 4
            && ((orig_blur_x * requested_scale) > 1.0 || (orig_blur_y * requested_scale) > 1.0)
        {
            (
                ((source.size.0 as f32 * requested_scale).round() as u32).clamp(1, source.size.0),
                ((source.size.1 as f32 * requested_scale).round() as u32).clamp(1, source.size.1),
            )
        } else {
            source.size
        };

        let scale_x = logical_w as f32 / source.size.0.max(1) as f32;
        let scale_y = logical_h as f32 / source.size.1.max(1) as f32;

        // Pre-collect active passes so we know which pass is the final one.
        let mut active_passes: Vec<(bool, f32)> = Vec::with_capacity(num_passes * 2);
        for _ in 0..num_passes {
            let full_x = (orig_blur_x * scale_x).min(255.0);
            if full_x > 1.0 {
                active_passes.push((true, full_x));
            }
            let full_y = (orig_blur_y * scale_y).min(255.0);
            if full_y > 1.0 {
                active_passes.push((false, full_y));
            }
        }

        if active_passes.is_empty() {
            return None;
        }

        let sample_count = source.texture.sample_count();
        let format = source.texture.format();
        let pipeline = self.pipeline(descriptors, sample_count);
        let max_dim = descriptors.limits.max_texture_dimension_2d;

        let bucket_w = bucket_filter_dim(logical_w, max_dim);
        let bucket_h = bucket_filter_dim(logical_h, max_dim);
        let needs_exact_final =
            exact_final_target && (bucket_w != source.size.0 || bucket_h != source.size.1);

        let mut flip = if active_passes.len() > 1 || !needs_exact_final {
            Some(CommandTarget::new_filter_only(
                descriptors,
                texture_pool,
                wgpu::Extent3d {
                    width: bucket_w,
                    height: bucket_h,
                    depth_or_array_layers: 1,
                },
                format,
                sample_count,
                RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
                draw_encoder,
            ))
        } else {
            None
        };

        let mut flop =
            if active_passes.len() > 2 || (active_passes.len() == 2 && !needs_exact_final) {
                Some(CommandTarget::new_filter_only(
                    descriptors,
                    texture_pool,
                    wgpu::Extent3d {
                        width: bucket_w,
                        height: bucket_h,
                        depth_or_array_layers: 1,
                    },
                    format,
                    sample_count,
                    RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
                    draw_encoder,
                ))
            } else {
                None
            };

        staging_belt
            .write_buffer(draw_encoder, &self.vertex_buffer, 0, self.vertices_size)
            .copy_from_slice(bytemuck::cast_slice(&[source.vertices()]));

        let sub_u_max = logical_w as f32 / bucket_w as f32;
        let sub_v_max = logical_h as f32 / bucket_h as f32;
        let subregion_vertices = [
            FilterVertex {
                position: [0.0, 0.0],
                uv: [0.0, 0.0],
            },
            FilterVertex {
                position: [1.0, 0.0],
                uv: [sub_u_max, 0.0],
            },
            FilterVertex {
                position: [1.0, 1.0],
                uv: [sub_u_max, sub_v_max],
            },
            FilterVertex {
                position: [0.0, 1.0],
                uv: [0.0, sub_v_max],
            },
        ];
        staging_belt
            .write_buffer(
                draw_encoder,
                &self.subregion_vertex_buffer,
                0,
                self.vertices_size,
            )
            .copy_from_slice(bytemuck::cast_slice(&[subregion_vertices]));

        let source_view = source.view;
        let src_tex_w = source.texture.width() as f32;
        let src_tex_h = source.texture.height() as f32;
        let src_uv_min = [
            (source.point.0 as f32 + 0.5) / src_tex_w,
            (source.point.1 as f32 + 0.5) / src_tex_h,
        ];
        let src_uv_max = [
            ((source.point.0 + source.size.0) as f32 - 0.5).max(source.point.0 as f32 + 0.5)
                / src_tex_w,
            ((source.point.1 + source.size.1) as f32 - 0.5).max(source.point.1 as f32 + 0.5)
                / src_tex_h,
        ];

        let sub_uv_min = [0.5 / bucket_w as f32, 0.5 / bucket_h as f32];
        let sub_uv_max = [
            (logical_w as f32 - 0.5).max(0.5) / bucket_w as f32,
            (logical_h as f32 - 0.5).max(0.5) / bucket_h as f32,
        ];

        let mut exact_final: Option<CommandTarget> = None;
        let total_passes = active_passes.len();

        for (pass_idx, (horizontal, full_size)) in active_passes.into_iter().enumerate() {
            let is_first = pass_idx == 0;
            let is_last = pass_idx + 1 == total_passes;

            let (previous_view, previous_vertices, step_x, step_y, uv_min, uv_max) = if is_first {
                (
                    source_view,
                    self.vertex_buffer.slice(..),
                    (1.0 / scale_x) / src_tex_w,
                    (1.0 / scale_y) / src_tex_h,
                    src_uv_min,
                    src_uv_max,
                )
            } else {
                let prev = flip
                    .as_ref()
                    .expect("Previous blur buffer must exist after first pass");
                (
                    prev.color_view(),
                    self.subregion_vertex_buffer.slice(..),
                    1.0 / prev.width() as f32,
                    1.0 / prev.height() as f32,
                    sub_uv_min,
                    sub_uv_max,
                )
            };

            // See https://fgiesen.wordpress.com/2012/08/01/fast-blurs-2/
            let radius = (full_size - 1.0) / 2.0;
            let m = radius.ceil() - 1.0;
            let alpha = ((radius - m) * 255.0).floor() / 255.0;
            let last_offset = 1.0 / ((1.0 / alpha) + 1.0);
            let last_weight = alpha + 1.0;

            let uniform = BlurUniform {
                direction: if horizontal {
                    [step_x, 0.0]
                } else {
                    [0.0, step_y]
                },
                full_size,
                m,
                m2: m * 2.0,
                first_weight: alpha,
                last_offset,
                last_weight,
                uv_min,
                uv_max,
            };
            staging_belt
                .write_buffer(draw_encoder, &self.uniform_buffer, 0, self.uniform_size)
                .copy_from_slice(bytemuck::cast_slice(&[uniform]));

            if is_last && needs_exact_final {
                let final_target = CommandTarget::new_filter_only(
                    descriptors,
                    texture_pool,
                    wgpu::Extent3d {
                        width: source.size.0,
                        height: source.size.1,
                        depth_or_array_layers: 1,
                    },
                    format,
                    sample_count,
                    RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
                    draw_encoder,
                );
                self.render_with_uniform_buffers(
                    descriptors,
                    draw_encoder,
                    pipeline,
                    &final_target,
                    previous_view,
                    previous_vertices,
                    source.size,
                );
                exact_final = Some(final_target);
            } else {
                let dest = if is_first {
                    flip.as_ref().expect("flip target must exist")
                } else {
                    flop.as_ref().expect("flop target must exist")
                };
                self.render_with_uniform_buffers(
                    descriptors,
                    draw_encoder,
                    pipeline,
                    dest,
                    previous_view,
                    previous_vertices,
                    (logical_w, logical_h),
                );
                if !is_first {
                    std::mem::swap(&mut flip, &mut flop);
                }
            }
        }

        if let Some(target) = exact_final {
            Some(BlurredSubregion {
                target,
                logical_size: source.size,
            })
        } else {
            flip.map(|target| BlurredSubregion {
                target,
                logical_size: (logical_w, logical_h),
            })
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn render_with_uniform_buffers(
        &self,
        descriptors: &Descriptors,
        draw_encoder: &mut CommandEncoder,
        pipeline: &RenderPipeline,
        destination: &CommandTarget,
        source: &TextureView,
        vertices: BufferSlice,
        viewport: (u32, u32),
    ) {
        let filter_group = descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: create_debug_label!("Filter group").as_deref(),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            descriptors.bitmap_samplers.get_sampler(false, true),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                ],
            });

        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!("Blur filter").as_deref(),
            color_attachments: &[destination.color_attachments()],
            ..Default::default()
        });
        render_pass.set_viewport(0.0, 0.0, viewport.0 as f32, viewport.1 as f32, 0.0, 1.0);
        render_pass.set_scissor_rect(0, 0, viewport.0, viewport.1);
        render_pass.set_pipeline(pipeline);

        render_pass.set_bind_group(0, &filter_group, &[]);

        render_pass.set_vertex_buffer(0, vertices);
        render_pass.set_index_buffer(
            descriptors.quad.index_buffer.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        render_pass.draw_indexed(descriptors.quad.indices_quad.clone(), 0, 0..1);
    }
}
