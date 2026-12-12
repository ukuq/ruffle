pub mod buffers;
mod chunk;
mod commands;
pub mod mask;
pub mod region;
pub mod target;

use crate::backend::RenderTargetMode;
use crate::blend::ComplexBlend;
use crate::buffer_pool::TexturePool;
use crate::command_encoder::{
    can_flush_inside_profiler_scope, flush_encoder_and_belt, maybe_pressure_poll_in_scope,
    resolve_chunk_pass_budget,
};
use crate::filters::FilterSource;
use crate::mesh::Mesh;
use crate::pixel_bender::{ShaderMode, run_pixelbender_shader_impl};
use crate::surface::buffers::{ChunkBufferBuilder, ChunkBuffers};
pub use crate::surface::commands::LayerRef;
use crate::surface::commands::execute_commands;
use crate::utils::run_copy_pipeline;
use crate::utils::supported_sample_count;
use crate::pipelines::DirectComplexBlendMode;
use crate::surface::region::BlendRegion;
use crate::{Descriptors, Pipelines, PosUvVertex};
use chunk::{ChunkBlendMode, CommandRenderer, DrawCommand};
use ruffle_render::commands::CommandList;
use ruffle_render::pixel_bender_support::{ImageInputTexture, PixelBenderShaderArgument};
use ruffle_render::quality::StageQuality;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use target::{CommandTarget, PoolOrArcTexture};
use tracing::instrument;
use wgpu_profiler::Scope;

use crate::surface::mask::MaskState;

/// Pixel area threshold (QHD 2560x1440) above which MSAA is automatically
/// capped to 2x unless overridden by `RUFFLE_GPU_MAX_MSAA` or `set_configured_max_msaa`.
const HIGH_RES_MSAA_CAP_PIXELS: u64 = 2560 * 1440;

static CONFIGURED_MAX_MSAA: AtomicU32 = AtomicU32::new(0);

/// Configures the runtime MSAA sample cap from CLI or saved preferences.
/// Passing `None` restores the automatic QHD/4K 2x cap (unless `RUFFLE_GPU_MAX_MSAA` is set).
pub fn set_configured_max_msaa(cap: Option<u32>) {
    let encoded = match cap {
        Some(v @ (1 | 2 | 4 | 8 | 16)) => v,
        _ => 0,
    };
    CONFIGURED_MAX_MSAA.store(encoded, Ordering::Relaxed);
}

fn max_msaa_env_override() -> Option<u32> {
    static OVERRIDE: OnceLock<Option<u32>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = std::env::var("RUFFLE_GPU_MAX_MSAA").ok()?;
        match raw.trim().parse::<u32>() {
            Ok(v @ (1 | 2 | 4 | 8 | 16)) => Some(v),
            _ => {
                tracing::warn!(
                    "Ignoring invalid RUFFLE_GPU_MAX_MSAA={raw:?} (allowed: 1, 2, 4, 8, 16)"
                );
                None
            }
        }
    })
}

pub(crate) fn effective_requested_samples(requested: u32, width: u32, height: u32) -> u32 {
    if let Some(cap) = max_msaa_env_override() {
        return requested.min(cap).max(1);
    }
    let configured = CONFIGURED_MAX_MSAA.load(Ordering::Relaxed);
    if configured != 0 {
        return requested.min(configured).max(1);
    }
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels >= HIGH_RES_MSAA_CAP_PIXELS {
        requested.min(2).max(1)
    } else {
        requested.max(1)
    }
}

#[derive(Debug)]
pub struct Surface {
    size: wgpu::Extent3d,
    quality: StageQuality,
    sample_count: u32,
    pipelines: Arc<Pipelines>,
    format: wgpu::TextureFormat,
    chunk_pass_budget: usize,
    passes_since_flush: AtomicUsize,
}

impl Surface {
    pub fn new(
        descriptors: &Descriptors,
        quality: StageQuality,
        width: u32,
        height: u32,
        frame_buffer_format: wgpu::TextureFormat,
    ) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let requested_samples = effective_requested_samples(quality.sample_count(), width, height);
        let sample_count = supported_sample_count(
            &descriptors.adapter,
            requested_samples,
            frame_buffer_format,
        );
        let pipelines = descriptors.pipelines(sample_count, frame_buffer_format);
        let chunk_pass_budget = resolve_chunk_pass_budget(descriptors.backend);
        Self {
            size,
            quality,
            sample_count,
            pipelines,
            format: frame_buffer_format,
            chunk_pass_budget,
            passes_since_flush: AtomicUsize::new(0),
        }
    }

    #[expect(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    pub fn draw_commands_and_copy_to<'encoder, 'global: 'encoder>(
        &self,
        frame_view: &wgpu::TextureView,
        render_target_mode: RenderTargetMode,
        descriptors: &'global Descriptors,
        staging_belt: &'global mut wgpu::util::StagingBelt,
        chunk_buffers: &'global mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'global Vec<Mesh>,
        commands: CommandList,
        layer: LayerRef<'encoder>,
        texture_pool: &'global mut TexturePool,
    ) {
        let target = self.draw_commands(
            render_target_mode,
            descriptors,
            meshes,
            commands,
            staging_belt,
            chunk_buffers,
            draw_encoder,
            layer,
            texture_pool,
        );

        run_copy_pipeline(
            descriptors,
            self.format,
            frame_view,
            target.color_view(),
            1,
            draw_encoder,
        );
    }

    #[expect(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    pub fn draw_commands<'encoder, 'global: 'encoder>(
        &self,
        render_target_mode: RenderTargetMode,
        descriptors: &'encoder Descriptors,
        meshes: &'encoder Vec<Mesh>,
        commands: CommandList,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        chunk_buffers: &'encoder mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
    ) -> CommandTarget {
        let target = CommandTarget::new(
            descriptors,
            texture_pool,
            self.size,
            self.format,
            self.sample_count,
            render_target_mode,
            draw_encoder,
        );

        let mut mask_state = MaskState::empty();
        execute_commands(
            self,
            &target,
            &mut mask_state,
            commands,
            descriptors,
            staging_belt,
            chunk_buffers,
            draw_encoder,
            meshes,
            nearest_layer,
            texture_pool,
        );

        // If nothing happened, ensure it's cleared so we don't operate on garbage data
        target.ensure_cleared(draw_encoder);

        target
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn execute_draw_chunk<'encoder, 'global: 'encoder>(
        &self,
        target: &CommandTarget,
        descriptors: &'encoder Descriptors,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        chunk_buffers: &'encoder mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        texture_pool: &'encoder mut TexturePool,
        mask_state: &mut MaskState,
        chunk: Vec<DrawCommand>,
        needs_stencil: bool,
        chunk_buffer_builder: ChunkBufferBuilder,
    ) {
        chunk_buffer_builder.copy_to(
            staging_belt,
            &descriptors.device,
            draw_encoder,
            chunk_buffers,
        );
        let mut render_pass = draw_encoder.scoped_render_pass(
            format!(
                "Chunked draw calls {}",
                if needs_stencil {
                    "(with stencil)"
                } else {
                    "(Stencilless)"
                }
            ),
            wgpu::RenderPassDescriptor {
                color_attachments: &[target.color_attachments()],
                depth_stencil_attachment: if needs_stencil {
                    target.stencil_attachment(descriptors, texture_pool)
                } else {
                    None
                },
                ..Default::default()
            },
        );
        render_pass.set_bind_group(0, target.globals().bind_group(), &[]);
        render_pass.set_bind_group(1, &chunk_buffers.bind_group, &[]);
        let mut renderer =
            CommandRenderer::new(&self.pipelines, chunk_buffers, mask_state, needs_stencil);

        for command in &chunk {
            renderer.execute(&mut render_pass.scope(command.name()), command);
        }
        drop(render_pass);

        self.record_pass_and_maybe_flush(descriptors, draw_encoder, staging_belt, texture_pool);
    }

    pub(crate) fn record_pass_and_maybe_flush(
        &self,
        descriptors: &Descriptors,
        draw_encoder: &mut Scope<'_, wgpu::CommandEncoder>,
        staging_belt: &mut wgpu::util::StagingBelt,
        texture_pool: &mut TexturePool,
    ) {
        if maybe_pressure_poll_in_scope(descriptors, draw_encoder, staging_belt, texture_pool) {
            self.passes_since_flush.store(0, Ordering::Relaxed);
            return;
        }
        if self.chunk_pass_budget == 0 || !can_flush_inside_profiler_scope() {
            return;
        }
        let passes = self.passes_since_flush.fetch_add(1, Ordering::Relaxed) + 1;
        if passes >= self.chunk_pass_budget {
            flush_encoder_and_belt(descriptors, draw_encoder, staging_belt, false);
            self.passes_since_flush.store(0, Ordering::Relaxed);
        }
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn execute_direct_complex_blend_chunk<'encoder, 'global: 'encoder>(
        &self,
        target: &CommandTarget,
        descriptors: &'encoder Descriptors,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        chunk_buffers: &'encoder mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        texture_pool: &'encoder mut TexturePool,
        mask_state: MaskState,
        region: BlendRegion,
        chunk: Vec<(DirectComplexBlendMode, DrawCommand)>,
        needs_stencil: bool,
        chunk_buffer_builder: ChunkBufferBuilder,
    ) {
        chunk_buffer_builder.copy_to(
            staging_belt,
            &descriptors.device,
            draw_encoder,
            chunk_buffers,
        );

        let parent_blend_buffer = target.update_blend_buffer_region(
            descriptors,
            texture_pool,
            draw_encoder,
            region.origin(),
            region.extent(),
        );
        let parent_bind_group =
            descriptors
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: create_debug_label!("Direct complex blend parent snapshot").as_deref(),
                    layout: &descriptors.bind_layouts.bitmap,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                parent_blend_buffer.view(),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(
                                descriptors.bitmap_samplers.get_sampler(false, false),
                            ),
                        },
                    ],
                });

        let mut render_pass = draw_encoder.scoped_render_pass(
            "Direct complex blend batch",
            wgpu::RenderPassDescriptor {
                color_attachments: &[target.color_attachments()],
                depth_stencil_attachment: if needs_stencil {
                    target.stencil_attachment(descriptors, texture_pool)
                } else {
                    None
                },
                ..Default::default()
            },
        );
        render_pass.set_bind_group(0, target.globals().bind_group(), &[]);
        render_pass.set_bind_group(1, &chunk_buffers.bind_group, &[]);
        if needs_stencil {
            mask_state.apply_stencil_reference(&mut render_pass);
        }

        let mut current_pipeline: Option<*const wgpu::RenderPipeline> = None;
        let mut current_index_buffer: Option<&wgpu::Buffer> = None;

        for (mode, command) in &chunk {
            let direct_pipelines = &self.pipelines.direct_complex_blends[*mode];
            let draw_offsets = match command {
                DrawCommand::DrawColor { draw_offsets } => {
                    let pipeline = if needs_stencil {
                        direct_pipelines.color.pipeline_for(mask_state.mode)
                    } else {
                        direct_pipelines.color.stencilless_pipeline()
                    };
                    let ptr: *const wgpu::RenderPipeline = pipeline;
                    if current_pipeline != Some(ptr) {
                        render_pass.set_pipeline(pipeline);
                        current_pipeline = Some(ptr);
                    }
                    render_pass.set_bind_group(2, &parent_bind_group, &[]);
                    draw_offsets
                }
                DrawCommand::RenderGradient {
                    bind_group,
                    draw_offsets,
                } => {
                    let pipeline = if needs_stencil {
                        direct_pipelines.gradient.pipeline_for(mask_state.mode)
                    } else {
                        direct_pipelines.gradient.stencilless_pipeline()
                    };
                    let ptr: *const wgpu::RenderPipeline = pipeline;
                    if current_pipeline != Some(ptr) {
                        render_pass.set_pipeline(pipeline);
                        current_pipeline = Some(ptr);
                    }
                    render_pass.set_bind_group(2, bind_group, &[]);
                    render_pass.set_bind_group(3, &parent_bind_group, &[]);
                    draw_offsets
                }
                DrawCommand::RenderTexture {
                    binds,
                    draw_offsets,
                    ..
                } => {
                    let pipeline = if needs_stencil {
                        direct_pipelines.bitmap.pipeline_for(mask_state.mode)
                    } else {
                        direct_pipelines.bitmap.stencilless_pipeline()
                    };
                    let ptr: *const wgpu::RenderPipeline = pipeline;
                    if current_pipeline != Some(ptr) {
                        render_pass.set_pipeline(pipeline);
                        current_pipeline = Some(ptr);
                    }
                    render_pass.set_bind_group(2, binds, &[]);
                    render_pass.set_bind_group(3, &parent_bind_group, &[]);
                    draw_offsets
                }
                _ => continue,
            };

            render_pass.set_vertex_buffer(
                0,
                draw_offsets
                    .vertex_buffer
                    .as_ref()
                    .unwrap_or(&chunk_buffers.vertex_buffer)
                    .slice(draw_offsets.vertices.clone()),
            );
            if current_index_buffer != Some(&draw_offsets.index_buffer) {
                render_pass.set_index_buffer(
                    draw_offsets.index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                current_index_buffer = Some(&draw_offsets.index_buffer);
            }
            render_pass.draw_indexed(
                draw_offsets.indices.clone(),
                0,
                draw_offsets.instances.clone(),
            );
        }
        drop(render_pass);

        self.record_pass_and_maybe_flush(descriptors, draw_encoder, staging_belt, texture_pool);
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn execute_blend_chunk<'encoder, 'global: 'encoder>(
        &self,
        target: &CommandTarget,
        descriptors: &'encoder Descriptors,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        chunk_buffers: &'encoder mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        texture_pool: &'encoder mut TexturePool,
        mask_state: MaskState,
        nearest_layer: LayerRef<'_>,
        texture: PoolOrArcTexture,
        blend_mode: ChunkBlendMode,
        needs_stencil: bool,
        copy_region: Option<BlendRegion>,
        custom_quad: Option<[PosUvVertex; 4]>,
        smoothing: bool,
    ) {
        match blend_mode {
            ChunkBlendMode::Shader(shader) => {
                assert!(!needs_stencil, "Shader blend mode not implemented in masks");
                let parent_blend_buffer =
                    target.update_blend_buffer(descriptors, texture_pool, draw_encoder);
                run_pixelbender_shader_impl(
                    descriptors,
                    shader,
                    ShaderMode::Filter,
                    &[
                        PixelBenderShaderArgument::ImageInput {
                            index: 0,
                            channels: 0xFF,
                            name: "background".to_string(),
                            texture: Some(ImageInputTexture::TextureRef(
                                parent_blend_buffer.texture(),
                            )),
                        },
                        PixelBenderShaderArgument::ImageInput {
                            index: 1,
                            channels: 0xff,
                            name: "foreground".to_string(),
                            texture: Some(ImageInputTexture::TextureRef(texture.texture())),
                        },
                    ],
                    parent_blend_buffer.texture(),
                    draw_encoder,
                    target.color_attachments(),
                    target.sample_count(),
                    &FilterSource::for_entire_texture(texture.texture(), texture.view()),
                )
                .expect("Failed to run PixelBender blend mode");
            }
            ChunkBlendMode::Complex(blend_mode) => {
                let parent = match blend_mode {
                    ComplexBlend::Alpha | ComplexBlend::Erase => {
                        match nearest_layer {
                            LayerRef::None => {
                                // An Alpha or Erase with no Layer above it should be ignored
                                return;
                            }
                            LayerRef::Current => target,
                            LayerRef::Parent(layer) => layer,
                        }
                    }
                    _ => target,
                };

                let parent_blend_buffer = if let Some(region) = copy_region {
                    parent.update_blend_buffer_region(
                        descriptors,
                        texture_pool,
                        draw_encoder,
                        region.origin(),
                        region.extent(),
                    )
                } else {
                    parent.update_blend_buffer(descriptors, texture_pool, draw_encoder)
                };

                let quad_bytes_len = if let Some(verts) = custom_quad {
                    let bytes: &[u8] = bytemuck::cast_slice(&verts);
                    let len = bytes.len() as u64;
                    chunk_buffers.ensure_vertex_buffer_fit(&descriptors.device, len);
                    if let Some(size) = wgpu::BufferSize::new(len) {
                        staging_belt
                            .write_buffer(draw_encoder, &chunk_buffers.vertex_buffer, 0, size)
                            .copy_from_slice(bytes);
                    }
                    Some(len)
                } else {
                    None
                };

                let blend_bind_group =
                    descriptors
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: create_debug_label!(
                                "Complex blend binds {:?} {}",
                                blend_mode,
                                if needs_stencil {
                                    "(with stencil)"
                                } else {
                                    "(Stencilless)"
                                }
                            )
                            .as_deref(),
                            layout: &descriptors.bind_layouts.blend,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(
                                        parent_blend_buffer.view(),
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(texture.view()),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Sampler(
                                        descriptors.bitmap_samplers.get_sampler(false, smoothing),
                                    ),
                                },
                            ],
                        });

                let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: create_debug_label!(
                        "Complex blend {:?} {}",
                        blend_mode,
                        if needs_stencil {
                            "(with stencil)"
                        } else {
                            "(Stencilless)"
                        }
                    )
                    .as_deref(),
                    color_attachments: &[target.color_attachments()],
                    depth_stencil_attachment: if needs_stencil {
                        target.stencil_attachment(descriptors, texture_pool)
                    } else {
                        None
                    },
                    ..Default::default()
                });
                render_pass.set_bind_group(0, target.globals().bind_group(), &[]);

                if needs_stencil {
                    mask_state.apply_stencil_reference(&mut render_pass);
                    render_pass.set_pipeline(
                        self.pipelines.complex_blends[blend_mode].pipeline_for(mask_state.mode),
                    );
                } else {
                    render_pass.set_pipeline(
                        self.pipelines.complex_blends[blend_mode].stencilless_pipeline(),
                    );
                }

                render_pass.set_bind_group(2, &blend_bind_group, &[]);

                if let Some(len) = quad_bytes_len {
                    render_pass.set_vertex_buffer(0, chunk_buffers.vertex_buffer.slice(0..len));
                } else {
                    render_pass.set_vertex_buffer(
                        0,
                        descriptors
                            .quad
                            .vertex_buffer
                            .slice(descriptors.quad.vertices_pos_uv.clone()),
                    );
                }
                render_pass.set_index_buffer(
                    descriptors.quad.index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );

                render_pass.draw_indexed(descriptors.quad.indices_quad.clone(), 0, 0..1);
                drop(render_pass);

                self.record_pass_and_maybe_flush(
                    descriptors,
                    draw_encoder,
                    staging_belt,
                    texture_pool,
                );
            }
        }
    }

    pub fn quality(&self) -> StageQuality {
        self.quality
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    pub fn size(&self) -> wgpu::Extent3d {
        self.size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_res_msaa_cap_preserves_1080p_and_caps_qhd_4k() {
        assert_eq!(effective_requested_samples(4, 1920, 1080), 4);
        assert_eq!(effective_requested_samples(2, 1920, 1080), 2);
        assert_eq!(effective_requested_samples(1, 1920, 1080), 1);

        // QHD and 4K automatically cap to 2x MSAA (unless RUFFLE_GPU_MAX_MSAA is set).
        assert_eq!(effective_requested_samples(4, 2560, 1440), 2);
        assert_eq!(effective_requested_samples(4, 3840, 2160), 2);
        assert_eq!(effective_requested_samples(1, 3840, 2160), 1);
    }
}
