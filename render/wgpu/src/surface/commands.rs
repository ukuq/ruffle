use crate::backend::RenderTargetMode;
use crate::blend::{BlendType, ComplexBlend, TrivialBlend};
use crate::buffer_pool::{TexturePool, bucket_filter_dim};
use crate::mesh::{DrawType, Mesh, as_mesh};
use crate::pipelines::DirectComplexBlendMode;
use crate::surface::Surface;
use crate::surface::buffers::{ChunkBufferBuilder, ChunkBuffers, DrawOffsets, DrawVertices};
use crate::surface::chunk::{ChunkBlendMode, DrawCommand};
use crate::surface::mask::{MaskMode, MaskState};
use crate::surface::region::{
    BlendRegion, RegionBounds, aabbs_disjoint, aabbs_to_clamped_region, command_screen_aabb,
    compute_blend_region, contains_layer_dependent_blend, translate_command_list,
};
use crate::surface::target::{CommandTarget, PoolOrArcTexture};
use crate::{Descriptors, PosUvVertex, as_texture};
use ruffle_render::backend::ShapeHandle;
use ruffle_render::bitmap::{BitmapHandle, PixelRegion, PixelSnapping};
use ruffle_render::commands::{Command, CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::lines::{emulate_line, emulate_line_rect};
use ruffle_render::matrix::Matrix;
use ruffle_render::transform::Transform;
use std::mem;
use swf::{BlendMode, Color, ColorTransform, Twips};
use wgpu::Backend;
use wgpu_profiler::Scope;

#[derive(Copy, Clone)]
pub enum LayerRef<'a> {
    None,
    Current,
    Parent(&'a CommandTarget),
}

/// Executes a command list directly onto `target`, flushing draw chunks and complex blends
/// in streaming order so temporary full-screen textures are immediately returned to `texture_pool`.
#[expect(clippy::too_many_arguments)]
pub fn execute_commands<'encoder, 'global: 'encoder>(
    surface: &'encoder Surface,
    target: &'encoder CommandTarget,
    render_mask_state: &'encoder mut MaskState,
    commands: CommandList,
    descriptors: &'encoder Descriptors,
    staging_belt: &'encoder mut wgpu::util::StagingBelt,
    chunk_buffers: &'encoder mut ChunkBuffers,
    draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
    meshes: &'encoder Vec<Mesh>,
    nearest_layer: LayerRef<'encoder>,
    texture_pool: &'encoder mut TexturePool,
) {
    WgpuCommandHandler::new(
        surface,
        target,
        render_mask_state,
        descriptors,
        staging_belt,
        chunk_buffers,
        draw_encoder,
        meshes,
        nearest_layer,
        texture_pool,
    )
    .execute(commands);
}

struct PendingDirectBlendBatch {
    needs_stencil: bool,
    mask_state: MaskState,
    aabbs: Vec<[f32; 4]>,
    builder: ChunkBufferBuilder,
    items: Vec<(DirectComplexBlendMode, DrawCommand)>,
}

struct WgpuCommandHandler<'encoder, 'global: 'encoder> {
    surface: &'encoder Surface,
    target: &'encoder CommandTarget,
    render_mask_state: &'encoder mut MaskState,
    descriptors: &'encoder Descriptors,
    nearest_layer: LayerRef<'encoder>,
    meshes: &'encoder Vec<Mesh>,
    staging_belt: &'encoder mut wgpu::util::StagingBelt,
    chunk_buffers: &'encoder mut ChunkBuffers,
    draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
    texture_pool: &'encoder mut TexturePool,
    emulate_lines: bool,

    current: Vec<DrawCommand>,
    chunk_buffer_builder: ChunkBufferBuilder,
    needs_stencil: bool,
    mask_state: MaskState,
    current_has_pooled_textures: bool,
    pending_direct_blends: Option<PendingDirectBlendBatch>,
}

impl<'encoder, 'global: 'encoder> WgpuCommandHandler<'encoder, 'global> {
    #[expect(clippy::too_many_arguments)]
    fn new(
        surface: &'encoder Surface,
        target: &'encoder CommandTarget,
        render_mask_state: &'encoder mut MaskState,
        descriptors: &'encoder Descriptors,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        chunk_buffers: &'encoder mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'encoder Vec<Mesh>,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
    ) -> Self {
        let chunk_buffer_builder = ChunkBufferBuilder::new(chunk_buffers, &descriptors.limits);

        // DirectX does support drawing lines, but it's very inconsistent.
        // With MSAA, lines have 1.4px thickness, which makes them too thick.
        // Without MSAA, lines have 1px thickness, but their placement is sometimes off.
        let emulate_lines = descriptors.backend == Backend::Dx12;

        Self {
            surface,
            target,
            render_mask_state,
            descriptors,
            nearest_layer,
            meshes,
            staging_belt,
            chunk_buffers,
            draw_encoder,
            texture_pool,
            emulate_lines,

            current: vec![],
            chunk_buffer_builder,
            needs_stencil: false,
            mask_state: MaskState::empty(),
            current_has_pooled_textures: false,
            pending_direct_blends: None,
        }
    }

    fn execute(&mut self, commands: CommandList) {
        commands.execute(self);
        self.flush_pending_direct_blends();
        self.flush_current();
    }

    fn flush_pending_direct_blends(&mut self) {
        let Some(batch) = self.pending_direct_blends.take() else {
            return;
        };
        if batch.items.is_empty() {
            return;
        }
        let Some(region) =
            aabbs_to_clamped_region(&batch.aabbs, self.target.width(), self.target.height())
        else {
            return;
        };
        self.surface.execute_direct_complex_blend_chunk(
            self.target,
            self.descriptors,
            self.staging_belt,
            self.chunk_buffers,
            self.draw_encoder,
            self.texture_pool,
            batch.mask_state,
            region,
            batch.items,
            batch.needs_stencil,
            batch.builder,
        );
        self.needs_stencil = batch.needs_stencil;
    }

    fn flush_current(&mut self) {
        self.flush_pending_direct_blends();
        if self.current.is_empty() {
            return;
        }
        let chunk = mem::take(&mut self.current);
        let needs_stencil = self.needs_stencil;
        let chunk_buffer_builder = mem::replace(
            &mut self.chunk_buffer_builder,
            ChunkBufferBuilder::new(self.chunk_buffers, &self.descriptors.limits),
        );
        self.needs_stencil = self.mask_state.count > 0;
        self.current_has_pooled_textures = false;

        self.surface.execute_draw_chunk(
            self.target,
            self.descriptors,
            self.staging_belt,
            self.chunk_buffers,
            self.draw_encoder,
            self.texture_pool,
            self.render_mask_state,
            chunk,
            needs_stencil,
            chunk_buffer_builder,
        );
    }

    fn push_command(&mut self, command: DrawCommand) {
        self.flush_pending_direct_blends();
        if let Some(existing) = self.current.last_mut()
            && existing.try_merge(&command)
        {
            return;
        }
        self.current.push(command);
    }

    fn add_to_current(
        &mut self,
        transform: &Transform,
        instance: &mut Option<u32>,
        vertices: DrawVertices,
        command_builder: impl FnOnce(DrawOffsets) -> DrawCommand,
    ) {
        self.flush_pending_direct_blends();
        let result = match *instance {
            Some(existing) => Ok(existing),
            None => self.chunk_buffer_builder.add_transform(transform),
        };
        let result = match result {
            Ok(new_instance) => {
                *instance = Some(new_instance);
                self.chunk_buffer_builder
                    .add_draw(&self.descriptors.quad, new_instance, vertices)
            }
            Err(e) => Err((e, vertices)),
        };

        match result {
            Ok(offsets) => {
                self.push_command(command_builder(offsets));
            }
            Err((_, vertices)) => {
                self.flush_current();
                // The transform may already have been written to the old builder, but it's not valid
                // in the new one - so we must write it again.
                let new_instance = self
                    .chunk_buffer_builder
                    .add_transform(transform)
                    .expect("Buffer must be able to fit a new transform, it was just emptied");
                *instance = Some(new_instance);
                let offsets = self
                    .chunk_buffer_builder
                    .add_draw(&self.descriptors.quad, new_instance, vertices)
                    .expect("Buffer must be able to fit a new thing, it was just emptied");
                self.push_command(command_builder(offsets));
            }
        }
    }

    fn render_bitmap_with_blend(
        &mut self,
        bitmap: BitmapHandle,
        mut transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
        blend_mode: TrivialBlend,
    ) {
        let texture = as_texture(&bitmap);

        pixel_snapping.apply(&mut transform.matrix);
        transform.matrix *= Matrix::scale(region.width() as f32, region.height() as f32);

        let binds = texture.bind_group(
            false,
            smoothing,
            &self.descriptors.device,
            &self.descriptors.bind_layouts.bitmap,
            bitmap.clone(),
            &self.descriptors.bitmap_samplers,
        );

        let command_builder = |draw_offsets| DrawCommand::RenderTexture {
            _texture: Some(PoolOrArcTexture::Manual((
                texture.texture.clone(),
                texture.view.clone(),
            ))),
            binds: binds.bind_group.clone(),
            draw_offsets,
            blend_mode,
            render_stage3d: false,
        };

        let texture_width = texture.texture.width();
        let texture_height = texture.texture.height();

        if region.x_min == 0
            && region.y_min == 0
            && region.width() == texture_width
            && region.height() == texture_height
        {
            // Special case "full texture" so that we can merge subsequent draw calls
            self.add_to_current(
                &transform,
                &mut None,
                DrawVertices::PosUvQuad,
                command_builder,
            );
        } else {
            let (u0, u1, v0, v1) = (
                region.x_min as f32 / texture_width as f32,
                region.x_max as f32 / texture_width as f32,
                region.y_min as f32 / texture_height as f32,
                region.y_max as f32 / texture_height as f32,
            );
            let vertices = &[
                PosUvVertex::new(0.0, 0.0, u0, v0, 1.0),
                PosUvVertex::new(1.0, 0.0, u1, v0, 1.0),
                PosUvVertex::new(1.0, 1.0, u1, v1, 1.0),
                PosUvVertex::new(0.0, 1.0, u0, v1, 1.0),
            ];
            self.add_to_current(
                &transform,
                &mut None,
                DrawVertices::CustomPosUvQuad(bytemuck::cast_slice(vertices)),
                command_builder,
            );
        }
    }

    /// Tier 2A: Directly blends a single axis-aligned, identity-ColorTransform bitmap
    /// onto `self.target` under any of the 7 non-layer complex blends without allocating
    /// an intermediate offscreen render target.
    fn try_direct_single_bitmap_complex_blend(
        &mut self,
        command: &Command,
        complex: ComplexBlend,
    ) -> bool {
        let Command::RenderBitmap {
            bitmap,
            transform,
            smoothing,
            pixel_snapping,
            region,
        } = command
        else {
            return false;
        };

        if transform.color_transform != ColorTransform::IDENTITY
            || transform.tz != 0.0
            || transform.perspective_projection.is_some()
        {
            return false;
        }
        if region.width() == 0 || region.height() == 0 {
            return true;
        }

        let mut matrix = transform.matrix;
        pixel_snapping.apply(&mut matrix);
        // Only handle axis-aligned positive scale directly (no rotation/skew/flip).
        if matrix.b != 0.0 || matrix.c != 0.0 || matrix.a <= 0.0 || matrix.d <= 0.0 {
            return false;
        }

        let tw = self.target.width() as f32;
        let th = self.target.height() as f32;
        if tw <= 0.0 || th <= 0.0 {
            return true;
        }

        let x0 = matrix.tx.to_pixels() as f32;
        let y0 = matrix.ty.to_pixels() as f32;
        let x1 = x0 + matrix.a * region.width() as f32;
        let y1 = y0 + matrix.d * region.height() as f32;
        if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return false;
        }

        let cx0 = x0.clamp(0.0, tw);
        let cy0 = y0.clamp(0.0, th);
        let cx1 = x1.clamp(0.0, tw);
        let cy1 = y1.clamp(0.0, th);
        if cx1 <= cx0 || cy1 <= cy0 {
            // Completely outside viewport.
            return true;
        }

        let texture = as_texture(bitmap);
        let tex_w = texture.texture.width().max(1) as f32;
        let tex_h = texture.texture.height().max(1) as f32;
        let ru0 = region.x_min as f32 / tex_w;
        let rv0 = region.y_min as f32 / tex_h;
        let ru1 = region.x_max as f32 / tex_w;
        let rv1 = region.y_max as f32 / tex_h;

        let span_x = (x1 - x0).max(f32::EPSILON);
        let span_y = (y1 - y0).max(f32::EPSILON);
        let u0 = ru0 + (ru1 - ru0) * ((cx0 - x0) / span_x);
        let u1 = ru0 + (ru1 - ru0) * ((cx1 - x0) / span_x);
        let v0 = rv0 + (rv1 - rv0) * ((cy0 - y0) / span_y);
        let v1 = rv0 + (rv1 - rv0) * ((cy1 - y0) / span_y);

        let min_x = (cx0.floor() as u32).min(self.target.width());
        let min_y = (cy0.floor() as u32).min(self.target.height());
        let max_x = (cx1.ceil() as u32).min(self.target.width());
        let max_y = (cy1.ceil() as u32).min(self.target.height());
        if max_x <= min_x || max_y <= min_y {
            return true;
        }

        let copy_region = BlendRegion {
            min_x,
            min_y,
            width: max_x - min_x,
            height: max_y - min_y,
        };
        let px0 = cx0 / tw;
        let py0 = cy0 / th;
        let px1 = cx1 / tw;
        let py1 = cy1 / th;
        let custom_quad = [
            PosUvVertex::new(px0, py0, u0, v0, 1.0),
            PosUvVertex::new(px1, py0, u1, v0, 1.0),
            PosUvVertex::new(px1, py1, u1, v1, 1.0),
            PosUvVertex::new(px0, py1, u0, v1, 1.0),
        ];

        self.flush_current();
        let needs_stencil = self.mask_state.count > 0;
        self.surface.execute_blend_chunk(
            self.target,
            self.descriptors,
            self.staging_belt,
            self.chunk_buffers,
            self.draw_encoder,
            self.texture_pool,
            *self.render_mask_state,
            self.nearest_layer,
            PoolOrArcTexture::Manual((texture.texture.clone(), texture.view.clone())),
            ChunkBlendMode::Complex(complex),
            needs_stencil,
            Some(copy_region),
            Some(custom_quad),
            *smoothing,
        );
        self.needs_stencil = needs_stencil;
        true
    }

    /// Tier 2B: Directly renders non-overlapping shapes and rects under `Overlay` or
    /// `HardLight` in a single RenderPass against a partial parent snapshot, eliminating
    /// the intermediate offscreen render target completely.
    fn try_direct_complex_blend_shapes(
        &mut self,
        commands: &CommandList,
        mode: DirectComplexBlendMode,
    ) -> bool {
        if commands.commands.is_empty() || commands.commands.len() > 16 {
            return false;
        }

        let mut aabbs: Vec<[f32; 4]> = Vec::with_capacity(commands.commands.len());
        for cmd in &commands.commands {
            match cmd {
                Command::RenderShape { shape, transform } => {
                    let mesh = as_mesh(shape);
                    if !mesh.non_overlapping_fills
                        || transform.tz != 0.0
                        || transform.perspective_projection.is_some()
                    {
                        return false;
                    }
                }
                Command::DrawRect { .. } => {}
                _ => return false,
            }
            match command_screen_aabb(cmd, 0) {
                Some(Some(aabb)) => aabbs.push(aabb),
                Some(None) => {}
                None => return false,
            }
        }

        if aabbs.is_empty() {
            return true;
        }
        // Multiple commands must be pairwise disjoint so no pixel is blended twice.
        for i in 0..aabbs.len() {
            for j in (i + 1)..aabbs.len() {
                if !aabbs_disjoint(aabbs[i], aabbs[j]) {
                    return false;
                }
            }
        }

        let Some(_region) =
            aabbs_to_clamped_region(&aabbs, self.target.width(), self.target.height())
        else {
            // Completely outside viewport.
            return true;
        };

        let needs_stencil = self.mask_state.count > 0;
        let current_mask_state = *self.render_mask_state;

        // Check whether this command can join the currently open cross-command
        // Direct Complex Blend batch (same mask state & pairwise disjoint AABBs).
        let can_append_existing = if let Some(batch) = &self.pending_direct_blends {
            batch.needs_stencil == needs_stencil
                && batch.mask_state == current_mask_state
                && batch.aabbs.len() + aabbs.len() <= 64
                && aabbs
                    .iter()
                    .all(|a| batch.aabbs.iter().all(|b| aabbs_disjoint(*a, *b)))
        } else {
            false
        };

        if !can_append_existing {
            // Flush any prior normal draws or incompatible direct blend batch first.
            self.flush_current();
        }

        // Try encoding into either the active batch or a fresh batch.
        if can_append_existing
            && let Some(batch) = self.pending_direct_blends.as_mut()
        {
            let prev_items_len = batch.items.len();
            if Self::encode_direct_blend_commands(
                &self.descriptors.quad,
                commands,
                mode,
                &mut batch.builder,
                &mut batch.items,
            ) {
                batch.aabbs.extend_from_slice(&aabbs);
                return true;
            }
            // Active batch's transform/vertex buffer ran out of space: roll back
            // partial items, flush the full batch, and fall through to a fresh batch.
            batch.items.truncate(prev_items_len);
            self.flush_pending_direct_blends();
        }

        let mut builder = ChunkBufferBuilder::new(self.chunk_buffers, &self.descriptors.limits);
        let mut items: Vec<(DirectComplexBlendMode, DrawCommand)> = Vec::new();
        if !Self::encode_direct_blend_commands(
            &self.descriptors.quad,
            commands,
            mode,
            &mut builder,
            &mut items,
        ) {
            return false;
        }
        if items.is_empty() {
            return true;
        }

        self.pending_direct_blends = Some(PendingDirectBlendBatch {
            needs_stencil,
            mask_state: current_mask_state,
            aabbs,
            builder,
            items,
        });
        true
    }

    fn encode_direct_blend_commands(
        quad: &crate::descriptors::Quad,
        commands: &CommandList,
        mode: DirectComplexBlendMode,
        builder: &mut ChunkBufferBuilder,
        out_items: &mut Vec<(DirectComplexBlendMode, DrawCommand)>,
    ) -> bool {
        for cmd in &commands.commands {
            match cmd {
                Command::RenderShape { shape, transform } => {
                    let mesh = as_mesh(shape);
                    let mut instance = None;
                    for draw in &mesh.draws {
                        if draw.indices.is_empty() {
                            continue;
                        }
                        let inst = match instance {
                            Some(existing) => existing,
                            None => match builder.add_transform(transform) {
                                Ok(i) => {
                                    instance = Some(i);
                                    i
                                }
                                Err(_) => return false,
                            },
                        };
                        let vertices = DrawVertices::CustomBuffers {
                            vertex_buffer: mesh.vertex_buffer.clone(),
                            vertex_range: draw.vertices.clone(),
                            index_buffer: mesh.index_buffer.clone(),
                            indices: draw.indices.clone(),
                        };
                        let Ok(draw_offsets) = builder.add_draw(quad, inst, vertices) else {
                            return false;
                        };
                        let draw_cmd = match &draw.draw_type {
                            DrawType::Color => DrawCommand::DrawColor { draw_offsets },
                            DrawType::Gradient { bind_group } => DrawCommand::RenderGradient {
                                bind_group: bind_group.clone(),
                                draw_offsets,
                            },
                            DrawType::Bitmap { binds } => DrawCommand::RenderTexture {
                                _texture: None,
                                binds: binds.bind_group.clone(),
                                blend_mode: TrivialBlend::Normal,
                                render_stage3d: false,
                                draw_offsets,
                            },
                        };
                        out_items.push((mode, draw_cmd));
                    }
                }
                Command::DrawRect { color, matrix } => {
                    let transform = Transform {
                        matrix: *matrix,
                        tz: 0.0,
                        color_transform: ColorTransform::multiply_from(*color),
                        perspective_projection: None,
                    };
                    let Ok(inst) = builder.add_transform(&transform) else {
                        return false;
                    };
                    let Ok(draw_offsets) =
                        builder.add_draw(quad, inst, DrawVertices::PosColorQuad)
                    else {
                        return false;
                    };
                    out_items.push((mode, DrawCommand::DrawColor { draw_offsets }));
                }
                _ => return false,
            }
        }
        true
    }
}

impl CommandHandler for WgpuCommandHandler<'_, '_> {
    fn blend(&mut self, commands: CommandList, blend_mode: RenderBlendMode) {
        let mut commands = commands;
        let is_layer = matches!(blend_mode, RenderBlendMode::Builtin(BlendMode::Layer));
        let blend_type = BlendType::from(blend_mode);

        // We currently do not support shader blends in masks. In order not to
        // break other parts of the scene, we just fall back to a normal blend.
        //
        // TODO Add support for shader blends in masks.
        let is_shader_blend_in_mask =
            self.mask_state.count > 0 && matches!(blend_type, BlendType::Shader(_));
        let blend_type = if is_shader_blend_in_mask {
            BlendType::Trivial(TrivialBlend::Normal)
        } else {
            blend_type
        };

        let drawing_mask_stencil = matches!(
            self.mask_state.mode,
            MaskMode::DrawMaskStencil | MaskMode::ClearMaskStencil
        );

        if commands.commands.is_empty()
            && !matches!(
                blend_type,
                BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
            )
        {
            return;
        }

        // Tier 1: Layer Elision.
        // A Normal blend, or a Layer blend with no nested Alpha/Erase children,
        // does not need an offscreen render target at all.
        if matches!(blend_type, BlendType::Trivial(TrivialBlend::Normal))
            && !drawing_mask_stencil
            && (!is_layer || !contains_layer_dependent_blend(&commands))
        {
            commands.execute(self);
            return;
        }

        if let BlendType::Trivial(trivial_blend) = blend_type
            && !drawing_mask_stencil
        {
            if commands.commands.len() == 1
                && matches!(commands.commands[0], Command::RenderBitmap { .. })
            {
                let Some(Command::RenderBitmap {
                    bitmap,
                    transform,
                    smoothing,
                    pixel_snapping,
                    region,
                }) = commands.commands.into_iter().next()
                else {
                    unreachable!();
                };
                self.render_bitmap_with_blend(
                    bitmap,
                    transform,
                    smoothing,
                    pixel_snapping,
                    region,
                    trivial_blend,
                );
                return;
            }
        } else if matches!(
            blend_type,
            BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
        ) && matches!(self.nearest_layer, LayerRef::None)
        {
            // An Alpha or Erase with no Layer above it has no effect.
            return;
        }

        // Tier 2A: Direct single-bitmap Complex Blend (skips intermediate current_texture RT).
        if let BlendType::Complex(complex) = blend_type
            && !matches!(complex, ComplexBlend::Alpha | ComplexBlend::Erase)
            && !drawing_mask_stencil
            && commands.commands.len() == 1
            && self.try_direct_single_bitmap_complex_blend(&commands.commands[0], complex)
        {
            return;
        }

        // Tier 2B: Direct Complex Blend for Overlay / HardLight on non-overlapping
        // shapes and rects (skips intermediate RT and copies only union bounds from parent).
        if let BlendType::Complex(complex) = blend_type
            && let Some(direct_mode) = DirectComplexBlendMode::from_complex(complex)
            && !drawing_mask_stencil
            && self.try_direct_complex_blend_shapes(&commands, direct_mode)
        {
            return;
        }

        // Tier 3: Compact Region Blend Target (< 75% target area).
        let can_use_compact_region = !is_layer
            && !matches!(
                blend_type,
                BlendType::Shader(_)
                    | BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
            );
        let compact_region = if can_use_compact_region {
            match compute_blend_region(&commands, (self.target.width(), self.target.height())) {
                RegionBounds::Empty => return,
                RegionBounds::Compact(region) => {
                    translate_command_list(
                        &mut commands,
                        -(region.min_x as i32),
                        -(region.min_y as i32),
                    );
                    Some(region)
                }
                RegionBounds::Full => None,
            }
        } else {
            None
        };

        // Flush pending commands before complex/shader blends (which read `self.target`),
        // or whenever `self.current` already holds a pooled full-screen texture so we can
        // return it to `texture_pool` and reuse it instead of allocating another full-screen texture.
        if !matches!(blend_type, BlendType::Trivial(_)) || self.current_has_pooled_textures {
            self.flush_current();
        }

        let (render_width, render_height) = match compact_region {
            Some(region) => (
                bucket_filter_dim(region.width, self.target.width()),
                bucket_filter_dim(region.height, self.target.height()),
            ),
            None => (self.target.width(), self.target.height()),
        };

        let surface = Surface::new(
            self.descriptors,
            self.surface.quality(),
            render_width,
            render_height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let target_layer = if is_layer {
            LayerRef::Current
        } else {
            match self.nearest_layer {
                LayerRef::Current => LayerRef::Parent(self.target),
                layer => layer,
            }
        };
        let clear_color = blend_type.default_color();
        let target = surface.draw_commands(
            RenderTargetMode::FreshWithColor(clear_color),
            self.descriptors,
            self.meshes,
            commands,
            self.staging_belt,
            self.chunk_buffers,
            self.draw_encoder,
            target_layer,
            self.texture_pool,
        );
        target.ensure_cleared(self.draw_encoder);

        match blend_type {
            BlendType::Trivial(blend_mode) => {
                let (blit_w, blit_h) = match compact_region {
                    Some(region) => (region.width, region.height),
                    None => (target.width(), target.height()),
                };
                let mut matrix = Matrix::scale(blit_w as f32, blit_h as f32);
                if let Some(region) = compact_region {
                    matrix.tx = Twips::from_pixels_i32(region.min_x as i32);
                    matrix.ty = Twips::from_pixels_i32(region.min_y as i32);
                }
                let transform = Transform {
                    matrix,
                    tz: 0.0,
                    color_transform: Default::default(),
                    perspective_projection: None,
                };
                let target_w = target.width();
                let target_h = target.height();
                let texture = target.take_color_texture();
                let bind_group =
                    self.descriptors
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            layout: &self.descriptors.bind_layouts.bitmap,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(texture.view()),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::Sampler(
                                        self.descriptors.bitmap_samplers.get_sampler(false, false),
                                    ),
                                },
                            ],
                            label: None,
                        });
                let sub_quad = if blit_w < target_w || blit_h < target_h {
                    let u_max = blit_w as f32 / target_w as f32;
                    let v_max = blit_h as f32 / target_h as f32;
                    Some([
                        PosUvVertex {
                            position: [0.0, 0.0],
                            uv: [0.0, 0.0, 1.0],
                        },
                        PosUvVertex {
                            position: [1.0, 0.0],
                            uv: [u_max, 0.0, 1.0],
                        },
                        PosUvVertex {
                            position: [1.0, 1.0],
                            uv: [u_max, v_max, 1.0],
                        },
                        PosUvVertex {
                            position: [0.0, 1.0],
                            uv: [0.0, v_max, 1.0],
                        },
                    ])
                } else {
                    None
                };
                let vertices = match &sub_quad {
                    Some(quad) => DrawVertices::CustomPosUvQuad(bytemuck::cast_slice(quad)),
                    None => DrawVertices::PosUvQuad,
                };
                self.add_to_current(
                    &transform,
                    &mut None,
                    vertices,
                    |draw_offsets| DrawCommand::RenderTexture {
                        _texture: Some(texture),
                        binds: bind_group,
                        draw_offsets,
                        blend_mode,
                        render_stage3d: false,
                    },
                );
                self.current_has_pooled_textures = true;
            }
            blend_type => {
                let chunk_blend_mode = match blend_type {
                    BlendType::Complex(complex) => ChunkBlendMode::Complex(complex),
                    BlendType::Shader(shader) => ChunkBlendMode::Shader(shader),
                    _ => unreachable!(),
                };
                let needs_stencil = self.mask_state.count > 0;
                let target_w = target.width() as f32;
                let target_h = target.height() as f32;
                let custom_quad = compact_region.map(|region| {
                    region.quad_vertices(
                        self.target.width(),
                        self.target.height(),
                        [
                            0.0,
                            0.0,
                            region.width as f32 / target_w,
                            region.height as f32 / target_h,
                        ],
                    )
                });
                self.surface.execute_blend_chunk(
                    self.target,
                    self.descriptors,
                    self.staging_belt,
                    self.chunk_buffers,
                    self.draw_encoder,
                    self.texture_pool,
                    *self.render_mask_state,
                    self.nearest_layer,
                    target.take_color_texture(),
                    chunk_blend_mode,
                    needs_stencil,
                    compact_region,
                    custom_quad,
                    false,
                );
                self.needs_stencil = needs_stencil;
            }
        }
    }

    fn render_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
    ) {
        self.render_bitmap_with_blend(
            bitmap,
            transform,
            smoothing,
            pixel_snapping,
            region,
            TrivialBlend::Normal,
        );
    }

    fn render_stage3d(&mut self, bitmap: BitmapHandle, mut transform: Transform) {
        {
            let texture = as_texture(&bitmap);
            transform.matrix *= Matrix::scale(
                texture.texture.width() as f32,
                texture.texture.height() as f32,
            );
        }
        let texture = as_texture(&bitmap);

        let binds = texture.bind_group(
            false,
            false,
            &self.descriptors.device,
            &self.descriptors.bind_layouts.bitmap,
            bitmap.clone(),
            &self.descriptors.bitmap_samplers,
        );
        self.add_to_current(
            &transform,
            &mut None,
            DrawVertices::PosUvQuad,
            |draw_offsets| DrawCommand::RenderTexture {
                _texture: Some(PoolOrArcTexture::Manual((
                    texture.texture.clone(),
                    texture.view.clone(),
                ))),
                draw_offsets,
                blend_mode: TrivialBlend::Normal,
                render_stage3d: true,
                binds: binds.bind_group.clone(),
            },
        );
    }

    fn render_shape(&mut self, shape: ShapeHandle, transform: Transform) {
        let mesh = as_mesh(&shape);
        let mut instance = None;
        for draw in &mesh.draws {
            let indices = if self.mask_state.mode != MaskMode::DrawMaskStencil
                && self.mask_state.mode != MaskMode::ClearMaskStencil
            {
                draw.indices.clone()
            } else {
                // Omit strokes when drawing a mask stencil.
                draw.mask_indices.clone()
            };
            if indices.is_empty() {
                continue;
            }

            let vertices = DrawVertices::CustomBuffers {
                vertex_buffer: mesh.vertex_buffer.clone(),
                vertex_range: draw.vertices.clone(),
                index_buffer: mesh.index_buffer.clone(),
                indices,
            };
            match &draw.draw_type {
                DrawType::Color => {
                    self.add_to_current(&transform, &mut instance, vertices, |draw_offsets| {
                        DrawCommand::DrawColor { draw_offsets }
                    });
                }
                DrawType::Gradient { bind_group } => {
                    self.add_to_current(&transform, &mut instance, vertices, |draw_offsets| {
                        DrawCommand::RenderGradient {
                            bind_group: bind_group.clone(),
                            draw_offsets,
                        }
                    });
                }
                DrawType::Bitmap { binds } => {
                    self.add_to_current(&transform, &mut instance, vertices, |draw_offsets| {
                        DrawCommand::RenderTexture {
                            _texture: None,
                            binds: binds.bind_group.clone(),
                            blend_mode: TrivialBlend::Normal,
                            render_stage3d: false,
                            draw_offsets,
                        }
                    });
                }
            }
        }
    }

    fn draw_rect(&mut self, color: Color, matrix: Matrix) {
        self.add_to_current(
            &Transform {
                matrix,
                tz: 0.0,
                color_transform: ColorTransform::multiply_from(color),
                perspective_projection: None,
            },
            &mut None,
            DrawVertices::PosColorQuad,
            |draw_offsets| DrawCommand::DrawColor { draw_offsets },
        );
    }

    fn draw_line(&mut self, color: Color, mut matrix: Matrix) {
        if self.emulate_lines {
            let mut cl = CommandList::new();
            emulate_line(&mut cl, color, matrix);
            cl.execute(self);
        } else {
            matrix.tx += Twips::HALF_PX;
            matrix.ty += Twips::HALF_PX;
            self.add_to_current(
                &Transform {
                    matrix,
                    tz: 0.0,
                    color_transform: ColorTransform::multiply_from(color),
                    perspective_projection: None,
                },
                &mut None,
                DrawVertices::Line,
                |draw_offsets| DrawCommand::DrawLine { draw_offsets },
            );
        }
    }

    fn draw_line_rect(&mut self, color: Color, mut matrix: Matrix) {
        if self.emulate_lines {
            let mut cl = CommandList::new();
            emulate_line_rect(&mut cl, color, matrix);
            cl.execute(self);
        } else {
            matrix.tx += Twips::HALF_PX;
            matrix.ty += Twips::HALF_PX;
            self.add_to_current(
                &Transform {
                    matrix,
                    tz: 0.0,
                    color_transform: ColorTransform::multiply_from(color),
                    perspective_projection: None,
                },
                &mut None,
                DrawVertices::RectLine,
                |draw_offsets| DrawCommand::DrawLine { draw_offsets },
            );
        }
    }

    fn push_mask(&mut self) {
        self.needs_stencil = true;
        self.mask_state.push_mask();
        self.push_command(DrawCommand::SetMask(self.mask_state));
    }

    fn activate_mask(&mut self) {
        self.needs_stencil = true;
        self.mask_state.activate_mask();
        self.push_command(DrawCommand::SetMask(self.mask_state));
    }

    fn deactivate_mask(&mut self) {
        self.needs_stencil = true;
        self.mask_state.deactivate_mask();
        self.push_command(DrawCommand::SetMask(self.mask_state));
    }

    fn pop_mask(&mut self) {
        self.needs_stencil = true;
        self.mask_state.pop_mask();
        self.push_command(DrawCommand::SetMask(self.mask_state));
    }

    fn render_alpha_mask(&mut self, maskee_commands: CommandList, mask_commands: CommandList) {
        if self.current_has_pooled_textures {
            self.flush_current();
        }
        let surface = Surface::new(
            self.descriptors,
            self.surface.quality(),
            self.target.width(),
            self.target.height(),
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let maskee = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            maskee_commands,
            self.staging_belt,
            self.chunk_buffers,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        maskee.ensure_cleared(self.draw_encoder);
        let matrix = Matrix::scale(maskee.width() as f32, maskee.height() as f32);
        let maskee = maskee.take_color_texture();

        let mask = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            mask_commands,
            self.staging_belt,
            self.chunk_buffers,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        mask.ensure_cleared(self.draw_encoder);
        let mask = mask.take_color_texture();

        let binds = self
            .descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &self.descriptors.bind_layouts.alpha_mask,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(maskee.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(mask.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(
                            self.descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
                label: None,
            });

        self.add_to_current(
            &Transform {
                matrix,
                tz: 0.0,
                color_transform: Default::default(),
                perspective_projection: None,
            },
            &mut None,
            DrawVertices::PosQuad,
            |draw_offsets| DrawCommand::RenderAlphaMask {
                maskee,
                mask,
                binds,
                draw_offsets,
            },
        );
        self.current_has_pooled_textures = true;
    }
}
