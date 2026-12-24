use crate::buffer_builder::BufferBuilder;
use crate::buffer_pool::{
    BufferPool, DEFAULT_EMPTY_LARGE_TEXTURE_IDLE_MS, DEFAULT_SMALL_TEXTURE_IDLE_MS, TexturePool,
    default_empty_texture_pool_budget, default_offscreen_pool_budget, default_texture_pool_budget,
};
use crate::command_encoder::flush_encoder_and_belt;
use crate::context3d::WgpuContext3D;
use crate::filters::{FilterOutput, FilterSource};
use crate::mesh::{CommonGradient, Mesh, PendingDraw};
use crate::pixel_bender::{ShaderMode, run_pixelbender_shader_impl};
use crate::surface::buffers::ChunkBuffers;
use crate::surface::{LayerRef, Surface};
use crate::target::{MaybeOwnedBuffer, TextureTarget};
use crate::target::{RenderTargetFrame, TextureBufferInfo};
use crate::utils::{BufferDimensions, run_copy_pipeline};
use crate::{
    Descriptors, Error, QueueSyncHandle, RenderTarget, SwapChainTarget, Texture,
    TextureDiagnosticCounters, TextureDiagnosticKind, as_texture, format_list, get_backend_names,
};
use image::imageops::FilterType;
use ruffle_render::backend::{
    BitmapCacheEntry, Context3D, Context3DProfile, PixelBenderOutput, PixelBenderTarget,
};
use ruffle_render::backend::{RenderBackend, ShapeHandle, ViewportDimensions};
use ruffle_render::bitmap::{
    Bitmap, BitmapFormat, BitmapHandle, BitmapSource, PixelRegion, RgbaBufRead, SyncHandle,
};
use ruffle_render::commands::CommandList;
use ruffle_render::error::Error as BitmapError;
use ruffle_render::filters::Filter;
use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use ruffle_render::pixel_bender_support::PixelBenderShaderArgument;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::DistilledShape;
use ruffle_render::tessellator::ShapeTessellator;
use std::any::Any;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;
use swf::Color;
use tracing::instrument;
use wgpu::SubmissionIndex;
use wgpu_profiler::{GpuProfiler, GpuProfilerSettings};

/// Creates a wgpu instance with Ruffle's required configuration.
///
/// This disables indirect call validation because wgpu's validation runs a compute
/// shader that uses `array<u32>`, which requires the `DYNAMIC_ARRAY_SIZE` feature.
/// However, wgpu runs this shader without first checking if the device supports
/// that feature, causing device creation to fail on GPUs that lack it.
/// Since Ruffle doesn't use indirect draws, disabling this validation has no
/// functional impact.
///
/// See <https://github.com/gfx-rs/wgpu/issues/8799>
pub fn create_wgpu_instance(
    backends: wgpu::Backends,
    backend_options: wgpu::BackendOptions,
    display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>,
) -> wgpu::Instance {
    let descriptor = match display {
        Some(display) => wgpu::InstanceDescriptor::new_with_display_handle(display),
        None => wgpu::InstanceDescriptor::new_without_display_handle(),
    };
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        flags: wgpu::InstanceFlags::default()
            .difference(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL)
            .with_env(),
        backend_options,
        ..descriptor
    })
}

pub struct WgpuRenderBackend<T: RenderTarget> {
    pub(crate) descriptors: Arc<Descriptors>,
    target: T,
    surface: Surface,
    meshes: Vec<Mesh>,
    shape_tessellator: ShapeTessellator,
    // This is currently unused - we just store it to report in
    // `get_viewport_dimensions`
    viewport_scale_factor: f64,
    texture_pool: TexturePool,
    offscreen_texture_pool: TexturePool,
    empty_texture_pool: TexturePool,
    pub(crate) offscreen_buffer_pool: Arc<BufferPool<wgpu::Buffer, BufferDimensions>>,
    chunk_buffers: ChunkBuffers,
    active_frame: ActiveFrame,
    in_flight_submissions: VecDeque<SubmissionIndex>,
    profiler: GpuProfiler,
    diagnostics: WgpuRenderDiagnostics,
    texture_diagnostics: Arc<TextureDiagnosticCounters>,
}

#[derive(Debug, Default)]
struct WgpuRenderDiagnostics {
    submitted_frames: u64,
    cache_entries: u64,
    registered_bitmaps: u64,
    registered_bitmap_bytes: u64,
    updated_textures: u64,
    updated_texture_bytes: u64,
    empty_textures: u64,
    empty_textures_created: u64,
    empty_texture_bytes: u64,
    offscreen_renders: u64,
    offscreen_render_bytes: u64,
    filters_applied: u64,
    filter_copy_bytes: u64,
    pixelbender_shaders: u64,
    pixelbender_runs: u64,
    pixelbender_temporary_textures: u64,
    sync_handles_resolved: u64,
}

fn rgba_bytes(width: u32, height: u32) -> u64 {
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(4)
}

fn bytes_to_mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

impl WgpuRenderBackend<SwapChainTarget> {
    #[cfg(target_family = "wasm")]
    pub async fn for_canvas(
        canvas: web_sys::HtmlCanvasElement,
        webgpu: bool,
    ) -> Result<Self, Error> {
        let backends = if webgpu {
            wgpu::Backends::BROWSER_WEBGPU
        } else {
            wgpu::Backends::GL
        };
        let instance = create_wgpu_instance(
            backends,
            wgpu::BackendOptions {
                gl: wgpu::GlBackendOptions {
                    // See <https://github.com/gfx-rs/wgpu/releases/tag/v25.0.0>
                    fence_behavior: wgpu::GlFenceBehavior::AutoFinish,
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
        );
        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas))?;
        let (adapter, device, queue) = request_adapter_and_device(
            backends,
            &instance,
            Some(&surface),
            wgpu::PowerPreference::HighPerformance,
        )
        .await?;
        let descriptors = Descriptors::new(instance, adapter, device, queue);
        let target =
            SwapChainTarget::new(surface, &descriptors.adapter, (1, 1), &descriptors.device);
        Self::new(Arc::new(descriptors), target)
    }

    /// # Safety
    ///  See [`wgpu::SurfaceTargetUnsafe`] variants for safety requirements.
    ///
    /// Since wgpu 29, a display handle is needed at instance creation time:
    /// pass one via `display`, or make sure the `window` target carries a raw
    /// display handle (note that `SurfaceTargetUnsafe::from_window` does not
    /// provide one). Prefer passing `display` - some backends (e.g. GL via
    /// EGL) select their platform when the instance is created, before the
    /// target's display handle is seen.
    #[cfg(not(target_family = "wasm"))]
    pub unsafe fn for_window_unsafe(
        window: wgpu::SurfaceTargetUnsafe,
        size: (u32, u32),
        backend: wgpu::Backends,
        power_preference: wgpu::PowerPreference,
        display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>,
    ) -> Result<Self, Error> {
        if wgpu::Backends::SECONDARY.contains(backend) {
            tracing::warn!(
                "{} graphics backend support may not be fully supported.",
                format_list(&get_backend_names(backend), "and")
            );
        }
        let instance = create_wgpu_instance(backend, wgpu::BackendOptions::default(), display);
        let surface = unsafe { instance.create_surface_unsafe(window)? };
        let (adapter, device, queue) = futures::executor::block_on(request_adapter_and_device(
            backend,
            &instance,
            Some(&surface),
            power_preference,
        ))?;
        let descriptors = Descriptors::new(instance, adapter, device, queue);
        let target = SwapChainTarget::new(surface, &descriptors.adapter, size, &descriptors.device);
        Self::new(Arc::new(descriptors), target)
    }

    /// # Safety
    ///  See [`wgpu::SurfaceTargetUnsafe`] variants for safety requirements.
    #[cfg(not(target_family = "wasm"))]
    pub unsafe fn recreate_surface_unsafe(
        &mut self,
        window: wgpu::SurfaceTargetUnsafe,
        size: (u32, u32),
    ) -> Result<(), Error> {
        let descriptors = &self.descriptors;
        let surface = unsafe { descriptors.wgpu_instance.create_surface_unsafe(window)? };
        self.target =
            SwapChainTarget::new(surface, &descriptors.adapter, size, &descriptors.device);
        Ok(())
    }
}

#[cfg(not(target_family = "wasm"))]
impl WgpuRenderBackend<crate::target::TextureTarget> {
    pub fn for_offscreen(
        size: (u32, u32),
        backend: wgpu::Backends,
        power_preference: wgpu::PowerPreference,
    ) -> Result<Self, Error> {
        if wgpu::Backends::SECONDARY.contains(backend) {
            tracing::warn!(
                "{} graphics backend support may not be fully supported.",
                format_list(&get_backend_names(backend), "and")
            );
        }
        let instance = create_wgpu_instance(backend, wgpu::BackendOptions::default(), None);
        let (adapter, device, queue) = futures::executor::block_on(request_adapter_and_device(
            backend,
            &instance,
            None,
            power_preference,
        ))?;
        let descriptors = Descriptors::new(instance, adapter, device, queue);
        let target = crate::target::TextureTarget::new(&descriptors.device, size)?;
        Self::new(Arc::new(descriptors), target)
    }

    pub fn capture_frame(&self) -> Option<image::RgbaImage> {
        use crate::utils::buffer_to_image;
        if let Some(buffer) = &self.target.buffer {
            let (buffer, dimensions) = buffer.buffer.inner();
            Some(buffer_to_image(
                &self.descriptors.device,
                buffer,
                dimensions,
                None,
                self.target.size,
            ))
        } else {
            None
        }
    }
}

impl<T: RenderTarget> WgpuRenderBackend<T> {
    pub fn new(descriptors: Arc<Descriptors>, target: T) -> Result<Self, Error> {
        if target.width() > descriptors.limits.max_texture_dimension_2d
            || target.height() > descriptors.limits.max_texture_dimension_2d
        {
            return Err(format!(
                "Render target texture cannot be larger than {}px on either dimension (requested {} x {})",
                descriptors.limits.max_texture_dimension_2d,
                target.width(),
                target.height()
            )
                .into());
        }

        let surface = Surface::new(
            &descriptors,
            StageQuality::Low,
            target.width(),
            target.height(),
            target.format(),
        );

        let offscreen_buffer_pool = BufferPool::new(Box::new(
            |descriptors: &Descriptors, dimensions: &BufferDimensions| {
                descriptors.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: dimensions.size(),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            },
        ));

        let chunk_buffers = ChunkBuffers::new(&descriptors);
        let active_frame = ActiveFrame::new(&descriptors);
        let texture_diagnostics = Arc::new(TextureDiagnosticCounters::default());

        let profiler_settings = GpuProfilerSettings {
            enable_timer_queries: cfg!(feature = "profile-with-tracy"),
            enable_debug_groups: cfg!(feature = "render_debug_labels"),
            ..Default::default()
        };
        #[cfg(feature = "profile-with-tracy")]
        let profiler = GpuProfiler::new_with_tracy_client(
            profiler_settings,
            descriptors.backend,
            &descriptors.device,
            &descriptors.queue,
        )?;
        #[cfg(not(feature = "profile-with-tracy"))]
        let profiler = GpuProfiler::new(&descriptors.device, profiler_settings)?;

        let pool_budget = default_texture_pool_budget(target.width(), target.height());
        let offscreen_budget = default_offscreen_pool_budget(target.width(), target.height());
        let empty_budget = default_empty_texture_pool_budget(target.width(), target.height());
        descriptors
            .filters
            .update_auto_soft_filter_scale_for_viewport(target.width(), target.height());

        Ok(Self {
            descriptors,
            target,
            surface,
            meshes: Vec::new(),
            shape_tessellator: ShapeTessellator::new(),
            viewport_scale_factor: 1.0,
            texture_pool: TexturePool::with_budget(pool_budget),
            offscreen_texture_pool: TexturePool::with_budget(offscreen_budget),
            empty_texture_pool: TexturePool::with_budget(empty_budget),
            offscreen_buffer_pool: Arc::new(offscreen_buffer_pool),
            chunk_buffers,
            active_frame,
            in_flight_submissions: VecDeque::with_capacity(4),
            profiler,
            diagnostics: WgpuRenderDiagnostics::default(),
            texture_diagnostics,
        })
    }

    fn register_shape_internal(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        scale: f32,
    ) -> Mesh {
        let shape_id = shape.id;
        let lyon_mesh =
            self.shape_tessellator
                .tessellate_shape_with_scale(shape, bitmap_source, scale);

        let mut draws = Vec::with_capacity(lyon_mesh.draws.len());
        let mut uniform_buffer = BufferBuilder::new(
            &self.descriptors.limits,
            self.descriptors.limits.min_uniform_buffer_offset_alignment,
        );
        let mut vertex_buffer = BufferBuilder::new(&self.descriptors.limits, 0);
        let mut index_buffer = BufferBuilder::new(&self.descriptors.limits, 0);
        let mut indices_so_far = 0;
        let mut gradients = Vec::with_capacity(lyon_mesh.gradients.len());

        for gradient in lyon_mesh.gradients {
            gradients.push(CommonGradient::new(
                &self.descriptors,
                gradient,
                &mut uniform_buffer,
            ));
        }

        let mut draw_bounds: Vec<[f32; 4]> = Vec::with_capacity(lyon_mesh.draws.len());
        let mut local_bounds: Option<[f32; 4]> = None;

        for draw in lyon_mesh.draws {
            let mut single_bounds: Option<[f32; 4]> = None;
            for vertex in &draw.vertices {
                if !vertex.x.is_finite() || !vertex.y.is_finite() {
                    continue;
                }
                single_bounds = Some(match single_bounds {
                    Some([min_x, min_y, max_x, max_y]) => [
                        min_x.min(vertex.x),
                        min_y.min(vertex.y),
                        max_x.max(vertex.x),
                        max_y.max(vertex.y),
                    ],
                    None => [vertex.x, vertex.y, vertex.x, vertex.y],
                });
            }

            let draw_id = draws.len();
            if let Some(draw) = PendingDraw::new(
                self,
                bitmap_source,
                draw,
                shape_id,
                draw_id,
                &mut vertex_buffer,
                &mut index_buffer,
                &mut indices_so_far,
            ) {
                if let Some(b) = single_bounds {
                    draw_bounds.push(b);
                    local_bounds = Some(match local_bounds {
                        Some([min_x, min_y, max_x, max_y]) => [
                            min_x.min(b[0]),
                            min_y.min(b[1]),
                            max_x.max(b[2]),
                            max_y.max(b[3]),
                        ],
                        None => b,
                    });
                }
                draws.push(draw);
            }
        }

        let non_overlapping_fills = if draw_bounds.len() <= 1 {
            true
        } else if draw_bounds.len() <= 16 {
            let mut disjoint = true;
            'outer: for i in 0..draw_bounds.len() {
                for j in (i + 1)..draw_bounds.len() {
                    let a = draw_bounds[i];
                    let b = draw_bounds[j];
                    let separated = a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1];
                    if !separated {
                        disjoint = false;
                        break 'outer;
                    }
                }
            }
            disjoint
        } else {
            false
        };

        let uniform_buffer = uniform_buffer.finish(
            &self.descriptors.device,
            create_debug_label!("Shape {} uniforms", shape_id),
            wgpu::BufferUsages::UNIFORM,
        );
        let vertex_buffer = vertex_buffer.finish(
            &self.descriptors.device,
            create_debug_label!("Shape {} vertices", shape_id),
            wgpu::BufferUsages::VERTEX,
        );
        let index_buffer = index_buffer.finish(
            &self.descriptors.device,
            create_debug_label!("Shape {} indices", shape_id),
            wgpu::BufferUsages::INDEX,
        );

        let draws = draws
            .into_iter()
            .map(|d| d.finish(&self.descriptors, &uniform_buffer, &gradients))
            .collect();

        Mesh {
            draws,
            vertex_buffer,
            index_buffer,
            local_bounds,
            non_overlapping_fills,
        }
    }

    fn clamp_bitmap(&self, bitmap: &mut Bitmap) -> bool {
        let max_size = self.descriptors.limits.max_texture_dimension_2d;
        if bitmap.width() > max_size || bitmap.height() > max_size {
            let image =
                image::RgbaImage::from_raw(bitmap.width(), bitmap.height(), bitmap.data().to_vec())
                    .expect("Width and height of bitmap must match bitmap data");

            let ratio = bitmap.width() as f32 / bitmap.height() as f32;
            let mut width = bitmap.width();
            let mut height = bitmap.height();
            if width > max_size {
                width = max_size;
                height = (max_size as f32 / ratio) as u32;
            }
            if height > max_size {
                height = max_size;
                width = (max_size as f32 * ratio) as u32;
            }
            let resized = image::imageops::resize(&image, width, height, FilterType::CatmullRom);
            *bitmap = Bitmap::new(width, height, BitmapFormat::Rgba, resized.into_raw());
            true
        } else {
            false
        }
    }

    pub fn descriptors(&self) -> &Arc<Descriptors> {
        &self.descriptors
    }

    pub fn target(&self) -> &T {
        &self.target
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.descriptors.device
    }

    /// Sets the soft-filter blur downscale percentage (`50`, `75`, or `100`)
    /// used by `GlowFilter` and `DropShadowFilter`, returning the normalized value.
    pub fn set_soft_filter_scale(&self, percent: u8) -> u8 {
        self.descriptors
            .filters
            .set_soft_filter_scale_percent(percent)
    }

    pub fn soft_filter_scale(&self) -> u8 {
        self.descriptors.filters.soft_filter_scale_percent()
    }

    pub fn make_queue_sync_handle(
        &self,
        target: TextureTarget,
        index: Option<SubmissionIndex>,
        destination: BitmapHandle,
        copy_area: PixelRegion,
    ) -> Box<QueueSyncHandle> {
        match target.take_buffer() {
            None => Box::new(QueueSyncHandle::NotCopied {
                handle: destination,
                copy_area,
                descriptors: self.descriptors.clone(),
                pool: self.offscreen_buffer_pool.clone(),
            }),
            Some(TextureBufferInfo {
                buffer: MaybeOwnedBuffer::Borrowed(buffer, copy_dimensions),
                ..
            }) => Box::new(QueueSyncHandle::AlreadyCopied {
                index,
                buffer,
                copy_dimensions,
                descriptors: self.descriptors.clone(),
            }),
            Some(TextureBufferInfo {
                buffer: MaybeOwnedBuffer::Owned(..),
                ..
            }) => unreachable!("Buffer must be Borrowed as it was set to be Borrowed earlier"),
        }
    }
}

impl<T: RenderTarget + 'static> RenderBackend for WgpuRenderBackend<T> {
    fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
        // Avoid panics from creating 0-sized framebuffers.
        // TODO: find a way to bubble an error when the size is too large
        let width = std::cmp::max(
            std::cmp::min(
                dimensions.width,
                self.descriptors.limits.max_texture_dimension_2d,
            ),
            1,
        );
        let height = std::cmp::max(
            std::cmp::min(
                dimensions.height,
                self.descriptors.limits.max_texture_dimension_2d,
            ),
            1,
        );
        self.target.resize(&self.descriptors.device, width, height);

        self.surface = Surface::new(
            &self.descriptors,
            self.surface.quality(),
            width,
            height,
            self.target.format(),
        );

        self.viewport_scale_factor = dimensions.scale_factor;
        let pool_budget = default_texture_pool_budget(width, height);
        let offscreen_budget = default_offscreen_pool_budget(width, height);
        let empty_budget = default_empty_texture_pool_budget(width, height);
        self.texture_pool = TexturePool::with_budget(pool_budget);
        self.offscreen_texture_pool
            .set_budget_bytes(offscreen_budget);
        self.empty_texture_pool.set_budget_bytes(empty_budget);
        self.descriptors
            .filters
            .update_auto_soft_filter_scale_for_viewport(width, height);
    }

    fn create_context3d(
        &mut self,
        profile: Context3DProfile,
    ) -> Result<Box<dyn Context3D>, BitmapError> {
        Ok(Box::new(WgpuContext3D::new(
            self.descriptors.clone(),
            profile,
        )))
    }

    fn debug_info(&self) -> Cow<'static, str> {
        let mut result = vec![];
        result.push("Renderer: wgpu".to_string());

        let info = self.descriptors.adapter.get_info();
        result.push(format!("Adapter Backend: {:?}", info.backend));
        result.push(format!("Adapter Name: {:?}", info.name));
        result.push(format!("Adapter Device Type: {:?}", info.device_type));
        result.push(format!("Adapter Driver Name: {:?}", info.driver));
        result.push(format!("Adapter Driver Info: {:?}", info.driver_info));

        let enabled_features = self.descriptors.device.features();
        let available_features = self.descriptors.adapter.features() - enabled_features;
        let current_limits = &self.descriptors.limits;

        result.push(format!("Enabled features: {enabled_features:?}"));
        result.push(format!("Available features: {available_features:?}"));
        result.push(format!("Current limits: {current_limits:?}"));
        result.push(format!("Surface quality: {}", self.surface.quality()));
        result.push(format!("Surface samples: {}", self.surface.sample_count()));
        result.push(format!("Surface size: {:?}", self.surface.size()));

        Cow::Owned(result.join("\n"))
    }

    fn diagnostic_info(&self) -> Cow<'static, str> {
        let diagnostics = &self.diagnostics;
        let texture_diagnostics = self.texture_diagnostics.snapshot();
        let (tex_buckets, tex_idle_count) = self.texture_pool.idle_counts();
        let (offscreen_buckets, offscreen_idle_count) = self.offscreen_texture_pool.idle_counts();
        let (empty_buckets, empty_idle_count) = self.empty_texture_pool.idle_counts();
        let (offscreen_buf_count, offscreen_buf_bytes) =
            self.offscreen_buffer_pool.sum_idle_with(|buf| buf.size());
        let counters = self.descriptors.device.get_internal_counters();
        let (wgpu_alloc_mb, wgpu_reserved_mb, wgpu_blocks) = self
            .descriptors
            .device
            .generate_allocator_report()
            .map(|r| {
                (
                    bytes_to_mb(r.total_allocated_bytes),
                    bytes_to_mb(r.total_reserved_bytes),
                    r.blocks.len(),
                )
            })
            .unwrap_or((0.0, 0.0, 0));
        Cow::Owned(format!(
            "renderer=wgpu submitted_frames={} cache_entries={} registered_bitmaps={} registered_bitmap_mb={:.1} updated_textures={} updated_texture_mb={:.1} empty_textures={} empty_textures_created={} empty_texture_mb={:.1} offscreen_renders={} offscreen_render_mb={:.1} filters_applied={} filter_copy_mb={:.1} pixelbender_shaders={} pixelbender_runs={} pixelbender_temporary_textures={} sync_handles_resolved={} live_registered_bitmaps={} live_registered_bitmap_mb={:.1} live_empty_textures={} live_empty_texture_mb={:.1} live_pixelbender_temporary_textures={} live_pixelbender_temporary_mb={:.1} texture_pool_idle_mb={:.1} texture_pool_idle_count={} texture_pool_buckets={} offscreen_pool_idle_mb={:.1} offscreen_pool_idle_count={} offscreen_pool_buckets={} empty_pool_idle_mb={:.1} empty_pool_idle_count={} empty_pool_buckets={} texture_pool_budget_mb={:.1} offscreen_buf_idle_count={} offscreen_buf_idle_mb={:.1} wgpu_hal_tex={} wgpu_hal_views={} wgpu_hal_bufs={} wgpu_hal_bgs={} wgpu_hal_pipes={} wgpu_hal_tex_mb={:.1} wgpu_hal_buf_mb={:.1} wgpu_hal_mem_allocs={} wgpu_alloc_mb={:.1} wgpu_reserved_mb={:.1} wgpu_blocks={}",
            diagnostics.submitted_frames,
            diagnostics.cache_entries,
            diagnostics.registered_bitmaps,
            bytes_to_mb(diagnostics.registered_bitmap_bytes),
            diagnostics.updated_textures,
            bytes_to_mb(diagnostics.updated_texture_bytes),
            diagnostics.empty_textures,
            diagnostics.empty_textures_created,
            bytes_to_mb(diagnostics.empty_texture_bytes),
            diagnostics.offscreen_renders,
            bytes_to_mb(diagnostics.offscreen_render_bytes),
            diagnostics.filters_applied,
            bytes_to_mb(diagnostics.filter_copy_bytes),
            diagnostics.pixelbender_shaders,
            diagnostics.pixelbender_runs,
            diagnostics.pixelbender_temporary_textures,
            diagnostics.sync_handles_resolved,
            texture_diagnostics.live_registered_bitmaps,
            bytes_to_mb(texture_diagnostics.live_registered_bitmap_bytes),
            texture_diagnostics.live_empty_textures,
            bytes_to_mb(texture_diagnostics.live_empty_texture_bytes),
            texture_diagnostics.live_pixelbender_temporaries,
            bytes_to_mb(texture_diagnostics.live_pixelbender_temporary_bytes),
            bytes_to_mb(self.texture_pool.total_idle_bytes()),
            tex_idle_count,
            tex_buckets,
            bytes_to_mb(self.offscreen_texture_pool.total_idle_bytes()),
            offscreen_idle_count,
            offscreen_buckets,
            bytes_to_mb(self.empty_texture_pool.total_idle_bytes()),
            empty_idle_count,
            empty_buckets,
            bytes_to_mb(self.texture_pool.budget_bytes()),
            offscreen_buf_count,
            bytes_to_mb(offscreen_buf_bytes),
            counters.hal.textures.read(),
            counters.hal.texture_views.read(),
            counters.hal.buffers.read(),
            counters.hal.bind_groups.read(),
            counters.hal.render_pipelines.read(),
            bytes_to_mb(counters.hal.texture_memory.read().max(0) as u64),
            bytes_to_mb(counters.hal.buffer_memory.read().max(0) as u64),
            counters.hal.memory_allocations.read(),
            wgpu_alloc_mb,
            wgpu_reserved_mb,
            wgpu_blocks,
        ))
    }

    fn name(&self) -> &'static str {
        if cfg!(target_family = "wasm") {
            let info = self.descriptors.adapter.get_info();
            if info.backend == wgpu::Backend::BrowserWebGpu {
                "webgpu"
            } else {
                "wgpu-webgl"
            }
        } else {
            "wgpu"
        }
    }

    fn set_quality(&mut self, quality: StageQuality) {
        self.surface = Surface::new(
            &self.descriptors,
            quality,
            self.surface.size().width,
            self.surface.size().height,
            self.target.format(),
        );
    }

    fn viewport_dimensions(&self) -> ViewportDimensions {
        ViewportDimensions {
            width: self.target.width(),
            height: self.target.height(),
            scale_factor: self.viewport_scale_factor,
        }
    }

    #[instrument(level = "debug", skip_all)]
    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> ShapeHandle {
        let mesh = self.register_shape_internal(shape, bitmap_source, 1.0);
        ShapeHandle(Arc::new(mesh))
    }

    #[instrument(level = "debug", skip_all)]
    fn register_shape_with_scale(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        scale: f32,
    ) -> ShapeHandle {
        let mesh = self.register_shape_internal(shape, bitmap_source, scale);
        ShapeHandle(Arc::new(mesh))
    }

    fn can_submit_extra_frame(&self) -> bool {
        self.in_flight_submissions.len() <= 2
    }

    #[instrument(level = "debug", skip_all)]
    fn submit_frame(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) {
        let cache_entry_count = cache_entries.len() as u64;
        let Some(frame_output) = self.target.get_next_texture() else {
            // Attempt to recreate the swap chain in this case.
            self.target.resize(
                &self.descriptors.device,
                self.target.width(),
                self.target.height(),
            );
            return;
        };

        self.diagnostics.submitted_frames = self.diagnostics.submitted_frames.saturating_add(1);
        self.diagnostics.cache_entries = self
            .diagnostics
            .cache_entries
            .saturating_add(cache_entry_count);

        for entry in cache_entries {
            let texture = as_texture(&entry.handle);
            let tex_w = texture.texture.width();
            let tex_h = texture.texture.height();
            let logical_w = entry.size.0.clamp(1, tex_w);
            let logical_h = entry.size.1.clamp(1, tex_h);
            let clear_color = wgpu::Color {
                r: f64::from(entry.clear.r) / 255.0,
                g: f64::from(entry.clear.g) / 255.0,
                b: f64::from(entry.clear.b) / 255.0,
                a: f64::from(entry.clear.a) / 255.0,
            };

            if entry.filters.is_empty() {
                let surface = Surface::new(
                    &self.descriptors,
                    self.surface.quality(),
                    tex_w,
                    tex_h,
                    wgpu::TextureFormat::Rgba8Unorm,
                );
                surface.draw_commands(
                    RenderTargetMode::ExistingWithColor(texture.texture.clone(), clear_color),
                    &self.descriptors,
                    &self.meshes,
                    entry.commands,
                    &mut self.active_frame.staging_belt,
                    &mut self.chunk_buffers,
                    &mut self
                        .profiler
                        .scope("Draw to CAB", &mut self.active_frame.command_encoder),
                    LayerRef::None,
                    &mut self.offscreen_texture_pool,
                );
            } else {
                // Draw directly into the already-bucketed CAB texture first so
                // MSAA / stencil scratch targets stay bucketed and never spawn
                // hundreds of exact-size offscreen pool buckets. All filters
                // read strictly within `FilterSource.size = (logical_w, logical_h)`
                // and write into bucketed scratch targets.
                let surface = Surface::new(
                    &self.descriptors,
                    self.surface.quality(),
                    tex_w,
                    tex_h,
                    wgpu::TextureFormat::Rgba8Unorm,
                );
                let mut scope = self
                    .profiler
                    .scope("Filters", &mut self.active_frame.command_encoder);
                let mut target = surface.draw_commands(
                    RenderTargetMode::ExistingWithColor(texture.texture.clone(), clear_color),
                    &self.descriptors,
                    &self.meshes,
                    entry.commands,
                    &mut self.active_frame.staging_belt,
                    &mut self.chunk_buffers,
                    &mut scope.scope("Draw to CAB"),
                    LayerRef::None,
                    &mut self.offscreen_texture_pool,
                );
                target.ensure_cleared(&mut scope);
                let mut current_logical_size = (logical_w, logical_h);
                for filter in entry.filters {
                    let output = self.descriptors.filters.apply(
                        &self.descriptors,
                        &mut scope.scope(filter.name()),
                        &mut self.offscreen_texture_pool,
                        &mut self.active_frame.staging_belt,
                        FilterSource {
                            texture: target.color_texture(),
                            view: target.color_view(),
                            point: (0, 0),
                            size: current_logical_size,
                        },
                        filter,
                    );
                    target = output.target;
                    current_logical_size = output.logical_size;
                }
                let src_tex = target.color_texture();
                let (copy_w, copy_h) = (
                    current_logical_size.0.min(logical_w),
                    current_logical_size.1.min(logical_h),
                );
                if src_tex.sample_count() == 1 && src_tex.format() == texture.texture.format() {
                    scope.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: src_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &texture.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: copy_w,
                            height: copy_h,
                            depth_or_array_layers: 1,
                        },
                    );
                } else {
                    run_copy_pipeline(
                        &self.descriptors,
                        texture.texture.format(),
                        &texture.view,
                        target.color_view(),
                        src_tex.sample_count(),
                        &mut scope.scope("Copy filtered to CAB"),
                    );
                }
            }
            // Periodically flush GPU work to prevent OOM when many cache entries
            // accumulate (e.g. when a large container's cacheAsBitmap is skipped
            // but its hundreds of children each have their own bitmap caches).
            if !self
                .active_frame
                .maybe_pressure_poll(&self.descriptors, &mut self.offscreen_texture_pool)
                && !self
                    .active_frame
                    .maybe_pressure_poll(&self.descriptors, &mut self.empty_texture_pool)
            {
                self.active_frame.maybe_flush(&self.descriptors);
            }
        }

        self.surface.draw_commands_and_copy_to(
            frame_output.view(),
            RenderTargetMode::FreshWithColor(wgpu::Color {
                r: f64::from(clear.r) / 255.0,
                g: f64::from(clear.g) / 255.0,
                b: f64::from(clear.b) / 255.0,
                a: f64::from(clear.a) / 255.0,
            }),
            &self.descriptors,
            &mut self.active_frame.staging_belt,
            &mut self.chunk_buffers,
            &mut self
                .profiler
                .scope("Frame commands", &mut self.active_frame.command_encoder),
            &self.meshes,
            commands,
            LayerRef::None,
            &mut self.texture_pool,
        );
        self.profiler
            .resolve_queries(&mut self.active_frame.command_encoder);
        self.active_frame.staging_belt.finish();

        let submission =
            self.active_frame
                .submit_for_target(&self.descriptors, &self.target, frame_output);
        // Apply bounded backpressure. If the wait times out, keep the oldest
        // fence and the newest two; queue order covers all intermediate work.
        self.in_flight_submissions.push_back(submission);
        if self.in_flight_submissions.len() > 2 {
            let oldest = self.in_flight_submissions.front().cloned();
            let result = self.descriptors.device.poll(wgpu::PollType::Wait {
                submission_index: oldest,
                timeout: Some(Duration::from_millis(8)),
            });
            if self.in_flight_submissions.len() > 3 {
                self.in_flight_submissions.remove(1);
            }
            if !matches!(result, Err(wgpu::PollError::Timeout)) {
                self.in_flight_submissions.pop_front();
            }
        } else {
            let _ = self.descriptors.device.poll(wgpu::PollType::Poll);
        }
        self.offscreen_texture_pool.end_frame();
        self.empty_texture_pool.end_frame_with_ttls(
            DEFAULT_SMALL_TEXTURE_IDLE_MS,
            DEFAULT_EMPTY_LARGE_TEXTURE_IDLE_MS,
        );
        self.texture_pool.end_frame();
        self.profiler
            .end_frame()
            .expect("Frame should end successfully");
        let timestamp_period = self.descriptors.queue.get_timestamp_period();
        self.profiler.process_finished_frame(timestamp_period);
    }

    #[instrument(level = "debug", skip_all)]
    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, BitmapError> {
        let mut bitmap = bitmap.to_rgba();

        self.clamp_bitmap(&mut bitmap);

        let extent = wgpu::Extent3d {
            width: bitmap.width(),
            height: bitmap.height(),
            depth_or_array_layers: 1,
        };
        self.diagnostics.registered_bitmaps = self.diagnostics.registered_bitmaps.saturating_add(1);
        self.diagnostics.registered_bitmap_bytes = self
            .diagnostics
            .registered_bitmap_bytes
            .saturating_add(rgba_bytes(extent.width, extent.height));

        let texture_label = create_debug_label!("Bitmap");
        let texture = self
            .descriptors
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: texture_label.as_deref(),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC,
            });

        self.descriptors.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Default::default(),
                aspect: wgpu::TextureAspect::All,
            },
            bitmap.data(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * extent.width),
                rows_per_image: None,
            },
            extent,
        );

        let handle = BitmapHandle(Arc::new(Texture::new_with_diagnostic(
            texture,
            &self.texture_diagnostics,
            TextureDiagnosticKind::RegisteredBitmap,
            rgba_bytes(extent.width, extent.height),
        )));

        Ok(handle)
    }

    #[instrument(level = "debug", skip_all)]
    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        bitmap: Bitmap<'_>,
        mut region: PixelRegion,
    ) -> Result<(), BitmapError> {
        if region.width() == 0 || region.height() == 0 {
            // Nothing to do. It's important to bail out now, as the
            // write_texture call panics when the source buffer is of zero size.
            return Ok(());
        }

        let texture = as_texture(handle);

        let mut bitmap = bitmap.to_rgba();
        if self.clamp_bitmap(&mut bitmap) {
            // If we're updating a resized texture, just redo the whole thing.
            // We can't trivially map pixel regions as we use a filter to resize.
            region = PixelRegion::for_whole_size(bitmap.width(), bitmap.height());
        }

        let extent = wgpu::Extent3d {
            width: region.width(),
            height: region.height(),
            depth_or_array_layers: 1,
        };
        self.diagnostics.updated_textures = self.diagnostics.updated_textures.saturating_add(1);
        self.diagnostics.updated_texture_bytes = self
            .diagnostics
            .updated_texture_bytes
            .saturating_add(rgba_bytes(extent.width, extent.height));

        self.active_frame.submit_direct(&self.descriptors);
        self.descriptors.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: region.x_min,
                    y: region.y_min,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &bitmap.data()[(region.y_min * texture.texture.width() * 4) as usize
                ..(region.y_max * texture.texture.width() * 4) as usize],
            wgpu::TexelCopyBufferLayout {
                offset: (region.x_min * 4) as wgpu::BufferAddress,
                bytes_per_row: Some(4 * texture.texture.width()),
                rows_per_image: None,
            },
            extent,
        );

        Ok(())
    }

    #[instrument(level = "debug", skip_all)]
    fn render_offscreen(
        &mut self,
        handle: BitmapHandle,
        commands: CommandList,
        quality: StageQuality,
        bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>> {
        let texture = as_texture(&handle);
        self.diagnostics.offscreen_renders = self.diagnostics.offscreen_renders.saturating_add(1);
        self.diagnostics.offscreen_render_bytes = self
            .diagnostics
            .offscreen_render_bytes
            .saturating_add(rgba_bytes(
                texture.texture.width(),
                texture.texture.height(),
            ));

        let extent = wgpu::Extent3d {
            width: texture.texture.width(),
            height: texture.texture.height(),
            depth_or_array_layers: 1,
        };

        let mut target = TextureTarget {
            size: extent,
            texture: texture.texture.clone(),
            format: wgpu::TextureFormat::Rgba8Unorm,
            buffer: None,
        };

        let frame_output = target
            .get_next_texture()
            .expect("TextureTargetFrame.get_next_texture is infallible");

        let surface = Surface::new(
            &self.descriptors,
            quality,
            texture.texture.width(),
            texture.texture.height(),
            wgpu::TextureFormat::Rgba8Unorm,
        );
        surface.draw_commands_and_copy_to(
            frame_output.view(),
            RenderTargetMode::FreshWithTexture(target.get_texture()),
            &self.descriptors,
            &mut self.active_frame.staging_belt,
            &mut self.chunk_buffers,
            &mut self
                .profiler
                .scope("Offscreen commands", &mut self.active_frame.command_encoder),
            &self.meshes,
            commands,
            LayerRef::Current,
            &mut self.offscreen_texture_pool,
        );

        if !self
            .active_frame
            .maybe_pressure_poll(&self.descriptors, &mut self.offscreen_texture_pool)
        {
            self.active_frame.maybe_flush(&self.descriptors);
        }
        Some(self.make_queue_sync_handle(target, None, handle, bounds))
    }

    fn is_filter_supported(&self, filter: &Filter) -> bool {
        matches!(
            filter,
            Filter::BlurFilter(_)
                | Filter::GlowFilter(_)
                | Filter::DropShadowFilter(_)
                | Filter::ColorMatrixFilter(_)
                | Filter::ShaderFilter(_)
                | Filter::BevelFilter(_)
                | Filter::DisplacementMapFilter(_)
        )
    }

    fn is_offscreen_supported(&self) -> bool {
        true
    }

    fn apply_filter(
        &mut self,
        source: BitmapHandle,
        source_point: (u32, u32),
        source_size: (u32, u32),
        destination: BitmapHandle,
        dest_point: (i32, i32),
        filter: Filter,
    ) -> Option<Box<dyn SyncHandle>> {
        let source_texture = as_texture(&source);
        let dest_texture = as_texture(&destination);

        let copy_area = PixelRegion::for_whole_size(
            dest_texture.texture.width(),
            dest_texture.texture.height(),
        );

        let target = TextureTarget {
            size: wgpu::Extent3d {
                width: dest_texture.texture.width(),
                height: dest_texture.texture.height(),
                depth_or_array_layers: 1,
            },
            texture: dest_texture.texture.clone(),
            format: wgpu::TextureFormat::Rgba8Unorm,
            buffer: None,
        };

        let FilterOutput {
            target: applied_filter,
            logical_size: (applied_w, applied_h),
        } = self.descriptors.filters.apply(
            &self.descriptors,
            &mut self.active_frame.command_encoder,
            &mut self.offscreen_texture_pool,
            &mut self.active_frame.staging_belt,
            FilterSource {
                texture: &source_texture.texture,
                view: &source_texture.view,
                point: source_point,
                size: source_size,
            },
            filter,
        );

        let (dest_x, dest_y) = dest_point;

        let src_offset_x = dest_x.min(0).unsigned_abs();
        let src_offset_y = dest_y.min(0).unsigned_abs();

        let final_dest_x = dest_x.max(0) as u32;
        let final_dest_y = dest_y.max(0) as u32;

        let available_width = applied_w.saturating_sub(src_offset_x);
        let available_height = applied_h.saturating_sub(src_offset_y);
        let dest_available_width = dest_texture.texture.width().saturating_sub(final_dest_x);
        let dest_available_height = dest_texture.texture.height().saturating_sub(final_dest_y);

        let copy_width = available_width.min(dest_available_width);
        let copy_height = available_height.min(dest_available_height);

        if copy_width == 0 || copy_height == 0 {
            return None;
        }

        self.diagnostics.filters_applied = self.diagnostics.filters_applied.saturating_add(1);
        self.diagnostics.filter_copy_bytes = self
            .diagnostics
            .filter_copy_bytes
            .saturating_add(rgba_bytes(copy_width, copy_height));

        self.active_frame.command_encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: applied_filter.color_texture(),
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: src_offset_x,
                    y: src_offset_y,
                    z: 0,
                },
                aspect: Default::default(),
            },
            wgpu::TexelCopyTextureInfo {
                texture: &dest_texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: final_dest_x,
                    y: final_dest_y,
                    z: 0,
                },
                aspect: Default::default(),
            },
            wgpu::Extent3d {
                width: copy_width,
                height: copy_height,
                depth_or_array_layers: 1,
            },
        );

        if !self
            .active_frame
            .maybe_pressure_poll(&self.descriptors, &mut self.offscreen_texture_pool)
        {
            self.active_frame.maybe_flush(&self.descriptors);
        }
        Some(self.make_queue_sync_handle(target, None, destination, copy_area))
    }

    fn compile_pixelbender_shader(
        &mut self,
        shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, BitmapError> {
        let shader = self.compile_pixelbender_shader_impl(shader)?;
        self.diagnostics.pixelbender_shaders =
            self.diagnostics.pixelbender_shaders.saturating_add(1);
        Ok(shader)
    }

    fn run_pixelbender_shader(
        &mut self,
        shader: PixelBenderShaderHandle,
        arguments: &[PixelBenderShaderArgument],
        target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, BitmapError> {
        self.diagnostics.pixelbender_runs = self.diagnostics.pixelbender_runs.saturating_add(1);
        let output_channels = shader
            .0
            .parsed_shader()
            .output_channels()
            .expect("No output parameter");

        // Always render into an RGBA texture, unused channels are stripped on readback.
        let texture_format = wgpu::TextureFormat::Rgba32Float;

        let target_handle = match target {
            PixelBenderTarget::Bitmap(handle) => handle.clone(),
            PixelBenderTarget::Bytes { width, height } => {
                self.diagnostics.pixelbender_temporary_textures = self
                    .diagnostics
                    .pixelbender_temporary_textures
                    .saturating_add(1);
                let extent = wgpu::Extent3d {
                    width: *width,
                    height: *height,
                    depth_or_array_layers: 1,
                };
                // FIXME - cache this texture somehow. We might also want to consider using
                // a compute shader
                let texture_label = create_debug_label!("Temporary pixelbender output texture");
                let texture = self
                    .descriptors
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: texture_label.as_deref(),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: texture_format,
                        view_formats: &[texture_format],
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_DST
                            | wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::COPY_SRC,
                    });
                BitmapHandle(Arc::new(Texture::new_with_diagnostic(
                    texture,
                    &self.texture_diagnostics,
                    TextureDiagnosticKind::PixelBenderTemporary,
                    rgba_bytes(extent.width, extent.height),
                )))
            }
        };

        let target_texture = as_texture(&target_handle);

        let extent = wgpu::Extent3d {
            width: target_texture.texture.width(),
            height: target_texture.texture.height(),
            depth_or_array_layers: 1,
        };

        let copy_dimensions = BufferDimensions::new(
            target_texture.texture.width() as usize,
            target_texture.texture.height() as usize,
            target_texture.texture.format(),
        );
        let buffer_info = Some(TextureBufferInfo {
            buffer: MaybeOwnedBuffer::Borrowed(
                self.offscreen_buffer_pool
                    .take(&self.descriptors, copy_dimensions.clone()),
                copy_dimensions,
            ),
            copy_area: PixelRegion::for_whole_size(
                target_texture.texture.width(),
                target_texture.texture.height(),
            ),
        });

        let mut texture_target = TextureTarget {
            size: extent,
            texture: target_texture.texture.clone(),
            format: target_texture.texture.format(),
            buffer: buffer_info,
        };

        let frame_output = texture_target
            .get_next_texture()
            .expect("TextureTargetFrame.get_next_texture is infallible");

        run_pixelbender_shader_impl(
            &self.descriptors,
            shader,
            ShaderMode::ShaderJob,
            arguments,
            &target_texture.texture,
            &mut self.active_frame.command_encoder,
            Some(wgpu::RenderPassColorAttachment {
                view: frame_output.view(),
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            }),
            1,
            // When running a standalone shader, we always process the entire image
            &FilterSource::for_entire_texture(&target_texture.texture, &target_texture.view),
        )?;

        let index = Some(self.active_frame.submit_for_target(
            &self.descriptors,
            &texture_target,
            frame_output,
        ));

        let sync_handle = self.make_queue_sync_handle(
            texture_target,
            index,
            target_handle,
            PixelRegion::for_whole_size(extent.width, extent.height),
        );

        match target {
            PixelBenderTarget::Bitmap(_) => Ok(PixelBenderOutput::Bitmap(sync_handle)),
            PixelBenderTarget::Bytes { width, .. } => {
                let mut output = None;
                self.resolve_sync_handle(
                    sync_handle,
                    Box::new(|raw_pixels, buffer_width| {
                        let width = *width as usize;
                        let out_stride = output_channels * size_of::<f32>();

                        if buffer_width as usize != width * out_stride {
                            let mut new_pixels = Vec::new();
                            for row in raw_pixels.chunks(buffer_width as usize) {
                                let actual_row = &row[0..(width * std::mem::size_of::<[f32; 4]>())];

                                for pixel in actual_row
                                    .as_chunks::<{ std::mem::size_of::<[f32; 4]>() }>()
                                    .0
                                {
                                    new_pixels.extend_from_slice(&pixel[0..out_stride]);
                                }
                            }
                            output = Some(new_pixels);
                        } else {
                            output = Some(raw_pixels.to_vec());
                        };
                    }),
                )?;
                Ok(PixelBenderOutput::Bytes(output.unwrap()))
            }
        }
    }

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, BitmapError> {
        let width = width.get();
        let height = height.get();

        if width > self.descriptors.limits.max_texture_dimension_2d
            || height > self.descriptors.limits.max_texture_dimension_2d
        {
            return Err(BitmapError::TooLarge);
        }

        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let bytes = rgba_bytes(width, height);
        self.diagnostics.empty_textures = self.diagnostics.empty_textures.saturating_add(1);
        self.diagnostics.empty_texture_bytes =
            self.diagnostics.empty_texture_bytes.saturating_add(bytes);

        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC;
        let (entry, created_new) = self.empty_texture_pool.get_texture_with_created_flag(
            &self.descriptors,
            extent,
            usage,
            wgpu::TextureFormat::Rgba8Unorm,
            1,
        );
        if created_new {
            self.diagnostics.empty_textures_created =
                self.diagnostics.empty_textures_created.saturating_add(1);
        }
        Ok(BitmapHandle(Arc::new(Texture::new_pooled_with_diagnostic(
            entry,
            &self.texture_diagnostics,
            TextureDiagnosticKind::EmptyTexture,
            bytes,
        ))))
    }

    fn resolve_sync_handle(
        &mut self,
        handle: Box<dyn SyncHandle>,
        with_rgba: RgbaBufRead,
    ) -> Result<(), ruffle_render::error::Error> {
        self.diagnostics.sync_handles_resolved =
            self.diagnostics.sync_handles_resolved.saturating_add(1);
        let handle = Box::<dyn Any>::downcast::<QueueSyncHandle>(handle).unwrap();
        handle.capture(with_rgba, &mut self.active_frame);
        Ok(())
    }
}

pub async fn request_adapter_and_device(
    backend: wgpu::Backends,
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
    power_preference: wgpu::PowerPreference,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), Error> {
    request_adapter_and_device_with_memory_hints(backend, instance, surface, power_preference, None)
        .await
}

pub async fn request_adapter_and_device_with_memory_hints(
    backend: wgpu::Backends,
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
    power_preference: wgpu::PowerPreference,
    memory_hints_override: Option<wgpu::MemoryHints>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), Error> {
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference,
        compatible_surface: surface,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }).await
        .map_err(|_e| {
            let names = get_backend_names(backend);
            if names.is_empty() {
                "Ruffle requires hardware acceleration, but no compatible graphics device was found (no backend provided?)".to_string()
            } else if cfg!(target_vendor = "apple") {
                "Ruffle does not support OpenGL on macOS/iOS.".to_string()
            } else {
                format!("Ruffle requires hardware acceleration, but no compatible graphics device was found supporting {}", format_list(&names, "or"))
            }
        })?;

    let (device, queue) = request_device(&adapter, memory_hints_override).await?;
    Ok((adapter, device, queue))
}

// We try to request the highest limits we can get away with
async fn request_device(
    adapter: &wgpu::Adapter,
    memory_hints_override: Option<wgpu::MemoryHints>,
) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    // We start off with the lowest limits we actually need - basically GL-ES 3.0
    let mut limits = wgpu::Limits::downlevel_webgl2_defaults();
    // Then we increase parts of it to the maximum supported by the adapter, to take advantage of
    // more powerful hardware or capabilities
    limits = limits.using_resolution(adapter.limits());
    limits = limits.using_alignment(adapter.limits());
    limits.max_uniform_buffer_binding_size = adapter.limits().max_uniform_buffer_binding_size;
    limits.max_inter_stage_shader_variables = adapter.limits().max_inter_stage_shader_variables;
    // This will be a default limit in a future wgpu version (down from 8).
    // It's required for some WebGL devices to be supported.
    limits.max_color_attachments = 4;

    let mut features = Default::default();

    let optional_features = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        | wgpu::Features::TEXTURE_COMPRESSION_BC
        | wgpu::Features::FLOAT32_FILTERABLE
        | GpuProfiler::ALL_WGPU_TIMER_FEATURES;

    features |= optional_features & adapter.features();

    let memory_hints_env = std::env::var("RUFFLE_GPU_MEMORY_HINTS").ok();
    let memory_hints = resolve_memory_hints(
        adapter.get_info().backend,
        memory_hints_override,
        memory_hints_env.as_deref(),
    );
    tracing::info!("GPU memory policy: hints={memory_hints:?}");

    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: features,
            required_limits: limits,
            memory_hints,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })
        .await
}

fn default_compact_memory_hints() -> wgpu::MemoryHints {
    wgpu::MemoryHints::Manual {
        suballocated_device_memory_block_size: (4 * 1024 * 1024)..(16 * 1024 * 1024),
    }
}

fn resolve_memory_hints(
    backend: wgpu::Backend,
    override_hint: Option<wgpu::MemoryHints>,
    env_hint: Option<&str>,
) -> wgpu::MemoryHints {
    // Keep the environment variable as an explicit advanced opt-out from the fallback.
    if let Some(raw) = env_hint {
        match raw.trim().to_ascii_lowercase().as_str() {
            "performance" => return wgpu::MemoryHints::Performance,
            "memory" | "memory_usage" | "memoryusage" => return wgpu::MemoryHints::MemoryUsage,
            "compact" | "manual" => return default_compact_memory_hints(),
            other => {
                tracing::warn!(
                    "Ignoring unknown RUFFLE_GPU_MEMORY_HINTS={other:?} (expected performance, memory, or compact)"
                );
            }
        }
    }
    match (backend, override_hint) {
        (wgpu::Backend::Vulkan, Some(wgpu::MemoryHints::Performance)) => {
            // Large Vulkan allocator blocks (128-256 MiB) can exhaust low-VRAM cards
            // before actual resources fill memory. The GL backend ignores memory hints,
            // so leave it and all other backends unchanged.
            tracing::warn!(
                "GPU memory policy: falling back from Performance to compact blocks (4-16 MiB) \
                 on Vulkan to avoid VRAM exhaustion; set RUFFLE_GPU_MEMORY_HINTS=performance to opt out"
            );
            default_compact_memory_hints()
        }
        (_, hint) => hint.unwrap_or_else(default_compact_memory_hints),
    }
}

/// Determines how we choose our frame buffer
#[derive(Clone)]
pub enum RenderTargetMode {
    // Construct a new frame buffer, clearng it with the provided color.
    // This is used when rendering to the actual display,
    // or when applying a filter. In both cases, we have a fixed background color,
    // and don't need to blend with anything else
    FreshWithColor(wgpu::Color),
    // Construct a new frame buffer, cleared with an existing texture.
    // we will blend with the previous contents of the texture.
    // This is used in `render_offscreen`, as we need to blend with the previous
    // contents of our `BitmapData` texture
    FreshWithTexture(wgpu::Texture),
    // Use the provided texture as our frame buffer, and clear it with the given color.
    ExistingWithColor(wgpu::Texture, wgpu::Color),
}

impl RenderTargetMode {
    pub fn color(&self) -> Option<wgpu::Color> {
        match self {
            RenderTargetMode::FreshWithColor(color) => Some(*color),
            RenderTargetMode::FreshWithTexture(_) => None,
            RenderTargetMode::ExistingWithColor(_, color) => Some(*color),
        }
    }
}

pub struct ActiveFrame {
    pub staging_belt: wgpu::util::StagingBelt,
    pub command_encoder: wgpu::CommandEncoder,
    draws_since_flush: u32,
}

impl ActiveFrame {
    const MAX_DRAWS_PER_FLUSH: u32 = 100;

    pub fn new(descriptors: &Descriptors) -> Self {
        Self {
            command_encoder: descriptors
                .device
                .create_command_encoder(&Default::default()),
            staging_belt: wgpu::util::StagingBelt::new(descriptors.device.clone(), 65536),
            draws_since_flush: 0,
        }
    }

    pub fn submit_for_target<T: RenderTarget>(
        &mut self,
        descriptors: &Descriptors,
        target: &T,
        frame: T::Frame,
    ) -> SubmissionIndex {
        self.draws_since_flush = 0;
        self.staging_belt.finish();
        let draw_encoder = std::mem::replace(
            &mut self.command_encoder,
            descriptors
                .device
                .create_command_encoder(&Default::default()),
        );
        let index = target.submit(
            &descriptors.device,
            &descriptors.queue,
            Some(draw_encoder.finish()),
            frame,
        );
        self.staging_belt.recall();
        index
    }

    pub fn submit_direct(&mut self, descriptors: &Descriptors) -> SubmissionIndex {
        self.draws_since_flush = 0;
        self.staging_belt.finish();
        let draw_encoder = std::mem::replace(
            &mut self.command_encoder,
            descriptors
                .device
                .create_command_encoder(&Default::default()),
        );
        let index = descriptors.queue.submit(Some(draw_encoder.finish()));
        self.staging_belt.recall();
        index
    }

    pub fn maybe_flush(&mut self, descriptors: &Descriptors) {
        // [NA] This is kind of a hack.
        // If we do "too much" during one frame, the submission ends up being way too large and goes OutOfMemory.
        // What it is that we're OOMing on is likely buffers and temporary textures and such from render_offscreen
        // Hard to track that though... so let's just flush it out if we do more than X draws per frame
        self.draws_since_flush += 1;

        if self.draws_since_flush > Self::MAX_DRAWS_PER_FLUSH {
            self.submit_direct(descriptors);
        }
    }

    /// Flushes the current command encoder and performs a non-blocking device
    /// poll when cumulative scratch texture allocations reach the pressure threshold.
    pub fn maybe_pressure_poll(
        &mut self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
    ) -> bool {
        if !texture_pool.should_pressure_poll() {
            return false;
        }
        let allocated_mb =
            texture_pool.allocated_bytes_since_pressure_poll() as f64 / (1024.0 * 1024.0);
        tracing::debug!(
            "Scratch texture pressure poll: {:.1} MiB allocated since last poll",
            allocated_mb
        );
        self.draws_since_flush = 0;
        flush_encoder_and_belt(
            descriptors,
            &mut self.command_encoder,
            &mut self.staging_belt,
            true,
        );
        texture_pool.reset_pressure_bytes();
        true
    }
}

#[cfg(test)]
mod memory_hint_tests {
    use super::resolve_memory_hints;
    use wgpu::{Backend, MemoryHints};

    fn assert_compact(hint: MemoryHints) {
        match hint {
            MemoryHints::Manual {
                suballocated_device_memory_block_size: blocks,
            } => assert_eq!(blocks, (4 * 1024 * 1024)..(16 * 1024 * 1024)),
            actual => panic!("expected compact blocks, got {actual:?}"),
        }
    }

    #[test]
    fn only_vulkan_falls_back_from_performance() {
        assert_compact(resolve_memory_hints(
            Backend::Vulkan,
            Some(MemoryHints::Performance),
            None,
        ));
        for backend in [Backend::Gl, Backend::Dx12, Backend::Metal] {
            assert!(matches!(
                resolve_memory_hints(backend, Some(MemoryHints::Performance), None),
                MemoryHints::Performance
            ));
        }
    }

    #[test]
    fn preserves_non_performance_and_default_hints() {
        assert!(matches!(
            resolve_memory_hints(Backend::Vulkan, Some(MemoryHints::MemoryUsage), None),
            MemoryHints::MemoryUsage
        ));
        let custom = (8 * 1024 * 1024)..(32 * 1024 * 1024);
        assert!(matches!(
            resolve_memory_hints(
                Backend::Vulkan,
                Some(MemoryHints::Manual {
                    suballocated_device_memory_block_size: custom.clone(),
                }),
                None,
            ),
            MemoryHints::Manual {
                suballocated_device_memory_block_size: blocks,
            } if blocks == custom
        ));
        assert_compact(resolve_memory_hints(Backend::Vulkan, None, None));
        assert_compact(resolve_memory_hints(Backend::Gl, None, None));
    }

    #[test]
    fn valid_environment_values_take_precedence() {
        assert!(matches!(
            resolve_memory_hints(
                Backend::Vulkan,
                Some(MemoryHints::MemoryUsage),
                Some(" Performance "),
            ),
            MemoryHints::Performance
        ));
        assert!(matches!(
            resolve_memory_hints(
                Backend::Vulkan,
                Some(MemoryHints::Performance),
                Some("memory"),
            ),
            MemoryHints::MemoryUsage
        ));
        assert_compact(resolve_memory_hints(
            Backend::Dx12,
            Some(MemoryHints::Performance),
            Some("manual"),
        ));
    }

    #[test]
    fn unknown_environment_value_uses_normal_policy() {
        assert_compact(resolve_memory_hints(
            Backend::Vulkan,
            Some(MemoryHints::Performance),
            Some("unknown"),
        ));
        assert!(matches!(
            resolve_memory_hints(Backend::Gl, Some(MemoryHints::Performance), Some("unknown")),
            MemoryHints::Performance
        ));
    }
}
