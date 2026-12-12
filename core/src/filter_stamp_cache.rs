use fnv::FnvHashMap;
use ruffle_render::backend::ShapeHandleImpl;
use ruffle_render::bitmap::{BitmapHandle, BitmapHandleImpl, BitmapInfo, PixelSnapping};
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::filters::Filter;
use ruffle_render::matrix::Matrix;
use ruffle_render::transform::Transform;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use swf::{BlendMode, Color, ColorTransform};

const MIB: u64 = 1024 * 1024;
const DEFAULT_MAX_BYTES: u64 = 32 * MIB;
const MIN_ADAPTIVE_MAX_BYTES: u64 = 32 * MIB;
const MAX_ADAPTIVE_MAX_BYTES: u64 = 128 * MIB;
const ADAPTIVE_BYTES_PER_VIEWPORT_PIXEL: u64 = 12;
const MAX_SINGLE_STAMP_BYTES_HD: u64 = 2 * MIB;
const MAX_SINGLE_STAMP_BYTES_4K: u64 = 4 * MIB;
const MAX_IDLE_FRAMES: u64 = 180;
/// Entries used within this many frames are considered part of the active hot
/// working set and will not be evicted to admit new candidates, preventing
/// cache thrashing and repeated GPU texture reallocation on animated objects.
const HOT_PROTECTION_FRAMES: u64 = 30;
const PROMOTION_HITS: u8 = 3;
const MAX_CANDIDATES: usize = 4096;
const MAX_HASH_DEPTH: usize = 16;
const MAX_HASH_COMMANDS: usize = 512;
const MAX_TRACKED_BITMAP_VERSIONS: usize = 8192;

static BITMAP_VERSION_EPOCH: AtomicU64 = AtomicU64::new(1);
static BITMAP_VERSIONS: LazyLock<Mutex<FnvHashMap<usize, u64>>> =
    LazyLock::new(|| Mutex::new(FnvHashMap::default()));

/// Bumps the mutation version for a `BitmapHandle` whose underlying pixels changed.
/// Called by `BitmapRawData` on CPU/GPU writes and disposal so cached filter stamps
/// referencing that bitmap are never served stale.
pub fn notify_bitmap_handle_mutated(handle: &BitmapHandle) {
    let key = Arc::as_ptr(&handle.0) as *const () as usize;
    let mut map = BITMAP_VERSIONS
        .lock()
        .expect("Bitmap version lock poisoned");
    if map.len() >= MAX_TRACKED_BITMAP_VERSIONS && !map.contains_key(&key) {
        map.clear();
        BITMAP_VERSION_EPOCH.fetch_add(1, Ordering::Relaxed);
    }
    let entry = map.entry(key).or_insert(0);
    *entry = entry.wrapping_add(1);
}

fn bitmap_handle_version(ptr: usize) -> (u64, u64) {
    let epoch = BITMAP_VERSION_EPOCH.load(Ordering::Relaxed);
    let version = BITMAP_VERSIONS
        .lock()
        .expect("Bitmap version lock poisoned")
        .get(&ptr)
        .copied()
        .unwrap_or(0);
    (epoch, version)
}

/// 32-byte collision-resistant key for cached filtered display object stamps,
/// using two independent 64-bit hashes (FNV-1a-64 + rol13/xor/mul-64).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct FilterStampKey {
    hash_a: u64,
    hash_b: u64,
    width: u32,
    height: u32,
    clear_rgba: u32,
    filter_count: u16,
    command_count: u16,
}

#[derive(Default)]
pub struct StampDependencies {
    bitmaps: Vec<Weak<dyn BitmapHandleImpl>>,
    shapes: Vec<Weak<dyn ShapeHandleImpl>>,
}

impl StampDependencies {
    fn all_alive(&self) -> bool {
        self.bitmaps.iter().all(|w| w.strong_count() > 0)
            && self.shapes.iter().all(|w| w.strong_count() > 0)
    }
}

struct DualHasher {
    a: u64,
    b: u64,
}

impl DualHasher {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001b3;
    const MIX_SEED: u64 = 0x9e3779b97f4a7c15;
    const MIX_MUL: u64 = 0xbf58476d1ce4e5b9;

    fn new() -> Self {
        Self {
            a: Self::FNV_OFFSET,
            b: Self::MIX_SEED,
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.a ^= u64::from(byte);
            self.a = self.a.wrapping_mul(Self::FNV_PRIME);
        }
        self.b = self
            .b
            .rotate_left(13)
            .bitxor_add_mul(value, Self::MIX_MUL);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    #[inline]
    fn write_i32(&mut self, value: i32) {
        self.write_u64(value as i64 as u64);
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.write_u64(u64::from(value));
    }

    #[inline]
    fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    #[inline]
    fn write_f32(&mut self, value: f32) {
        let normalized = if value == 0.0 { 0.0 } else { value };
        self.write_u32(normalized.to_bits());
    }

    #[inline]
    fn write_f64(&mut self, value: f64) {
        let normalized = if value == 0.0 { 0.0 } else { value };
        self.write_u64(normalized.to_bits());
    }

    #[inline]
    fn write_color(&mut self, c: Color) {
        self.write_u32(u32::from_le_bytes([c.r, c.g, c.b, c.a]));
    }

    #[inline]
    fn write_matrix(&mut self, m: &Matrix) {
        self.write_f32(m.a);
        self.write_f32(m.b);
        self.write_f32(m.c);
        self.write_f32(m.d);
        self.write_i32(m.tx.get());
        self.write_i32(m.ty.get());
    }

    #[inline]
    fn write_color_transform(&mut self, ct: &ColorTransform) {
        self.write_u64(u64::from(ct.r_multiply.get() as u16));
        self.write_u64(u64::from(ct.g_multiply.get() as u16));
        self.write_u64(u64::from(ct.b_multiply.get() as u16));
        self.write_u64(u64::from(ct.a_multiply.get() as u16));
        self.write_i32(i32::from(ct.r_add));
        self.write_i32(i32::from(ct.g_add));
        self.write_i32(i32::from(ct.b_add));
        self.write_i32(i32::from(ct.a_add));
    }

    #[inline]
    fn write_transform(&mut self, t: &Transform) {
        self.write_matrix(&t.matrix);
        self.write_f64(t.tz);
        self.write_color_transform(&t.color_transform);
        match &t.perspective_projection {
            None => self.write_u8(0),
            Some(p) => {
                self.write_u8(1);
                self.write_f64(p.field_of_view);
                self.write_f64(p.center.0);
                self.write_f64(p.center.1);
            }
        }
    }

    fn finish(self) -> (u64, u64) {
        (self.a, self.b)
    }
}

trait MixOps {
    fn bitxor_add_mul(self, v: u64, mul: u64) -> u64;
}

impl MixOps for u64 {
    #[inline]
    fn bitxor_add_mul(self, v: u64, mul: u64) -> u64 {
        (self ^ v).wrapping_add(0x9e3779b97f4a7c15).wrapping_mul(mul)
    }
}

fn hash_command_list(
    hasher: &mut DualHasher,
    commands: &CommandList,
    deps: &mut StampDependencies,
    depth: usize,
    total_commands: &mut usize,
) -> bool {
    if depth > MAX_HASH_DEPTH {
        return false;
    }
    hasher.write_u64(commands.commands.len() as u64);
    for cmd in &commands.commands {
        *total_commands += 1;
        if *total_commands > MAX_HASH_COMMANDS {
            return false;
        }
        match cmd {
            Command::RenderBitmap {
                bitmap,
                transform,
                smoothing,
                pixel_snapping,
                region,
            } => {
                hasher.write_u8(1);
                let ptr = Arc::as_ptr(&bitmap.0) as *const () as usize;
                let (epoch, version) = bitmap_handle_version(ptr);
                hasher.write_u64(ptr as u64);
                hasher.write_u64(epoch);
                hasher.write_u64(version);
                hasher.write_transform(transform);
                hasher.write_bool(*smoothing);
                hasher.write_u8(match pixel_snapping {
                    PixelSnapping::Never => 0,
                    PixelSnapping::Auto => 1,
                    PixelSnapping::Always => 2,
                });
                hasher.write_u32(region.x_min);
                hasher.write_u32(region.y_min);
                hasher.write_u32(region.x_max);
                hasher.write_u32(region.y_max);
                deps.bitmaps.push(Arc::downgrade(&bitmap.0));
            }
            Command::RenderShape { shape, transform } => {
                hasher.write_u8(2);
                let ptr = Arc::as_ptr(&shape.0) as *const () as usize;
                hasher.write_u64(ptr as u64);
                hasher.write_transform(transform);
                deps.shapes.push(Arc::downgrade(&shape.0));
            }
            Command::DrawRect { color, matrix } => {
                hasher.write_u8(3);
                hasher.write_color(*color);
                hasher.write_matrix(matrix);
            }
            Command::DrawLine { color, matrix } => {
                hasher.write_u8(4);
                hasher.write_color(*color);
                hasher.write_matrix(matrix);
            }
            Command::DrawLineRect { color, matrix } => {
                hasher.write_u8(5);
                hasher.write_color(*color);
                hasher.write_matrix(matrix);
            }
            Command::PushMask => hasher.write_u8(6),
            Command::ActivateMask => hasher.write_u8(7),
            Command::DeactivateMask => hasher.write_u8(8),
            Command::PopMask => hasher.write_u8(9),
            Command::Blend(sub, mode) => {
                hasher.write_u8(10);
                match mode {
                    RenderBlendMode::Builtin(b) => {
                        hasher.write_u8(0);
                        hasher.write_u8(blend_mode_tag(*b));
                    }
                    RenderBlendMode::Shader(_) => {
                        // Conservative: skip caching PixelBender shader blends.
                        return false;
                    }
                }
                if !hash_command_list(hasher, sub, deps, depth + 1, total_commands) {
                    return false;
                }
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                hasher.write_u8(11);
                if !hash_command_list(hasher, maskee_commands, deps, depth + 1, total_commands)
                    || !hash_command_list(hasher, mask_commands, deps, depth + 1, total_commands)
                {
                    return false;
                }
            }
            Command::RenderStage3D { .. } => return false,
        }
    }
    true
}

fn blend_mode_tag(mode: BlendMode) -> u8 {
    match mode {
        BlendMode::Normal => 0,
        BlendMode::Layer => 1,
        BlendMode::Multiply => 2,
        BlendMode::Screen => 3,
        BlendMode::Lighten => 4,
        BlendMode::Darken => 5,
        BlendMode::Difference => 6,
        BlendMode::Add => 7,
        BlendMode::Subtract => 8,
        BlendMode::Invert => 9,
        BlendMode::Alpha => 10,
        BlendMode::Erase => 11,
        BlendMode::Overlay => 12,
        BlendMode::HardLight => 13,
    }
}

fn hash_filters(hasher: &mut DualHasher, filters: &[Filter], deps: &mut StampDependencies) -> bool {
    hasher.write_u64(filters.len() as u64);
    for filter in filters {
        match filter {
            Filter::BlurFilter(f) => {
                hasher.write_u8(1);
                hasher.write_u32(f.blur_x.get() as u32);
                hasher.write_u32(f.blur_y.get() as u32);
                hasher.write_u8(f.flags.bits());
            }
            Filter::GlowFilter(f) => {
                hasher.write_u8(2);
                hasher.write_color(f.color);
                hasher.write_u32(f.blur_x.get() as u32);
                hasher.write_u32(f.blur_y.get() as u32);
                hasher.write_u32(u32::from(f.strength.get() as u16));
                hasher.write_u8(f.flags.bits());
            }
            Filter::DropShadowFilter(f) => {
                hasher.write_u8(3);
                hasher.write_color(f.color);
                hasher.write_u32(f.blur_x.get() as u32);
                hasher.write_u32(f.blur_y.get() as u32);
                hasher.write_u32(f.angle.get() as u32);
                hasher.write_u32(f.distance.get() as u32);
                hasher.write_u32(u32::from(f.strength.get() as u16));
                hasher.write_u8(f.flags.bits());
            }
            Filter::BevelFilter(f) => {
                hasher.write_u8(4);
                hasher.write_color(f.shadow_color);
                hasher.write_color(f.highlight_color);
                hasher.write_u32(f.blur_x.get() as u32);
                hasher.write_u32(f.blur_y.get() as u32);
                hasher.write_u32(f.angle.get() as u32);
                hasher.write_u32(f.distance.get() as u32);
                hasher.write_u32(u32::from(f.strength.get() as u16));
                hasher.write_u8(f.flags.bits());
            }
            Filter::ColorMatrixFilter(f) => {
                hasher.write_u8(5);
                for &v in &f.matrix {
                    hasher.write_f32(v);
                }
            }
            Filter::ConvolutionFilter(f) => {
                hasher.write_u8(6);
                hasher.write_u8(f.num_matrix_cols);
                hasher.write_u8(f.num_matrix_rows);
                hasher.write_f32(f.divisor);
                hasher.write_f32(f.bias);
                for &v in &f.matrix {
                    hasher.write_f32(v);
                }
                hasher.write_color(f.default_color);
                hasher.write_u8(f.flags.bits());
            }
            Filter::GradientGlowFilter(f) | Filter::GradientBevelFilter(f) => {
                hasher.write_u8(if matches!(filter, Filter::GradientGlowFilter(_)) {
                    7
                } else {
                    8
                });
                hasher.write_u64(f.colors.len() as u64);
                for stop in &f.colors {
                    hasher.write_color(stop.color);
                    hasher.write_u8(stop.ratio);
                }
                hasher.write_u32(f.blur_x.get() as u32);
                hasher.write_u32(f.blur_y.get() as u32);
                hasher.write_u32(f.angle.get() as u32);
                hasher.write_u32(f.distance.get() as u32);
                hasher.write_u32(u32::from(f.strength.get() as u16));
                hasher.write_u8(f.flags.bits());
            }
            Filter::DisplacementMapFilter(f) => {
                hasher.write_u8(9);
                hasher.write_color(f.color);
                hasher.write_u32(f.component_x);
                hasher.write_u32(f.component_y);
                hasher.write_f32(f.scale_x);
                hasher.write_f32(f.scale_y);
                hasher.write_i32(f.map_point.0);
                hasher.write_i32(f.map_point.1);
                hasher.write_f32(f.viewscale_x);
                hasher.write_f32(f.viewscale_y);
                hasher.write_u8(f.mode as u8);
                match &f.map_bitmap {
                    Some(handle) => {
                        hasher.write_u8(1);
                        let ptr = Arc::as_ptr(&handle.0) as *const () as usize;
                        let (epoch, version) = bitmap_handle_version(ptr);
                        hasher.write_u64(ptr as u64);
                        hasher.write_u64(epoch);
                        hasher.write_u64(version);
                        deps.bitmaps.push(Arc::downgrade(&handle.0));
                    }
                    None => hasher.write_u8(0),
                }
            }
            Filter::ShaderFilter(_) => {
                // Conservative: skip caching arbitrary PixelBender shader filters.
                return false;
            }
        }
    }
    true
}

/// Computes a 32-byte `FilterStampKey` and its `Weak` resource dependencies.
/// Returns `None` if the command list or filter stack is too complex or uncacheable.
pub fn build_filter_stamp_key(
    width: u32,
    height: u32,
    clear: Color,
    commands: &CommandList,
    filters: &[Filter],
) -> Option<(FilterStampKey, StampDependencies)> {
    if width == 0 || height == 0 || filters.is_empty() || commands.commands.is_empty() {
        return None;
    }

    let mut hasher = DualHasher::new();
    let clear_rgba = u32::from_le_bytes([clear.r, clear.g, clear.b, clear.a]);
    hasher.write_u32(width);
    hasher.write_u32(height);
    hasher.write_u32(clear_rgba);

    let mut deps = StampDependencies::default();
    let mut total_commands = 0usize;
    if !hash_command_list(&mut hasher, commands, &mut deps, 0, &mut total_commands) {
        return None;
    }
    if !hash_filters(&mut hasher, filters, &mut deps) {
        return None;
    }

    let (hash_a, hash_b) = hasher.finish();
    let key = FilterStampKey {
        hash_a,
        hash_b,
        width,
        height,
        clear_rgba,
        filter_count: filters.len().min(u16::MAX as usize) as u16,
        command_count: total_commands.min(u16::MAX as usize) as u16,
    };
    Some((key, deps))
}

struct StampEntry {
    bitmap: BitmapInfo,
    bytes: u64,
    last_used_frame: u64,
    deps: StampDependencies,
}

/// Outcome of querying `FilterStampCache` for a dirty filtered DisplayObject.
pub enum StampLookup {
    /// Reuse this already-filtered GPU texture directly — skip GPU redraw & filters!
    Hit(BitmapInfo),
    /// Seen before (2nd hit); caller should render once and call `insert` to cache it.
    Promote,
    /// First time seen; caller should render normally without polluting the cache yet.
    Miss,
}

/// Cross-frame & cross-instance cache for rendered filtered DisplayObject stamps.
///
/// Features:
/// - 128-bit dual hash key over command list + filter parameters + bitmap versions
/// - 2-hit promotion filter (prevents transient 1-frame animations from polluting VRAM)
/// - Adaptive 64–192 MiB LRU VRAM budget (16 B/viewport pixel, overridable via
///   `RUFFLE_FILTER_STAMP_CACHE_MB`), 16 MiB single-stamp cap, and 180-frame idle TTL
/// - Automatic invalidation via `Weak` handle liveness and `BitmapData` mutation versions
pub struct FilterStampCache {
    current_frame: u64,
    max_bytes: u64,
    budget_pinned: bool,
    total_bytes: u64,
    candidates: FnvHashMap<FilterStampKey, (u64, u8)>,
    entries: FnvHashMap<FilterStampKey, StampEntry>,
    hits: u64,
    misses: u64,
}

impl Default for FilterStampCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FilterStampCache {
    pub fn new() -> Self {
        let env_override = std::env::var("RUFFLE_FILTER_STAMP_CACHE_MB")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(MIB));
        let (max_bytes, budget_pinned) = match env_override {
            Some(bytes) => (bytes, true),
            None => (DEFAULT_MAX_BYTES, false),
        };

        Self {
            current_frame: 0,
            max_bytes,
            budget_pinned,
            total_bytes: 0,
            candidates: FnvHashMap::default(),
            entries: FnvHashMap::default(),
            hits: 0,
            misses: 0,
        }
    }

    /// Scales the cache VRAM budget with the active viewport resolution (64 MiB at
    /// 1080p/QHD up to 192 MiB at 4K+) unless the user explicitly pinned
    /// `RUFFLE_FILTER_STAMP_CACHE_MB`.
    pub fn update_budget_for_viewport(&mut self, width: u32, height: u32) {
        if self.budget_pinned {
            return;
        }
        let target = u64::from(width)
            .saturating_mul(u64::from(height))
            .saturating_mul(ADAPTIVE_BYTES_PER_VIEWPORT_PIXEL)
            .clamp(MIN_ADAPTIVE_MAX_BYTES, MAX_ADAPTIVE_MAX_BYTES);
        if target != self.max_bytes {
            self.max_bytes = target;
            self.evict_over_budget();
        }
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    #[inline]
    fn max_single_stamp_bytes(&self) -> u64 {
        let cap = if self.max_bytes >= 64 * MIB {
            MAX_SINGLE_STAMP_BYTES_4K
        } else {
            MAX_SINGLE_STAMP_BYTES_HD
        };
        cap.min(self.max_bytes)
    }

    #[inline]
    fn estimated_stamp_bytes(width: u32, height: u32) -> u64 {
        u64::from(width)
            .saturating_mul(u64::from(height))
            .saturating_mul(4)
    }

    /// Returns `true` if a new stamp of `bytes` fits within `max_bytes` either
    /// directly or by evicting only cold entries (`age > HOT_PROTECTION_FRAMES`).
    fn can_admit(&self, bytes: u64) -> bool {
        if self.total_bytes.saturating_add(bytes) <= self.max_bytes {
            return true;
        }
        let current_frame = self.current_frame;
        let evictable_cold: u64 = self
            .entries
            .values()
            .filter(|e| current_frame.wrapping_sub(e.last_used_frame) > HOT_PROTECTION_FRAMES)
            .map(|e| e.bytes)
            .sum();
        self.total_bytes
            .saturating_sub(evictable_cold)
            .saturating_add(bytes)
            <= self.max_bytes
    }

    pub fn lookup(&mut self, key: FilterStampKey) -> StampLookup {
        if self.max_bytes == 0 {
            return StampLookup::Miss;
        }
        let estimated_bytes = Self::estimated_stamp_bytes(key.width, key.height);
        if estimated_bytes == 0 || estimated_bytes > self.max_single_stamp_bytes() {
            return StampLookup::Miss;
        }

        if let Some(entry) = self.entries.get_mut(&key) {
            if entry.deps.all_alive() {
                entry.last_used_frame = self.current_frame;
                self.hits = self.hits.saturating_add(1);
                return StampLookup::Hit(entry.bitmap.clone());
            } else {
                let removed = self.entries.remove(&key).expect("entry existed");
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }

        self.misses = self.misses.saturating_add(1);

        let mut ready_to_promote = false;
        let mut stale_candidate = false;
        if let Some((first_seen, hits)) = self.candidates.get_mut(&key) {
            if self.current_frame.wrapping_sub(*first_seen) <= MAX_IDLE_FRAMES {
                *hits = hits.saturating_add(1).min(PROMOTION_HITS);
                *first_seen = self.current_frame;
                if *hits >= PROMOTION_HITS {
                    ready_to_promote = true;
                } else {
                    return StampLookup::Miss;
                }
            } else {
                stale_candidate = true;
            }
        }
        if ready_to_promote {
            if self.can_admit(estimated_bytes) {
                self.candidates.remove(&key);
                return StampLookup::Promote;
            }
            return StampLookup::Miss;
        }
        if stale_candidate {
            self.candidates.remove(&key);
        }

        if self.candidates.len() >= MAX_CANDIDATES {
            let current_frame = self.current_frame;
            self.candidates.retain(|_, (seen_frame, _)| {
                current_frame.wrapping_sub(*seen_frame) <= MAX_IDLE_FRAMES / 2
            });
            if self.candidates.len() >= MAX_CANDIDATES {
                let mut order: Vec<(u64, FilterStampKey)> = self
                    .candidates
                    .iter()
                    .map(|(k, (seen, _))| (*seen, *k))
                    .collect();
                order.sort_by(|a, b| {
                    current_frame
                        .wrapping_sub(b.0)
                        .cmp(&current_frame.wrapping_sub(a.0))
                });
                let to_drop = order.len() / 2;
                for (_, old_key) in order.into_iter().take(to_drop) {
                    self.candidates.remove(&old_key);
                }
            }
        }
        self.candidates.insert(key, (self.current_frame, 1));
        StampLookup::Miss
    }

    pub fn insert(&mut self, key: FilterStampKey, bitmap: BitmapInfo, deps: StampDependencies) {
        if self.max_bytes == 0 {
            return;
        }
        let bytes = Self::estimated_stamp_bytes(bitmap.width, bitmap.height);
        if bytes == 0 || bytes > self.max_single_stamp_bytes() {
            return;
        }
        if !self.entries.contains_key(&key) && !self.can_admit(bytes) {
            return;
        }

        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }

        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.insert(
            key,
            StampEntry {
                bitmap,
                bytes,
                last_used_frame: self.current_frame,
                deps,
            },
        );
        self.evict_over_budget();
    }

    /// Advances the frame counter, drops expired candidates/stamps (> 180 frames idle)
    /// and stamps with dropped dependencies, and enforces the 64 MiB LRU budget.
    pub fn end_frame(&mut self) {
        self.current_frame = self.current_frame.wrapping_add(1);
        let current_frame = self.current_frame;

        self.candidates
            .retain(|_, (seen_frame, _)| current_frame.wrapping_sub(*seen_frame) <= MAX_IDLE_FRAMES);

        let mut reclaimed = 0u64;
        self.entries.retain(|_, entry| {
            let keep = current_frame.wrapping_sub(entry.last_used_frame) <= MAX_IDLE_FRAMES
                && entry.deps.all_alive();
            if !keep {
                reclaimed = reclaimed.saturating_add(entry.bytes);
            }
            keep
        });
        self.total_bytes = self.total_bytes.saturating_sub(reclaimed);

        self.evict_over_budget();
    }

    fn evict_over_budget(&mut self) {
        if self.total_bytes <= self.max_bytes {
            return;
        }
        let current_frame = self.current_frame;
        let mut order: Vec<(u64, FilterStampKey)> = self
            .entries
            .iter()
            .map(|(k, v)| (v.last_used_frame, *k))
            .collect();
        // Oldest (largest wrapping age) evicted first.
        order.sort_by(|a, b| {
            current_frame
                .wrapping_sub(b.0)
                .cmp(&current_frame.wrapping_sub(a.0))
        });

        for (_, key) in order {
            if self.total_bytes <= self.max_bytes {
                break;
            }
            if let Some(removed) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }
    }

    pub fn stats(&self) -> (usize, u64, u64, u64) {
        (self.entries.len(), self.total_bytes, self.hits, self.misses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::commands::CommandHandler;
    use swf::{BlurFilter, BlurFilterFlags, Fixed16};

    #[derive(Debug)]
    struct DummyBitmap;
    impl BitmapHandleImpl for DummyBitmap {}

    fn sample_commands_and_filters() -> (CommandList, Vec<Filter>) {
        let mut cl = CommandList::new();
        cl.draw_rect(Color::WHITE, Matrix::scale(64.0, 64.0));
        let filters = vec![Filter::BlurFilter(BlurFilter {
            blur_x: Fixed16::from_f32(8.0),
            blur_y: Fixed16::from_f32(8.0),
            flags: BlurFilterFlags::from_passes(1),
        })];
        (cl, filters)
    }

    #[test]
    fn key_size_is_32_bytes() {
        assert_eq!(std::mem::size_of::<FilterStampKey>(), 32);
    }

    #[test]
    fn three_hit_promotion_and_hit() {
        let mut cache = FilterStampCache::new();
        let (cl, filters) = sample_commands_and_filters();
        let (key, deps) = build_filter_stamp_key(64, 64, Color::TRANSPARENT, &cl, &filters)
            .expect("key should build");

        // 1st & 2nd lookup: Miss (tracks candidate count)
        assert!(matches!(cache.lookup(key), StampLookup::Miss));
        assert!(matches!(cache.lookup(key), StampLookup::Miss));
        // 3rd lookup: Promote
        assert!(matches!(cache.lookup(key), StampLookup::Promote));

        let info = BitmapInfo {
            handle: BitmapHandle(Arc::new(DummyBitmap)),
            width: 64,
            height: 64,
        };
        cache.insert(key, info.clone(), deps);

        // 4th lookup: Hit!
        match cache.lookup(key) {
            StampLookup::Hit(hit) => assert_eq!(hit.handle, info.handle),
            _ => panic!("expected cache hit"),
        }
    }

    #[test]
    fn bitmap_mutation_changes_key() {
        let handle = BitmapHandle(Arc::new(DummyBitmap));
        let mut cl = CommandList::new();
        cl.render_bitmap(
            handle.clone(),
            Transform::default(),
            false,
            PixelSnapping::Never,
            ruffle_render::bitmap::PixelRegion::for_whole_size(32, 32),
        );
        let (_, filters) = sample_commands_and_filters();

        let (k1, _) = build_filter_stamp_key(32, 32, Color::TRANSPARENT, &cl, &filters).unwrap();
        notify_bitmap_handle_mutated(&handle);
        let (k2, _) = build_filter_stamp_key(32, 32, Color::TRANSPARENT, &cl, &filters).unwrap();
        assert_ne!(k1, k2);
    }

    #[test]
    fn idle_ttl_evicts_after_180_frames() {
        let mut cache = FilterStampCache::new();
        let (cl, filters) = sample_commands_and_filters();
        let (key, deps) = build_filter_stamp_key(64, 64, Color::TRANSPARENT, &cl, &filters).unwrap();
        let info = BitmapInfo {
            handle: BitmapHandle(Arc::new(DummyBitmap)),
            width: 64,
            height: 64,
        };
        cache.insert(key, info, deps);
        assert_eq!(cache.stats().0, 1);

        for _ in 0..181 {
            cache.end_frame();
        }
        assert_eq!(cache.stats().0, 0);
        assert_eq!(cache.stats().1, 0);
    }

    #[test]
    fn adaptive_budget_scales_for_4k_and_rejects_oversized_stamp() {
        let mut cache = FilterStampCache::new();
        cache.budget_pinned = false;

        cache.update_budget_for_viewport(1920, 1080);
        assert_eq!(cache.max_bytes(), 32 * MIB);

        cache.update_budget_for_viewport(3840, 2160);
        assert_eq!(cache.max_bytes(), 3840 * 2160 * 12);

        cache.update_budget_for_viewport(7680, 4320);
        assert_eq!(cache.max_bytes(), 128 * MIB);

        // Single stamp larger than 4 MiB (e.g. 2048x2048x4 = 16 MiB) must not be promoted/cached.
        let (cl, filters) = sample_commands_and_filters();
        let (big_key, big_deps) =
            build_filter_stamp_key(2048, 2048, Color::TRANSPARENT, &cl, &filters).unwrap();
        assert!(matches!(cache.lookup(big_key), StampLookup::Miss));
        assert!(matches!(cache.lookup(big_key), StampLookup::Miss));
        assert!(matches!(cache.lookup(big_key), StampLookup::Miss));
        let big_info = BitmapInfo {
            handle: BitmapHandle(Arc::new(DummyBitmap)),
            width: 2048,
            height: 2048,
        };
        cache.insert(big_key, big_info, big_deps);
        assert_eq!(cache.stats().0, 0);
        assert_eq!(cache.stats().1, 0);
    }

    #[test]
    fn hot_set_thrash_protection_preserves_active_entries() {
        let mut cache = FilterStampCache::new();
        cache.max_bytes = 64 * 64 * 4; // Exactly 1 stamp of 64x64

        let (cl1, filters) = sample_commands_and_filters();
        let (k1, d1) = build_filter_stamp_key(64, 64, Color::TRANSPARENT, &cl1, &filters).unwrap();
        let info1 = BitmapInfo {
            handle: BitmapHandle(Arc::new(DummyBitmap)),
            width: 64,
            height: 64,
        };
        cache.insert(k1, info1.clone(), d1);
        assert_eq!(cache.stats().0, 1);

        let mut cl2 = CommandList::new();
        cl2.draw_rect(Color::BLACK, Matrix::scale(64.0, 64.0));
        let (k2, _) = build_filter_stamp_key(64, 64, Color::TRANSPARENT, &cl2, &filters).unwrap();

        // While k1 is hot (age <= 30), k2 must NOT promote and evict k1.
        assert!(matches!(cache.lookup(k2), StampLookup::Miss));
        assert!(matches!(cache.lookup(k2), StampLookup::Miss));
        assert!(matches!(cache.lookup(k2), StampLookup::Miss));
        assert!(matches!(cache.lookup(k1), StampLookup::Hit(_)));

        // After > 30 frames without using k1, k1 becomes cold and k2 can promote.
        for _ in 0..(HOT_PROTECTION_FRAMES + 1) {
            cache.end_frame();
        }
        assert!(matches!(cache.lookup(k2), StampLookup::Promote));
    }
}
