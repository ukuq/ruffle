use crate::descriptors::Descriptors;
use crate::globals::Globals;
use fnv::FnvHashMap;
use std::fmt::{Debug, Formatter};
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

type PoolInner<T> = Mutex<Vec<T>>;
type Constructor<Type, Description> = Box<dyn Fn(&Descriptors, &Description) -> Type>;
type PooledTextureBuffer = BufferPool<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible>;

const MIB: u64 = 1024 * 1024;
const MIN_DEFAULT_POOL_BUDGET_BYTES: u64 = 64 * MIB;
const MAX_DEFAULT_POOL_BUDGET_BYTES: u64 = 256 * MIB;
const MIN_OFFSCREEN_POOL_BUDGET_BYTES: u64 = 48 * MIB;
const MAX_OFFSCREEN_POOL_BUDGET_BYTES: u64 = 128 * MIB;
const MIN_EMPTY_POOL_BUDGET_BYTES: u64 = 48 * MIB;
const MAX_EMPTY_POOL_BUDGET_BYTES: u64 = 96 * MIB;
const MIN_PRESSURE_POLL_BYTES: u64 = 64 * MIB;
const MAX_PRESSURE_POLL_BYTES: u64 = 256 * MIB;

/// Threshold separating large scratch textures (e.g. full-screen MSAA targets)
/// from small/medium bucketed scratch textures.
const LARGE_TEXTURE_THRESHOLD_BYTES: u64 = 8 * MIB;
/// Idle frame TTL for scratch textures >= 8 MiB.
pub const DEFAULT_LARGE_TEXTURE_IDLE_FRAMES: u64 = 15;
/// Idle frame TTL for pooled `BitmapCache` (`empty_texture_pool`) textures >= 8 MiB
/// so active battle/effect stamps aren't destroyed every 0.75s and reallocated.
pub const DEFAULT_EMPTY_LARGE_TEXTURE_IDLE_FRAMES: u64 = 120;
/// Idle frame TTL for textures < 8 MiB.
pub const DEFAULT_SMALL_TEXTURE_IDLE_FRAMES: u64 = 120;

const FILTER_BUCKET_LADDER: [u32; 9] = [64, 128, 256, 384, 512, 768, 1024, 1536, 2048];

/// Quantizes a filter scratch texture dimension onto a discrete reuse ladder
/// so slightly varying object sizes share pooled GPU textures instead of
/// causing continuous texture allocations and driver churn.
pub fn bucket_filter_dim(dim: u32, max_dim: u32) -> u32 {
    let clamped = dim.clamp(1, max_dim.max(1));
    for &bucket in &FILTER_BUCKET_LADDER {
        if clamped <= bucket {
            return bucket.min(max_dim);
        }
    }
    let aligned = (clamped.saturating_add(511)) & !511;
    aligned.min(max_dim).max(clamped)
}

/// Computes the default VRAM byte budget for `TexturePool` based on viewport size,
/// optionally overridden by `RUFFLE_GPU_TEXTURE_POOL_BUDGET_MB`.
pub fn default_texture_pool_budget(width: u32, height: u32) -> u64 {
    if let Ok(raw) = std::env::var("RUFFLE_GPU_TEXTURE_POOL_BUDGET_MB")
        && let Ok(mb) = raw.trim().parse::<u64>()
    {
        return mb.saturating_mul(MIB);
    }
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(24)
        .clamp(MIN_DEFAULT_POOL_BUDGET_BYTES, MAX_DEFAULT_POOL_BUDGET_BYTES)
}

/// Computes the default VRAM byte budget for `offscreen_texture_pool`.
pub fn default_offscreen_pool_budget(width: u32, height: u32) -> u64 {
    if let Ok(raw) = std::env::var("RUFFLE_GPU_TEXTURE_POOL_BUDGET_MB")
        && let Ok(mb) = raw.trim().parse::<u64>()
    {
        return mb.saturating_mul(MIB);
    }
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(24)
        .clamp(
            MIN_OFFSCREEN_POOL_BUDGET_BYTES,
            MAX_OFFSCREEN_POOL_BUDGET_BYTES,
        )
}

/// Computes the default VRAM byte budget for recycled `create_empty_texture`
/// (`BitmapCache`) textures, optionally overridden by `RUFFLE_GPU_EMPTY_TEXTURE_POOL_BUDGET_MB`.
pub fn default_empty_texture_pool_budget(width: u32, height: u32) -> u64 {
    if let Ok(raw) = std::env::var("RUFFLE_GPU_EMPTY_TEXTURE_POOL_BUDGET_MB")
        && let Ok(mb) = raw.trim().parse::<u64>()
    {
        return mb.saturating_mul(MIB);
    }
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(16)
        .clamp(MIN_EMPTY_POOL_BUDGET_BYTES, MAX_EMPTY_POOL_BUDGET_BYTES)
}

/// Estimates the GPU memory footprint of a 2D texture in bytes.
pub fn estimate_texture_bytes(
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
    sample_count: u32,
) -> u64 {
    let bytes_per_pixel = u64::from(format.block_copy_size(None).unwrap_or(4));
    u64::from(size.width)
        .saturating_mul(u64::from(size.height))
        .saturating_mul(u64::from(size.depth_or_array_layers.max(1)))
        .saturating_mul(bytes_per_pixel)
        .saturating_mul(u64::from(sample_count.max(1)))
}

#[derive(Debug)]
struct TexturePoolBucket {
    last_used: u64,
    bytes_per_texture: u64,
    pool: PooledTextureBuffer,
}

#[derive(Debug)]
pub struct TexturePool {
    current_frame: u64,
    frame_clock: Arc<AtomicU64>,
    budget_bytes: u64,
    allocated_bytes_since_pressure_poll: u64,
    pools: FnvHashMap<TextureKey, TexturePoolBucket>,
    globals_cache: FnvHashMap<GlobalsKey, (u64, Arc<Globals>)>,
}

impl Default for TexturePool {
    fn default() -> Self {
        Self::with_budget(MIN_DEFAULT_POOL_BUDGET_BYTES)
    }
}

impl TexturePool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_budget(budget_bytes: u64) -> Self {
        Self {
            current_frame: 0,
            frame_clock: Arc::new(AtomicU64::new(0)),
            budget_bytes,
            allocated_bytes_since_pressure_poll: 0,
            pools: FnvHashMap::default(),
            globals_cache: FnvHashMap::default(),
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn set_budget_bytes(&mut self, budget_bytes: u64) {
        self.budget_bytes = budget_bytes;
    }

    pub fn pressure_poll_threshold_bytes(&self) -> u64 {
        self.budget_bytes
            .clamp(MIN_PRESSURE_POLL_BYTES, MAX_PRESSURE_POLL_BYTES)
    }

    pub fn allocated_bytes_since_pressure_poll(&self) -> u64 {
        self.allocated_bytes_since_pressure_poll
    }

    pub fn should_pressure_poll(&self) -> bool {
        self.allocated_bytes_since_pressure_poll >= self.pressure_poll_threshold_bytes()
    }

    pub fn reset_pressure_bytes(&mut self) {
        self.allocated_bytes_since_pressure_poll = 0;
    }

    /// Total estimated VRAM bytes currently held idle inside the pool.
    pub fn total_idle_bytes(&self) -> u64 {
        self.pools
            .values()
            .map(|bucket| {
                bucket
                    .bytes_per_texture
                    .saturating_mul(bucket.pool.idle_count() as u64)
            })
            .sum()
    }

    /// Returns `(bucket_count, total_idle_texture_count)` currently held in the pool.
    pub fn idle_counts(&self) -> (usize, usize) {
        let mut textures = 0usize;
        for bucket in self.pools.values() {
            textures = textures.saturating_add(bucket.pool.idle_count());
        }
        (self.pools.len(), textures)
    }

    /// Advances the pool's frame counter, applies tiered idle TTL eviction
    /// (`>= 8 MiB`: 15 frames, `< 8 MiB`: 120 frames), and enforces the VRAM
    /// byte budget via LRU eviction of oldest idle pooled textures.
    pub fn end_frame(&mut self) {
        self.end_frame_with_ttls(
            DEFAULT_SMALL_TEXTURE_IDLE_FRAMES,
            DEFAULT_LARGE_TEXTURE_IDLE_FRAMES,
        );
    }

    /// Advances the pool's frame counter with explicit idle-frame caps for
    /// small (`< 8 MiB`) and large (`>= 8 MiB`) textures, expiring excess idle
    /// textures per entry even in active buckets, then trims any remaining
    /// excess idle textures LRU-first until within `budget_bytes`.
    pub fn end_frame_with_ttls(&mut self, small_idle_frames: u64, large_idle_frames: u64) {
        self.current_frame = self.current_frame.wrapping_add(1);
        let current_frame = self.current_frame;
        self.frame_clock.store(current_frame, Ordering::Relaxed);
        self.allocated_bytes_since_pressure_poll = 0;

        self.pools.retain(|_, bucket| {
            let ttl = if bucket.bytes_per_texture >= LARGE_TEXTURE_THRESHOLD_BYTES {
                large_idle_frames
            } else {
                small_idle_frames
            };
            bucket.pool.evict_idle_older_than(current_frame, ttl);
            bucket.pool.idle_count() > 0 || current_frame.wrapping_sub(bucket.last_used) <= ttl
        });

        self.globals_cache.retain(|_, (last_used, _)| {
            current_frame.wrapping_sub(*last_used) <= small_idle_frames
        });

        self.evict_over_budget();
    }

    fn evict_over_budget(&mut self) {
        let mut total_bytes = self.total_idle_bytes();
        if total_bytes <= self.budget_bytes {
            return;
        }

        let mut candidates: Vec<(u64, TextureKey)> = self
            .pools
            .iter()
            .filter(|(_, bucket)| bucket.pool.idle_count() > 0)
            .map(|(key, bucket)| (bucket.last_used, *key))
            .collect();
        // Evict least-recently-used buckets first (wrapping-safe age descending).
        let current_frame = self.current_frame;
        candidates.sort_by(|a, b| {
            current_frame
                .wrapping_sub(b.0)
                .cmp(&current_frame.wrapping_sub(a.0))
        });

        for (_, key) in candidates {
            if total_bytes <= self.budget_bytes {
                break;
            }
            if let Some(bucket) = self.pools.get(&key) {
                while total_bytes > self.budget_bytes && bucket.pool.drop_one_idle() {
                    total_bytes = total_bytes.saturating_sub(bucket.bytes_per_texture);
                }
                if bucket.pool.idle_count() == 0 {
                    self.pools.remove(&key);
                }
            }
        }
    }

    pub fn get_texture(
        &mut self,
        descriptors: &Descriptors,
        size: wgpu::Extent3d,
        usage: wgpu::TextureUsages,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible> {
        self.get_texture_with_created_flag(descriptors, size, usage, format, sample_count)
            .0
    }

    pub fn get_texture_with_created_flag(
        &mut self,
        descriptors: &Descriptors,
        size: wgpu::Extent3d,
        usage: wgpu::TextureUsages,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> (
        PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible>,
        bool,
    ) {
        let key = TextureKey {
            size,
            usage,
            format,
            sample_count,
        };
        let bytes_per_texture = estimate_texture_bytes(size, format, sample_count);
        let current_frame = self.current_frame;
        let frame_clock = self.frame_clock.clone();
        let bucket = self.pools.entry(key).or_insert_with(|| {
            let label = if cfg!(feature = "render_debug_labels") {
                use std::sync::atomic::AtomicU32;
                static ID_COUNT: AtomicU32 = AtomicU32::new(0);
                let id = ID_COUNT.fetch_add(1, Ordering::Relaxed);
                create_debug_label!("Pooled texture {}", id)
            } else {
                None
            };
            TexturePoolBucket {
                last_used: current_frame,
                bytes_per_texture,
                pool: BufferPool::new_with_clock(
                    frame_clock,
                    Box::new(move |descriptors, _description| {
                        let texture = descriptors.device.create_texture(&wgpu::TextureDescriptor {
                            label: label.as_deref(),
                            size,
                            mip_level_count: 1,
                            sample_count,
                            dimension: wgpu::TextureDimension::D2,
                            format,
                            view_formats: &[format],
                            usage,
                        });
                        let view = texture.create_view(&Default::default());
                        (texture, view)
                    }),
                ),
            }
        });
        bucket.last_used = current_frame;
        let (entry, created_new) = bucket.pool.take_with_created_flag(descriptors, AlwaysCompatible);
        if created_new {
            self.allocated_bytes_since_pressure_poll = self
                .allocated_bytes_since_pressure_poll
                .saturating_add(bytes_per_texture);
        }
        (entry, created_new)
    }

    pub fn get_globals(
        &mut self,
        descriptors: &Descriptors,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Arc<Globals> {
        let current_frame = self.current_frame;
        let (last_used, globals) = self
            .globals_cache
            .entry(GlobalsKey {
                viewport_width,
                viewport_height,
            })
            .or_insert_with(|| {
                (
                    current_frame,
                    Arc::new(Globals::new(
                        &descriptors.device,
                        &descriptors.bind_layouts.globals,
                        viewport_width,
                        viewport_height,
                    )),
                )
            });
        *last_used = current_frame;
        globals.clone()
    }
}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq)]
struct TextureKey {
    size: wgpu::Extent3d,
    usage: wgpu::TextureUsages,
    format: wgpu::TextureFormat,
    sample_count: u32,
}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq)]
struct GlobalsKey {
    viewport_width: u32,
    viewport_height: u32,
}

pub trait BufferDescription: Clone + Debug {
    type Cost: Ord;

    /// If the potential buffer represented by this description (`self`)
    /// fits another existing buffer and its description (`other`),
    /// return the cost to use that buffer instead of making a new one.
    ///
    /// Cost is an arbitrary unit, but lower is better.
    /// None means that the other buffer cannot be used in place of this one.
    fn cost_to_use(&self, other: &Self) -> Option<Self::Cost>;
}

#[derive(Clone, Debug)]
pub struct AlwaysCompatible;

impl BufferDescription for AlwaysCompatible {
    type Cost = ();

    fn cost_to_use(&self, _other: &Self) -> Option<()> {
        Some(())
    }
}

pub struct BufferPool<Type, Description: BufferDescription> {
    available: Arc<PoolInner<(Type, Description, u64)>>,
    clock: Arc<AtomicU64>,
    constructor: Constructor<Type, Description>,
}

impl<Type, Description: BufferDescription> Debug for BufferPool<Type, Description> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferPool").finish()
    }
}

impl<Type, Description: BufferDescription> BufferPool<Type, Description> {
    pub fn new(constructor: Constructor<Type, Description>) -> Self {
        Self::new_with_clock(Arc::new(AtomicU64::new(0)), constructor)
    }

    pub fn new_with_clock(
        clock: Arc<AtomicU64>,
        constructor: Constructor<Type, Description>,
    ) -> Self {
        Self {
            available: Arc::new(Mutex::new(vec![])),
            clock,
            constructor,
        }
    }

    pub fn idle_count(&self) -> usize {
        self.available
            .lock()
            .expect("Should not be able to lock recursively")
            .len()
    }

    pub fn sum_idle_with(&self, f: impl Fn(&Type) -> u64) -> (usize, u64) {
        let guard = self
            .available
            .lock()
            .expect("Should not be able to lock recursively");
        let total = guard
            .iter()
            .fold(0u64, |acc, (item, _, _)| acc.saturating_add(f(item)));
        (guard.len(), total)
    }

    pub fn evict_idle_older_than(&self, current_frame: u64, max_idle_frames: u64) -> usize {
        let mut guard = self
            .available
            .lock()
            .expect("Should not be able to lock recursively");
        let before = guard.len();
        guard.retain(|(_, _, returned_frame)| {
            current_frame.wrapping_sub(*returned_frame) <= max_idle_frames
        });
        before - guard.len()
    }

    pub fn drop_one_idle(&self) -> bool {
        let mut guard = self
            .available
            .lock()
            .expect("Should not be able to lock recursively");
        if guard.is_empty() {
            false
        } else {
            // Drop oldest idle item first so recently reused entries stay warm.
            guard.remove(0);
            true
        }
    }

    pub fn take(
        &self,
        descriptors: &Descriptors,
        description: Description,
    ) -> PoolEntry<Type, Description> {
        self.take_with_created_flag(descriptors, description).0
    }

    pub fn take_with_created_flag(
        &self,
        descriptors: &Descriptors,
        description: Description,
    ) -> (PoolEntry<Type, Description>, bool) {
        let mut guard = self
            .available
            .lock()
            .expect("Should not be able to lock recursively");
        let mut best: Option<(Description::Cost, usize)> = None;
        // Scan LIFO so equal-cost items reuse the most recently returned entry,
        // allowing older excess items from past bursts to age out via idle TTL.
        for i in (0..guard.len()).rev() {
            if let Some(cost) = description.cost_to_use(&guard[i].1) {
                if let Some(best) = &mut best {
                    if best.0 > cost {
                        *best = (cost, i);
                    }
                } else if best.is_none() {
                    best = Some((cost, i));
                }
            }
        }

        let (item, used_description, created_new) = if let Some((_, best)) = best {
            let (item, desc, _) = guard.remove(best);
            (item, desc, false)
        } else {
            let item = (self.constructor)(descriptors, &description);
            (item, description, true)
        };
        (
            PoolEntry {
                item: Some(item),
                description: used_description,
                pool: Arc::downgrade(&self.available),
                clock: Arc::downgrade(&self.clock),
            },
            created_new,
        )
    }
}

pub struct PoolEntry<Type, Description: BufferDescription> {
    item: Option<Type>,
    description: Description,
    pool: Weak<PoolInner<(Type, Description, u64)>>,
    clock: Weak<AtomicU64>,
}

impl<Type: PartialEq, Description: BufferDescription> PartialEq for PoolEntry<Type, Description> {
    fn eq(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.pool, &other.pool) && self.item.eq(&other.item)
    }
}

impl<Type, Description: BufferDescription> Debug for PoolEntry<Type, Description>
where
    Type: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PoolEntry").field(&self.item).finish()
    }
}

impl<Type, Description: BufferDescription> Drop for PoolEntry<Type, Description> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take()
            && let Some(pool) = self.pool.upgrade()
        {
            let frame = self
                .clock
                .upgrade()
                .map(|c| c.load(Ordering::Relaxed))
                .unwrap_or(0);
            pool.lock()
                .expect("Should not be able to lock recursively")
                .push((item, self.description.clone(), frame))
        }
    }
}

impl<Type, Description: BufferDescription> Deref for PoolEntry<Type, Description> {
    type Target = Type;

    fn deref(&self) -> &Self::Target {
        self.item.as_ref().expect("Item should exist until dropped")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_filter_dim_matches_ladder() {
        assert_eq!(bucket_filter_dim(1, 8192), 64);
        assert_eq!(bucket_filter_dim(64, 8192), 64);
        assert_eq!(bucket_filter_dim(65, 8192), 128);
        assert_eq!(bucket_filter_dim(257, 8192), 384);
        assert_eq!(bucket_filter_dim(513, 8192), 768);
        assert_eq!(bucket_filter_dim(1025, 8192), 1536);
        assert_eq!(bucket_filter_dim(1537, 8192), 2048);
        assert_eq!(bucket_filter_dim(2049, 8192), 2560);
        assert_eq!(bucket_filter_dim(2560, 8192), 2560);
        assert_eq!(bucket_filter_dim(4000, 2048), 2048);
    }

    #[test]
    fn estimate_texture_bytes_accounts_for_msaa_and_format() {
        let extent = wgpu::Extent3d {
            width: 1024,
            height: 1024,
            depth_or_array_layers: 1,
        };
        assert_eq!(
            estimate_texture_bytes(extent, wgpu::TextureFormat::Rgba8Unorm, 1),
            4 * MIB
        );
        assert_eq!(
            estimate_texture_bytes(extent, wgpu::TextureFormat::Rgba8Unorm, 4),
            16 * MIB
        );
        assert_eq!(
            estimate_texture_bytes(extent, wgpu::TextureFormat::Rgba32Float, 1),
            16 * MIB
        );
    }

    #[test]
    fn buffer_pool_lifo_reuse_and_per_entry_idle_ttl() {
        let clock = Arc::new(AtomicU64::new(0));
        let pool: BufferPool<u32, AlwaysCompatible> =
            BufferPool::new_with_clock(clock.clone(), Box::new(|_, _| unreachable!()));

        // Seed 3 returned items at frames 0, 50, and 100.
        {
            let mut guard = pool.available.lock().unwrap();
            guard.push((1, AlwaysCompatible, 0));
            guard.push((2, AlwaysCompatible, 50));
            guard.push((3, AlwaysCompatible, 100));
        }

        // At frame 110 with TTL=60: item 1 (age 110) expires, items 2 (age 60) and 3 (age 10) stay.
        assert_eq!(pool.evict_idle_older_than(110, 60), 1);
        assert_eq!(pool.idle_count(), 2);

        // drop_one_idle drops the oldest remaining item (item 2), leaving newest (item 3).
        assert!(pool.drop_one_idle());
        assert_eq!(pool.idle_count(), 1);
        let guard = pool.available.lock().unwrap();
        assert_eq!(guard[0].0, 3);
    }
}
