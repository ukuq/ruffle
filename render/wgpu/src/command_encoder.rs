use crate::buffer_pool::TexturePool;
use crate::descriptors::Descriptors;
use std::sync::OnceLock;

const DEFAULT_VULKAN_CHUNK_PASS_BUDGET: usize = 256;
const ALLOWED_CHUNK_PASS_BUDGETS: [usize; 4] = [0, 32, 128, 256];

/// Parses `RUFFLE_RENDER_CHUNK_PASS_BUDGET` against the allowed whitelist
/// `{0, 32, 128, 256}`. Returns `None` if invalid.
pub fn parse_chunk_pass_budget_str(raw: &str) -> Option<usize> {
    let parsed = raw.trim().parse::<usize>().ok()?;
    if ALLOWED_CHUNK_PASS_BUDGETS.contains(&parsed) {
        Some(parsed)
    } else {
        None
    }
}

/// Returns the configured per-submission render-pass budget for `backend`.
///
/// Defaults to `256` passes per command buffer on Vulkan (preventing gigantic
/// single-frame command buffers from stalling or exhausting descriptor pools)
/// and `0` (disabled) on other backends. Can be overridden via
/// `RUFFLE_RENDER_CHUNK_PASS_BUDGET` (`0`, `32`, `128`, or `256`).
pub fn resolve_chunk_pass_budget(backend: wgpu::Backend) -> usize {
    static ENV_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    let env_override = *ENV_OVERRIDE.get_or_init(|| {
        let raw = std::env::var("RUFFLE_RENDER_CHUNK_PASS_BUDGET").ok()?;
        match parse_chunk_pass_budget_str(&raw) {
            Some(v) => Some(v),
            None => {
                tracing::warn!(
                    "Ignoring invalid RUFFLE_RENDER_CHUNK_PASS_BUDGET={raw:?} (allowed: 0, 32, 128, 256)"
                );
                None
            }
        }
    });

    if let Some(budget) = env_override {
        budget
    } else if backend == wgpu::Backend::Vulkan {
        DEFAULT_VULKAN_CHUNK_PASS_BUDGET
    } else {
        0
    }
}

/// Finishes `staging_belt`, replaces `encoder` with a fresh `CommandEncoder`,
/// submits the completed command buffer to `descriptors.queue`, and recalls the
/// staging belt. Optionally triggers a non-blocking `PollType::Poll` to retire
/// completed GPU resources.
pub fn flush_encoder_and_belt(
    descriptors: &Descriptors,
    encoder: &mut wgpu::CommandEncoder,
    staging_belt: &mut wgpu::util::StagingBelt,
    poll_nonblocking: bool,
) -> wgpu::SubmissionIndex {
    staging_belt.finish();
    let finished = std::mem::replace(
        encoder,
        descriptors
            .device
            .create_command_encoder(&Default::default()),
    );
    let index = descriptors.queue.submit(Some(finished.finish()));
    staging_belt.recall();
    if poll_nonblocking {
        let _ = descriptors.device.poll(wgpu::PollType::Poll);
    }
    index
}

/// Returns `true` when swapping a `CommandEncoder` underneath an open
/// `wgpu_profiler::Scope` is safe (i.e. neither debug groups nor GPU timer
/// queries are active on that scope).
#[inline]
pub const fn can_flush_inside_profiler_scope() -> bool {
    !cfg!(feature = "render_debug_labels") && !cfg!(feature = "profile-with-tracy")
}

/// Checks whether cumulative scratch texture allocations in `texture_pool`
/// reached the pressure threshold (`clamp(budget, 128 MiB, 512 MiB)`), and if
/// so flushes the encoder + staging belt and performs a non-blocking device poll
/// to let the driver recycle transient allocations mid-frame.
pub fn maybe_pressure_poll_in_scope(
    descriptors: &Descriptors,
    encoder: &mut wgpu::CommandEncoder,
    staging_belt: &mut wgpu::util::StagingBelt,
    texture_pool: &mut TexturePool,
) -> bool {
    if !can_flush_inside_profiler_scope() || !texture_pool.should_pressure_poll() {
        return false;
    }
    let allocated_mb =
        texture_pool.allocated_bytes_since_pressure_poll() as f64 / (1024.0 * 1024.0);
    tracing::debug!(
        "Scratch texture pressure poll: {:.1} MiB allocated since last poll",
        allocated_mb
    );
    flush_encoder_and_belt(descriptors, encoder, staging_belt, true);
    texture_pool.reset_pressure_bytes();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_pass_budget_whitelist() {
        assert_eq!(parse_chunk_pass_budget_str("0"), Some(0));
        assert_eq!(parse_chunk_pass_budget_str("32"), Some(32));
        assert_eq!(parse_chunk_pass_budget_str("128"), Some(128));
        assert_eq!(parse_chunk_pass_budget_str("256"), Some(256));
        assert_eq!(parse_chunk_pass_budget_str(" 128 "), Some(128));
        assert_eq!(parse_chunk_pass_budget_str("64"), None);
        assert_eq!(parse_chunk_pass_budget_str("512"), None);
        assert_eq!(parse_chunk_pass_budget_str("abc"), None);
    }
}
