use std::sync::LazyLock;
use web_time::Instant;

/// Maximum configurable idle timeout for SWF / shape / glyph caches (24 hours).
pub const MAX_CACHE_IDLE_SECONDS: u64 = 86_400;

/// Default idle timeouts (seconds) used when the corresponding `RUFFLE_*_CACHE_IDLE_SECONDS`
/// env var is unset. Set any env var to `0` to disable idle expiry for that cache.
pub const DEFAULT_SWF_CACHE_IDLE_SECONDS: u64 = 180;
pub const DEFAULT_SHAPE_CACHE_IDLE_SECONDS: u64 = 0;
pub const DEFAULT_SWF_GLYPH_CACHE_IDLE_SECONDS: u64 = 180;
pub const DEFAULT_FONT_FACE_CACHE_IDLE_SECONDS: u64 = 180;

/// Per-frame bounded sweep limits for glyph caches (matching bounded embedded-SWF
/// and FontFace batches so idle expiry never causes a single-frame stall).
pub const MAX_GLYPH_SWEEP_FONTS_PER_FRAME: usize = 64;
pub const MAX_GLYPH_SWEEP_GLYPHS_PER_FRAME: usize = 1024;
pub const MAX_GLYPH_SWEEP_EVICTIONS_PER_FRAME: usize = 128;

/// Per-frame bounded sweep limits for SWF render/shape character caches.
pub const MAX_SWF_CHAR_SWEEP_PER_FRAME: usize = 256;
pub const MAX_SWF_CHAR_EVICTIONS_PER_FRAME: usize = 64;

static CLOCK_EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Monotonic millisecond timestamp (>= 1) used to stamp cache last-use times.
/// `0` is reserved to mean "never used / not yet stamped".
#[inline]
pub fn cache_clock_ms() -> u64 {
    let elapsed_ms = CLOCK_EPOCH
        .elapsed()
        .as_millis()
        .min(u128::from(u64::MAX - 1)) as u64;
    elapsed_ms.saturating_add(1)
}

/// Returns `true` when `last_used_ms` is stamped (`> 0`) and has been idle for
/// at least `idle_ms` milliseconds relative to `now_ms`.
#[inline]
pub fn is_idle_expired(last_used_ms: u64, now_ms: u64, idle_ms: u64) -> bool {
    idle_ms > 0 && last_used_ms > 0 && now_ms.saturating_sub(last_used_ms) >= idle_ms
}

/// Optional idle-expiry cache policies for long-running sessions.
///
/// All limits default to `0` (expiry disabled) and accept `0..=86400` seconds.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CachePolicy {
    /// `RUFFLE_SWF_CACHE_IDLE_SECONDS`: Graphic/Morph and immutable bitmap fills, preserves BitmapData.
    pub swf_cache_idle_seconds: u64,
    /// `RUFFLE_SHAPE_CACHE_IDLE_SECONDS`: Graphic/Morph shape meshes only.
    pub shape_cache_idle_seconds: u64,
    /// `RUFFLE_SWF_GLYPH_CACHE_IDLE_SECONDS`: Embedded SWF font glyph GPU handles.
    pub swf_glyph_cache_idle_seconds: u64,
    /// `RUFFLE_FONT_FACE_CACHE_IDLE_SECONDS`: FontFace device font glyph GPU handles.
    pub font_face_cache_idle_seconds: u64,
}

impl CachePolicy {
    /// Parses all four `RUFFLE_*_CACHE_IDLE_SECONDS` environment variables (defaulting
    /// SWF / glyph caches to 180s when unset; explicit `0` disables expiry) and logs
    /// active policies when any are configured.
    pub fn from_env() -> Self {
        let swf_cache_idle_seconds = parse_idle_seconds_env(
            "RUFFLE_SWF_CACHE_IDLE_SECONDS",
            DEFAULT_SWF_CACHE_IDLE_SECONDS,
            "Invalid SWF cache idle limit; using default",
        );
        let shape_cache_idle_seconds = parse_idle_seconds_env(
            "RUFFLE_SHAPE_CACHE_IDLE_SECONDS",
            DEFAULT_SHAPE_CACHE_IDLE_SECONDS,
            "Invalid shape cache idle limit; leaving expiry disabled",
        );
        let swf_glyph_cache_idle_seconds = parse_idle_seconds_env(
            "RUFFLE_SWF_GLYPH_CACHE_IDLE_SECONDS",
            DEFAULT_SWF_GLYPH_CACHE_IDLE_SECONDS,
            "Invalid SWF glyph cache idle limit; using default",
        );
        let font_face_cache_idle_seconds = parse_idle_seconds_env(
            "RUFFLE_FONT_FACE_CACHE_IDLE_SECONDS",
            DEFAULT_FONT_FACE_CACHE_IDLE_SECONDS,
            "Invalid FontFace cache idle limit; using default",
        );

        let policy = Self {
            swf_cache_idle_seconds,
            shape_cache_idle_seconds,
            swf_glyph_cache_idle_seconds,
            font_face_cache_idle_seconds,
        };
        policy.log_if_enabled();
        policy
    }

    pub fn log_if_enabled(&self) {
        if self.swf_cache_idle_seconds > 0 {
            tracing::info!(
                "SWF render cache policy: idle_seconds={}; zero disables expiry; Graphic/Morph and immutable bitmap fills, preserves BitmapData",
                self.swf_cache_idle_seconds
            );
        }
        if self.shape_cache_idle_seconds > 0 {
            tracing::info!(
                "SWF shape cache policy: idle_seconds={}; zero disables expiry; Graphic/Morph only",
                self.shape_cache_idle_seconds
            );
        }
        if self.swf_glyph_cache_idle_seconds > 0 {
            tracing::info!(
                "SWF glyph cache policy: idle_seconds={}; zero disables expiry; bounded embedded-SWF glyph batches",
                self.swf_glyph_cache_idle_seconds
            );
        }
        if self.font_face_cache_idle_seconds > 0 {
            tracing::info!(
                "FontFace cache policy: idle_seconds={}; zero disables expiry; bounded font-file drawing batches, preserves outlines and text",
                self.font_face_cache_idle_seconds
            );
        }
    }

    /// Effective idle threshold (in ms) for immutable SWF bitmap fill handles (`None` if disabled).
    #[inline]
    pub fn swf_bitmap_idle_ms(&self) -> Option<u64> {
        (self.swf_cache_idle_seconds > 0).then(|| self.swf_cache_idle_seconds.saturating_mul(1000))
    }

    /// Effective idle threshold (in ms) for Graphic / MorphShape GPU meshes (`None` if disabled).
    #[inline]
    pub fn shape_idle_ms(&self) -> Option<u64> {
        let secs = match (self.swf_cache_idle_seconds, self.shape_cache_idle_seconds) {
            (0, 0) => return None,
            (a, 0) => a,
            (0, b) => b,
            (a, b) => a.min(b),
        };
        Some(secs.saturating_mul(1000))
    }

    /// Effective idle threshold (in ms) for embedded SWF font glyph GPU handles.
    #[inline]
    pub fn swf_glyph_idle_ms(&self) -> Option<u64> {
        (self.swf_glyph_cache_idle_seconds > 0)
            .then(|| self.swf_glyph_cache_idle_seconds.saturating_mul(1000))
    }

    /// Effective idle threshold (in ms) for system FontFace glyph GPU handles.
    #[inline]
    pub fn font_face_idle_ms(&self) -> Option<u64> {
        (self.font_face_cache_idle_seconds > 0)
            .then(|| self.font_face_cache_idle_seconds.saturating_mul(1000))
    }

    #[inline]
    pub fn any_enabled(&self) -> bool {
        self.swf_cache_idle_seconds > 0
            || self.shape_cache_idle_seconds > 0
            || self.swf_glyph_cache_idle_seconds > 0
            || self.font_face_cache_idle_seconds > 0
    }
}

pub fn parse_idle_seconds_str(raw: &str) -> Option<u64> {
    let parsed = raw.trim().parse::<u64>().ok()?;
    (parsed <= MAX_CACHE_IDLE_SECONDS).then_some(parsed)
}

fn parse_idle_seconds_env(var_name: &str, default_seconds: u64, invalid_msg: &str) -> u64 {
    let Ok(raw) = std::env::var(var_name) else {
        return default_seconds;
    };
    match parse_idle_seconds_str(&raw) {
        Some(seconds) => seconds,
        None => {
            tracing::warn!(variable = var_name, value = raw, "{invalid_msg}");
            default_seconds
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_and_rejects_out_of_range_idle_seconds() {
        assert_eq!(parse_idle_seconds_str("0"), Some(0));
        assert_eq!(parse_idle_seconds_str("300"), Some(300));
        assert_eq!(parse_idle_seconds_str("86400"), Some(86_400));
        assert_eq!(parse_idle_seconds_str("86401"), None);
        assert_eq!(parse_idle_seconds_str("-5"), None);
        assert_eq!(parse_idle_seconds_str("abc"), None);
    }

    #[test]
    fn shape_idle_ms_prefers_shorter_nonzero_limit() {
        let p1 = CachePolicy {
            swf_cache_idle_seconds: 600,
            shape_cache_idle_seconds: 120,
            ..Default::default()
        };
        assert_eq!(p1.shape_idle_ms(), Some(120_000));
        assert_eq!(p1.swf_bitmap_idle_ms(), Some(600_000));

        let p2 = CachePolicy {
            swf_cache_idle_seconds: 0,
            shape_cache_idle_seconds: 90,
            ..Default::default()
        };
        assert_eq!(p2.shape_idle_ms(), Some(90_000));
        assert_eq!(p2.swf_bitmap_idle_ms(), None);
    }

    #[test]
    fn is_idle_expired_respects_unstamped_and_elapsed() {
        assert!(!is_idle_expired(0, 100_000, 1_000));
        assert!(!is_idle_expired(1_000, 1_999, 1_000));
        assert!(is_idle_expired(1_000, 2_000, 1_000));
        assert!(!is_idle_expired(1_000, 5_000, 0));
    }
}
