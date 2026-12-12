use crate::PosUvVertex;
use crate::mesh::as_mesh;
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::matrix::Matrix;
use std::sync::OnceLock;
use swf::{BlendMode, Twips};

const MAX_REGION_DEPTH: usize = 16;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BlendRegion {
    pub min_x: u32,
    pub min_y: u32,
    pub width: u32,
    pub height: u32,
}

impl BlendRegion {
    pub fn origin(&self) -> wgpu::Origin3d {
        wgpu::Origin3d {
            x: self.min_x,
            y: self.min_y,
            z: 0,
        }
    }

    pub fn extent(&self) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: 1,
        }
    }

    pub fn quad_vertices(
        &self,
        target_width: u32,
        target_height: u32,
        uv: [f32; 4],
    ) -> [PosUvVertex; 4] {
        let tw = target_width.max(1) as f32;
        let th = target_height.max(1) as f32;
        let x0 = self.min_x as f32 / tw;
        let y0 = self.min_y as f32 / th;
        let x1 = (self.min_x + self.width) as f32 / tw;
        let y1 = (self.min_y + self.height) as f32 / th;
        let [u0, v0, u1, v1] = uv;
        [
            PosUvVertex::new(x0, y0, u0, v0, 1.0),
            PosUvVertex::new(x1, y0, u1, v0, 1.0),
            PosUvVertex::new(x1, y1, u1, v1, 1.0),
            PosUvVertex::new(x0, y1, u0, v1, 1.0),
        ]
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RegionBounds {
    /// Commands produce no pixels inside the target viewport.
    Empty,
    /// Tight sub-region covering strictly less than 75% of the target area.
    Compact(BlendRegion),
    /// Use full target size (covers >= 75% or bounds could not be tightly proven).
    Full,
}

/// Returns `true` when `RUFFLE_GPU_FULL_BLEND_TARGETS` is set to a truthy value,
/// disabling compact region blend targets for debugging/parity comparisons.
pub fn force_full_blend_targets() -> bool {
    static FORCE_FULL: OnceLock<bool> = OnceLock::new();
    *FORCE_FULL.get_or_init(|| {
        std::env::var("RUFFLE_GPU_FULL_BLEND_TARGETS")
            .map(|v| {
                let trimmed = v.trim();
                !trimmed.is_empty()
                    && trimmed != "0"
                    && !trimmed.eq_ignore_ascii_case("false")
                    && !trimmed.eq_ignore_ascii_case("off")
            })
            .unwrap_or(false)
    })
}

#[derive(Copy, Clone, Debug)]
struct FloatBounds {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
}

impl FloatBounds {
    fn from_transformed_rect(matrix: &Matrix, rect: [f32; 4], pad_px: f32) -> Option<Self> {
        let [rx0, ry0, rx1, ry1] = rect;
        let tx = matrix.tx.to_pixels() as f32;
        let ty = matrix.ty.to_pixels() as f32;
        let corners = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)];

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for (x, y) in corners {
            let wx = matrix.a * x + matrix.c * y + tx;
            let wy = matrix.b * x + matrix.d * y + ty;
            if !wx.is_finite() || !wy.is_finite() {
                return None;
            }
            min_x = min_x.min(wx);
            min_y = min_y.min(wy);
            max_x = max_x.max(wx);
            max_y = max_y.max(wy);
        }

        Some(Self {
            min_x: min_x - pad_px,
            min_y: min_y - pad_px,
            max_x: max_x + pad_px,
            max_y: max_y + pad_px,
        })
    }

    fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }

    fn to_clamped_region(self, target_width: u32, target_height: u32) -> Option<BlendRegion> {
        if target_width == 0 || target_height == 0 {
            return None;
        }
        let tw = target_width as f32;
        let th = target_height as f32;
        let min_x = (self.min_x.floor() - 1.0).clamp(0.0, tw) as u32;
        let min_y = (self.min_y.floor() - 1.0).clamp(0.0, th) as u32;
        let max_x = (self.max_x.ceil() + 1.0).clamp(0.0, tw) as u32;
        let max_y = (self.max_y.ceil() + 1.0).clamp(0.0, th) as u32;
        if max_x <= min_x || max_y <= min_y {
            return None;
        }
        Some(BlendRegion {
            min_x,
            min_y,
            width: max_x - min_x,
            height: max_y - min_y,
        })
    }
}

/// Computes the unpadded screen-space AABB `[min_x, min_y, max_x, max_y]` of a single
/// command. Returns `None` if the command cannot be bounded tightly (e.g. 3D projection,
/// Stage3D, or too deep), `Some(None)` if the command draws no geometry, or `Some(Some(aabb))`.
pub fn command_screen_aabb(command: &Command, depth: usize) -> Option<Option<[f32; 4]>> {
    if depth > MAX_REGION_DEPTH {
        return None;
    }
    match command {
        Command::RenderBitmap {
            transform,
            pixel_snapping,
            region,
            ..
        } => {
            if transform.tz != 0.0 || transform.perspective_projection.is_some() {
                return None;
            }
            if region.width() == 0 || region.height() == 0 {
                return Some(None);
            }
            let mut matrix = transform.matrix;
            pixel_snapping.apply(&mut matrix);
            matrix *= Matrix::scale(region.width() as f32, region.height() as f32);
            let b = FloatBounds::from_transformed_rect(&matrix, [0.0, 0.0, 1.0, 1.0], 0.0)?;
            Some(Some([b.min_x, b.min_y, b.max_x, b.max_y]))
        }
        Command::RenderShape { shape, transform } => {
            if transform.tz != 0.0 || transform.perspective_projection.is_some() {
                return None;
            }
            let mesh = as_mesh(shape);
            let Some(local_bounds) = mesh.local_bounds else {
                return Some(None);
            };
            let b = FloatBounds::from_transformed_rect(&transform.matrix, local_bounds, 0.0)?;
            Some(Some([b.min_x, b.min_y, b.max_x, b.max_y]))
        }
        Command::DrawRect { matrix, .. } => {
            let b = FloatBounds::from_transformed_rect(matrix, [0.0, 0.0, 1.0, 1.0], 0.0)?;
            Some(Some([b.min_x, b.min_y, b.max_x, b.max_y]))
        }
        Command::DrawLine { matrix, .. } | Command::DrawLineRect { matrix, .. } => {
            let b = FloatBounds::from_transformed_rect(matrix, [0.0, 0.0, 1.0, 1.0], 2.0)?;
            Some(Some([b.min_x, b.min_y, b.max_x, b.max_y]))
        }
        Command::Blend(sub, _) => {
            let bounds = collect_command_list_bounds(sub, depth + 1)?;
            Some(bounds.map(|b| [b.min_x, b.min_y, b.max_x, b.max_y]))
        }
        Command::RenderAlphaMask {
            maskee_commands,
            mask_commands,
        } => {
            let b1 = collect_command_list_bounds(maskee_commands, depth + 1)?;
            let b2 = collect_command_list_bounds(mask_commands, depth + 1)?;
            match (b1, b2) {
                (Some(a), Some(b)) => {
                    let u = a.union(b);
                    Some(Some([u.min_x, u.min_y, u.max_x, u.max_y]))
                }
                _ => Some(None),
            }
        }
        Command::PushMask | Command::ActivateMask | Command::DeactivateMask | Command::PopMask => {
            Some(None)
        }
        Command::RenderStage3D { .. } => None,
    }
}

fn collect_command_list_bounds(commands: &CommandList, depth: usize) -> Option<Option<FloatBounds>> {
    if depth > MAX_REGION_DEPTH {
        return None;
    }
    let mut acc: Option<FloatBounds> = None;
    for cmd in &commands.commands {
        let Some(cmd_aabb) = command_screen_aabb(cmd, depth) else {
            return None;
        };
        if let Some([min_x, min_y, max_x, max_y]) = cmd_aabb {
            let fb = FloatBounds {
                min_x,
                min_y,
                max_x,
                max_y,
            };
            acc = Some(match acc {
                Some(prev) => prev.union(fb),
                None => fb,
            });
        }
    }
    Some(acc)
}

/// Computes a clamped `BlendRegion` for a list of screen-space AABBs (used for
/// partial parent snapshot copying in Direct Complex Blend).
pub fn aabbs_to_clamped_region(
    aabbs: &[[f32; 4]],
    target_width: u32,
    target_height: u32,
) -> Option<BlendRegion> {
    let mut acc: Option<FloatBounds> = None;
    for &[min_x, min_y, max_x, max_y] in aabbs {
        let fb = FloatBounds {
            min_x,
            min_y,
            max_x,
            max_y,
        };
        acc = Some(match acc {
            Some(prev) => prev.union(fb),
            None => fb,
        });
    }
    acc?.to_clamped_region(target_width, target_height)
}

/// Computes whether `commands` can be rendered into a compact sub-region target
/// instead of a full-screen offscreen target (`region_area < 75%` of `target_size`).
pub fn compute_blend_region(commands: &CommandList, target_size: (u32, u32)) -> RegionBounds {
    if force_full_blend_targets() || target_size.0 == 0 || target_size.1 == 0 {
        return RegionBounds::Full;
    }
    let Some(bounds_opt) = collect_command_list_bounds(commands, 0) else {
        return RegionBounds::Full;
    };
    let Some(bounds) = bounds_opt else {
        return RegionBounds::Empty;
    };
    let Some(region) = bounds.to_clamped_region(target_size.0, target_size.1) else {
        return RegionBounds::Empty;
    };

    let region_area = u64::from(region.width).saturating_mul(u64::from(region.height));
    let target_area = u64::from(target_size.0).saturating_mul(u64::from(target_size.1));
    if region_area.saturating_mul(4) < target_area.saturating_mul(3) {
        RegionBounds::Compact(region)
    } else {
        RegionBounds::Full
    }
}

/// Translates every draw command inside `commands` by `(dx_pixels, dy_pixels)`.
pub fn translate_command_list(commands: &mut CommandList, dx_pixels: i32, dy_pixels: i32) {
    if dx_pixels == 0 && dy_pixels == 0 {
        return;
    }
    let dx = Twips::from_pixels_i32(dx_pixels);
    let dy = Twips::from_pixels_i32(dy_pixels);
    translate_command_list_twips(commands, dx, dy);
}

fn translate_command_list_twips(commands: &mut CommandList, dx: Twips, dy: Twips) {
    for cmd in &mut commands.commands {
        match cmd {
            Command::RenderBitmap { transform, .. }
            | Command::RenderShape { transform, .. }
            | Command::RenderStage3D { transform, .. } => {
                transform.matrix.tx += dx;
                transform.matrix.ty += dy;
            }
            Command::DrawRect { matrix, .. }
            | Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. } => {
                matrix.tx += dx;
                matrix.ty += dy;
            }
            Command::Blend(sub, _) => {
                translate_command_list_twips(sub, dx, dy);
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                translate_command_list_twips(maskee_commands, dx, dy);
                translate_command_list_twips(mask_commands, dx, dy);
            }
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => {}
        }
    }
}

/// Returns `true` if `commands` contains any `BlendMode::Alpha` or `BlendMode::Erase`
/// blend that depends on an enclosing `BlendMode::Layer` target (stopping at nested
/// `BlendMode::Layer` boundaries since those establish their own layer).
pub fn contains_layer_dependent_blend(commands: &CommandList) -> bool {
    for cmd in &commands.commands {
        match cmd {
            Command::Blend(sub, mode) => match mode {
                RenderBlendMode::Builtin(BlendMode::Alpha | BlendMode::Erase) => return true,
                RenderBlendMode::Builtin(BlendMode::Layer) => {
                    // Nested layer isolates its own Alpha/Erase children.
                }
                _ => {
                    if contains_layer_dependent_blend(sub) {
                        return true;
                    }
                }
            },
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                if contains_layer_dependent_blend(maskee_commands)
                    || contains_layer_dependent_blend(mask_commands)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` if `a` and `b` (`[min_x, min_y, max_x, max_y]`) do not overlap.
#[inline]
pub fn aabbs_disjoint(a: [f32; 4], b: [f32; 4]) -> bool {
    a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::commands::CommandHandler;
    use swf::Color;

    #[test]
    fn compact_region_for_small_rect() {
        let mut cl = CommandList::new();
        let mut m = Matrix::scale(100.0, 80.0);
        m.tx = Twips::from_pixels_i32(200);
        m.ty = Twips::from_pixels_i32(150);
        cl.draw_rect(Color::WHITE, m);

        match compute_blend_region(&cl, (1000, 1000)) {
            RegionBounds::Compact(r) => {
                assert_eq!(r.min_x, 199);
                assert_eq!(r.min_y, 149);
                assert_eq!(r.width, 102);
                assert_eq!(r.height, 82);
            }
            other => panic!("Expected compact region, got {other:?}"),
        }
    }

    #[test]
    fn full_region_when_above_75_percent() {
        let mut cl = CommandList::new();
        cl.draw_rect(Color::WHITE, Matrix::scale(900.0, 900.0));
        assert_eq!(compute_blend_region(&cl, (1000, 1000)), RegionBounds::Full);
    }

    #[test]
    fn empty_region_when_offscreen() {
        let mut cl = CommandList::new();
        let mut m = Matrix::scale(50.0, 50.0);
        m.tx = Twips::from_pixels_i32(2000);
        cl.draw_rect(Color::WHITE, m);
        assert_eq!(compute_blend_region(&cl, (1000, 1000)), RegionBounds::Empty);
    }

    #[test]
    fn layer_elision_detects_alpha_and_erase_only() {
        let mut safe = CommandList::new();
        safe.draw_rect(Color::WHITE, Matrix::scale(10.0, 10.0));
        assert!(!contains_layer_dependent_blend(&safe));

        let mut with_alpha = CommandList::new();
        let mut inner = CommandList::new();
        inner.draw_rect(Color::WHITE, Matrix::scale(10.0, 10.0));
        with_alpha.blend(inner, RenderBlendMode::Builtin(BlendMode::Alpha));
        assert!(contains_layer_dependent_blend(&with_alpha));

        // Nested layer isolates its own Alpha child
        let mut nested_layer = CommandList::new();
        nested_layer.blend(with_alpha, RenderBlendMode::Builtin(BlendMode::Layer));
        assert!(!contains_layer_dependent_blend(&nested_layer));
    }
}
