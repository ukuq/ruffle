//! Translation-only interpolation. Capture one immutable draw list per moving
//! SWF frame. Extra presentations never enter the display tree or dispatch AS3.
use ruffle_render::commands::{Command, CommandList};
use ruffle_render::matrix::Matrix;
use std::cell::Cell;
use std::ops::Range;
use swf::{Color, Twips};

// Sample at most once per logical frame, on the main draw only. This also
// catches movement driven by Timer, sockets, or RENDER outside run_frame.
// Rebuilding after input in the same epoch must not advance the origin.
pub(crate) type History = Cell<(u64, Twips, Twips, Twips, Twips)>;

pub(crate) fn reset(history: &History) {
    history.set(Default::default());
}

pub(crate) fn sample(history: &History, epoch: u64, current: Matrix) -> Matrix {
    let (last, ox, oy, x, y) = history.get();
    let (tx, ty) = if last == 0 || last > epoch || epoch - last > 1 {
        (current.tx, current.ty)
    } else if last == epoch {
        (ox, oy)
    } else {
        (x, y)
    };
    history.set((epoch, tx, ty, current.tx, current.ty));
    Matrix { tx, ty, ..current }
}

pub(crate) struct MotionPlan {
    pub epoch: u64,
    ranges: Vec<(Range<usize>, Twips, Twips)>,
}

impl MotionPlan {
    pub fn new(epoch: u64) -> Self {
        Self {
            epoch,
            ranges: Vec::new(),
        }
    }

    pub fn add(&mut self, range: Range<usize>, dx: Twips, dy: Twips) {
        if !range.is_empty() && (dx != Twips::ZERO || dy != Twips::ZERO) {
            self.ranges.push((range, dx, dy));
        }
    }

    pub fn capture(self, clear: Color, commands: CommandList) -> Result<Replay, CommandList> {
        if self.ranges.is_empty() {
            Err(commands)
        } else {
            Ok(Replay {
                clear,
                commands,
                plan: self,
            })
        }
    }
}

pub(crate) struct Replay {
    pub clear: Color,
    commands: CommandList,
    plan: MotionPlan,
}

impl Replay {
    pub fn sample(&self, alpha: f64) -> CommandList {
        // Always offset the original positions. Never accumulate rounding error.
        let mut commands = self.commands.clone();
        let offset =
            |delta: Twips| Twips::new((f64::from(delta.get()) * (1.0 - alpha)).round() as i32);
        for (range, dx, dy) in &self.plan.ranges {
            translate(
                &mut commands.commands[range.clone()],
                offset(*dx),
                offset(*dy),
            );
        }
        commands
    }
}

fn translate(commands: &mut [Command], dx: Twips, dy: Twips) {
    for command in commands {
        let matrix = match command {
            Command::RenderShape { transform, .. }
            | Command::RenderBitmap { transform, .. }
            | Command::RenderStage3D { transform, .. } => &mut transform.matrix,
            Command::DrawRect { matrix, .. }
            | Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. } => matrix,
            Command::Blend(list, _) => {
                translate(&mut list.commands, dx, dy);
                continue;
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                translate(&mut maskee_commands.commands, dx, dy);
                translate(&mut mask_commands.commands, dx, dy);
                continue;
            }
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => continue,
        };
        matrix.tx += dx;
        matrix.ty += dy;
    }
}
