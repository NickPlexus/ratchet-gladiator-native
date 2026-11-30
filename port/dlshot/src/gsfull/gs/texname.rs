//! Deadlocked: rac-rs's texture-pack name hook (RAC_TEXNAMES) is not carried over.
use super::{Gs, Vtx};

pub(super) fn bump() {}

impl Gs {
    pub(super) fn note_texture(&mut self, _ty: u32, _vs: &[Vtx; 3]) {}
}
