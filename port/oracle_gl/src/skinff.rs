//! Deadlocked: stub of rac-rs's native one-joint skinning fast path (that one is generated from R&C1 code words).
//! The compiled code always runs the loop itself.
use crate::cpu::Cpu;

#[derive(Default)]
pub struct SkinFf {
    pub mode: u8,
    pub resume_at: u64,
    pub calls: u64,
    pub passes: u64,
    pub bad: u64,
    pub diff_runs: u64,
    pub diff_bad: u64,
}

impl Cpu {
    pub fn skin_ff(&mut self, _pc: u32) -> bool {
        false
    }
}
