//! GS -> memory downloads (the game grabs the frame buffer): the data is produced by the GS / GPU threads some fields after
//! the DMA is kicked, and the old code copied whatever had arrived at each vblank, so the field where it landed (and
//! with it the game's code path) depended on thread timing. Here a download requested in field F is applied exactly at the
//! vblank of field F + `LATENCY` (the EE waits there until the GPU thread has handled that field): the same on every run.
//! The host installs `HOOK(wait_for, upto, ram)`: wait until the GPU side has finished field `wait_for` (0 = no wait), then
//! move the queued downloads of fields <= `upto` into `ram`, in order.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Fields between a download request and the moment its data is in EE RAM.
const LATENCY: u64 = 3;

static FIELD: AtomicU64 = AtomicU64::new(0);
static PENDING: Mutex<VecDeque<u64>> = Mutex::new(VecDeque::new());

pub static HOOK: OnceLock<Box<dyn Fn(u64, u64, &mut [u8]) + Send + Sync>> = OnceLock::new();

pub fn enabled() -> bool {
    HOOK.get().is_some()
}

/// A download job was queued; it travels in the field that ends at the next vblank.
pub fn request() {
    PENDING.lock().unwrap().push_back(FIELD.load(Ordering::Relaxed) + 1);
}

/// Vblank: applies the downloads whose time has come.
pub fn vblank(ram: &mut [u8]) {
    let now = FIELD.fetch_add(1, Ordering::Relaxed) + 1;
    let Some(hook) = HOOK.get() else { return };
    let mut wait_for = 0;
    {
        let mut p = PENDING.lock().unwrap();
        while p.front().is_some_and(|&f| f + LATENCY <= now) {
            wait_for = p.pop_front().unwrap();
        }
    }
    hook(wait_for, now.saturating_sub(LATENCY), ram);
}
