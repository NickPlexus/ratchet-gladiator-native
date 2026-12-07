//! Byte patches over the disc image, applied to every sector read (the EE-side HLE reads and this IOP's cdvdman),
//! so the game sees the same patched disc whichever path reads it. Used for host-side fixes of a modded disc.
use std::sync::Mutex;

static PATCHES: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());

/// Adds a patch: `bytes` at absolute byte offset `at` of the image (a patch already registered at `at` is replaced).
pub fn add(at: u64, bytes: &[u8]) {
    if let Ok(mut p) = PATCHES.lock() {
        p.retain(|(a, _)| *a != at);
        p.push((at, bytes.to_vec()));
    }
}

/// Applies the patches that overlap a read of `buf.len()` bytes starting at sector `lba`.
pub fn apply(lba: u32, buf: &mut [u8]) {
    let Ok(p) = PATCHES.lock() else { return };
    if p.is_empty() {
        return;
    }
    let start = u64::from(lba) * 2048;
    let end = start + buf.len() as u64;
    for (at, bytes) in p.iter() {
        let (a, b) = (*at, *at + bytes.len() as u64);
        if b <= start || a >= end {
            continue;
        }
        for (k, &v) in bytes.iter().enumerate() {
            let x = a + k as u64;
            if x >= start && x < end {
                buf[(x - start) as usize] = v;
            }
        }
    }
}
