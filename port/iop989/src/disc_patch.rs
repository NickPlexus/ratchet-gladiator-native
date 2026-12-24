//! Byte patches over the disc image, applied to every sector read (the EE-side HLE reads and this IOP's cdvdman),
//! so the game sees the same patched disc whichever path reads it. Used for host-side fixes of a modded disc and for
//! swapped models (SKIN-RA-1 hides the armour, MPSKIN-1 puts another one in its slot).
use std::sync::Mutex;

static PATCHES: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());
/// Watched ranges: (start, length, last read: None never, Some(patched)).
static WATCHES: Mutex<Vec<(u64, u64, Option<bool>)>> = Mutex::new(Vec::new());

/// Adds a patch: `bytes` at absolute byte offset `at` of the image (a patch already registered at `at` is replaced).
pub fn add(at: u64, bytes: &[u8]) {
    if let Ok(mut p) = PATCHES.lock() {
        p.retain(|(a, _)| *a != at);
        p.push((at, bytes.to_vec()));
    }
}

/// Removes the patch registered at `at` (later reads see the disc again). True: there was one.
pub fn remove(at: u64) -> bool {
    PATCHES.lock().is_ok_and(|mut p| {
        let n = p.len();
        p.retain(|(a, _)| *a != at);
        p.len() != n
    })
}

/// Watches `len` bytes at `at`: `last_read` then tells whether the last read that touched them was patched.
pub fn watch(at: u64, len: u64) {
    if let Ok(mut w) = WATCHES.lock() {
        if !w.iter().any(|x| x.0 == at && x.1 == len) {
            w.push((at, len, None));
        }
    }
}

/// For a watched range: None = not read since `watch`, Some(true) = last read with a patch over it, Some(false) = plain.
pub fn last_read(at: u64) -> Option<bool> {
    WATCHES.lock().ok()?.iter().find(|x| x.0 == at)?.2
}

/// Applies the patches that overlap a read of `buf.len()` bytes starting at sector `lba`.
pub fn apply(lba: u32, buf: &mut [u8]) {
    let start = u64::from(lba) * 2048;
    let end = start + buf.len() as u64;
    let Ok(p) = PATCHES.lock() else { return };
    if let Ok(mut w) = WATCHES.lock() {
        for (a, len, last) in w.iter_mut() {
            if *a < end && *a + *len > start {
                *last = Some(p.iter().any(|(pa, b)| *pa < *a + *len && *pa + b.len() as u64 > *a));
            }
        }
    }
    for (at, bytes) in p.iter() {
        // copy only the overlap
        let (a, b) = ((*at).max(start), (*at + bytes.len() as u64).min(end));
        if a >= b {
            continue;
        }
        buf[(a - start) as usize..(b - start) as usize].copy_from_slice(&bytes[(a - at) as usize..(b - at) as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_remove_and_watch() {
        let at = 7 * 2048 + 2040;
        add(at, &[1u8; 20]);
        watch(at, 20);
        assert_eq!(last_read(at), None);
        let mut buf = vec![0u8; 2048];
        apply(7, &mut buf);
        assert_eq!(&buf[2040..], &[1u8; 8]);
        assert_eq!(buf[2039], 0);
        apply(8, &mut buf);
        assert_eq!(&buf[..12], &[1u8; 12]);
        assert_eq!(last_read(at), Some(true));
        assert!(remove(at));
        let mut buf = vec![0u8; 2048];
        apply(8, &mut buf);
        assert_eq!(buf[0], 0);
        assert_eq!(last_read(at), Some(false));
        assert!(!remove(at));
    }
}
