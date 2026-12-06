//! A fast non-cryptographic hasher (the rustc "Fx" multiply-rotate hash) for the small integer keys of the hot lookups
//! (guest PCs, semaphore ids): the default SipHash cost ~3% of the game thread.

use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    h: u64,
}

const K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline(always)]
    fn add(&mut self, w: u64) {
        self.h = (self.h.rotate_left(5) ^ w).wrapping_mul(K);
    }
}

impl Hasher for FxHasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(b));
        }
    }
    #[inline(always)]
    fn write_u8(&mut self, v: u8) {
        self.add(v as u64)
    }
    #[inline(always)]
    fn write_u32(&mut self, v: u32) {
        self.add(v as u64)
    }
    #[inline(always)]
    fn write_u64(&mut self, v: u64) {
        self.add(v)
    }
    #[inline(always)]
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64)
    }
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.h
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuild>;
pub type FxHashSet<K> = std::collections::HashSet<K, FxBuild>;
