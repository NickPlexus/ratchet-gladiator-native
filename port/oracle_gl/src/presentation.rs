//! Presentation-only identification of the PAL L01 cutscene loader's vblank wait.
use crate::{cpu::Cpu, ver::Disc};

const LOADER_HASH: u64 = 0x991b_aa22_9914_a46e;

pub fn pal_vox_loader_wait(cpu: &Cpu) -> bool {
    let ram = &cpu.mem.ram;
    if !matches_wait(ram, crate::ver::disc(), cpu.pc, cpu.g(29) as u32) {
        return false;
    }
    // The full PAL L01 f_634a08 fingerprint from gen_gl/rec/l1_47, not a stale rec table.
    ram.get(0x634a08..0x634a90).is_some()
        && crate::rec::hash(&cpu.mem, 0x634a08, 0x634a90) == LOADER_HASH
}

/// The game thread polls in sceGsSyncV (0x138d70) for the vblank: its frame is drawn (Gladiator; false otherwise).
pub fn in_vsync_wait(cpu: &Cpu) -> bool {
    let (offset, ra) = match cpu.pc {
        0x127070..=0x127088 if cpu.pc & 3 == 0 => (0u32, 0x138d9cu64),
        0x127110..=0x127128 if cpu.pc & 3 == 0 => (0x10, 0x138dd8u64),
        _ => return false,
    };
    let sp = cpu.g(29) as u32;
    crate::ver::disc() == Disc::Gladiator
        && sp.checked_add(offset).filter(|&a| a < 0x0200_0000 - 8).is_some_and(|a| {
            cpu.mem.ram.get(a as usize..a as usize + 8).is_some_and(|b| u64::from_le_bytes(b.try_into().unwrap()) == ra)
        })
}

fn matches_wait(ram: &[u8], disc: Disc, pc: u32, sp: u32) -> bool {
    if disc != Disc::Gladiator || ram.get(0x21de98) != Some(&1) || sp & 15 != 0 {
        return false;
    }
    let Some(loader) = ram.get(crate::rec::LOADER as usize..crate::rec::LOADER as usize + 2) else {
        return false;
    };
    if (1..=6).contains(&u16::from_le_bytes(loader.try_into().unwrap())) {
        return false;
    }
    // Generated boot_01/boot_02: 127030 reserves 0x10, 1270c0 reserves 0x20;
    // sceGsSyncV (138d70) reserves 0x20, loader (634a08) reserves 0x10.
    // Poll PCs include post-load 127074 (rec::hw) and timer ticks within either loop.
    let (offsets, caller) = match pc {
        0x127070..=0x127088 if pc & 3 == 0 => ([0, 0x20, 0x38], 0x138d9cu64),
        0x127110..=0x127128 if pc & 3 == 0 => ([0x10, 0x30, 0x48], 0x138dd8u64),
        _ => return false,
    };
    offsets.into_iter().zip([caller, 0x634a70, 0x634f54]).all(|(offset, ra)| {
        // Only physical EE RAM stack addresses; no wrapping or device/alias reads.
        let Some(address) = sp.checked_add(offset) else { return false };
        let Some(end) = address.checked_add(8).filter(|&end| end <= 0x0200_0000) else { return false };
        ram.get(address as usize..end as usize)
            .is_some_and(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()) == ra)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pal_vox_wait_stack_and_near_misses() {
        let mut ram = vec![0; 0x21de99];
        ram[0x21de98] = 1;
        let sp = 0x1000u32;
        for (pcs, offsets, caller) in [
            ([0x127070, 0x127074, 0x127088], [0, 0x20, 0x38], 0x138d9cu64),
            ([0x127110, 0x127120, 0x127128], [0x10, 0x30, 0x48], 0x138dd8u64),
        ] {
            for (offset, ra) in offsets.into_iter().zip([caller, 0x634a70, 0x634f54]) {
                let a = sp as usize + offset;
                ram[a..a + 8].copy_from_slice(&ra.to_le_bytes());
            }
            for pc in pcs {
                assert!(matches_wait(&ram, Disc::Gladiator, pc, sp));
                for offset in offsets {
                    let a = sp as usize + offset;
                    ram[a] ^= 1;
                    assert!(!matches_wait(&ram, Disc::Gladiator, pc, sp));
                    ram[a] ^= 1;
                    ram[a + 4] = 1;
                    assert!(!matches_wait(&ram, Disc::Gladiator, pc, sp));
                    ram[a + 4] = 0;
                }
                for disc in [Disc::Pal, Disc::Usa] {
                    assert!(!matches_wait(&ram, disc, pc, sp));
                }
                for level in [0, 2, 19] {
                    ram[0x21de98] = level;
                    assert!(!matches_wait(&ram, Disc::Gladiator, pc, sp));
                }
                ram[0x21de98] = 1;
                for loader in 1..=6 {
                    ram[crate::rec::LOADER as usize] = loader;
                    assert!(!matches_wait(&ram, Disc::Gladiator, pc, sp));
                }
                ram[crate::rec::LOADER as usize] = 0;
                for bad_sp in [sp + 1, 0x1fffff0, 0x80001000, 0xfffffff0] {
                    assert!(!matches_wait(&ram, Disc::Gladiator, pc, bad_sp));
                }
                assert!(!matches_wait(&ram[..0x1000], Disc::Gladiator, pc, sp));
            }
        }
        for pc in [0x12706c, 0x127071, 0x12708c, 0x12710c, 0x12712c, 0x634a70, 0x138d9c] {
            assert!(!matches_wait(&ram, Disc::Gladiator, pc, sp));
        }
    }
}
