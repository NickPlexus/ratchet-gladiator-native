//! Gladiator PAL + Russian translation (language 6): the Cyrillic font block lives outside the language table.
//!
//! The translated disc appends its font block (`RUFN`: 3 glyph tables + 3 font containers, 0x35640 bytes) to the
//! Russian text table, and the font hook cave (0x1961A0, Tools/lab/font/cyr_font.py) passes pointers into that tail to
//! FontLoad, which keeps them. The Russian table is 481920 bytes, far larger than any stock language (276 KB at most),
//! so in a level it overlaps the level heap: loading a save from inside a level decompresses it over level assets
//! (garbled Catacrom textures and models, then a crash).
//!
//! The fix, host side, disc unchanged:
//! - the compressed size in the Russian entry's WAD header is cut (`iop989::disc_patch`, every disc read path) at the
//!   first packet boundary past the text, so the game decompresses only the text (0x40440 bytes and a few more);
//! - the font block is read from the disc once and kept at `BLOCK` in the EE kernel area (0x2000..0x100000, which
//!   holds the BIOS kernel on a console and stays unused here), and the cave reads it there instead of `table + 0x40440`.
use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

/// Where the font block goes (64-aligned: the containers inside are 64-aligned relative to the block start).
const BLOCK: u32 = 0x2_0000;
/// The cave's `s0 = table + 0x40440` (lui at,4; addiu at,at,0x440; addu s0,s0,at) ...
const SITE: u32 = 0x19_620c;
const ORIG: [u32; 3] = [0x3c01_0004, 0x2421_0440, 0x0201_8021];
/// ... becomes `s0 = BLOCK` (lui s0,2; nop; nop).
const NEW: [u32; 3] = [0x3c10_0000 | (BLOCK >> 16), 0, 0];
const MAGIC: &[u8; 4] = b"RUFN";
/// Offset of the font block inside the Russian table (the text, padded to 64, comes before it).
const TABLE_OFF: usize = 0x4_0440;

struct State {
    prepared: bool,
    /// The font block (None: no Russian table on this disc, e.g. the stock EU disc).
    block: Option<Vec<u8>>,
    logged: bool,
}

static STATE: Mutex<State> = Mutex::new(State { prepared: false, block: None, logged: false });

fn word(ram: &[u8], a: u32) -> u32 {
    u32::from_le_bytes(ram[a as usize..a as usize + 4].try_into().unwrap())
}

/// The Russian entry: misc WAD (sector from the global header at sector 1001) -> BootWad (misc header +0x40:
/// relative sector, sector count) -> entry 16 (+0x80: offset, size). Returns (byte offset of the packed entry, packed).
fn read_entry(iso: &mut std::fs::File) -> Option<(u64, Vec<u8>)> {
    const SECTOR: u64 = 2048;
    let mut rd = |at: u64, n: usize| -> Option<Vec<u8>> {
        let mut b = vec![0; n];
        iso.seek(SeekFrom::Start(at)).ok()?;
        iso.read_exact(&mut b).ok()?;
        Some(b)
    };
    let w = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let hdr = rd(1001 * SECTOR + 0x648, 8)?;
    if w(&hdr, 0) != 0x50 {
        return None;
    }
    let misc = u64::from(w(&hdr, 4)) * SECTOR;
    let mh = rd(misc + 0x40, 8)?;
    let (boot_sec, boot_cnt) = (u64::from(w(&mh, 0)), w(&mh, 4) as u64);
    if !(1..=4096).contains(&boot_cnt) {
        return None;
    }
    let boot = misc + boot_sec * SECTOR;
    let bh = rd(boot, 0x88)?;
    let (off, size) = (u64::from(w(&bh, 0x80)), w(&bh, 0x84) as usize);
    if off < 0x88 || size < 16 || size > 4 << 20 || off + size as u64 > boot_cnt * SECTOR {
        return None;
    }
    let packed = rd(boot + off, size)?;
    crate::wad::is_wad(&packed).then_some((boot + off, packed))
}

/// Once (Gladiator, translated disc): reads the font block and registers the cut WAD size. Cheap afterwards.
pub fn prepare(iso: &mut std::fs::File) {
    let Ok(mut st) = STATE.lock() else { return };
    if st.prepared {
        return;
    }
    st.prepared = true;
    if crate::ver::disc() != crate::ver::Disc::Gladiator || std::env::var("DL_RU_FONT_FIX").is_ok_and(|v| v == "0") {
        return;
    }
    let Some((at, packed)) = read_entry(iso) else { return };
    let Ok(table) = crate::wad::decompress(&packed) else { return };
    let Some(block) = table.get(TABLE_OFF..).filter(|b| b.starts_with(MAGIC)) else { return };
    let Some(cut) = crate::wad::cut_after(&packed, TABLE_OFF) else { return };
    // the cut stream must still give the text unchanged
    let mut short = packed[..cut].to_vec();
    short[3..7].copy_from_slice(&(cut as u32).to_le_bytes());
    match crate::wad::decompress(&short) {
        Ok(t) if t.len() >= TABLE_OFF && t[..TABLE_OFF] == table[..TABLE_OFF] => {}
        _ => return,
    }
    iop989::disc_patch::add(at + 3, &(cut as u32).to_le_bytes());
    eprintln!("ru_font: Russian table {} -> {} bytes decompressed (packed {} -> {cut}), font block {} bytes at {BLOCK:#x}",
        table.len(), crate::wad::decompress(&short).map(|t| t.len()).unwrap_or(0), packed.len(), block.len());
    st.block = Some(block.to_vec());
}

/// The font containers of the block in RAM (64-aligned, 16-entry alpha ramp at +0x110) while the game's language is Russian.
pub fn containers(ram: &[u8]) -> Vec<u32> {
    const LANG: usize = 0x17_1e75;
    const LEN: u32 = 0x3_5640;
    const RAMP: [u32; 4] = [0x0080_8080, 0x0880_8080, 0x1180_8080, 0x1980_8080];
    if ram.len() < 0x20_0000 || ram[LANG] != 6 || !ram[BLOCK as usize..].starts_with(MAGIC) {
        return Vec::new();
    }
    (BLOCK..BLOCK + LEN).step_by(64).filter(|&a| (0..4).all(|j| word(ram, a + 0x110 + 4 * j) == RAMP[j as usize])).collect()
}

/// Once per field: patch the font hook cave and keep the block in place (after `prepare`).
pub fn field(ram: &mut [u8], iso: Option<&mut std::fs::File>) {
    if crate::ver::disc() != crate::ver::Disc::Gladiator || ram.len() < 0x20_0000 {
        return;
    }
    let cur = [word(ram, SITE), word(ram, SITE + 4), word(ram, SITE + 8)];
    let patched = cur == NEW;
    if cur != ORIG && !patched {
        return;
    }
    if let Some(f) = iso {
        prepare(f);
    }
    let Ok(mut st) = STATE.lock() else { return };
    let Some(block) = st.block.as_ref() else { return };
    let (b, n) = (BLOCK as usize, block.len());
    if ram[b..b + n] != block[..] {
        ram[b..b + n].copy_from_slice(block);
    }
    if !patched {
        for (k, v) in NEW.iter().enumerate() {
            let a = SITE as usize + 4 * k;
            ram[a..a + 4].copy_from_slice(&v.to_le_bytes());
        }
        if !st.logged {
            st.logged = true;
            eprintln!("ru_font: font hook redirected to {BLOCK:#x}");
        }
    }
}
