//! PCSX2 replacement names for indexed GS textures.
//!
//! The name encodes XXH3 of the texture and its draw-time CLUT. PCSX2 hashes
//! full GS blocks when possible and hashes expanded index rows for subregions.

use super::gs_mem::{a4, a8, luts, rd_px};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};
use xxhash_rust::xxh3::{xxh3_64, Xxh3};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Extent {
    width: u32,
    height: u32,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Name {
    texture: u64,
    palette: u64,
    bits: u32,
    region: Extent,
}

impl Name {
    fn parse(file: &Path) -> Option<Self> {
        if !file.extension()?.to_str()?.eq_ignore_ascii_case("png") {
            return None;
        }
        let stem = file.file_stem()?.to_str()?;
        let mut parts = stem.split('-');
        let texture = u64::from_str_radix(parts.next()?, 16).ok()?;
        let palette = u64::from_str_radix(parts.next()?, 16).ok()?;
        let third = parts.next()?;
        let (bits, region) = if let Some(region) = third.strip_prefix('r') {
            (parts.next()?, parse_region(region)?)
        } else {
            (
                third,
                Extent {
                    width: 0,
                    height: 0,
                },
            )
        };
        if bits.len() != 8 || parts.next().is_some() {
            return None;
        }
        // Older dumps set TCC in bit 14. It is not part of the texture identity.
        let bits = u32::from_str_radix(bits, 16).ok()? & !(1 << 14);
        (bits < 1 << 14 && matches!(bits & 63, 0x13 | 0x14 | 0x1b)).then_some(Self {
            texture,
            palette,
            bits,
            region,
        })
    }
}

fn parse_region(region: &str) -> Option<Extent> {
    let (width, height) = if let Some((w, h)) = region.split_once('x') {
        (w.parse::<i32>().ok()?, h.parse::<i32>().ok()?)
    } else {
        let old = u64::from_str_radix(region, 16).ok()?;
        let edge = |shift| i32::from((old >> shift) as i16);
        (edge(16) - edge(0), edge(48) - edge(32))
    };
    (0..=1024).contains(&width).then_some(())?;
    (0..=1024).contains(&height).then_some(())?;
    Some(Extent {
        width: width as u32,
        height: height as u32,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct Replacement {
    pub path: &'static Path,
    /// X, Y, width, height within the original texture.
    pub rect: [u32; 4],
}

pub(super) struct Pack {
    paths: HashMap<Name, PathBuf>,
    // Filter by format, then palette, before touching the texture's VRAM.
    formats: [u8; 1 << 14],
    palettes: HashMap<(u32, u64), Vec<Extent>>,
}

pub(super) fn pack() -> Option<&'static Pack> {
    static PACK: OnceLock<Option<Pack>> = OnceLock::new();
    PACK.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("DL_PCSX2_HD_DIR").filter(|value| value != "0")?);
        match Pack::open(&dir) {
            Ok(pack) => {
                eprintln!(
                    "PCSX2 HD textures: indexed {} replacements in {}",
                    pack.paths.len(),
                    dir.display()
                );
                Some(pack)
            }
            Err(err) => {
                eprintln!("PCSX2 HD textures: {}: {err}", dir.display());
                None
            }
        }
    })
    .as_ref()
}

impl Pack {
    fn open(dir: &Path) -> std::io::Result<Self> {
        let mut pack = Self {
            paths: HashMap::new(),
            formats: [0; 1 << 14],
            palettes: HashMap::new(),
        };
        let mut paths = Vec::new();
        let mut dirs = vec![dir.to_path_buf()];
        while let Some(dir) = dirs.pop() {
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let kind = entry.file_type()?;
                if kind.is_dir() {
                    dirs.push(entry.path());
                } else if kind.is_file() {
                    let path = entry.path();
                    if let Some(name) = Name::parse(&path) {
                        paths.push((path, name));
                    }
                }
            }
        }
        paths.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (path, name) in paths {
            if let std::collections::hash_map::Entry::Vacant(entry) = pack.paths.entry(name) {
                entry.insert(path);
                let region = name.region.width != 0 || name.region.height != 0;
                pack.formats[name.bits as usize] |= if region { 2 } else { 1 };
                let extents = pack.palettes.entry((name.bits, name.palette)).or_default();
                if !extents.contains(&name.region) {
                    extents.push(name.region);
                }
            }
        }
        Ok(pack)
    }

    pub(super) fn has_format(&self, tex0: u64) -> bool {
        self.formats[((tex0 >> 20) & 0x3fff) as usize] != 0
    }

    pub(super) fn region_clamp(&self, tex0: u64, clamp: u64) -> u64 {
        if self.formats[((tex0 >> 20) & 0x3fff) as usize] & 2 == 0 {
            return 0;
        }
        // Bits 0..43 hold CLAMP; ordinary repeat/clamp needs no region key.
        let clamp = clamp & ((1 << 44) - 1);
        if clamp & 0xa == 0 {
            0
        } else {
            clamp
        }
    }

    pub(super) fn find(
        &'static self,
        vram: &[u8],
        clut: &[[u8; 4]],
        tex0: u64,
        clamp: u64,
    ) -> Option<Replacement> {
        let bits = ((tex0 >> 20) & 0x3fff) as u32;
        let psm = bits & 63;
        let (tw, th) = (
            1 << ((bits >> 6) & 15).min(10),
            1 << ((bits >> 10) & 15).min(10),
        );
        let (start, count) = if psm == 0x14 {
            let csa = ((tex0 >> 56) & 31) as usize;
            let csa = if tex0 & (2 << 51) == 0 { csa & 15 } else { csa };
            (csa * 16, 16)
        } else {
            (0, 256)
        };
        let palette = xxh3_64(clut[start..start + count].as_flattened());
        let extents = self.palettes.get(&(bits, palette))?;
        let rect = clamp_rect(tw, th, clamp);
        let full = (
            Extent {
                width: 0,
                height: 0,
            },
            [0, 0, tw, th],
        );
        let rect = (rect.0 != full.0).then_some(rect);
        for (region, rect) in rect.into_iter().chain([full]) {
            if !extents.contains(&region) {
                continue;
            }
            let texture = tex_hash(vram, tex0, rect, region.width != 0);
            if let Some(path) = self.paths.get(&Name {
                texture,
                palette,
                bits,
                region,
            }) {
                return Some(Replacement { path, rect });
            }
        }
        None
    }
}

pub(super) fn storage_extent(tw: u32, th: u32, clamp: u64) -> (u32, u32) {
    let (_, [x, y, w, h]) = clamp_rect(tw, th, clamp);
    (tw.max(x + w).next_power_of_two(), th.max(y + h).next_power_of_two())
}

fn clamp_rect(tw: u32, th: u32, clamp: u64) -> (Extent, [u32; 4]) {
    fn axis(size: u32, mode: u64, lo: u32, hi: u32) -> (u32, u32, u32) {
        if mode == 2 && hi >= lo && (hi - lo + 1 < size || hi >= size) {
            return (lo, hi - lo + 1, hi - lo + 1);
        }
        let repeat = (lo | hi) - hi + 1;
        if mode == 3 && lo != 0 && (repeat < size || (hi != 0 && repeat == size)) {
            return (hi, repeat, repeat);
        }
        (0, size, 0)
    }
    let (x, w, width) = axis(
        tw,
        clamp & 3,
        ((clamp >> 4) & 1023) as u32,
        ((clamp >> 14) & 1023) as u32,
    );
    let (y, h, height) = axis(
        th,
        (clamp >> 2) & 3,
        ((clamp >> 24) & 1023) as u32,
        ((clamp >> 34) & 1023) as u32,
    );
    (Extent { width, height }, [x, y, w, h])
}

fn tex_hash(vram: &[u8], tex0: u64, [x, y, w, h]: [u32; 4], region_x: bool) -> u64 {
    let psm = ((tex0 >> 20) & 63) as u32;
    let bp = (tex0 & 0x3fff) as u32;
    let bw = ((tex0 >> 14) & 63) as u32;
    let tables = luts();
    let (block_w, block_h) = if psm == 0x14 { (32, 16) } else { (16, 16) };
    let mut hash = Xxh3::new();
    if psm != 0x1b && w >= block_w && h >= block_h && !region_x && y == 0 {
        for by in (y..y + h).step_by(block_h as usize) {
            for bx in (x..x + w).step_by(block_w as usize) {
                let address = if psm == 0x14 {
                    a4(tables, bp, bw, bx, by) / 2
                } else {
                    a8(tables, bp, bw, bx, by)
                };
                let block = address & !255;
                hash.update(&vram[block..block + 256]);
            }
        }
    } else {
        let mut row = vec![0; w as usize];
        for py in y..y + h {
            for (i, pixel) in row.iter_mut().enumerate() {
                *pixel =
                    unsafe { rd_px(vram.as_ptr(), tables, psm, bp, bw, x + i as u32, py) } as u8;
            }
            hash.update(&row);
        }
    }
    hash.digest()
}

/// DL_TEX_DUMP=dir: writes every texture the game samples (first level, RGBA) to `dir` as `<name>_<w>x<h>.rgba`.
/// Indexed textures get the PCSX2 replacement name (texture hash, palette hash, format bits), others a hash of the pixels.
pub(super) fn dump(vram: &[u8], clut: &[[u8; 4]], tex0: u64, level: &(u32, u32, Vec<u8>)) {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    static SEEN: OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("DL_TEX_DUMP").filter(|v| v != "0")?);
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir)
    }) else {
        return;
    };
    let bits = ((tex0 >> 20) & 0x3fff) as u32;
    let psm = bits & 63;
    let (tw, th) = (1 << ((bits >> 6) & 15).min(10), 1 << ((bits >> 10) & 15).min(10));
    let name = if matches!(psm, 0x13 | 0x14 | 0x1b) {
        let (start, count) = if psm == 0x14 {
            let csa = ((tex0 >> 56) & 31) as usize;
            let csa = if tex0 & (2 << 51) == 0 { csa & 15 } else { csa };
            (csa * 16, 16)
        } else {
            (0, 256)
        };
        let palette = xxh3_64(clut[start..start + count].as_flattened());
        format!("{:016x}-{:016x}-{:08x}", tex_hash(vram, tex0, [0, 0, tw, th], false), palette, bits & !(1 << 14))
    } else {
        format!("raw-{:016x}-{:02x}", xxh3_64(&level.2), psm)
    };
    let name = format!("{name}_{}x{}", level.0, level.1);
    if !SEEN.get_or_init(Default::default).lock().unwrap().insert(name.clone()) {
        return;
    }
    let _ = std::fs::write(dir.join(format!("{name}.rgba")), &level.2);
}

pub(super) fn dump_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DL_TEX_DUMP_SW").is_some_and(|v| v != "0") && std::env::var_os("DL_TEX_DUMP").is_some())
}

/// Software-renderer variant: named by the pixel content.
pub(super) fn dump_content(level: &(u32, u32, Vec<u8>)) {
    static SEEN: OnceLock<std::sync::Mutex<std::collections::HashSet<u64>>> = OnceLock::new();
    let Some(dir) = std::env::var_os("DL_TEX_DUMP").map(PathBuf::from) else { return };
    let hash = xxh3_64(&level.2);
    if !SEEN.get_or_init(Default::default).lock().unwrap().insert(hash) {
        return;
    }
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("tex-{hash:016x}_{}x{}.rgba", level.0, level.1)), &level.2);
}

/// DL_HD_KEYS=<dir>: reads `<id>.idx` files (u32 w, h, psm; w*h index bytes; 256 RGBA palette entries) and writes
/// `keys.tsv` with the PCSX2 replacement name each texture would have in the game, so extracted assets can be
/// upscaled straight into a pack without capturing them in a level first.
pub(super) fn hd_keys(dir: &std::path::Path) -> std::io::Result<()> {
    use super::gs_mem::{wr_px, VRAM_SIZE};
    let tables = luts();
    let mut vram = vec![0u8; VRAM_SIZE];
    let mut out = String::new();
    let mut files: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "idx")).collect();
    files.sort();
    for path in files {
        let d = std::fs::read(&path)?;
        let u = |i: usize| u32::from_le_bytes(d[i * 4..i * 4 + 4].try_into().unwrap());
        let (w, h, psm) = (u(0), u(1), u(2));
        let n = (w * h) as usize;
        if !w.is_power_of_two() || !h.is_power_of_two() || d.len() < 12 + n + 1024 || w > 1024 || h > 1024 {
            continue;
        }
        let bw = (w / 64).max(1);
        for y in 0..h {
            for x in 0..w {
                unsafe { wr_px(vram.as_mut_ptr(), tables, psm, 0, bw, x, y, d[12 + (y * w + x) as usize] as u32) };
            }
        }
        let tex0 = (bw as u64) << 14 | (psm as u64) << 20 | (w.ilog2() as u64) << 26 | (h.ilog2() as u64) << 30;
        let hash = tex_hash(&vram, tex0, [0, 0, w, h], false);
        let count = if psm == 0x14 { 16 } else { 256 };
        let pal: Vec<[u8; 4]> = (0..count).map(|i| d[12 + n + i * 4..12 + n + i * 4 + 4].try_into().unwrap()).collect();
        let palette = xxh3_64(pal.as_flattened());
        let bits = ((tex0 >> 20) & 0x3fff) as u32;
        out += &format!("{}\t{hash:016x}-{palette:016x}-{bits:08x}\n", path.file_stem().unwrap().to_string_lossy());
    }
    std::fs::write(dir.join("keys.tsv"), out)
}
