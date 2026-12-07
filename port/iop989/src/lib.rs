//! IOP (MIPS R3000A, little-endian) interpreter and IRX loader. No GTE / FPU. Imports of the module are
//! intercepted at their stub addresses and answered by the host (`Host`), which is how the kernel libraries
//! (sysmem, thbase, libsd, ...) are provided.

use std::collections::HashMap;

pub mod disc_patch;
pub mod gauss;
pub mod kernel;
pub mod libsd;
pub mod reverb;
pub mod spu2_voice;

pub const RAM_SIZE: usize = 2 << 20;
/// A return address that ends a `call`.
pub const SENTINEL: u32 = 0xffff_0000;

#[derive(Clone, Debug)]
pub struct Import {
    pub lib: String,
    pub ord: u32,
}

pub struct Iop {
    pub ram: Vec<u8>,
    pub r: [u32; 32],
    pub hi: u32,
    pub lo: u32,
    pub pc: u32,
    pub npc: u32,
    pub icount: u64,
    pub stubs: HashMap<u32, Import>,
    /// Reads / writes outside RAM (hardware registers): each (address, direction) logged once.
    pub io_seen: std::collections::HashSet<(u32, bool)>,
    pub halted: Option<String>,
}

fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}

pub struct Module {
    pub base: u32,
    pub entry: u32,
    pub gp: u32,
    pub size: u32,
}

impl Default for Iop {
    fn default() -> Self {
        Self::new()
    }
}

impl Iop {
    pub fn new() -> Iop {
        Iop { ram: vec![0; RAM_SIZE], r: [0; 32], hi: 0, lo: 0, pc: 0, npc: 4, icount: 0, stubs: HashMap::new(), io_seen: Default::default(), halted: None }
    }

    #[inline]
    fn phys(a: u32) -> u32 {
        a & 0x1fff_ffff
    }
    pub fn rd8(&mut self, a: u32) -> u8 {
        let p = Self::phys(a) as usize;
        if p < RAM_SIZE { self.ram[p] } else { self.io(a, 1, false) as u8 }
    }
    pub fn rd16(&mut self, a: u32) -> u16 {
        let p = Self::phys(a) as usize;
        if p + 2 <= RAM_SIZE { u16le(&self.ram, p) } else { self.io(a, 2, false) as u16 }
    }
    pub fn rd32(&mut self, a: u32) -> u32 {
        let p = Self::phys(a) as usize;
        if p + 4 <= RAM_SIZE { u32le(&self.ram, p) } else { self.io(a, 4, false) }
    }
    pub fn wr8(&mut self, a: u32, v: u8) {
        let p = Self::phys(a) as usize;
        if p < RAM_SIZE { self.ram[p] = v } else { self.io(a, 1, true); }
    }
    pub fn wr16(&mut self, a: u32, v: u16) {
        let p = Self::phys(a) as usize;
        if p + 2 <= RAM_SIZE { self.ram[p..p + 2].copy_from_slice(&v.to_le_bytes()) } else { self.io(a, 2, true); }
    }
    pub fn wr32(&mut self, a: u32, v: u32) {
        let p = Self::phys(a) as usize;
        if p + 4 <= RAM_SIZE { self.ram[p..p + 4].copy_from_slice(&v.to_le_bytes()) } else { self.io(a, 4, true); }
    }
    fn io(&mut self, a: u32, size: u32, write: bool) -> u32 {
        if self.io_seen.insert((a, write)) && self.io_seen.len() < 64 {
            eprintln!("iop io {} {:#010x} size {} (pc {:#x})", if write { "write" } else { "read" }, a, size, self.pc);
        }
        0
    }
    pub fn cstr(&mut self, mut a: u32) -> String {
        let mut s = Vec::new();
        while s.len() < 256 {
            let c = self.rd8(a);
            if c == 0 {
                break;
            }
            s.push(c);
            a += 1;
        }
        String::from_utf8_lossy(&s).into_owned()
    }

    /// Loads an IRX (ELF32 LE MIPS) at `base`: segments copied, bss cleared, `.rel*` applied, import stubs found.
    pub fn load_irx(&mut self, elf: &[u8], base: u32) -> Result<Module, String> {
        if elf.get(0..4) != Some(b"\x7fELF") {
            return Err("not ELF".into());
        }
        let entry = u32le(elf, 0x18);
        let phoff = u32le(elf, 0x1c) as usize;
        let shoff = u32le(elf, 0x20) as usize;
        let (phes, phn) = (u16le(elf, 0x2a) as usize, u16le(elf, 0x2c) as usize);
        let (shes, shn) = (u16le(elf, 0x2e) as usize, u16le(elf, 0x30) as usize);
        let mut top = 0u32;
        let mut gp = 0u32;
        for i in 0..phn {
            let o = phoff + i * phes;
            let (ty, off, va, fsz, msz) = (u32le(elf, o), u32le(elf, o + 4) as usize, u32le(elf, o + 8), u32le(elf, o + 16) as usize, u32le(elf, o + 20) as usize);
            if ty == 0x7000_0080 {
                gp = u32le(elf, off + 8);
            } else if ty == 1 {
                let dst = (base + va) as usize;
                self.ram[dst..dst + fsz].copy_from_slice(&elf[off..off + fsz]);
                for b in &mut self.ram[dst + fsz..dst + msz] {
                    *b = 0;
                }
                top = top.max(va + msz as u32);
            }
        }
        // relocations (symbol 0 = relative to the module base)
        let mut hi16: Vec<u32> = Vec::new();
        for i in 0..shn {
            let o = shoff + i * shes;
            if u32le(elf, o + 4) != 9 {
                continue;
            }
            let (off, sz) = (u32le(elf, o + 16) as usize, u32le(elf, o + 20) as usize);
            for k in 0..sz / 8 {
                let (ro, ri) = (u32le(elf, off + k * 8), u32le(elf, off + k * 8 + 4));
                let loc = (base + ro) as usize;
                match ri & 0xff {
                    2 => {
                        let v = u32le(&self.ram, loc).wrapping_add(base);
                        self.ram[loc..loc + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    4 => {
                        let w = u32le(&self.ram, loc);
                        let t = ((w & 0x03ff_ffff) << 2).wrapping_add(base) >> 2;
                        let v = (w & 0xfc00_0000) | (t & 0x03ff_ffff);
                        self.ram[loc..loc + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    5 => hi16.push(loc as u32),
                    6 => {
                        // the pending HI16s take the carry of (their addend << 16) + this LO16 addend + base
                        let w = u32le(&self.ram, loc);
                        let lo_add = w as u16 as i16 as i32;
                        for &h in &hi16 {
                            let hw = u32le(&self.ram, h as usize);
                            let full = (((hw & 0xffff) << 16) as i32).wrapping_add(lo_add).wrapping_add(base as i32) as u32;
                            let hi = full.wrapping_add(0x8000) >> 16;
                            let v = (hw & 0xffff_0000) | hi;
                            self.ram[h as usize..h as usize + 4].copy_from_slice(&v.to_le_bytes());
                        }
                        hi16.clear();
                        let full = (lo_add as u32).wrapping_add(base);
                        let v = (w & 0xffff_0000) | (full & 0xffff);
                        self.ram[loc..loc + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    t => eprintln!("iop: unhandled reloc type {t}"),
                }
            }
        }
        // import tables: magic 0x41e00000, 0, version, name[8], then `jr ra; addiu zero, zero, N` stubs
        let mut a = base as usize;
        let end = (base + top) as usize;
        while a + 20 < end {
            if u32le(&self.ram, a) == 0x41e0_0000 && u32le(&self.ram, a + 4) == 0 {
                let name: String = self.ram[a + 12..a + 20].iter().take_while(|&&c| c != 0).map(|&c| c as char).collect();
                let mut j = a + 20;
                while j + 8 <= end && u32le(&self.ram, j) == 0x03e0_0008 && (u32le(&self.ram, j + 4) >> 16) == 0x2400 {
                    let ord = u32le(&self.ram, j + 4) & 0xffff;
                    self.stubs.insert(j as u32, Import { lib: name.clone(), ord });
                    j += 8;
                }
                a = j;
            } else {
                a += 4;
            }
        }
        Ok(Module { base, entry: base + entry, gp: if gp != 0 { base + gp } else { 0 }, size: top })
    }

    /// Link already loaded import stubs to a library registered by a guest IRX.
    fn link_exports(&mut self, table: u32) -> bool {
        let Some(table) = self.ram.get(table as usize..) else { return false };
        if table.len() < 24 || u32le(table, 0) != 0x41c0_0000 {
            return false;
        }
        let name = &table[12..20];
        let name = &name[..name.iter().position(|&b| b == 0).unwrap_or(name.len())];
        let exports: Vec<_> = table[20..].chunks_exact(4).take(256)
            .map(|w| u32le(w, 0)).take_while(|&target| target != 0).collect();
        let links: Vec<_> = self.stubs.iter().filter_map(|(&pc, imp)| {
            if imp.lib.as_bytes() != name {
                return None;
            }
            let target = *exports.get(imp.ord as usize)?;
            (target < RAM_SIZE as u32 && target & 3 == 0).then_some((pc, target))
        }).collect();
        for (pc, target) in links {
            self.wr32(pc, 0x0800_0000 | (target >> 2));
            self.wr32(pc + 4, 0);
            self.stubs.remove(&pc);
        }
        true
    }

    pub fn set_args(&mut self, a: [u32; 4]) {
        self.r[4..8].copy_from_slice(&a);
    }

    /// Runs until `pc == SENTINEL`, the host yields, or `budget` instructions passed.
    pub fn run<H: Host>(&mut self, host: &mut H, budget: u64) -> RunEnd {
        let start = self.icount;
        loop {
            if self.pc == SENTINEL {
                return RunEnd::Returned;
            }
            if self.halted.is_some() {
                return RunEnd::Halted;
            }
            if self.icount - start >= budget {
                return RunEnd::Budget;
            }
            if let Some(imp) = self.stubs.get(&self.pc).cloned() {
                match host.import(self, &imp) {
                    ImportRes::Ret(v) => {
                        self.r[2] = v;
                        self.pc = self.r[31];
                        self.npc = self.pc.wrapping_add(4);
                    }
                    ImportRes::Resume => {}
                    ImportRes::Yield => return RunEnd::Yield,
                }
                continue;
            }
            self.step();
        }
    }

    #[inline]
    pub fn step(&mut self) {
        let cur = self.pc;
        let w = self.rd32(cur);
        self.pc = self.npc;
        self.npc = self.npc.wrapping_add(4);
        self.icount += 1;
        let (op, rs, rt, rd, sa, fun) = (w >> 26, ((w >> 21) & 31) as usize, ((w >> 16) & 31) as usize, ((w >> 11) & 31) as usize, (w >> 6) & 31, w & 63);
        let imm = w as u16 as i16 as i32 as u32;
        let immu = w & 0xffff;
        let tgt = cur.wrapping_add(4).wrapping_add(imm << 2);
        macro_rules! br {
            ($c:expr) => {
                if $c {
                    self.npc = tgt;
                }
            };
        }
        let (a, b) = (self.r[rs], self.r[rt]);
        match op {
            0 => match fun {
                0 => self.r[rd] = b << sa,
                2 => self.r[rd] = b >> sa,
                3 => self.r[rd] = ((b as i32) >> sa) as u32,
                4 => self.r[rd] = b << (a & 31),
                6 => self.r[rd] = b >> (a & 31),
                7 => self.r[rd] = ((b as i32) >> (a & 31)) as u32,
                8 => self.npc = a,
                9 => {
                    let ra = cur.wrapping_add(8);
                    self.npc = a;
                    self.r[rd] = ra;
                }
                12 => self.halted = Some(format!("syscall at {cur:#x}")),
                13 => self.halted = Some(format!("break at {cur:#x}")),
                16 => self.r[rd] = self.hi,
                17 => self.hi = a,
                18 => self.r[rd] = self.lo,
                19 => self.lo = a,
                24 => {
                    let p = (a as i32 as i64) * (b as i32 as i64);
                    self.lo = p as u32;
                    self.hi = (p >> 32) as u32;
                }
                25 => {
                    let p = (a as u64) * (b as u64);
                    self.lo = p as u32;
                    self.hi = (p >> 32) as u32;
                }
                26 => {
                    if b != 0 {
                        self.lo = (a as i32).wrapping_div(b as i32) as u32;
                        self.hi = (a as i32).wrapping_rem(b as i32) as u32;
                    } else {
                        self.lo = if (a as i32) < 0 { 1 } else { u32::MAX };
                        self.hi = a;
                    }
                }
                27 => {
                    if b != 0 {
                        self.lo = a / b;
                        self.hi = a % b;
                    } else {
                        self.lo = u32::MAX;
                        self.hi = a;
                    }
                }
                32 | 33 => self.r[rd] = a.wrapping_add(b),
                34 | 35 => self.r[rd] = a.wrapping_sub(b),
                36 => self.r[rd] = a & b,
                37 => self.r[rd] = a | b,
                38 => self.r[rd] = a ^ b,
                39 => self.r[rd] = !(a | b),
                42 => self.r[rd] = ((a as i32) < (b as i32)) as u32,
                43 => self.r[rd] = (a < b) as u32,
                _ => self.halted = Some(format!("special {fun} at {cur:#x} ({w:#010x})")),
            },
            1 => {
                let link = cur.wrapping_add(8);
                match rt {
                    0 => br!((a as i32) < 0),
                    1 => br!((a as i32) >= 0),
                    16 => {
                        self.r[31] = link;
                        br!((a as i32) < 0)
                    }
                    17 => {
                        self.r[31] = link;
                        br!((a as i32) >= 0)
                    }
                    _ => self.halted = Some(format!("regimm {rt} at {cur:#x}")),
                }
            }
            2 => self.npc = (cur.wrapping_add(4) & 0xf000_0000) | ((w & 0x03ff_ffff) << 2),
            3 => {
                self.r[31] = cur.wrapping_add(8);
                self.npc = (cur.wrapping_add(4) & 0xf000_0000) | ((w & 0x03ff_ffff) << 2);
            }
            4 => br!(a == b),
            5 => br!(a != b),
            6 => br!((a as i32) <= 0),
            7 => br!((a as i32) > 0),
            8 | 9 => self.r[rt] = a.wrapping_add(imm),
            10 => self.r[rt] = ((a as i32) < (imm as i32)) as u32,
            11 => self.r[rt] = (a < imm) as u32,
            12 => self.r[rt] = a & immu,
            13 => self.r[rt] = a | immu,
            14 => self.r[rt] = a ^ immu,
            15 => self.r[rt] = immu << 16,
            16 => {
                // COP0: mfc0 reads 0, mtc0 / rfe ignored
                if rs == 0 {
                    self.r[rt] = 0;
                }
            }
            32 => {
                let v = self.rd8(a.wrapping_add(imm)) as i8 as i32 as u32;
                self.r[rt] = v
            }
            33 => {
                let v = self.rd16(a.wrapping_add(imm)) as i16 as i32 as u32;
                self.r[rt] = v
            }
            34 => {
                let ad = a.wrapping_add(imm);
                let m = self.rd32(ad & !3);
                let s = (ad & 3) * 8;
                self.r[rt] = (b & (0x00ff_ffff >> s)) | (m << (24 - s));
            }
            35 => {
                let v = self.rd32(a.wrapping_add(imm));
                self.r[rt] = v
            }
            36 => {
                let v = self.rd8(a.wrapping_add(imm)) as u32;
                self.r[rt] = v
            }
            37 => {
                let v = self.rd16(a.wrapping_add(imm)) as u32;
                self.r[rt] = v
            }
            38 => {
                let ad = a.wrapping_add(imm);
                let m = self.rd32(ad & !3);
                let s = (ad & 3) * 8;
                self.r[rt] = (b & (0xffff_ff00u32 << (24 - s))) | (m >> s);
            }
            40 => self.wr8(a.wrapping_add(imm), b as u8),
            41 => self.wr16(a.wrapping_add(imm), b as u16),
            42 => {
                let ad = a.wrapping_add(imm);
                let m = self.rd32(ad & !3);
                let s = (ad & 3) * 8;
                self.wr32(ad & !3, (m & (0xffff_ff00u32 << s)) | (b >> (24 - s)));
            }
            43 => self.wr32(a.wrapping_add(imm), b),
            46 => {
                let ad = a.wrapping_add(imm);
                let m = self.rd32(ad & !3);
                let s = (ad & 3) * 8;
                self.wr32(ad & !3, (m & (0x00ff_ffff >> (24 - s))) | (b << s));
            }
            _ => self.halted = Some(format!("opcode {op} at {cur:#x} ({w:#010x})")),
        }
        self.r[0] = 0;
    }

    /// Calls `func` with arguments `args` (a0..a3), returns when it returns (SENTINEL) or after `budget`.
    pub fn call<H: Host>(&mut self, host: &mut H, func: u32, args: [u32; 4], budget: u64) -> (RunEnd, u32) {
        self.r[31] = SENTINEL;
        self.set_args(args);
        self.pc = func;
        self.npc = func.wrapping_add(4);
        let e = self.run(host, budget);
        (e, self.r[2])
    }
}

#[derive(Debug, PartialEq)]
pub enum RunEnd {
    Returned,
    Halted,
    Budget,
    Yield,
}

pub enum ImportRes {
    /// Return `v0` to the caller (pc = ra).
    Ret(u32),
    /// The host replaced the whole CPU context (a thread switch).
    Resume,
    /// Nothing can run now.
    Yield,
}

pub trait Host {
    fn import(&mut self, cpu: &mut Iop, imp: &Import) -> ImportRes;
}
