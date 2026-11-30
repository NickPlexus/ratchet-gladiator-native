//! The SPU2 as libsd (the IOP sound library) presents it, plus a 48 kHz mixer. The registers / addresses are the libsd
//! macros of the PS2 SDK (SD_VP_*, SD_P_*, SD_S_*, SD_A_*): voice params 0x000..0x700 | voice << 1 | core, core params
//! 0x800.. | core, switches 0x1300..0x1b00 | core (24 bit voice masks), addresses 0x1d00.. / 0x2000.. .
//! Unknown entries are counted in `unknown` and logged once. No game data inside.

use crate::gauss::GAUSS;
use crate::spu2_voice::{volume_of, Spu2Voice, Step};
use std::collections::{HashMap, VecDeque};

pub const SPU_RAM: usize = 2 << 20;
pub const VOICES: usize = 48;
pub const SAMPLES_PER_TICK: usize = 200;

pub struct Libsd {
    pub ram: Vec<u8>,
    pub voices: Vec<Spu2Voice>,
    /// Voice masks per core: [L, R, EL, ER] (VMIXL / VMIXR / VMIXEL / VMIXER).
    pub vmix: [[u32; 4]; 2],
    /// Core master volume (MVOLL / MVOLR) per core, register values.
    pub mvol: [[i16; 2]; 2],
    pub evol: [[i16; 2]; 2],
    pub avol: [[i16; 2]; 2],
    pub mmix: [u16; 2],
    /// Transfer start address per core (SD_A_TSA), byte address.
    pub tsa: [u32; 2],
    /// Effect unit per core (sceSdSetEffectAttr mode, SD_CORE_EFFECT_ENABLE).
    pub fx: [crate::reverb::Reverb; 2],
    pub out: VecDeque<(i16, i16)>,
    pub log: bool,
    pub unknown: HashMap<String, u64>,
    pub kon_count: u64,
    pub trans_bytes: u64,
    /// Every call as text (for tests), when set.
    pub trace: Option<Vec<String>>,
}

impl Default for Libsd {
    fn default() -> Self {
        Self::new()
    }
}

impl Libsd {
    pub fn new() -> Libsd {
        Libsd {
            ram: vec![0; SPU_RAM],
            voices: (0..VOICES).map(|_| Spu2Voice::default()).collect(),
            vmix: [[0; 4]; 2],
            mvol: [[0; 2]; 2],
            evol: [[0; 2]; 2],
            avol: [[0; 2]; 2],
            mmix: [0; 2],
            tsa: [0; 2],
            fx: [crate::reverb::Reverb::default(), crate::reverb::Reverb::default()],
            out: VecDeque::new(),
            log: false,
            unknown: HashMap::new(),
            kon_count: 0,
            trans_bytes: 0,
            trace: None,
        }
    }

    fn note(&mut self, what: String) {
        if self.log {
            eprintln!("  [spu] {what}");
        }
        if let Some(t) = self.trace.as_mut() {
            t.push(what);
        }
    }

    fn unk(&mut self, what: String) {
        let n = self.unknown.entry(what.clone()).or_insert(0);
        *n += 1;
        if *n == 1 && self.log {
            eprintln!("  [spu] unhandled {what}");
        }
    }

    fn vidx(core: u32, voice: u32) -> usize {
        (core * 24 + voice) as usize % VOICES
    }

    /// sceSdSetParam(reg, value)
    pub fn set_param(&mut self, reg: u32, v: u32) {
        let core = reg & 1;
        if reg < 0x800 {
            let voice = (reg >> 1) & 31;
            let vi = Self::vidx(core, voice);
            match reg & 0xff00 {
                0x000 => self.voices[vi].vol_l = v as u16,
                0x100 => self.voices[vi].vol_r = v as u16,
                0x200 => self.voices[vi].pitch = v as u16,
                0x300 => self.voices[vi].adsr1 = v as u16,
                0x400 => self.voices[vi].adsr2 = v as u16,
                _ => self.unk(format!("SetParam voice reg {reg:#x}")),
            }
            return;
        }
        let c = core as usize;
        match reg & 0xff00 {
            0x800 => self.mmix[c] = v as u16,
            0x900 => self.mvol[c][0] = v as i16,
            0xa00 => self.mvol[c][1] = v as i16,
            0xb00 => self.evol[c][0] = v as i16,
            0xc00 => self.evol[c][1] = v as i16,
            0xd00 => self.avol[c][0] = v as i16,
            0xe00 => self.avol[c][1] = v as i16,
            _ => self.unk(format!("SetParam core reg {reg:#x}")),
        }
    }

    pub fn get_param(&mut self, reg: u32) -> u32 {
        let core = reg & 1;
        if reg < 0x800 {
            let vi = Self::vidx(core, (reg >> 1) & 31);
            let vv = &self.voices[vi];
            return match reg & 0xff00 {
                0x000 => vv.vol_l as u32,
                0x100 => vv.vol_r as u32,
                0x200 => vv.pitch as u32,
                0x300 => vv.adsr1 as u32,
                0x400 => vv.adsr2 as u32,
                0x500 => vv.env.envx() as u32,
                _ => 0,
            };
        }
        let c = core as usize;
        match reg & 0xff00 {
            0x800 => self.mmix[c] as u32,
            0x900 => self.mvol[c][0] as u16 as u32,
            0xa00 => self.mvol[c][1] as u16 as u32,
            _ => 0,
        }
    }

    /// sceSdSetSwitch(entry, mask)
    pub fn set_switch(&mut self, entry: u32, v: u32) {
        let core = (entry & 1) as usize;
        let mask = v & 0xff_ffff;
        match entry & 0xff00 {
            0x1500 => {
                for b in 0..24 {
                    if mask & (1 << b) != 0 {
                        let vi = core * 24 + b;
                        let ram = std::mem::take(&mut self.ram);
                        self.voices[vi].key_on(&ram);
                        self.ram = ram;
                        self.kon_count += 1;
                    }
                }
                self.note(format!("KON core {core} mask {mask:#x}"));
            }
            0x1600 => {
                for b in 0..24 {
                    if mask & (1 << b) != 0 {
                        self.voices[core * 24 + b].key_off();
                    }
                }
            }
            0x1800 => self.vmix[core][0] = mask,
            0x1a00 => self.vmix[core][1] = mask,
            0x1900 => self.vmix[core][2] = mask,
            0x1b00 => self.vmix[core][3] = mask,
            0x1300 | 0x1400 => {}
            _ => self.unk(format!("SetSwitch {entry:#x}")),
        }
    }

    pub fn get_switch(&mut self, entry: u32) -> u32 {
        let core = (entry & 1) as usize;
        match entry & 0xff00 {
            // ENDX: voices whose sample reached a loop end
            0x1700 => (0..24).filter(|&b| self.voices[core * 24 + b].cur.endx).fold(0, |m, b| m | (1 << b)),
            0x1800 => self.vmix[core][0],
            0x1a00 => self.vmix[core][1],
            _ => 0,
        }
    }

    /// sceSdSetCoreAttr(entry, value): SD_CORE_EFFECT_ENABLE = 2 | core (the others are not modelled).
    pub fn set_core_attr(&mut self, entry: u32, v: u32) {
        let core = (entry & 1) as usize;
        match entry & !1 {
            2 => self.fx[core].on = v != 0,
            4 | 6 | 8 | 0xa => {}
            _ => self.unk(format!("SetCoreAttr {entry:#x}")),
        }
        self.note(format!("SetCoreAttr({entry:#x}, {v:#x})"));
    }

    /// sceSdSetEffectAttr(core, attr): attr = {int core; int mode; short depth L, R; int delay; int feedback} (only the
    /// mode is used: delay / feedback of ECHO / DELAY keep the preset values). Mode bit 0x100 = clear the work area.
    pub fn set_effect_attr(&mut self, core: u32, mode: u32, depth_l: i16, depth_r: i16) {
        let c = (core & 1) as usize;
        self.fx[c].set_mode((mode & 0xff) as usize);
        self.evol[c] = [depth_l, depth_r];
        self.note(format!("SetEffectAttr core {c} mode {:#x} depth {depth_l:#x} {depth_r:#x}", mode));
    }

    /// sceSdSetAddr(entry, value), byte addresses. PS2SDK libsd: SD_A_ESA 0x1c00, SD_A_EEA 0x1d00, SD_A_TSA 0x1e00,
    /// SD_A_IRQA 0x1f00 (| core); SD_VA_SSA 0x2000, SD_VA_LSAX 0x2100, SD_VA_NAX 0x2200 (| voice << 1 | core).
    pub fn set_addr(&mut self, entry: u32, v: u32) {
        let core = entry & 1;
        let vi = Self::vidx(core, (entry >> 1) & 31);
        match entry & 0xff00 {
            0x1e00 => self.tsa[core as usize] = v,
            0x2000 => self.voices[vi].ssa = v,
            0x2100 => {
                // loop start: takes effect for the running voice too (a later loop-start flag block overrides it)
                self.voices[vi].lsax = Some(v);
                self.voices[vi].cur.loop_start = v;
            }
            0x1c00 | 0x1d00 | 0x1f00 | 0x2200 => {}
            _ => self.unk(format!("SetAddr {entry:#x}")),
        }
    }

    /// sceSdGetAddr(entry): NAX = where the voice reads now (streaming code polls it).
    pub fn get_addr(&mut self, entry: u32) -> u32 {
        let core = entry & 1;
        let vi = Self::vidx(core, (entry >> 1) & 31);
        match entry & 0xff00 {
            0x1e00 => self.tsa[core as usize],
            0x2000 => self.voices[vi].ssa,
            0x2100 => self.voices[vi].cur.loop_start,
            0x2200 => {
                let c = &self.voices[vi].cur;
                c.block + 2 * c.group.min(7)
            }
            _ => {
                self.unk(format!("GetAddr {entry:#x}"));
                0
            }
        }
    }

    /// sceSdVoiceTrans(channel, mode, iop_addr, spu_addr, size): the data goes into SPU RAM at once.
    pub fn voice_trans(&mut self, mode: u32, data: &[u8], spu_addr: u32) {
        if mode & 3 == 1 {
            return; // read direction: not needed
        }
        let a = (spu_addr as usize) & (SPU_RAM - 1);
        let n = data.len().min(SPU_RAM - a);
        self.ram[a..a + n].copy_from_slice(&data[..n]);
        self.trans_bytes += n as u64;
    }

    /// sceSdNote2Pitch(center_note, center_fine, note, fine): 0x1000 = the original rate.
    pub fn note2pitch(center_note: i32, center_fine: i32, note: i32, fine: i32) -> u32 {
        let cents128 = (note - center_note) * 128 + (fine - center_fine);
        let p = 4096.0 * (cents128 as f64 / (12.0 * 128.0)).exp2();
        (p as u32).min(0x3fff)
    }

    /// Mixes `n` 48 kHz samples into `out`.
    pub fn mix(&mut self, n: usize) {
        for _ in 0..n {
            let mut sum = [[0i32; 2]; 2];
            let mut wet = [[0i32; 2]; 2];
            let ram = std::mem::take(&mut self.ram);
            for vi in 0..VOICES {
                let v = &mut self.voices[vi];
                if !v.active() {
                    continue;
                }
                if v.cur.decode(&ram) == Step::Stop {
                    v.env.stop();
                    continue;
                }
                let w = v.cur.window();
                let i = v.cur.gauss_index();
                let interp = ((GAUSS[0xff - i] as i32 * w[0]) >> 15)
                    + ((GAUSS[0x1ff - i] as i32 * w[1]) >> 15)
                    + ((GAUSS[0x100 + i] as i32 * w[2]) >> 15)
                    + ((GAUSS[i] as i32 * w[3]) >> 15);
                if !v.env.tick() {
                    continue;
                }
                let (l, r) = v.mix(interp);
                v.cur.consume(v.pitch as u32);
                let (core, bit) = (vi / 24, 1u32 << (vi % 24));
                if self.vmix[core][0] & bit != 0 {
                    sum[core][0] += l;
                }
                if self.vmix[core][1] & bit != 0 {
                    sum[core][1] += r;
                }
                if self.vmix[core][2] & bit != 0 {
                    wet[core][0] += l;
                }
                if self.vmix[core][3] & bit != 0 {
                    wet[core][1] += r;
                }
            }
            self.ram = ram;
            // each core's effect output joins its dry mix at the effect volume (EVOL)
            for c in 0..2 {
                let (wl, wr) = self.fx[c].sample(wet[c][0], wet[c][1]);
                sum[c][0] += ((wl as i64 * self.evol[c][0] as i64) >> 15) as i32;
                sum[c][1] += ((wr as i64 * self.evol[c][1] as i64) >> 15) as i32;
            }
            // both cores' master volumes apply; the core 0 -> core 1 input path is not modelled yet
            let m = |s: i32, vol: i16| ((s as i64 * volume_of(vol as u16) as i64) >> 15) as i32;
            let l = m(sum[0][0], self.mvol[0][0]) + m(sum[1][0], self.mvol[1][0]);
            let r = m(sum[0][1], self.mvol[0][1]) + m(sum[1][1], self.mvol[1][1]);
            self.out.push_back((l.clamp(-0x8000, 0x7fff) as i16, r.clamp(-0x8000, 0x7fff) as i16));
        }
    }
}
