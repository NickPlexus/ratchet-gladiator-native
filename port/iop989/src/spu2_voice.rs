// Voice model copied from oracle_gl/src/spu2.rs (ADSR envelope, ADPCM cursor, voice), persist and tests left out.
//! SPU2 voice model: per-sample ADSR envelope, sample cursor (block flags, loop/stop), ENVX.
//! Rules: decomp/notes/sound_grains.md "SPU2 ADSR" (psx-spx register fields; PCSX2 V_ADSR::Calculate / UpdateCache for
//! the exact integer form). Reference model and numbers: scratch_grain/adsr_sim.py, adsr_golden.py.
//! Pure Rust, no oracle types: moves unchanged to oracle/src/spu2.rs. All rules run once per 48 kHz output sample.

/// Envelope phase, in the order the hardware walks them (`Stopped` = envelope 0, voice silent).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    Attack = 0,
    Decay = 1,
    Sustain = 2,
    Release = 3,
    Stopped = 4,
}

impl Phase {
    fn from_index(i: u8) -> Phase {
        match i {
            0 => Phase::Attack,
            1 => Phase::Decay,
            2 => Phase::Sustain,
            3 => Phase::Release,
            _ => Phase::Stopped,
        }
    }
}

/// One phase as PCSX2 `UpdateCache` builds it from ADSR1/ADSR2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseCfg {
    pub decr: bool,
    pub exp: bool,
    pub shift: u32,
    pub step: i32,
    pub target: i32,
}

/// ADSR1/ADSR2 (raw register values, written by the driver from tone p10 / p12) -> [attack, decay, sustain, release].
pub fn decode(adsr1: u16, adsr2: u16) -> [PhaseCfg; 4] {
    let (a1, a2) = (adsr1 as i32, adsr2 as i32);
    let sl = a1 & 15;
    let attack = PhaseCfg { decr: false, exp: (a1 >> 15) & 1 != 0, shift: ((a1 >> 10) & 31) as u32, step: 7 - ((a1 >> 8) & 3), target: 0x7fff };
    let decay = PhaseCfg { decr: true, exp: true, shift: ((a1 >> 4) & 15) as u32, step: -8, target: (sl + 1) << 11 };
    let sdecr = (a2 >> 14) & 1 != 0;
    let mut sstep = 7 - ((a2 >> 6) & 3);
    if sdecr {
        sstep = !sstep; // -8..-5
    }
    let sustain = PhaseCfg { decr: sdecr, exp: (a2 >> 15) & 1 != 0, shift: ((a2 >> 8) & 31) as u32, step: sstep, target: 0 };
    let release = PhaseCfg { decr: true, exp: (a2 >> 5) & 1 != 0, shift: (a2 & 31) as u32, step: -8, target: 0 };
    [attack, decay, sustain, release]
}

/// One voice's envelope. `value` is ENVX (0..=0x7fff); the driver only tests it for 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Env {
    cfg: [PhaseCfg; 4],
    phase: Phase,
    counter: u32,
    value: i32,
}

impl Env {
    /// A stopped envelope with the given ADSR registers.
    pub fn new(adsr1: u16, adsr2: u16) -> Env {
        Env { cfg: decode(adsr1, adsr2), phase: Phase::Stopped, counter: 0, value: 0 }
    }

    /// Adopt a running envelope (savestate: PCSX2 phase / counter / value).
    pub fn from_state(adsr1: u16, adsr2: u16, phase: Phase, counter: u32, value: i32) -> Env {
        Env { cfg: decode(adsr1, adsr2), phase, counter, value }
    }

    /// Register write while the voice runs: the phase parameters change, phase / counter / level are kept.
    pub fn set_adsr(&mut self, adsr1: u16, adsr2: u16) {
        self.cfg = decode(adsr1, adsr2);
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn counter(&self) -> u32 {
        self.counter
    }

    /// ENVX.
    pub fn envx(&self) -> u16 {
        self.value as u16
    }

    pub fn cfg(&self) -> &[PhaseCfg; 4] {
        &self.cfg
    }

    /// KON: attack from level 0 (also when the voice was playing; the stored ENVX is dropped).
    pub fn key_on(&mut self) {
        self.phase = Phase::Attack;
        self.counter = 0;
        self.value = 0;
    }

    /// KOFF: release from the current level. KOFF is applied BEFORE KON within one sample.
    pub fn key_off(&mut self) {
        if self.phase != Phase::Stopped {
            self.phase = Phase::Release;
            self.counter = 0;
        }
    }

    /// V_Voice::Stop: sample loop-end without repeat, or the envelope ran out.
    pub fn stop(&mut self) {
        self.value = 0;
        self.phase = Phase::Stopped;
    }

    /// One 48 kHz sample (PCSX2 V_ADSR::Calculate). Returns false when the voice has stopped.
    pub fn tick(&mut self) -> bool {
        if self.phase == Phase::Stopped {
            self.value = 0;
            return false;
        }
        let p = self.cfg[self.phase as usize];
        let mut counter_inc: u32 = 0x8000u32 >> p.shift.saturating_sub(11);
        let mut level_inc: i32 = p.step << 11u32.saturating_sub(p.shift);
        if p.exp {
            if !p.decr && self.value > 0x6000 {
                counter_inc >>= 2;
            }
            if p.decr {
                level_inc = ((level_inc * self.value) >> 15) as i16 as i32; // arithmetic shift, 16-bit wrap
            }
        }
        counter_inc = counter_inc.max(1);
        self.counter += counter_inc;
        if self.counter >= 0x8000 {
            self.counter = 0;
            self.value = (self.value + level_inc).clamp(0, 0x7fff);
        }
        if self.phase == Phase::Sustain {
            // no target test in sustain; a sustain that reaches 0 stops the voice
            if self.value == 0 {
                self.stop();
            }
            return self.value != 0;
        }
        // the target is tested EVERY sample, not only on level updates
        if (!p.decr && self.value >= p.target) || (p.decr && self.value <= p.target) {
            self.phase = Phase::from_index(self.phase as u8 + 1);
        }
        if self.phase > Phase::Release {
            self.stop();
            return false;
        }
        true
    }
}

pub const BLOCK_BYTES: u32 = 16;
pub const BLOCK_SAMPLES: u32 = 28;
/// Block flag byte (+1 of each 16-byte ADPCM block).
pub const FLAG_END: u8 = 1;
pub const FLAG_REPEAT: u8 = 2;
pub const FLAG_START: u8 = 4;
/// The SPU2 caps PITCH at 0x3fff (4 source samples per output sample at most is 0x4000).
pub const MAX_PITCH: u32 = 0x3fff;

/// What a cursor step did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Run,
    /// The sample ended without repeat (or ran off the data): V_Voice::Stop, the envelope goes to 0.
    Stop,
}

/// PS-ADPCM prediction filters (block header high nibble; 5..15 have no filter, (0, 0)).
pub const FILTERS: [(i32, i32); 5] = [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)];

/// Decodes one 16-byte block (header byte: shift low nibble, filter high nibble; 14 data bytes, low nibble first) with the
/// running history `prev1` (newest) / `prev2`. Each sample: the signed nibble at the top of a 32-bit word, arithmetic right
/// shift by 16 + shift, plus `(f0 * prev1 + f1 * prev2 + 32) >> 6`, clamped to 16 bits [C: PCSX2 Mixer.cpp XA_decode_block].
/// Shifts 13..15 therefore act as a plain shift (no block on the disc uses them: decomp/notes/sound_grains.md stage 10a).
pub fn decode_block(blk: &[u8], prev1: &mut i32, prev2: &mut i32) -> [i16; 28] {
    let shift = 16 + (blk[0] & 15) as u32;
    let (f0, f1) = FILTERS.get((blk[0] >> 4) as usize).copied().unwrap_or((0, 0));
    let mut out = [0i16; 28];
    for (k, o) in out.iter_mut().enumerate() {
        let b = blk[2 + k / 2] as u32;
        let nib = if k & 1 == 0 { b & 15 } else { b >> 4 };
        let s = (((nib << 28) as i32) >> shift) + ((f0 * *prev1 + f1 * *prev2 + 32) >> 6);
        let s = s.clamp(-0x8000, 0x7fff);
        *prev2 = *prev1;
        *prev1 = s;
        *o = s as i16;
    }
    out
}

/// The voice's sample engine as the SPU2 runs it (stage 10a, [C] PCSX2 master Mixer.cpp DecodeSamples / ConsumeSamples,
/// spu2sys.cpp V_Voice::Start): a decoder that runs ahead of the play position through a 32-entry FIFO of decoded samples.
/// Every output sample: the flags of NextA's block are read (loop-start flag: LoopStartA := that block); when fewer than 13
/// decoded samples are waiting, one group of 4 is decoded and NextA advances one halfword; when NextA leaves a block, its
/// loop-end flag sets ENDX and jumps to LoopStartA, and without the repeat flag the voice STOPS THERE (envelope 0), i.e.
/// while the last 12..16 decoded samples are still unplayed. The voice reads `fifo[DecPosRead + 0..=3]` (Gaussian window)
/// and the pitch step advances DecPosRead.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Cursor {
    /// NextA's block (byte offset into the sample data).
    pub block: u32,
    /// NextA & 7: the halfword inside the block (1..=7 = the next 4-sample group to decode is group - 1).
    pub group: u32,
    /// LoopStartA (byte offset): the last block NextA entered with the loop-start flag (KON: StartA [I], see `start`).
    pub loop_start: u32,
    /// LoopFlags: the flag byte of NextA's block, read every sample.
    pub flags: u8,
    /// SP low 12 bits: the interpolation phase (Gaussian table index = (frac & 0xff0) >> 4).
    pub frac: u32,
    /// DecPosWrite / DecPosRead: running sample counters since KON (FIFO index = counter & 31).
    pub w: u32,
    pub r: u32,
    pub fifo: [i16; 32],
    /// ADPCM history after the last decoded block.
    pub prev1: i32,
    pub prev2: i32,
    /// SBuffer: NextA's block decoded (None until its first group is needed).
    pub sbuf: Option<[i16; 28]>,
    /// ENDX bit of this voice: set at every loop-end block, cleared by KON.
    pub endx: bool,
}

impl Cursor {
    /// KON (V_Voice::Start): SP = 0, NextA = StartA + 1 halfword, history and FIFO counters 0, LoopFlags 0. The FIFO contents
    /// are not cleared (never read before they are written). LoopStartA := StartA [I: the SPU2 keeps the LSA register; the
    /// driver never writes LSA, and every looping sample of the banks starts its loop with the flag].
    pub fn start(offset: u32, _data: &[u8]) -> Cursor {
        Cursor { block: offset, group: 1, loop_start: offset, ..Cursor::default() }
    }

    /// Interpolation table index for the current phase.
    pub fn gauss_index(&self) -> usize {
        ((self.frac & 0xff0) >> 4) as usize
    }

    /// The four samples of the interpolation window, oldest first: `fifo[DecPosRead + 0..=3]`.
    pub fn window(&self) -> [i32; 4] {
        std::array::from_fn(|k| self.fifo[(self.r.wrapping_add(k as u32) & 31) as usize] as i32)
    }

    /// Samples consumed since KON.
    pub fn played(&self) -> u32 {
        self.r
    }

    /// The decoder part of one output sample (before the voice value). `Step::Stop` = the voice stops this sample (end block
    /// without repeat, or NextA ran off the sample data).
    pub fn decode(&mut self, data: &[u8]) -> Step {
        let Some(blk) = data.get(self.block as usize..self.block as usize + 16) else { return Step::Stop };
        self.flags = blk[1];
        if self.flags & FLAG_START != 0 {
            self.loop_start = self.block;
        }
        if self.w.wrapping_sub(self.r) as i32 > 12 {
            return Step::Run;
        }
        let (p1, p2) = (&mut self.prev1, &mut self.prev2);
        let buf = self.sbuf.get_or_insert_with(|| decode_block(blk, p1, p2));
        let at = (self.group - 1) as usize * 4;
        for k in 0..4 {
            self.fifo[(self.w.wrapping_add(k as u32) & 31) as usize] = buf[at + k];
        }
        self.w = self.w.wrapping_add(4);
        self.group += 1;
        if self.group < 8 {
            return Step::Run;
        }
        // NextA left the block: its flags apply now.
        self.group = 1;
        self.sbuf = None;
        if self.flags & FLAG_END != 0 {
            self.endx = true;
            self.block = self.loop_start;
            if self.flags & FLAG_REPEAT == 0 {
                return Step::Stop;
            }
        } else {
            self.block += BLOCK_BYTES;
        }
        Step::Run
    }

    /// UpdatePitch + ConsumeSamples: SP += min(pitch, 0x3fff); DecPosRead += SP >> 12; SP &= 0xfff.
    pub fn consume(&mut self, pitch: u32) {
        self.frac += pitch.min(MAX_PITCH);
        self.r = self.r.wrapping_add(self.frac >> 12);
        self.frac &= 0xfff;
    }
}

/// One of the 48 SPU2 voices as the driver programs it (registers VOLL/VOLR/PITCH/SSA/ADSR1/ADSR2, reverb mask bit).
#[derive(Clone, Debug)]
pub struct Spu2Voice {
    pub env: Env,
    pub cur: Cursor,
    /// VOLL / VOLR register values (fixed mode, 15 bit, bit 14 = phase invert): the driver writes `(result & 0xffff) >> 1`.
    pub vol_l: u16,
    pub vol_r: u16,
    pub pitch: u16,
    pub adsr1: u16,
    pub adsr2: u16,
    /// SSA: byte offset of the sample inside its bank's sample data.
    pub ssa: u32,
    pub reverb: bool,
    /// Loop start set by SD_VA_LSAX (None = from the sample's loop-start flag).
    pub lsax: Option<u32>,
}

impl Default for Spu2Voice {
    fn default() -> Self {
        Spu2Voice { env: Env::new(0, 0), cur: Cursor::default(), vol_l: 0, vol_r: 0, pitch: 0, adsr1: 0, adsr2: 0, ssa: 0, reverb: false, lsax: None }
    }
}

/// VOLL / VOLR register (fixed volume mode) -> signed volume, a multiplier of 1/0x8000 (bit 14 = phase invert).
pub fn volume_of(reg: u16) -> i32 {
    ((reg << 1) as i16) as i32
}

impl Spu2Voice {
    /// KON with the registers as currently written (ADSR, SSA, ...) over `data` = the bank's sample data.
    pub fn key_on(&mut self, data: &[u8]) {
        self.env = Env::new(self.adsr1, self.adsr2);
        self.env.key_on();
        self.cur = Cursor::start(self.ssa, data);
        if let Some(l) = self.lsax {
            self.cur.loop_start = l;
        }
    }

    pub fn key_off(&mut self) {
        self.env.key_off();
    }

    pub fn envx(&self) -> u16 {
        self.env.envx()
    }

    /// Voice still produces sound (envelope not stopped).
    pub fn active(&self) -> bool {
        self.env.phase() != Phase::Stopped
    }

    /// One output sample in PCSX2 MixVoice order: decoder (may stop the voice: end block without repeat, V_Voice::Stop sets
    /// ENVX = 0), envelope, pitch step. False once the voice has stopped.
    pub fn tick(&mut self, data: &[u8]) -> bool {
        if self.cur.decode(data) == Step::Stop {
            self.env.stop();
            return false;
        }
        if !self.env.tick() {
            return false;
        }
        self.cur.consume(self.pitch as u32);
        true
    }

    /// `n` output samples; returns how many samples the voice was alive for.
    pub fn step_samples(&mut self, data: &[u8], n: u32) -> u32 {
        let mut alive = 0;
        for _ in 0..n {
            if self.tick(data) {
                alive += 1;
            }
        }
        alive
    }

    /// Mixer output for one interpolated sample `interp` (16 bit): `(ENVX * s) >> 15`, then `(VOL * s) >> 15` per side.
    pub fn mix(&self, interp: i32) -> (i32, i32) {
        let s = (self.env.envx() as i32 * interp) >> 15;
        ((volume_of(self.vol_l) * s) >> 15, (volume_of(self.vol_r) * s) >> 15)
    }
}

