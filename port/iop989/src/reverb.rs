//! SPU2 reverb (one per core), the effect algorithm as the public SPU documentation (psx-spx "SPU Reverb Formula")
//! describes it, run at half rate (24 kHz) like the SPU2. The work area is our own ring of samples (the game never reads
//! the SPU RAM copy); register offsets are in 8-byte units = 4 samples. Presets: libsd's own table (below).
/// libsd's reverb presets by mode (OFF, ROOM, STUDIO_A, STUDIO_B, STUDIO_C, HALL, SPACE, ECHO, DELAY, PIPE), read from the
/// game's own libsd.irx (offset 0x4e94, 68-byte records: the 32 effect registers dAPF1..vRIN in SPU register order + 4 bytes).
pub const PRESETS: [[u16; 32]; 10] = [
    [0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0001, 0x0001, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0001, 0x0001, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000],
    [0x007d, 0x005b, 0x6d80, 0x54b8, 0xbed0, 0x0000, 0x0000, 0xba80, 0x5800, 0x5300, 0x04d6, 0x0333, 0x03f0, 0x0227, 0x0374, 0x01ef, 0x0336, 0x01b7, 0x0335, 0x01b6, 0x0334, 0x01b5, 0x0334, 0x01b5, 0x0334, 0x01b5, 0x01b4, 0x0136, 0x00b8, 0x005c, 0x8000, 0x8000],
    [0x0033, 0x0025, 0x70f0, 0x4fa8, 0xbce0, 0x4410, 0xc0f0, 0x9c00, 0x5280, 0x4ec0, 0x03e4, 0x031b, 0x03a4, 0x02af, 0x0372, 0x0266, 0x031c, 0x025d, 0x025c, 0x018e, 0x022f, 0x0135, 0x01d2, 0x00b7, 0x018f, 0x00b5, 0x00b4, 0x0080, 0x004c, 0x0026, 0x8000, 0x8000],
    [0x00b1, 0x007f, 0x70f0, 0x4fa8, 0xbce0, 0x4510, 0xbef0, 0xb4c0, 0x5280, 0x4ec0, 0x0904, 0x076b, 0x0824, 0x065f, 0x07a2, 0x0616, 0x076c, 0x05ed, 0x05ec, 0x042e, 0x050f, 0x0305, 0x0462, 0x02b7, 0x042f, 0x0265, 0x0264, 0x01b2, 0x0100, 0x0080, 0x8000, 0x8000],
    [0x00e3, 0x00a9, 0x6f60, 0x4fa8, 0xbce0, 0x4510, 0xbef0, 0xa680, 0x5680, 0x52c0, 0x0dfb, 0x0b58, 0x0d09, 0x0a3c, 0x0bd9, 0x0973, 0x0b59, 0x08da, 0x08d9, 0x05e9, 0x07ec, 0x04b0, 0x06ef, 0x03d2, 0x05ea, 0x031d, 0x031c, 0x0238, 0x0154, 0x00aa, 0x8000, 0x8000],
    [0x01a5, 0x0139, 0x6000, 0x5000, 0x4c00, 0xb800, 0xbc00, 0xc000, 0x6000, 0x5c00, 0x15ba, 0x11bb, 0x14c2, 0x10bd, 0x11bc, 0x0dc1, 0x11c0, 0x0dc3, 0x0dc0, 0x09c1, 0x0bc4, 0x07c1, 0x0a00, 0x06cd, 0x09c2, 0x05c1, 0x05c0, 0x041a, 0x0274, 0x013a, 0x8000, 0x8000],
    [0x033d, 0x0231, 0x7e00, 0x5000, 0xb400, 0xb000, 0x4c00, 0xb000, 0x6000, 0x5400, 0x1ed6, 0x1a31, 0x1d14, 0x183b, 0x1bc2, 0x16b2, 0x1a32, 0x15ef, 0x15ee, 0x1055, 0x1334, 0x0f2d, 0x11f6, 0x0c5d, 0x1056, 0x0ae1, 0x0ae0, 0x07a2, 0x0464, 0x0232, 0x8000, 0x8000],
    [0x0003, 0x0003, 0x7fff, 0x7fff, 0x0000, 0x0000, 0x0000, 0x8100, 0x0000, 0x0000, 0x1ffd, 0x0ffd, 0x1009, 0x0009, 0x0000, 0x0000, 0x1009, 0x0009, 0x1fff, 0x1fff, 0x1ffe, 0x1ffe, 0x1ffe, 0x1ffe, 0x1ffe, 0x1ffe, 0x1008, 0x1004, 0x0008, 0x0004, 0x8000, 0x8000],
    [0x0003, 0x0003, 0x7fff, 0x7fff, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x1ffd, 0x0ffd, 0x1009, 0x0009, 0x0000, 0x0000, 0x1009, 0x0009, 0x1fff, 0x1fff, 0x1ffe, 0x1ffe, 0x1ffe, 0x1ffe, 0x1ffe, 0x1ffe, 0x1008, 0x1004, 0x0008, 0x0004, 0x8000, 0x8000],
    [0x0017, 0x0013, 0x70f0, 0x4fa8, 0xbce0, 0x4510, 0xbef0, 0x8500, 0x5f80, 0x54c0, 0x0371, 0x02af, 0x02e5, 0x01df, 0x02b0, 0x01d7, 0x0358, 0x026a, 0x01d6, 0x011e, 0x012d, 0x00b1, 0x011f, 0x0059, 0x01a0, 0x00e3, 0x0058, 0x0040, 0x0028, 0x0014, 0x8000, 0x8000],
];

/// Work-area size in bytes by mode (libsd preset units * 8).
pub const SIZES: [u32; 10] = [0x80, 0x26c0, 0x1f40, 0x4840, 0x6fe0, 0xade0, 0xf6c0, 0x18040, 0x18040, 0x3c00];

#[derive(Clone, Default)]
pub struct Reverb {
    pub mode: usize,
    pub on: bool,
    r: [u16; 32],
    buf: Vec<i16>,
    pos: usize,
    acc: (i32, i32),
    half: bool,
    out: (i32, i32),
}

const D_APF1: usize = 0;
const D_APF2: usize = 1;
const V_IIR: usize = 2;
const V_COMB: [usize; 4] = [3, 4, 5, 6];
const V_WALL: usize = 7;
const V_APF1: usize = 8;
const V_APF2: usize = 9;
const M_SAME: [usize; 2] = [10, 11];
const M_COMB1: [usize; 2] = [12, 13];
const M_COMB2: [usize; 2] = [14, 15];
const D_SAME: [usize; 2] = [16, 17];
const M_DIFF: [usize; 2] = [18, 19];
const M_COMB3: [usize; 2] = [20, 21];
const M_COMB4: [usize; 2] = [22, 23];
const D_DIFF: [usize; 2] = [24, 25];
const M_APF1: [usize; 2] = [26, 27];
const M_APF2: [usize; 2] = [28, 29];
const V_IN: [usize; 2] = [30, 31];

fn mul(a: i32, v: u16) -> i32 {
    (a * v as i16 as i32) >> 15
}

impl Reverb {
    pub fn set_mode(&mut self, mode: usize) {
        let m = mode.min(9);
        self.mode = m;
        self.r = PRESETS[m];
        self.buf = vec![0; (SIZES[m] / 2) as usize];
        self.pos = 0;
        self.out = (0, 0);
    }

    fn at(&self, off_units: u16, back: usize) -> usize {
        let n = self.buf.len() as i64;
        (self.pos as i64 + off_units as i64 * 4 - back as i64).rem_euclid(n) as usize
    }
    fn rd(&self, reg: usize, back: usize) -> i32 {
        self.buf[self.at(self.r[reg], back)] as i32
    }
    fn wr(&mut self, reg: usize, v: i32) {
        let i = self.at(self.r[reg], 0);
        self.buf[i] = v.clamp(-0x8000, 0x7fff) as i16;
    }

    /// One 48 kHz input sample (the voices routed to the effect); returns the wet output before the core's EVOL.
    pub fn sample(&mut self, l: i32, r: i32) -> (i32, i32) {
        if !self.on || self.mode == 0 || self.buf.len() < 8 {
            return (0, 0);
        }
        self.acc.0 += l;
        self.acc.1 += r;
        self.half = !self.half;
        if self.half {
            return self.out;
        }
        let input = [self.acc.0 / 2, self.acc.1 / 2];
        self.acc = (0, 0);
        let mut o = [0i32; 2];
        for s in 0..2 {
            let other = 1 - s;
            let x = mul(input[s].clamp(-0x8000, 0x7fff), self.r[V_IN[s]]);
            // same-side and cross-side reflections (IIR)
            let same = mul(x + mul(self.rd(D_SAME[s], 0), self.r[V_WALL]) - self.rd(M_SAME[s], 1), self.r[V_IIR]) + self.rd(M_SAME[s], 1);
            let diff = mul(x + mul(self.rd(D_DIFF[other], 0), self.r[V_WALL]) - self.rd(M_DIFF[s], 1), self.r[V_IIR]) + self.rd(M_DIFF[s], 1);
            self.wr(M_SAME[s], same);
            self.wr(M_DIFF[s], diff);
            // early echo (comb filters)
            let mut y = mul(self.rd(M_COMB1[s], 0), self.r[V_COMB[0]])
                + mul(self.rd(M_COMB2[s], 0), self.r[V_COMB[1]])
                + mul(self.rd(M_COMB3[s], 0), self.r[V_COMB[2]])
                + mul(self.rd(M_COMB4[s], 0), self.r[V_COMB[3]]);
            // late reverb (two all-pass filters)
            let a1 = self.rd(M_APF1[s], self.r[D_APF1] as usize * 4);
            y -= mul(a1, self.r[V_APF1]);
            self.wr(M_APF1[s], y);
            y = mul(y, self.r[V_APF1]) + a1;
            let a2 = self.rd(M_APF2[s], self.r[D_APF2] as usize * 4);
            y -= mul(a2, self.r[V_APF2]);
            self.wr(M_APF2[s], y);
            y = mul(y, self.r[V_APF2]) + a2;
            o[s] = y.clamp(-0x8000, 0x7fff);
        }
        self.pos = (self.pos + 1) % self.buf.len();
        self.out = (o[0], o[1]);
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An impulse into every mode gives a bounded tail that dies out; OFF and a disabled unit stay silent.
    #[test]
    fn impulse_tail_is_bounded_and_decays() {
        for mode in 1..10 {
            let mut r = Reverb::default();
            r.set_mode(mode);
            r.on = true;
            let mut energy = [0f64; 4];
            for n in 0..48_000 * 4 {
                let x = if n < 2 { 0x4000 } else { 0 };
                let (l, rr) = r.sample(x, x);
                assert!(l.abs() <= 0x8000 && rr.abs() <= 0x8000);
                energy[n / 48_000] += (l as f64).powi(2) + (rr as f64).powi(2);
            }
            assert!(energy[0] > 0.0, "mode {mode}: no tail");
            assert!(energy[3] <= energy[0], "mode {mode}: tail grows {energy:?}");
        }
        let mut off = Reverb::default();
        off.set_mode(1);
        assert_eq!(off.sample(0x4000, 0x4000), (0, 0));
    }
}
