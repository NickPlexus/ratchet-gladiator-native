//! Native ties (DL_NATIVE_TIES=1 / check): the instance runs of the tie microprogram (AOT id 25) are recorded for the GPU
//! (hw.rs tie pass) instead of running VU1. The game still culls, picks the LOD and builds the matrices and colours; we
//! take its finished VIF1 packets.
//!
//! Program 25 (decomp/vu1/prog25.bin, entries by MSCAL immediate):
//! - 8 / a: model prep (a also builds the back-face table at data[30..]); 6: empty; 0x18: constants (966..977).
//! - 0: one instance; 2: the same with back-face culling through ADC (0x1df8). The instance reads its 6 qwords at
//!   vi3 = vf22.x (rows 0-3 the full matrix, row 4 x = LOD morph factor and y = alpha (0x80 = the vertex colours'
//!   own, else vi9 in the alpha of colours 0..63), row 5 z = cull flags and w = fog) and one colour qword per vertex
//!   at vi3 + 6. Vertex: P = d + p * row4.x, clip = row3 + row0 P.x + row1 P.y + row2 P.z, XYZ = ftoi4(clip.xyz / w),
//!   STQ = (s, t, q) / w, RGBA = the colour qword, F = ftoi4(row5.w).
//!   Persistent effects (`emulate_regs`): vf21 / vf22 rotate (output and instance buffers), vi15 follows vf21.x and
//!   vi4 / vi6 / vi7 / vi8 move with it, vf23.y = 0, vi2 = 0x30, vi3 = the new vf22.x.
//!
//! The mesh of a model is not parsed from the packet format: tainted runs of the program on a saved copy of VU1
//! (identity matrix, colour k = k, morph factor 0 / 1 / 0.5) give the exact output layout, each slot's vertex (its
//! colour tag) and its model-space data.
use super::vif::Out;
use super::vu1::Vu1;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// AOT id of the tie program.
pub const PROG: u8 = 25;
/// High half of a marker GIF tag's REGS (low half: the batch index). The tag has NLOOP 0: no data follows.
pub const MAGIC: u64 = 0x7135_7135_0000_0000;
const MAX_COLORS: usize = 512;

/// 0 off, 1 native (DL_NATIVE_TIES=1), 2 check (DL_NATIVE_TIES=check: VU1 runs and the native result is compared).
pub fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("DL_NATIVE_TIES").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

/// The level (play.rs sets it): a change clears the mesh registry.
pub static LEVEL: AtomicU32 = AtomicU32::new(u32::MAX);
/// Window counters: instance runs drawn natively / run on VU1, hw.rs tie work (ns), all since the last read.
pub static NATIVE: AtomicU64 = AtomicU64::new(0);
pub static VU1: AtomicU64 = AtomicU64::new(0);
pub static PASS_NS: AtomicU64 = AtomicU64::new(0);
/// DRAW-1 item C (examples/ties_check.rs sets TIMING): the model preps' VU1 time (entries 8 / a) and the xxh3 of the
/// model data, ns, with counts and hashed bytes. Off: one relaxed load per prep and per UNPACK.
pub static TIMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static PREP_NS: AtomicU64 = AtomicU64::new(0);
pub static PREP_N: AtomicU64 = AtomicU64::new(0);
pub static HASH_NS: AtomicU64 = AtomicU64::new(0);
pub static HASH_BYTES: AtomicU64 = AtomicU64::new(0);

/// A static mesh vertex as the GPU reads it (hw.wgsl TieV): d.xyz, colour index, p.xyz, 0, s, t, q, 0 (f32 bits).
pub type GpuVert = [u32; 12];
/// A triangle: corner vertex indices (global, strip order) and meta: bit 0 odd in its strip, bit 1 the strip is in the
/// back-face table, bits 16-31 its winding word.
pub type GpuTri = [u32; 4];
/// Instance record (hw.wgsl TieI): rows 0-5 (raw VU floats), colour base, cull word (bit 31 back-face run, low 16
/// bits row 5 z), 0, 0.
pub type GpuInst = [u32; 28];

pub struct Group {
    /// The A+D packet before the group (tag included, EOP cleared).
    pub ad: Vec<u128>,
    pub prim: u64,
    /// Triangle range in the registry (while building: the group's strip count in tri_n).
    pub tri_first: u32,
    pub tri_n: u32,
}

pub struct Strip {
    /// Chain offset of the strip's GIF tag (the back-face table addresses strips by it).
    pub off: u32,
    pub ks: Vec<u32>,
    pub wind: Option<u32>,
}

pub struct Mesh {
    pub groups: Vec<Group>,
    pub strips: Vec<Strip>,
    pub ncolors: u32,
    /// Chain length in qwords (check mode).
    pub chain_len: u32,
    /// Instances may share one draw per group (one group, or no blending in any).
    pub mergeable: bool,
    /// Per colour index: d.xyz, p.xyz, s, t, q.
    pub v: Vec<[f32; 9]>,
}

#[derive(Default)]
pub struct Registry {
    /// Bumped by a clear: batches of an older generation are not drawn.
    pub gen: u64,
    pub verts: Vec<GpuVert>,
    pub tris: Vec<GpuTri>,
    pub meshes: Vec<Mesh>,
    keys: Option<HashMap<u64, Result<u32, &'static str>>>,
    /// Geometry already in `verts` / `tris` (content hash -> first vertex, first triangle): the model key also covers the
    /// texture registers, and the game moves its textures around, so one model comes back under many keys.
    geo: Option<HashMap<u64, (u32, u32)>>,
}

/// Vertices kept before the registry starts over: 48 bytes each, below the 128 MiB a storage binding may have.
const MAX_VERTS: usize = 2_600_000;

/// DL_TIES_MAX_VERTS=n: a lower limit, to test the restart.
fn max_verts() -> usize {
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| std::env::var("DL_TIES_MAX_VERTS").ok().and_then(|v| v.parse().ok()).map_or(MAX_VERTS, |v: usize| v.min(MAX_VERTS)))
}

impl Registry {
    fn clear(&mut self) {
        self.gen += 1;
        self.verts.clear();
        self.tris.clear();
        self.meshes.clear();
        self.keys = None;
        self.geo = None;
    }
}

pub static REG: Mutex<Registry> = Mutex::new(Registry { gen: 0, verts: Vec::new(), tris: Vec::new(), meshes: Vec::new(), keys: None, geo: None });

/// One draw: a mesh group for a run of instances.
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    pub gen: u64,
    pub tri_first: u32,
    pub tri_n: u32,
    pub inst_first: u32,
    pub inst_n: u32,
}

/// The native ties of one field (or capture): instance records, packed colours, batches (marker index = batch index).
#[derive(Default)]
pub struct TieField {
    pub inst: Vec<GpuInst>,
    pub colors: Vec<u32>,
    pub batches: Vec<Batch>,
    /// The run open for merging: (qs length after its emission, mesh, its batches).
    open: Option<(usize, u32, Vec<u32>)>,
}

impl TieField {
    pub fn clear(&mut self) {
        self.inst.clear();
        self.colors.clear();
        self.batches.clear();
        self.open = None;
    }
    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }
    /// Appends `o` (a field's ties); returns the batch index base of its markers.
    pub fn append(&mut self, o: &TieField) -> u32 {
        let (b0, i0, c0) = (self.batches.len() as u32, self.inst.len() as u32, self.colors.len() as u32);
        self.colors.extend_from_slice(&o.colors);
        self.inst.extend(o.inst.iter().map(|r| {
            let mut r = *r;
            r[24] += c0;
            r
        }));
        self.batches.extend(o.batches.iter().map(|b| Batch { inst_first: b.inst_first + i0, ..*b }));
        b0
    }
}

/// Per-VIF state (Vif1::tie).
#[derive(Default)]
pub struct State {
    pub on: u8,
    hasher: Option<xxhash_rust::xxh3::Xxh3>,
    first_mark: Option<u32>,
    /// DMA block address of the VIF words being read (set by Vif1::feed).
    pub cur_mark: u32,
    /// (key, prepped by entry a, micro memory generation) of the model the last prep set up.
    model: Option<(u64, bool, u64)>,
    /// (absolute base, count) of the last TOP-relative V4-8 UNPACK at offset 0xDC (the instance colours).
    colors: Option<(usize, usize)>,
    level: u32,
    reasons: HashMap<&'static str, u64>,
    pub check: Check,
}

#[derive(Default, Clone)]
pub struct Check {
    pub runs: u64,
    pub verts: u64,
    pub xy: u64,
    pub z: u64,
    pub stq: u64,
    pub rgba: u64,
    pub fog: u64,
    pub tris: u64,
    pub adc: u64,
    pub adc_set: u64,
    pub regs_bad: u64,
    pub struct_bad: u64,
    pub worst_xy: f32,
    pub worst_z: i64,
    pub worst_stq: f32,
    pub fallback: HashMap<&'static str, u64>,
}

impl State {
    pub fn new() -> State {
        State { on: mode(), level: u32::MAX, ..Default::default() }
    }

    /// An UNPACK of the tie program: the instance colours are remembered, everything else feeds the model key.
    pub fn note_unpack(&mut self, cmd: u32, imm: u32, num: u32, base: usize, words: &[u32]) {
        if imm & 0x8000 != 0 && imm & 0x3ff == 0xdc && cmd & 0x6f == 0x6e {
            self.colors = Some((base & 0x3ff, num as usize));
            return;
        }
        let timed = TIMING.load(Relaxed).then(std::time::Instant::now);
        let h = self.hasher.get_or_insert_with(xxhash_rust::xxh3::Xxh3::new);
        for x in [cmd, imm, num, base as u32] {
            h.update(&x.to_le_bytes());
        }
        // SAFETY: a u32 slice viewed as its bytes.
        h.update(unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) });
        if let Some(t) = timed {
            HASH_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            HASH_BYTES.fetch_add(words.len() as u64 * 4 + 16, Relaxed);
        }
        self.first_mark.get_or_insert(self.cur_mark);
    }

    fn reason(&mut self, r: &'static str) {
        VU1.fetch_add(1, Relaxed);
        let n = self.reasons.entry(r).or_insert(0);
        *n += 1;
        if *n == 1 {
            eprintln!("ties: level {} VU1 fallback: {r}", self.level);
        }
        *self.check.fallback.entry(r).or_insert(0) += 1;
    }

    fn level_check(&mut self) {
        let l = LEVEL.load(Relaxed);
        if l != self.level {
            if !self.reasons.is_empty() {
                let mut v: Vec<_> = self.reasons.iter().collect();
                v.sort_by(|a, b| b.1.cmp(a.1));
                eprintln!("ties: level {} VU1 fallbacks by reason {:?}", self.level, v);
            }
            self.reasons.clear();
            self.level = l;
            let mut r = REG.lock().unwrap();
            let (n, v) = (r.meshes.len(), r.verts.len());
            r.clear();
            if n > 0 {
                eprintln!("ties: level {l}: mesh registry cleared ({n} meshes, {v} vertices)");
            }
        }
    }
}

/// What `Vif1::exec` does with a run of the tie program.
pub enum Pre {
    /// Not ours: run VU1.
    Run,
    /// Handled natively: VU1 does not run.
    Done,
    /// A model prep: run VU1, then `after` keys the model (true: entry a).
    Prep(bool),
    /// An instance that falls back: run VU1 (counted).
    Fallback,
    /// Check mode: run VU1, then compare (mesh, the registers emulated from the state before the run, the instance).
    Check(u32, Box<Regs>, Box<Inst>),
}

/// The persistent registers of the program.
#[derive(Clone, PartialEq, Debug)]
pub struct Regs {
    vf21: [u32; 4],
    vf22: [u32; 4],
    vf23: [u32; 4],
    vi: [u32; 16],
}

const KEPT_VI: [usize; 7] = [2, 3, 4, 6, 7, 8, 15];

fn regs_of(vu: &Vu1) -> Regs {
    let mut vi = [0; 16];
    vi.copy_from_slice(&vu.vi[..16]);
    Regs { vf21: vu.vf[21], vf22: vu.vf[22], vf23: vu.vf[23], vi }
}

fn mr32(v: [u32; 4]) -> [u32; 4] {
    [v[1], v[2], v[3], v[0]]
}

/// The register effects of one instance run (entry 0 or 2) that later runs read.
fn emulate_regs(r: &mut Regs) {
    r.vf21 = mr32(r.vf21);
    let vi1 = r.vf21[0] & 0xffff;
    let d = vi1.wrapping_sub(r.vi[15]) & 0xffff;
    r.vi[15] = vi1;
    for k in [4, 6, 7, 8] {
        r.vi[k] = (r.vi[k] + d) & 0xffff;
    }
    r.vf22 = mr32(r.vf22);
    r.vf23[1] = 0;
    r.vi[2] = 0x30;
    r.vi[3] = r.vf22[0] & 0xffff;
}

fn apply_regs(vu: &mut Vu1, r: &Regs) {
    vu.vf[21] = r.vf21;
    vu.vf[22] = r.vf22;
    vu.vf[23] = r.vf23;
    for k in KEPT_VI {
        vu.vi[k] = r.vi[k];
    }
}

/// One instance as the program reads it.
pub struct Inst {
    rows: [[u32; 4]; 6],
    base: usize,
    bfc: bool,
    /// Packed colours (check mode: read before the run, which rewrites alphas).
    colors: Vec<u32>,
}

fn inst_of(vu: &Vu1, bfc: bool, ncolors: usize) -> Inst {
    let base = (vu.vi[3] & 0x3ff) as usize;
    let rows = std::array::from_fn(|r| vu.data[(base + r) & 0x3ff]);
    let mut i = Inst { rows, base, bfc, colors: Vec::new() };
    i.colors = (0..ncolors).map(|k| color(vu, &i, k)).collect();
    i
}

/// Packed RGBA of colour k as the program sends it (alpha path: vi9 in the alpha of colours 0..63).
fn color(vu: &Vu1, i: &Inst, k: usize) -> u32 {
    let q = vu.data[(i.base + 6 + k) & 0x3ff];
    let vi9 = i.rows[4][1] & 0xffff;
    let a = if vi9 != 0x80 && k < 64 { vi9 } else { q[3] };
    (q[0] & 0xff) | (q[1] & 0xff) << 8 | (q[2] & 0xff) << 16 | (a & 0xff) << 24
}

/// Before a run of the tie program (`addr` = MSCAL immediate * 8).
pub fn before(st: &mut State, addr: usize, vu: &mut Vu1, top: u32, itop: u32, out: &mut Out) -> Pre {
    match addr {
        0x40 | 0x50 => {
            st.level_check();
            Pre::Prep(addr == 0x50)
        }
        0x00 | 0x10 => {
            let r = instance(st, addr == 0x10, vu, top, itop, out);
            st.hasher = None;
            st.first_mark = None;
            r
        }
        _ => Pre::Run,
    }
}

fn instance(st: &mut State, bfc: bool, vu: &mut Vu1, top: u32, itop: u32, out: &mut Out) -> Pre {
    let Some((key, table, mgen)) = st.model else {
        st.reason("no model prep since the program upload");
        return Pre::Fallback;
    };
    if mgen != vu.micro_gen() {
        st.model = None;
        st.reason("program re-uploaded after the prep");
        return Pre::Fallback;
    }
    let base = (vu.vi[3] & 0x3ff) as usize;
    let Some((cb, cn)) = st.colors else {
        st.reason("no colour unpack");
        return Pre::Fallback;
    };
    if cb != (base + 6) & 0x3ff {
        st.reason("colour unpack not at vi3 + 6");
        return Pre::Fallback;
    }
    if bfc && (!table || vu.data[30][0] & 0xffff == 0) {
        st.reason("back-face run without a table");
        return Pre::Fallback;
    }
    let known = REG.lock().unwrap().keys.as_ref().and_then(|k| k.get(&key).copied());
    let id = match known {
        Some(r) => r,
        None => {
            let m = build(vu, top, itop, table, cn);
            let mut reg = REG.lock().unwrap();
            if m.as_ref().is_ok_and(|m| reg.verts.len() + m.v.len() > max_verts()) {
                eprintln!("ties: mesh registry full ({} meshes, {} vertices): starting over", reg.meshes.len(), reg.verts.len());
                reg.clear();
                out.ties.open = None;
            }
            let r = m.map(|m| register(&mut reg, m));
            reg.keys.get_or_insert_with(HashMap::new).insert(key, r);
            if r.is_ok() && reg.meshes.len() % 2000 == 0 {
                let own: usize = reg.meshes.iter().map(|m| m.v.len()).sum();
                eprintln!("ties: level {}: {} meshes, {} vertices kept of {own}", st.level, reg.meshes.len(), reg.verts.len());
            }
            r
        }
    };
    let id = match id {
        Ok(id) => id,
        Err(e) => {
            st.reason(e);
            return Pre::Fallback;
        }
    };
    let ncolors = REG.lock().unwrap().meshes[id as usize].ncolors as usize;
    if ncolors > cn {
        st.reason("fewer colours unpacked than the mesh has");
        return Pre::Fallback;
    }
    if st.on == 2 {
        let mut r = regs_of(vu);
        emulate_regs(&mut r);
        return Pre::Check(id, Box::new(r), Box::new(inst_of(vu, bfc, ncolors)));
    }
    let inst = inst_of(vu, bfc, ncolors);
    emit(out, id, &inst);
    // the alpha path writes the alpha into VU memory (the 4th colour loaded before the branch and colours 4..63)
    let vi9 = inst.rows[4][1] & 0xffff;
    if vi9 != 0x80 {
        for a in std::iter::once(inst.base + 9).chain(inst.base + 10..inst.base + 0x46) {
            vu.data[a & 0x3ff][3] = vi9;
        }
    }
    let mut r = regs_of(vu);
    emulate_regs(&mut r);
    apply_regs(vu, &r);
    NATIVE.fetch_add(1, Relaxed);
    Pre::Done
}

/// After the VU1 run that `before` asked for (`start`: the run's first qword in `out.qs`).
pub fn after(st: &mut State, pre: Pre, vu: &mut Vu1, out: &mut Out, start: usize) {
    match pre {
        Pre::Prep(table) => {
            let h = st.hasher.take().map(|h| h.digest());
            let mark = st.first_mark.take().unwrap_or(0);
            st.model = h.map(|h| {
                let mut x = xxhash_rust::xxh3::Xxh3::new();
                x.update(&h.to_le_bytes());
                x.update(&mark.to_le_bytes());
                x.update(&[table as u8]);
                (x.digest(), table, vu.micro_gen())
            });
        }
        Pre::Fallback => {
            // a fallback run's output is not this run of the open batch
            out.ties.open = None;
        }
        Pre::Check(id, regs, inst) => {
            VU1.fetch_add(1, Relaxed);
            let real = regs_of(vu);
            if real.vf21 != regs.vf21 || real.vf22 != regs.vf22 || real.vf23 != regs.vf23 || KEPT_VI.iter().any(|&k| real.vi[k] != regs.vi[k]) {
                st.check.regs_bad += 1;
                if st.check.regs_bad <= 5 {
                    eprintln!("ties check: registers differ: real {real:x?} emulated {regs:x?}");
                }
            }
            compare(&mut st.check, id, &inst, &out.qs[start..]);
        }
        _ => {}
    }
}

fn register(reg: &mut Registry, mut m: Mesh) -> u32 {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    for x in m.v.iter().flatten() {
        h.update(&x.to_bits().to_le_bytes());
    }
    for st in &m.strips {
        h.update(&(st.ks.len() as u32).to_le_bytes());
        h.update(&st.wind.map_or(u32::MAX, |w| w as u32 & 0xffff).to_le_bytes());
        for k in &st.ks {
            h.update(&k.to_le_bytes());
        }
    }
    let fresh = (reg.verts.len() as u32, reg.tris.len() as u32);
    let at = *reg.geo.get_or_insert_with(HashMap::new).entry(h.digest()).or_insert(fresh);
    let (vbase, mut tri) = at;
    let new = at == fresh;
    if new {
        reg.verts.extend(m.v.iter().enumerate().map(|(k, v)| {
            let b = |x: f32| x.to_bits();
            [b(v[0]), b(v[1]), b(v[2]), k as u32, b(v[3]), b(v[4]), b(v[5]), 0, b(v[6]), b(v[7]), b(v[8]), 0]
        }));
    }
    let Mesh { groups, strips, .. } = &mut m;
    let mut s = 0;
    for g in groups.iter_mut() {
        let n = g.tri_n as usize;
        g.tri_first = tri;
        for st in &strips[s..s + n] {
            tri += st.ks.len().saturating_sub(2) as u32;
            if !new {
                continue;
            }
            for j in 0..st.ks.len().saturating_sub(2) {
                let meta = (j as u32 & 1) | (st.wind.is_some() as u32) << 1 | (st.wind.unwrap_or(0) & 0xffff) << 16;
                reg.tris.push([vbase + st.ks[j], vbase + st.ks[j + 1], vbase + st.ks[j + 2], meta]);
            }
        }
        g.tri_n = tri - g.tri_first;
        s += n;
    }
    reg.meshes.push(m);
    reg.meshes.len() as u32 - 1
}

/// DL_TIES_MERGE=all: instances of a model with several blended groups share draws too (their groups then draw
/// instance by instance per group, not instance by instance).
fn merge_all() -> bool {
    static M: OnceLock<bool> = OnceLock::new();
    *M.get_or_init(|| std::env::var_os("DL_TIES_MERGE").is_some_and(|v| v == "all"))
}

/// Writes the material packets and markers of one instance, or adds it to the open run of the same mesh.
fn emit(out: &mut Out, id: u32, i: &Inst) {
    let reg = REG.lock().unwrap();
    let m = &reg.meshes[id as usize];
    let f = &mut out.ties;
    let ib = f.inst.len() as u32;
    let mut rec = [0u32; 28];
    for r in 0..6 {
        rec[r * 4..r * 4 + 4].copy_from_slice(&i.rows[r]);
    }
    rec[24] = f.colors.len() as u32;
    rec[25] = if i.bfc { 0x8000_0000 | (i.rows[5][2] & 0xffff) } else { 0 };
    f.inst.push(rec);
    f.colors.extend_from_slice(&i.colors);
    if let Some((end, mid, bs)) = &f.open {
        if *end == out.qs.len() && *mid == id && (m.mergeable || merge_all()) {
            for &b in bs {
                f.batches[b as usize].inst_n += 1;
            }
            return;
        }
    }
    out.seg(1);
    let mut bs = Vec::with_capacity(m.groups.len());
    for g in &m.groups {
        out.qs.extend_from_slice(&g.ad);
        let b = out.ties.batches.len() as u32;
        out.ties.batches.push(Batch { gen: reg.gen, tri_first: g.tri_first, tri_n: g.tri_n, inst_first: ib, inst_n: 1 });
        // NLOOP 0, PRE with the strips' PRIM, REGS = magic | batch
        out.qs.push(1u128 << 46 | ((g.prim & 0x7ff) as u128) << 47 | ((MAGIC | b as u64) as u128) << 64);
        bs.push(b);
    }
    out.ties.open = Some((out.qs.len(), id, bs));
}

/// One tainted run on a saved copy of VU1: identity matrix, row 4 x = `f`, y = 0x80, colour k = k. The chain it kicks.
fn taint(vu: &mut Vu1, top: u32, itop: u32, f: f32, n: usize) -> Result<Vec<u128>, &'static str> {
    let data = vu.data.clone();
    let (vf, vi, acc, tpc, err) = (vu.vf, vu.vi, vu.acc, vu.tpc, vu.last_err.clone());
    let base = (vu.vi[3] & 0x3ff) as usize;
    let one = 1.0f32.to_bits();
    let rows = [[one, 0, 0, 0], [0, one, 0, 0], [0, 0, one, 0], [0, 0, 0, one]];
    for (r, row) in rows.iter().enumerate() {
        vu.data[(base + r) & 0x3ff] = *row;
    }
    vu.data[(base + 4) & 0x3ff][0] = f.to_bits();
    vu.data[(base + 4) & 0x3ff][1] = 0x80;
    for k in 0..n {
        vu.data[(base + 6 + k) & 0x3ff] = [k as u32, 0x5a, 0xa5, 0x80];
    }
    let mut o = Out::default();
    let r = vu.run(0x00, top, itop, &mut o);
    o.flush_kicks(&vu.data);
    vu.data = data;
    (vu.vf, vu.vi, vu.acc, vu.tpc, vu.last_err) = (vf, vi, acc, tpc, err);
    if r.is_err() || o.stats.bad_xgkick != 0 {
        return Err("tainted run failed");
    }
    Ok(o.qs)
}

/// A parsed chain.
struct Chain {
    items: Vec<Item>,
    len: u32,
}

/// Model-space data of a slot of a tainted run: colour tag, (x, y, z, s, t, q), ADC.
type Slot = (u32, [f32; 6], bool);

enum Item {
    Ad(Vec<u128>),
    Strip { off: u32, prim: u64, slots: Vec<Slot> },
}

fn slot(st: u128, rgba: u128, xyz: u128) -> Slot {
    let w = |q: u128, k: u32| (q >> (32 * k)) as u32;
    let p = [w(xyz, 0) as i32 as f32 / 16.0, w(xyz, 1) as i32 as f32 / 16.0, w(xyz, 2) as i32 as f32 / 16.0,
        f32::from_bits(w(st, 0)), f32::from_bits(w(st, 1)), f32::from_bits(w(st, 2))];
    (w(rgba, 0), p, w(xyz, 3) & 0x8000 != 0)
}

fn parse(qs: &[u128]) -> Result<Chain, &'static str> {
    let mut items = Vec::new();
    let mut i = 0;
    loop {
        let Some(&t) = qs.get(i) else { return Err("chain without EOP") };
        let nloop = (t & 0x7fff) as usize;
        let eop = (t >> 15) & 1 != 0;
        let pre = (t >> 46) & 1 != 0;
        let prim = ((t >> 47) & 0x7ff) as u64;
        let flg = ((t >> 58) & 3) as u32;
        let nreg = ((t >> 60) & 15) as u32;
        let regs = (t >> 64) as u64;
        if nloop == 0 {
            i += 1;
        } else if flg == 0 && nreg == 1 && regs & 0xf == 0xe {
            let Some(q) = qs.get(i..i + 1 + nloop) else { return Err("short A+D packet") };
            let mut v = q.to_vec();
            v[0] &= !(1u128 << 15);
            items.push(Item::Ad(v));
            i += 1 + nloop;
        } else if flg == 0 && nreg == 3 && regs & 0xfff == 0x412 && pre {
            let Some(q) = qs.get(i + 1..i + 1 + 3 * nloop) else { return Err("short strip") };
            let slots = q.chunks_exact(3).map(|v| slot(v[0], v[1], v[2])).collect();
            items.push(Item::Strip { off: i as u32, prim, slots });
            i += 1 + 3 * nloop;
        } else {
            return Err("unknown GIF tag in the chain");
        }
        if eop {
            return Ok(Chain { items, len: i as u32 });
        }
    }
}

/// Builds the mesh of the model now in VU1 memory (state at the start of an instance run).
fn build(vu: &mut Vu1, top: u32, itop: u32, table: bool, colors: usize) -> Result<Mesh, &'static str> {
    // the tags go where the game unpacked this instance's colours (more would overwrite the model or the other buffers)
    let n = colors.min(MAX_COLORS);
    let a = parse(&taint(vu, top, itop, 0.0, n)?)?;
    let b = parse(&taint(vu, top, itop, 1.0, n)?)?;
    let c = parse(&taint(vu, top, itop, 0.5, n)?)?;
    if a.len != b.len || a.items.len() != b.items.len() || a.len != c.len || a.items.len() != c.items.len() {
        return Err("layout depends on the morph factor");
    }
    // back-face table: data[30].x strips, data[31 + k] = (end, -, tag offset, winding), offsets from the output buffer
    let mut wind = HashMap::new();
    if table {
        let nt = (vu.data[30][0] & 0xffff) as usize;
        for k in 0..nt.min(64) {
            let e = vu.data[(31 + k) & 0x3ff];
            wind.insert(e[2] & 0xffff, e[3] & 0xffff);
        }
    }
    let mut v: Vec<Option<[f32; 9]>> = Vec::new();
    let mut groups: Vec<Group> = Vec::new();
    let mut strips = Vec::new();
    let mut ad: Option<Vec<u128>> = None;
    let mut blend = false;
    for ((ia, ib), ic) in a.items.iter().zip(&b.items).zip(&c.items) {
        match (ia, ib, ic) {
            (Item::Ad(x), Item::Ad(y), Item::Ad(z)) => {
                if x != y || x != z {
                    return Err("A+D depends on the morph factor");
                }
                ad = Some(x.clone());
            }
            (Item::Strip { off, prim, slots: sa }, Item::Strip { prim: pb, slots: sb, .. }, Item::Strip { slots: sc, .. }) => {
                if prim != pb || sa.len() != sb.len() || sa.len() != sc.len() {
                    return Err("strip depends on the morph factor");
                }
                if prim & 7 != 4 {
                    return Err("not a triangle strip");
                }
                if prim & 8 == 0 {
                    return Err("flat shaded strip");
                }
                blend |= prim & 0x40 != 0;
                let mut ks = Vec::with_capacity(sa.len());
                for ((x, y), z) in sa.iter().zip(sb).zip(sc) {
                    let k = x.0 as usize;
                    if x.0 != y.0 || x.0 != z.0 || k >= n {
                        return Err("colour tag lost");
                    }
                    if x.2 || y.2 {
                        return Err("ADC in the tainted run");
                    }
                    let (d, p1) = (&x.1, &y.1);
                    let p = [p1[0] - d[0], p1[1] - d[1], p1[2] - d[2]];
                    // linear in the factor: the half-way run agrees within the 12.4 step
                    if (0..3).any(|l| (d[l] + 0.5 * p[l] - z.1[l]).abs() > 0.13) {
                        return Err("morph is not linear");
                    }
                    if d[3..] != p1[3..] {
                        return Err("STQ depends on the morph factor");
                    }
                    let rec = [d[0], d[1], d[2], p[0], p[1], p[2], d[3], d[4], d[5]];
                    if v.len() <= k {
                        v.resize(k + 1, None);
                    }
                    match v[k] {
                        Some(o) if o != rec => return Err("one colour index, two vertices"),
                        _ => v[k] = Some(rec),
                    }
                    ks.push(k as u32);
                }
                if ad.is_some() || groups.last().is_none_or(|g| g.prim != *prim) {
                    groups.push(Group { ad: ad.take().unwrap_or_default(), prim: *prim, tri_first: 0, tri_n: 0 });
                }
                groups.last_mut().unwrap().tri_n += 1;
                strips.push(Strip { off: *off, ks, wind: wind.get(off).copied() });
            }
            _ => return Err("layout depends on the morph factor"),
        }
    }
    if strips.is_empty() {
        return Err("no strips");
    }
    let ncolors = v.len() as u32;
    let v = v.into_iter().map(|x| x.unwrap_or([0.0; 9])).collect();
    Ok(Mesh { mergeable: groups.len() == 1 || !blend, groups, strips, ncolors, chain_len: a.len, v })
}

/// The vertex as the GPU computes it (f32): X, Y (12.4 units, not truncated), Z (GS integer), S, T, Q.
pub fn vertex(rows: &[[u32; 4]; 6], v: &[f32; 9]) -> ([f32; 2], u32, [f32; 3]) {
    let r = |i: usize, l: usize| f32::from_bits(rows[i][l]);
    let f = r(4, 0);
    let p = [v[0] + v[3] * f, v[1] + v[4] * f, v[2] + v[5] * f];
    let c: [f32; 4] = std::array::from_fn(|l| r(3, l) + r(0, l) * p[0] + r(1, l) * p[1] + r(2, l) * p[2]);
    let q = 1.0 / c[3];
    let z = ((ftoi4(c[2] * q) >> 4) as u32) & 0xff_ffff;
    ([16.0 * (c[0] * q), 16.0 * (c[1] * q)], z, [v[6] * q, v[7] * q, v[8] * q])
}

pub fn ftoi4(x: f32) -> i32 {
    let t = x * 16.0;
    if t.is_nan() { 0 } else { t.clamp(i32::MIN as f32, i32::MAX as f32) as i32 }
}

/// Back-face decision for triangle j of a strip (corners in strip order, 12.4 integers) as the program's ADC: the
/// MAC sign / zero bits (0x20 / 0x02) of the cross product's z, alternate triangles reversed, against `want`.
pub fn culled(a: [i32; 2], b: [i32; 2], c: [i32; 2], odd: bool, want: u32) -> bool {
    let f = |p: [i32; 2]| [p[0] as f32 / 16.0, p[1] as f32 / 16.0];
    let (a, b, c) = (f(a), f(b), f(c));
    let u = [b[0] - a[0], b[1] - a[1]];
    let w = [c[0] - b[0], c[1] - b[1]];
    let z = if odd { w[0] * u[1] - w[1] * u[0] } else { u[0] * w[1] - u[1] * w[0] };
    let mac = if z == 0.0 { 0x02 } else if z < 0.0 { 0x20 } else { 0 };
    mac == want
}

/// Check mode: the real run's chain against the native vertices.
fn compare(ck: &mut Check, id: u32, i: &Inst, real: &[u128]) {
    let reg = REG.lock().unwrap();
    let m = &reg.meshes[id as usize];
    ck.runs += 1;
    // the live game: a report every 20000 checked runs (about 10-30 s)
    if ck.runs % 20000 == 0 {
        eprintln!("ties check: {}", ck.report());
    }
    if real.len() < m.chain_len as usize {
        ck.struct_bad += 1;
        return;
    }
    let w = |q: u128, k: u32| (q >> (32 * k)) as u32;
    let fog = ((ftoi4(f32::from_bits(i.rows[5][3])) >> 4) as u32) & 0xff;
    for s in &m.strips {
        let mut xy = Vec::with_capacity(s.ks.len());
        for (j, &k) in s.ks.iter().enumerate() {
            let o = s.off as usize + 1 + 3 * j;
            let (st, rgba, xyz) = (real[o], real[o + 1], real[o + 2]);
            let (p, z, stq) = vertex(&i.rows, &m.v[k as usize]);
            ck.verts += 1;
            let (rx, ry) = (w(xyz, 0) as i32, w(xyz, 1) as i32);
            let e = (p[0] - rx as f32).abs().max((p[1] - ry as f32).abs());
            if e <= 1.0 {
                ck.xy += 1;
            }
            if e.is_finite() {
                ck.worst_xy = ck.worst_xy.max(e);
            }
            let rz = (w(xyz, 2) >> 4) & 0xff_ffff;
            if rz == z {
                ck.z += 1;
            } else {
                ck.worst_z = ck.worst_z.max((rz as i64 - z as i64).abs());
            }
            let rs = [f32::from_bits(w(st, 0)), f32::from_bits(w(st, 1)), f32::from_bits(w(st, 2))];
            let es = (0..3).map(|l| (rs[l] - stq[l]).abs() / rs[l].abs().max(1e-3)).fold(0.0f32, f32::max);
            if es <= 1e-4 {
                ck.stq += 1;
            }
            if es.is_finite() {
                ck.worst_stq = ck.worst_stq.max(es);
            }
            let rc = (w(rgba, 0) & 0xff) | (w(rgba, 1) & 0xff) << 8 | (w(rgba, 2) & 0xff) << 16 | (w(rgba, 3) & 0xff) << 24;
            if rc == i.colors[k as usize] {
                ck.rgba += 1;
            }
            if (w(xyz, 3) >> 4) & 0xff == fog {
                ck.fog += 1;
            }
            xy.push(([rx, ry], w(xyz, 3) & 0x8000 != 0));
        }
        for j in 0..s.ks.len().saturating_sub(2) {
            ck.tris += 1;
            let real_adc = xy[j + 2].1;
            ck.adc_set += real_adc as u64;
            let mine = i.bfc && s.wind.is_some_and(|wd| culled(xy[j].0, xy[j + 1].0, xy[j + 2].0, j & 1 != 0, (i.rows[5][2] ^ wd) & 0xffff));
            if real_adc == mine {
                ck.adc += 1;
            }
        }
    }
}

impl Check {
    pub fn report(&self) -> String {
        let p = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        let mut fb: Vec<_> = self.fallback.iter().collect();
        fb.sort_by(|a, b| b.1.cmp(a.1));
        format!(
            "ties check: {} runs ({} layout differs, {} register states differ), {} vertices: XY within 1/16 px {:.2}% (worst {:.3} px), Z {:.2}% (worst {}), STQ {:.2}% (worst rel {:.1e}), RGBA {:.2}%, fog {:.2}%; {} triangles ({} culled by VU1): ADC {:.2}%; VU1 fallbacks {:?}",
            self.runs, self.struct_bad, self.regs_bad, self.verts,
            p(self.xy, self.verts), self.worst_xy / 16.0, p(self.z, self.verts), self.worst_z,
            p(self.stq, self.verts), self.worst_stq, p(self.rgba, self.verts), p(self.fog, self.verts),
            self.tris, self.adc_set, p(self.adc, self.tris), fb
        )
    }
}
