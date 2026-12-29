//! Software GS for the GS-full mode (draws the game's own GIF output: all three paths).
//!
//! Front end (this file, serial): GIF parsing (PACKED / REGLIST / IMAGE), registers, host->local uploads
//! (deferred until something reads them, as in the prototype), local->local copies, CLUT loads, vertex
//! queue and primitive assembly. Everything that touches GS memory is queued (`gs_queue`) and runs on a
//! back-end thread; prims are rasterised in parallel (`gs_raster`). Call `finish` before looking at memory.
//!
//! Semantics are those of the gsfull prototype (<dev>/scratch_gsfull/gsfull/src/gs.rs, see
//! <dev>/scratch_gsfull/GSFULL.md): frame buffers and textures live in the 4 MB local memory with the
//! real swizzles; z buffers are separate 1024x1024 planes keyed by (ZBP, FBW) [I: prototype model, not
//! stored in local memory]. The parallel renderer is proven identical (local memory and z planes, every
//! field) to the prototype on recorded fields: <dev>/scratch_play_gs (`gsbench`, GSBENCH.md).
use super::gs_mem::{clut_read, luts, put, rd_px, span, trx_advance, unpack_col, wr_px, Trx, VRAM_SIZE};
use super::gs_queue::{Queue, RasterStats};
use super::gs_raster::{Ctx, Prim};
use std::collections::{HashMap, VecDeque};

mod texname;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Vtx {
    pub x: u16,
    pub y: u16,
    pub z: u32,
    pub rgba: [u8; 4],
    pub q: f32,
    pub s: f32,
    pub t: f32,
    pub u: u16,
    pub v: u16,
    pub f: u8,
}

#[derive(Default)]
struct Tag {
    nloop: u32,
    flg: u32,
    nreg: u32,
    regs: u64,
    j: u32,
}

struct Pend {
    bb: u64,
    pos: u64,
    rr: u64,
    lo: u32,
    hi: u32,
    data: Vec<u128>,
}
/// GS registers a GPU draw depends on (both contexts), in this order; `at` (the PRIM attributes) is element 0.
pub const CAP_REGS: [usize; 31] = [
    0x06, 0x07, 0x08, 0x09, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x34, 0x35, 0x36, 0x37, 0x1c, 0x3b, 0x3d, 0x40, 0x41, 0x42,
    0x43, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e,
];

/// One field's primitives for the GPU renderer: (prim type, vertices, state index) and the distinct consecutive states.
/// DL_VWATCH=lo,hi (hex blocks): log uploads / copies / alpha-writing draws touching these blocks (field from WFIELD).
pub static WFIELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCH_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn watch() -> Option<(u32, u32)> {
    static W: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        let v = std::env::var("DL_VWATCH").ok()?;
        let (a, b) = v.split_once(',')?;
        Some((u32::from_str_radix(a.trim_start_matches("0x"), 16).ok()?, u32::from_str_radix(b.trim_start_matches("0x"), 16).ok()?))
    })
}
pub static TEX_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static TEX_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static TEX_DECODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy)]
pub struct FieldTiming {
    pub field: u64,
    pub ee_start: std::time::Instant,
    pub ee_ready: std::time::Instant,
    pub vif_start: std::time::Instant,
    pub vif_done: std::time::Instant,
    pub gs_start: std::time::Instant,
    pub capture_ready: std::time::Instant,
    pub gs_work_ns: u64,
    pub gs_cycles: u64,
    pub gs_publish_wait_ns: u64,
    pub vif_cycles: u64,
}

#[derive(Default)]
pub struct Capture {
    pub suppress_present: bool,
    /// 1-based number of the EE field this capture ends (downloads of the fields <= seq are in it)
    pub seq: u64,
    pub field_timing: Option<FieldTiming>,
    pub gif_dump: Option<GifDump>,
    pub main_fbp: Option<u32>,
    /// GS -> memory downloads met in hw_only mode (BITBLTBUF, TRXPOS, TRXREG, EE address, qwc): VRAM here does not
    /// hold the render targets, the GPU renderer reads them (hw.rs).
    pub downloads: Vec<(u64, u64, u64, u32, u32)>,
    /// Host -> local PSMCT32 transfers into the main target (BITBLTBUF, TRXPOS, TRXREG, qwords): the front end's
    /// pre-rendered backdrop is uploaded into the frame buffer every field; the GPU target gets them before the draws.
    pub uploads: Vec<(u64, u64, u64, Vec<u128>, usize)>,
    pub states: Vec<[u64; 33]>,
    pub prims: Vec<(u8, [Vtx; 3], u32)>,
    /// First prim of the last field's HUD (drawn after its last PATH1 segment); None: no world drawn in that field.
    pub hud_start: Option<usize>,
    /// First prim of the last field and the prim ranges its PATH1 segments drew (VU1: the world, a menu's 3D models)
    pub field_start: usize,
    pub path1: Vec<(usize, usize)>,
    /// The game's open menu screen (FieldIn::ui); None: not known
    pub ui: Option<u32>,
    /// Textures decoded for this field. A negative state index means no decoded texture.
    /// A GPU main-target read keeps its TEX registers and uses the GPU target directly.
    pub textures: Vec<std::sync::Arc<Tex>>,
    pub state_tex: Vec<i32>,
    tex_index: HashMap<u64, i32>,
    // (destination block, width, height, primitive count) of the last indexed upload at the origin.
    indexed_upload: Option<(u32, u32, u32, usize)>,
    /// Native ties (DL_NATIVE_TIES) of the fields in this capture, and their markers: (first prim after it, state, batch).
    pub ties: super::ties::TieField,
    pub tie_marks: Vec<(u32, u32, u32)>,
}

impl Capture {
    pub fn clear(&mut self) {
        self.suppress_present = false;
        self.field_timing = None;
        self.gif_dump = None;
        self.main_fbp = None;
        self.downloads.clear();
        self.uploads.clear();
        self.states.clear();
        self.prims.clear();
        self.hud_start = None;
        self.field_start = 0;
        self.path1.clear();
        self.ui = None;
        self.textures.clear();
        self.state_tex.clear();
        self.tex_index.clear();
        self.indexed_upload = None;
        self.ties.clear();
        self.tie_marks.clear();
    }
}

/// Raw input associated with the one field selected for a window capture.
pub struct GifDump {
    pub field: u64,
    pub qwords: Vec<u128>,
    pub segments: Vec<(u32, u8, u8)>,
}

pub type TextureLevels = Vec<(u32, u32, Vec<u8>)>;

/// A decoded texture: TEX0 (no CLD), TEXA, content key, levels 0..=MXL (width, height, RGBA8).
pub struct Tex {
    pub tex0: u64,
    pub texa: u64,
    pub key: u64,
    pub levels: TextureLevels,
    /// PSMT8H only: the 256 palette entries (RGBA8) at draw time. A texture of this format that lies in a render target is
    /// read by the GPU renderer from the target's alpha byte through this palette (hw.rs); `levels` has no use there.
    pub clut: Vec<[u8; 4]>,
    pub pcsx2_replacement: Option<super::pcsx2_textures::Replacement>,
    /// Decoded GS texels for a replacement whose clamp region exceeds TEX0.TW/TH.
    pub pcsx2_extended: Option<TextureLevels>,
}

const TEXTURE_CACHE_CAPACITY: usize = 8192;

struct CachedTexture {
    texture: std::sync::Arc<Tex>,
    referenced: bool,
}

#[derive(Default, Clone, Debug)]
pub struct GsStats {
    pub qw_in: u64,
    pub prims: [u64; 8],
    pub tris_drawn: u64,
    pub sprites_drawn: u64,
    pub up_qw: u64,
    pub up_flushed_qw: u64,
    pub up_deferred: u64,
    pub up_direct_qw: u64,
    pub clut_loads: u64,
    pub local_copies: u64,
    pub local_copy_px: u64,
    pub ctx_builds: u64,
}

pub struct Gs {
    // Declared first so it is dropped first: its back-end thread holds pointers into `vram` and the z planes.
    queue: Queue,
    vram: Vec<u8>,
    pub r: [u64; 0x80],
    tag: Tag,
    rgbaq: ([u8; 4], f32),
    st: (f32, f32),
    packed_q: f32,
    uv: (u16, u16),
    fog: u8,
    vq: [Vtx; 3],
    nvq: usize,
    trx: Trx,
    /// PSMCT24 / PSMZ24 host->local bytes not yet regrouped (`image`): 3-byte pixels straddle qwords.
    ct24: Vec<u8>,
    ct24_px: usize,
    /// The running host -> local transfer is recorded in `Capture::uploads`.
    cap_up: bool,
    pend: Vec<Pend>,
    pend_bits: Vec<u64>,
    pend_gen: u64,
    /// Deadlocked GPU-GS: bumped whenever uploads are applied to local memory (texture cache key).
    pub vram_writes: u64,
    pend_seen: u64,
    deferring: bool,
    clut_off: usize,
    cbp0: u32,
    cbp1: u32,
    clut_ver: u64,
    zplanes: Vec<Box<[u32]>>,
    zkeys: Vec<(u32, u32)>,
    /// GIF path (1-3) and VU1 program of the data being fed; only used by `hud_squeeze` / `skip_prog`.
    pub path: u8,
    pub hud: bool,
    pub prog: u8,
    pub stats: GsStats,
    /// Defer host->local uploads until something reads them (prototype default).
    pub lazy: bool,
    span_cache: HashMap<u64, (u32, u32)>,
    trx_span: Option<(u64, u64, u64, u32, u32)>,
    /// fbp (blocks) -> (fbw, psm, scissor x1+1, scissor y1+1) of the last prim drawn there.
    pub fb_info: HashMap<u32, (u32, u32, u32, u32)>,
    last_fb_info: Option<(u32, (u32, u32, u32, u32))>,
    /// Prototype widescreen HUD rule (GSFULL_HUDSQ / GSFULL_HUDMASK): 1.0 = off.
    pub hud_squeeze: f32,
    /// Deadlocked GPU-GS work: when set, every primitive is also recorded with a snapshot of its GS state.
    pub capture: Option<Capture>,
    /// Batch index base of the field being fed (native tie markers carry field-relative indices).
    pub tie_base: u32,
    /// GPU renderer mode: prims are captured, not rasterized (uploads, copies and CLUT loads still update VRAM).
    pub hw_only: bool,
    /// GS -> memory downloads read so far (EE address, bytes), for the host to write into EE RAM at the vblank.
    pub downloads: Vec<(u32, Vec<u8>)>,
    /// A register the capture snapshots changed since the last captured prim.
    cap_dirty: bool,
    cap_texture_version: (u64, u64),
    skip_target_snapshot: bool,
    /// Write generation of each VRAM block (bumped at every transfer start) and the decoded-texture cache keyed on it.
    blk_gen: Vec<u32>,
    upload_epoch: u64,
    tex_cache: HashMap<u64, CachedTexture>,
    tex_cache_order: VecDeque<u64>,
    /// Mirror of the GS CLUT buffer (filled at CLUT-load time, as the GS does; VRAM may be reused afterwards).
    clut_mirror: Vec<[u8; 4]>,
    clut_hash: u64,
    /// Per level span (bp, n): last generation sum and the content hash of its bytes then.
    span_memo: HashMap<(u32, u32), (u64, u64, u64)>,
    pub tex_misses: u64,
    pub tex_evictions: u64,
    pub hud_mask: u32,
    /// Skip draws of one VU1 program (prototype GSFULL_NOMOBY = Some(11)).
    pub skip_prog: Option<u8>,
    ctx_dirty: bool,
    cur: Ctx,
    cur_tex: Option<(u32, u32)>,
    rstats: RasterStats,
}

impl Gs {
    /// `vram` is the 4 MB local memory image (e.g. a savestate's GS.bin). `threads`: raster workers
    /// (0 = draw synchronously on the caller's thread, 1 = one back-end thread, n = back end + n workers).
    pub fn new(mut vram: Vec<u8>, threads: usize) -> Gs {
        assert_eq!(vram.len(), VRAM_SIZE);
        let queue = Queue::new(vram.as_mut_ptr(), threads);
        Gs {
            queue,
            vram,
            r: [0; 0x80],
            tag: Tag::default(),
            rgbaq: ([0x80; 4], 1.0),
            st: (0.0, 0.0),
            packed_q: 1.0,
            uv: (0, 0),
            fog: 0,
            vq: [Vtx::default(); 3],
            nvq: 0,
            trx: Trx::default(),
            ct24: Vec::new(),
            ct24_px: 0,
            cap_up: false,
            pend: Vec::new(),
            pend_bits: vec![0; 16384 / 64 + 1],
            pend_gen: 0,
            vram_writes: 0,
            pend_seen: 0,
            deferring: false,
            clut_off: 0,
            cbp0: 0,
            cbp1: 0,
            clut_ver: 1,
            zplanes: Vec::new(),
            zkeys: Vec::new(),
            path: 0,
            hud: false,
            prog: 0,
            stats: GsStats::default(),
            lazy: true,
            span_cache: HashMap::new(),
            trx_span: None,
            fb_info: HashMap::new(),
            last_fb_info: None,
            hud_squeeze: 1.0,
            capture: None,
            tie_base: 0,
            hw_only: false,
            downloads: Vec::new(),
            cap_dirty: true,
            cap_texture_version: (0, 0),
            skip_target_snapshot: std::env::var_os("DL_GS_SKIP_TARGET_SNAPSHOT").is_some_and(|v| v == "1"),
            blk_gen: vec![0; 16384],
            upload_epoch: 0,
            tex_cache: HashMap::new(),
            tex_cache_order: VecDeque::new(),
            clut_mirror: vec![[0; 4]; 512],
            clut_hash: 0,
            span_memo: HashMap::new(),
            tex_misses: 0,
            tex_evictions: 0,
            hud_mask: 0xc,
            skip_prog: None,
            ctx_dirty: true,
            cur: Ctx::default(),
            cur_tex: None,
            rstats: RasterStats::default(),
        }
    }

    /// The 4 MB local memory image stored in a p2s.py savestate's GS.bin.
    pub fn load_vram(path: &str) -> Option<Vec<u8>> {
        let d = std::fs::read(path).ok()?;
        (d.len() == 425 + VRAM_SIZE + 84).then(|| d[425..425 + VRAM_SIZE].to_vec())
    }

    /// Wait until everything fed so far is drawn.
    pub fn finish(&mut self) {
        self.rstats = self.queue.sync();
    }

    /// Rasteriser statistics as of the last `finish`.
    pub fn raster_stats(&self) -> &RasterStats {
        &self.rstats
    }

    /// GS local memory (after `finish`).
    pub fn vram(&mut self) -> &[u8] {
        self.finish();
        &self.vram
    }

    // ---------------- GIF ----------------

    pub fn gif(&mut self, q: u128) {
        self.stats.qw_in += 1;
        if self.tag.nloop == 0 {
            let nloop = (q & 0x7fff) as u32;
            let pre = (q >> 46) & 1 != 0;
            let prim = ((q >> 47) & 0x7ff) as u64;
            let flg = ((q >> 58) & 3) as u32;
            let nreg = ((q >> 60) & 0xf) as u32;
            self.tag = Tag { nloop, flg, nreg: if nreg == 0 { 16 } else { nreg }, regs: (q >> 64) as u64, j: 0 };
            if pre && flg == 0 {
                self.reg(0, prim);
            }
            if nloop == 0 && (q >> 96) as u64 == super::ties::MAGIC >> 32 {
                self.tie_marker((q >> 64) as u32);
            }
            return;
        }
        match self.tag.flg {
            0 => {
                let d = (self.tag.regs >> (4 * self.tag.j)) & 0xf;
                self.packed(d as u8, q);
                self.next_reg();
            }
            1 => {
                for half in [q as u64, (q >> 64) as u64] {
                    if self.tag.nloop == 0 {
                        break;
                    }
                    let d = (self.tag.regs >> (4 * self.tag.j)) & 0xf;
                    if d < 0xe {
                        self.reg(d as u8, half);
                    }
                    self.next_reg();
                }
            }
            _ => {
                self.image(q);
                self.tag.nloop -= 1;
            }
        }
    }

    /// Feed a contiguous GIF segment, specializing the common packed ST/RGBAQ/XYZF2 loop.
    pub fn gif_slice(&mut self, mut qs: &[u128]) {
        while let Some((&q, rest)) = qs.split_first() {
            if self.tag.nloop != 0 && self.tag.flg == 0 && self.tag.nreg == 3
                && self.tag.regs & 0xfff == 0x412 && self.tag.j == 0 && qs.len() >= 3
            {
                let loops = (self.tag.nloop as usize).min(qs.len() / 3);
                let (packed, remaining) = qs.split_at(loops * 3);
                for vertex in packed.chunks_exact(3) {
                    self.packed(2, vertex[0]);
                    self.packed(1, vertex[1]);
                    self.packed(4, vertex[2]);
                }
                self.stats.qw_in += packed.len() as u64;
                self.tag.nloop -= loops as u32;
                qs = remaining;
            } else if self.tag.nloop != 0 && self.tag.flg >= 2
                && !matches!((self.r[0x50] >> 56) & 0x3f, 0x01 | 0x31)
            {
                let len = (self.tag.nloop as usize).min(qs.len());
                let (image, remaining) = qs.split_at(len);
                if !Self::skip_image() && self.r[0x53] & 3 == 0 {
                    self.image_pixels(image);
                }
                self.stats.qw_in += len as u64;
                self.tag.nloop -= len as u32;
                qs = remaining;
            } else {
                self.gif(q);
                qs = rest;
            }
        }
    }

    #[inline]
    fn next_reg(&mut self) {
        self.tag.j += 1;
        if self.tag.j == self.tag.nreg {
            self.tag.j = 0;
            self.tag.nloop -= 1;
        }
    }

    #[inline]
    fn packed(&mut self, d: u8, q: u128) {
        let lo = q as u64;
        match d {
            0 => self.reg(0, lo & 0x7ff),
            1 => {
                let c = |s: u32| ((q >> s) & 0xff) as u8;
                self.rgbaq = ([c(0), c(32), c(64), c(96)], self.packed_q);
            }
            2 => {
                self.st = (f32::from_bits(q as u32), f32::from_bits((q >> 32) as u32));
                self.packed_q = f32::from_bits((q >> 64) as u32);
            }
            3 => self.uv = ((q & 0x3fff) as u16, ((q >> 32) & 0x3fff) as u16),
            4 => {
                let v = (q & 0xffff) as u64 | (((q >> 32) & 0xffff) as u64) << 16 | (((q >> 68) & 0xff_ffff) as u64) << 32 | (((q >> 100) & 0xff) as u64) << 56;
                self.reg(if (q >> 111) & 1 != 0 { 0x0c } else { 0x04 }, v);
            }
            5 => {
                let v = (q & 0xffff) as u64 | (((q >> 32) & 0xffff) as u64) << 16 | (((q >> 64) & 0xffff_ffff) as u64) << 32;
                self.reg(if (q >> 111) & 1 != 0 { 0x0d } else { 0x05 }, v);
            }
            0xa => self.fog = ((q >> 100) & 0xff) as u8,
            0xe => self.reg(((q >> 64) & 0x7f) as u8, lo),
            0xf => {}
            _ => self.reg(d, lo),
        }
    }

    fn reg(&mut self, a: u8, v: u64) {
        let a = a & 0x7f;
        match a {
            0x00 => {
                if self.r[0] != v {
                    self.r[0] = v;
                    self.ctx_dirty = true;
                    self.cap_dirty = true;
                }
                self.nvq = 0;
            }
            0x01 => self.rgbaq = ([v as u8, (v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8], f32::from_bits((v >> 32) as u32)),
            0x02 => self.st = (f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32)),
            0x03 => self.uv = ((v & 0x3fff) as u16, ((v >> 16) & 0x3fff) as u16),
            0x04 | 0x05 | 0x0c | 0x0d => {
                let f = a == 0x04 || a == 0x0c;
                if f {
                    self.fog = (v >> 56) as u8;
                }
                let vt = Vtx {
                    x: v as u16,
                    y: (v >> 16) as u16,
                    z: if f { ((v >> 32) & 0xff_ffff) as u32 } else { (v >> 32) as u32 },
                    rgba: self.rgbaq.0,
                    q: self.rgbaq.1,
                    s: self.st.0,
                    t: self.st.1,
                    u: self.uv.0,
                    v: self.uv.1,
                    f: self.fog,
                };
                self.kick(vt, a == 0x04 || a == 0x05);
            }
            0x0a => self.fog = (v >> 56) as u8,
            0x53 => {
                self.r[0x53] = v;
                self.trx = Trx::default();
                self.ct24.clear();
                self.ct24_px = 0;
                self.cap_up = false;
                self.deferring = false;
                match v & 3 {
                    0 => self.trx_start(),
                    2 => {
                        if let Some(cap) = self.capture.as_mut() {
                            cap.indexed_upload = None;
                        }
                        self.flush_all();
                        self.local_copy();
                    }
                    _ => {}
                }
            }
            0x54 => self.image_pixels(&[v as u128]),
            0x06 | 0x07 => {
                let (ver, off) = (self.clut_ver, self.clut_off);
                if self.r[a as usize] != v {
                    self.r[a as usize] = v;
                    self.ctx_dirty = true;
                    self.cap_dirty = true;
                }
                self.clut_load(v);
                if self.clut_ver != ver || self.clut_off != off {
                    self.ctx_dirty = true;
                    self.cap_dirty = true;
                }
            }
            0x16 | 0x17 => {
                let k = (a - 0x10) as usize;
                let m = (0x3fu64 << 20) | (!0u64 << 37);
                let t = (self.r[k] & !m) | (v & m);
                let (ver, off) = (self.clut_ver, self.clut_off);
                if self.r[k] != t {
                    self.r[k] = t;
                    self.ctx_dirty = true;
                    self.cap_dirty = true;
                }
                self.clut_load(t);
                if self.clut_ver != ver || self.clut_off != off {
                    self.ctx_dirty = true;
                    self.cap_dirty = true;
                }
            }
            _ => {
                if (a == 0x4c || a == 0x4d) && self.r[a as usize] != v && watch().is_some() {
                    let f = WFIELD.load(std::sync::atomic::Ordering::Relaxed);
                    if (11110..=11116).contains(&f) {
                        eprintln!("watch frame field {} reg {:#x} = {:#018x} (was {:#018x}) path {} prog {}", WFIELD.load(std::sync::atomic::Ordering::Relaxed), a, v, self.r[a as usize], self.path, self.prog);
                    }
                }
                if self.r[a as usize] != v {
                    self.r[a as usize] = v;
                    self.ctx_dirty = true;
                    self.cap_dirty = true;
                }
            }
        }
    }

    /// The capture's state index for a prim (or a tie marker) drawn now: snapshots the registers and decodes the texture
    /// when they changed.
    fn cap_state(&mut self, at: u64) -> u32 {
        let cap = self.capture.as_mut().unwrap();
        if self.cap_dirty || cap.states.is_empty() {
            self.cap_dirty = false;
            let mut st = [0u64; 33];
            st[0] = at;
            for (k, &r) in CAP_REGS.iter().enumerate() {
                st[k + 1] = self.r[r];
            }
            st[32] = self.r[0x4f];
            if cap.states.last() != Some(&st) {
                cap.states.push(st);
                cap.state_tex.push(-1);
            }
        }
        let mut si = cap.states.len() - 1;
        let previous_tex = cap.state_tex[si];
        let texture_version = (self.upload_epoch, self.clut_hash);
        // -2 marks a direct GPU read. There is no CPU texture version to update.
        if at & 0x10 != 0 && previous_tex != -2
            && (previous_tex == -1 || self.cap_texture_version != texture_version)
        {
            let ctx = ((at >> 9) & 1) as usize;
            let tx = self.r[0x06 + ctx];
            if self.skip_target_snapshot && self.hw_only && (tx >> 20) & 63 <= 1
                && cap.main_fbp.is_some_and(|fbp| tx & 0x3fff == u64::from(fbp * 32))
            {
                cap.state_tex[si] = -2;
            } else {
                let t = std::time::Instant::now();
                let tex = self.texture(ctx);
                TEX_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                TEX_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let cap = self.capture.as_mut().unwrap();
                let i = *cap.tex_index.entry(tex.key).or_insert_with(|| {
                    cap.textures.push(tex);
                    cap.textures.len() as i32 - 1
                });
                // Keep the previous state for primitives already captured with it.
                if previous_tex >= 0 && previous_tex != i {
                    cap.states.push(cap.states[si]);
                    cap.state_tex.push(i);
                    si += 1;
                } else {
                    cap.state_tex[si] = i;
                }
                self.cap_texture_version = texture_version;
            }
        }
        si as u32
    }

    /// A native tie marker (ties.rs): the batch is drawn here with the GS state of this point.
    fn tie_marker(&mut self, local: u32) {
        if self.capture.is_none() {
            return;
        }
        let at = self.attrs();
        let si = self.cap_state(at);
        let cap = self.capture.as_mut().unwrap();
        let at_prim = cap.prims.len() as u32;
        cap.tie_marks.push((at_prim, si, self.tie_base + local));
    }

    #[inline]
    fn kick(&mut self, v: Vtx, draw: bool) {
        let ty = (self.r[0] & 7) as u32;
        let need = match ty {
            0 => 1,
            1 | 2 | 6 => 2,
            3..=5 => 3,
            _ => {
                self.nvq = 0;
                return;
            }
        };
        self.vq[self.nvq] = v;
        self.nvq += 1;
        let n = self.nvq;
        if n < need {
            return;
        }
        let vs = [self.vq[0], if n > 1 { self.vq[1] } else { Vtx::default() }, if n > 2 { self.vq[2] } else { Vtx::default() }];
        match ty {
            2 => {
                self.vq[0] = self.vq[1];
                self.nvq = 1;
            }
            4 => {
                self.vq[0] = self.vq[1];
                self.vq[1] = self.vq[2];
                self.nvq = 2;
            }
            5 => {
                self.vq[1] = self.vq[2];
                self.nvq = 2;
            }
            _ => self.nvq = 0,
        }
        if draw {
            self.draw(ty, &vs);
        }
    }

    fn attrs(&self) -> u64 {
        if self.r[0x1a] & 1 != 0 { self.r[0] } else { (self.r[0] & 7) | (self.r[0x1b] & !7) }
    }

    // ---------------- local memory ----------------

    /// Pixels (x, y) in [0, w) x [0, h) of buffer (psm, bp, bw), row-major.
    /// A GS -> memory download (TRXDIR 1) at this point of the stream: `qwc` qwords for EE address `madr`.
    pub fn download(&mut self, madr: u32, qwc: u32) {
        let (bb, pos, rr) = (self.r[0x50], self.r[0x51], self.r[0x52]);
        let (sbp, sbw, spsm) = ((bb & 0x3fff) as u32, ((bb >> 16) & 0x3f) as u32, ((bb >> 24) & 0x3f) as u32);
        let (sx, sy) = ((pos & 0x7ff) as u32, ((pos >> 16) & 0x7ff) as u32);
        let (rw, rh) = ((rr & 0xfff) as u32, ((rr >> 32) & 0xfff) as u32);
        if self.hw_only {
            let Some(c) = self.capture.as_mut() else { return };
            // PSMT8 upload and PSMCT32 readback reinterpret the same local bytes. No GPU draw wrote them.
            let conversion = c.indexed_upload.take() == Some((sbp, rw * 2, rh * 2, c.prims.len()))
                && spsm == 0 && sx == 0 && sy == 0 && qwc * 4 == rw * rh;
            if !conversion {
                c.downloads.push((bb, pos, rr, madr, qwc));
                return;
            }
        }
        let px = self.read_px_rect(spsm, sbp, sbw, sx, sy, rw, rh);
        self.downloads.push((madr, pack_download(spsm, &px, qwc as usize * 16)));
    }

    /// Pixels of a rectangle, row by row (as `read_px` with an origin).
    pub fn read_px_rect(&mut self, psm: u32, bp: u32, bw: u32, x0: u32, y0: u32, w: u32, h: u32) -> Vec<u32> {
        self.flush_all();
        self.finish();
        let (m, l) = (self.vram.as_ptr(), luts());
        (0..w * h).map(|i| unsafe { rd_px(m, l, psm, bp, bw, x0 + i % w, y0 + i / w) }).collect()
    }

    pub fn read_px(&mut self, psm: u32, bp: u32, bw: u32, w: u32, h: u32) -> Vec<u32> {
        self.flush_all();
        self.finish();
        let (m, l) = (self.vram.as_ptr(), luts());
        (0..w * h).map(|i| unsafe { rd_px(m, l, psm, bp, bw, i % w, i / w) }).collect()
    }

    pub fn rd_px(&mut self, psm: u32, bp: u32, bw: u32, x: u32, y: u32) -> u32 {
        self.finish();
        unsafe { rd_px(self.vram.as_ptr(), luts(), psm, bp, bw, x, y) }
    }

    pub fn wr_px(&mut self, psm: u32, bp: u32, bw: u32, x: u32, y: u32, v: u32) {
        self.finish();
        unsafe { wr_px(self.vram.as_mut_ptr(), luts(), psm, bp, bw, x, y, v) }
    }

    fn skip_image() -> bool {
        static NOIMG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *NOIMG.get_or_init(|| std::env::var("DL_PROF_NOIMG").is_ok())
    }

    fn image(&mut self, q: u128) {
        if Self::skip_image() {
            return;
        }
        if self.r[0x53] & 3 != 0 {
            return;
        }
        // 24-bit pixels run across qword boundaries (3 qwords = 16 pixels), while the writers (`put`, `trx_advance`)
        // take whole pixels per qword: regroup the stream into qwords of 5 pixels (15 bytes, top byte unused).
        let bb = self.r[0x50];
        if matches!((bb >> 56) & 0x3f, 0x01 | 0x31) {
            self.ct24.extend_from_slice(&q.to_le_bytes());
            let rr = self.r[0x52];
            let total = (rr & 0xfff) as usize * ((rr >> 32) & 0xfff) as usize;
            let mut i = 0;
            loop {
                let n = 15.min(total.saturating_sub(self.ct24_px) * 3);
                if n == 0 || self.ct24.len() - i < n {
                    break;
                }
                let mut b = [0u8; 16];
                b[..n].copy_from_slice(&self.ct24[i..i + n]);
                i += n;
                self.ct24_px += n / 3;
                self.image_pixels(&[u128::from_le_bytes(b)]);
            }
            self.ct24.drain(..i);
            return;
        }
        self.image_pixels(&[q]);
    }

    fn image_pixels(&mut self, data: &[u128]) {
        if self.cap_up {
            if let Some(u) = self.capture.as_mut().and_then(|c| c.uploads.last_mut()) {
                u.3.extend_from_slice(data);
            }
        }
        self.stats.up_qw += data.len() as u64;
        if self.deferring {
            if let Some(p) = self.pend.last_mut() {
                p.data.extend_from_slice(data);
                return;
            }
        }
        let (bb, pos, rr) = (self.r[0x50], self.r[0x51], self.r[0x52]);
        let (lo, hi) = match self.trx_span {
            Some((b, p, r, lo, hi)) if b == bb && p == pos && r == rr => (lo, hi),
            _ => {
                let s = trx_blocks(bb, pos, rr);
                self.trx_span = Some((bb, pos, rr, s.0, s.1));
                s
            }
        };
        let t = self.trx;
        trx_advance(bb, rr, &mut self.trx, data.len());
        self.queue.direct(bb, pos, rr, t, data, lo, hi);
        self.stats.up_direct_qw += data.len() as u64;
    }

    fn trx_start(&mut self) {
        texname::bump();
        let (bb, pos, rr) = (self.r[0x50], self.r[0x51], self.r[0x52]);
        let (dbp, dbw, dpsm) = (((bb >> 32) & 0x3fff) as u32, ((bb >> 48) & 0x3f) as u32, ((bb >> 56) & 0x3f) as u32);
        let (dx, dy) = (((pos >> 32) & 0x7ff) as u32, ((pos >> 48) & 0x7ff) as u32);
        let (rw, rh) = ((rr & 0xfff) as u32, ((rr >> 32) & 0xfff) as u32);
        if let Some(cap) = self.capture.as_mut() {
            cap.indexed_upload = (dpsm == 0x13 && dx == 0 && dy == 0 && rw != 0 && rh != 0)
                .then_some((dbp, rw, rh, cap.prims.len()));
        }
        if rw == 0 || rh == 0 {
            return;
        }
        let (lo, hi) = trx_blocks(bb, pos, rr);
        self.invalidate_texture_blocks(lo, hi);
        if let Some((wlo, whi)) = watch() {
            if lo < whi && wlo < hi {
                eprintln!("watch upload field {} dbp {:#x} dbw {} dpsm {:#x} pos ({},{}) size {}x{} blocks {:#x}..{:#x}", WFIELD.load(std::sync::atomic::Ordering::Relaxed), dbp, dbw, dpsm, dx, dy, rw, rh, lo, hi);
            }
        }
        if let Some(c) = self.capture.as_mut() {
            let fbp = c.main_fbp.unwrap_or(super::MAIN_FBP);
            let mlo = fbp * 32;
            let mhi = mlo + super::MAIN_FBW * 32 * (super::main_height(fbp) / 32);
            if dpsm == 0 && lo < mhi && mlo < hi {
                c.uploads.push((bb, pos, rr, Vec::new(), c.prims.len()));
                self.cap_up = true;
            }
        }
        // Uploads into a render target go through at once; the rest wait until something reads them.
        let mut direct = !self.lazy;
        for c in 0..2 {
            let (flo, fhi) = self.fb_span(c);
            if lo < fhi && flo < hi {
                direct = true;
            }
        }
        if direct {
            self.flush(lo, hi);
            return;
        }
        self.pend.retain(|p| !(p.bb == bb && p.pos == pos && p.rr == rr));
        self.pend.push(Pend { bb, pos, rr, lo, hi, data: Vec::new() });
        self.pend_gen += 1;
        self.stats.up_deferred += 1;
        self.deferring = true;
        self.set_bits(lo, hi);
    }

    fn set_bits(&mut self, lo: u32, hi: u32) {
        for b in lo..hi.min(16384) {
            self.pend_bits[(b / 64) as usize] |= 1 << (b % 64);
        }
    }

    fn rebuild_bits(&mut self) {
        self.pend_bits.iter_mut().for_each(|w| *w = 0);
        let spans: Vec<(u32, u32)> = self.pend.iter().map(|p| (p.lo, p.hi)).collect();
        for (lo, hi) in spans {
            self.set_bits(lo, hi);
        }
    }

    fn any_pending(&self, lo: u32, hi: u32) -> bool {
        if self.pend.is_empty() {
            return false;
        }
        let hi = hi.min(16384);
        let mut b = lo;
        while b < hi {
            let w = self.pend_bits[(b / 64) as usize];
            if w >> (b % 64) != 0 {
                let nb = b + (w >> (b % 64)).trailing_zeros();
                return nb < hi;
            }
            b = (b / 64 + 1) * 64;
        }
        false
    }

    /// Block range of the render target of context `c` (its scissored rows).
    fn fb_span(&self, c: usize) -> (u32, u32) {
        let fr = self.r[0x4c + c];
        let sc = self.r[0x40 + c];
        let fbp = (fr & 0x1ff) as u32;
        let fbw = ((fr >> 16) & 0x3f) as u32;
        let rows = ((sc >> 48) & 0x7ff) as u32 / 32 + 1;
        (fbp * 32, fbp * 32 + rows * fbw.max(1) * 32)
    }

    /// Apply the deferred uploads that touch blocks [lo, hi) (and those they overlap), in order.
    fn flush(&mut self, lo: u32, hi: u32) {
        self.vram_writes += 1;
        let hit = |p: &Pend, lo: u32, hi: u32| p.lo < hi && lo < p.hi;
        if !self.pend.iter().any(|p| hit(p, lo, hi)) {
            return;
        }
        let n = self.pend.len();
        let mut sel: Vec<bool> = self.pend.iter().map(|p| hit(p, lo, hi)).collect();
        for j in (0..n).rev() {
            if sel[j] {
                let (l, h) = (self.pend[j].lo, self.pend[j].hi);
                for i in 0..j {
                    if !sel[i] && hit(&self.pend[i], l, h) {
                        sel[i] = true;
                    }
                }
            }
        }
        let active = self.deferring && sel[n - 1];
        let (mut run, mut keep) = (Vec::new(), Vec::new());
        for (p, s) in std::mem::take(&mut self.pend).into_iter().zip(sel) {
            if s {
                run.push(p);
            } else {
                keep.push(p);
            }
        }
        self.pend = keep;
        for p in run {
            let mut t = Trx::default();
            trx_advance(p.bb, p.rr, &mut t, p.data.len());
            self.stats.up_flushed_qw += p.data.len() as u64;
            self.queue.upload(p.bb, p.pos, p.rr, Trx::default(), p.data, p.lo, p.hi);
            self.trx = t;
        }
        if active {
            self.deferring = false;
        }
        self.rebuild_bits();
    }

    /// Apply all deferred uploads.
    pub fn flush_all(&mut self) {
        self.flush(0, u32::MAX);
    }

    fn invalidate_texture_blocks(&mut self, lo: u32, hi: u32) {
        if lo < hi {
            self.upload_epoch += 1;
            for generation in &mut self.blk_gen[lo as usize..hi.min(16384) as usize] {
                *generation = generation.wrapping_add(1);
            }
        }
    }

    fn local_copy(&mut self) {
        self.vram_writes += 1;
        texname::bump();
        let (bb, pos, rr) = (self.r[0x50], self.r[0x51], self.r[0x52]);
        let (lo, hi) = trx_blocks(bb, pos, rr);
        self.invalidate_texture_blocks(lo, hi);
        if let Some((wlo, whi)) = watch() {
            if lo < whi && wlo < hi {
                eprintln!("watch copy field {} src bp {:#x} bw {} psm {:#x} -> dbp {:#x} dbw {} dpsm {:#x} size {}x{} blocks {:#x}..{:#x}", WFIELD.load(std::sync::atomic::Ordering::Relaxed),
                    bb & 0x3fff, (bb >> 16) & 0x3f, (bb >> 24) & 0x3f, (bb >> 32) & 0x3fff, (bb >> 48) & 0x3f, (bb >> 56) & 0x3f, rr & 0xfff, (rr >> 32) & 0xfff, lo, hi);
            }
        }
        self.queue.copy(bb, pos, rr);
        self.stats.local_copies += 1;
        self.stats.local_copy_px += ((rr & 0xfff) * ((rr >> 32) & 0xfff)) as u64;
    }

    // ---------------- GPU renderer support (Deadlocked) ----------------

    /// The texture `tex0` names as RGBA8 (TW x TH, row major), read from local memory as it is now (deferred uploads
    /// applied). Indexed formats use the palette at TEX0.CBP / CPSM / CSA read now (not the CLD buffer).
    /// Block span [bp, bp + n) a level of `psm` with buffer width `bw`, size `w` x `h`, can touch (conservative).
    fn level_span(psm: u32, bp: u32, bw: u32, w: u32, h: u32) -> (u32, u32) {
        let (pw, ph) = match psm {
            0x13 => (128, 64),
            0x14 => (128, 128),
            0x02 | 0x0a | 0x30.. => (64, 64),
            _ => (64, 32),
        };
        let bwp = (bw.max(1) * 64).div_ceil(pw).max(1);
        let n = (h.div_ceil(ph) * bwp + w.div_ceil(pw)) * 32;
        (bp, (bp + n).min(16384))
    }

    /// The texture context `ctx` samples now, from the cache when neither its VRAM blocks nor the CLUT changed.
    pub fn texture(&mut self, ctx: usize) -> std::sync::Arc<Tex> {
        use std::hash::{Hash, Hasher};
        let (tex0, texa, tex1) = (self.r[0x06 + ctx] & !(7u64 << 61), self.r[0x3b], self.r[0x14 + ctx]);
        let psm = ((tex0 >> 20) & 0x3f) as u32;
        let tw = 1u32 << ((tex0 >> 26) & 0xf).min(10);
        let th = 1u32 << ((tex0 >> 30) & 0xf).min(10);
        let replacements = super::pcsx2_textures::pack().filter(|pack| pack.has_format(tex0));
        let clamp = replacements.map_or(0, |pack| pack.region_clamp(tex0, self.r[0x08 + ctx]));
        let (storage_w, storage_h) = if clamp != 0 {
            super::pcsx2_textures::storage_extent(tw, th, clamp)
        } else {
            (tw, th)
        };
        let extended = (storage_w, storage_h) != (tw, th);
        let mxl = ((tex1 >> 2) & 7).min(6) as u32;
        let mut levels = [(0, 0); 7];
        levels[0] = ((tex0 & 0x3fff) as u32, ((tex0 >> 14) & 0x3f) as u32);
        for l in 1..=mxl {
            let reg = self.r[if l <= 3 { 0x34 + ctx } else { 0x36 + ctx }];
            let f = reg >> (20 * ((l - 1) % 3));
            levels[l as usize] = ((f & 0x3fff) as u32, ((f >> 14) & 0x3f) as u32);
        }
        let lv = &levels[..=mxl as usize];
        let mut hs = std::collections::hash_map::DefaultHasher::new();
        (tex0, texa, &lv).hash(&mut hs);
        if clamp != 0 {
            clamp.hash(&mut hs);
        }
        if matches!(psm, 0x13 | 0x14 | 0x1b | 0x24 | 0x2c) {
            self.clut_hash.hash(&mut hs);
        }
        for (l, &(bp, bw)) in lv.iter().enumerate() {
            let (mut lo, hi) = Self::level_span(psm, bp, bw, (storage_w >> l).max(1), (storage_h >> l).max(1));
            if extended && hi == 0x4000 {
                // The GS wraps addresses at 4 MiB. Track the wrapped blocks too.
                lo = 0;
            }
            let prev = self.span_memo.get(&(lo, hi)).copied();
            if let Some((epoch, _, hash)) = prev {
                if epoch == self.upload_epoch {
                    hash.hash(&mut hs);
                    continue;
                }
            }
            let g: u64 = self.blk_gen[lo as usize..hi as usize].iter().map(|&x| x as u64).sum();
            let ch = match prev {
                Some((_, mg, h)) if mg == g => h,
                _ => {
                    if self.any_pending(lo, hi) {
                        self.flush(lo, hi);
                    }
                    self.finish();
                    let words: &[u64] = unsafe { std::slice::from_raw_parts(self.vram.as_ptr().add(lo as usize * 256) as *const u64, (hi - lo) as usize * 32) };
                    let h = words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w).wrapping_mul(0x0100_0000_01b3).rotate_left(29));
                    h
                }
            };
            self.span_memo.insert((lo, hi), (self.upload_epoch, g, ch));
            ch.hash(&mut hs);
        }
        let key = hs.finish();
        if let Some(entry) = self.tex_cache.get_mut(&key) {
            entry.referenced = true;
            return entry.texture.clone();
        }
        self.tex_misses += 1;
        static TIME_DECODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let start = TIME_DECODE.get_or_init(|| std::env::var_os("DL_GS_TEXTURE_TIMING").is_some_and(|v| v != "0"))
            .then(std::time::Instant::now);
        // All mip levels read the same VRAM state. Synchronize once for the whole chain.
        self.sync_texture_vram();
        let pcsx2_replacement = replacements.and_then(|pack| {
            pack.find(&self.vram, &self.clut_mirror, tex0, clamp)
        });
        let pcsx2_extended = pcsx2_replacement.filter(|entry| {
            let [x, y, w, h] = entry.rect;
            x + w > tw || y + h > th
        }).map(|_| lv.iter().enumerate().map(|(l, &(bp, bw))| {
            self.decode_level_ready(tex0, texa, bp, bw, (storage_w >> l).max(1), (storage_h >> l).max(1))
        }).collect());
        let levels: TextureLevels = lv.iter().enumerate().map(|(l, &(bp, bw))| {
            self.decode_level_ready(tex0, texa, bp, bw, (tw >> l).max(1), (th >> l).max(1))
        }).collect();
        if let Some(level0) = levels.first() {
            super::pcsx2_textures::dump(&self.vram, &self.clut_mirror, tex0, level0);
        }
        if let Some(start) = start {
            TEX_DECODE_NS.fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        if self.tex_cache.len() == TEXTURE_CACHE_CAPACITY {
            // Evict one entry per miss. Give recently sampled textures a second chance,
            // with bounded work even if every entry has been sampled since insertion.
            for _ in 0..16 {
                let oldest = self.tex_cache_order[0];
                let entry = self.tex_cache.get_mut(&oldest).unwrap();
                if !std::mem::take(&mut entry.referenced) {
                    break;
                }
                self.tex_cache_order.rotate_left(1);
            }
            let oldest = self.tex_cache_order.pop_front().unwrap();
            self.tex_cache.remove(&oldest);
            self.tex_evictions += 1;
        }
        let clut = if psm == 0x1b { self.clut_mirror[..256].to_vec() } else { Vec::new() };
        let t = std::sync::Arc::new(Tex { tex0, texa, key, levels, clut, pcsx2_replacement, pcsx2_extended });
        self.tex_cache.insert(key, CachedTexture { texture: t.clone(), referenced: false });
        self.tex_cache_order.push_back(key);
        t
    }

    /// DL_TEX_DUMP in the software renderer: decodes the texture the next draw samples, once per distinct content.
    fn dump_current_texture(&mut self, ctx: usize) {
        use std::sync::{Mutex, OnceLock};
        static SEEN: OnceLock<Mutex<std::collections::HashSet<(u64, u64, u64)>>> = OnceLock::new();
        let (tex0, texa) = (self.r[0x06 + ctx] & !(7u64 << 61), self.r[0x3b]);
        let psm = ((tex0 >> 20) & 0x3f) as u32;
        let (tbp, tbw) = ((tex0 & 0x3fff) as u32, ((tex0 >> 14) & 0x3f) as u32);
        let (tw, th) = (1u32 << ((tex0 >> 26) & 0xf).min(10), 1u32 << ((tex0 >> 30) & 0xf).min(10));
        let (lo, hi) = Self::level_span(psm, tbp, tbw, tw, th);
        if self.any_pending(lo, hi) {
            self.flush(lo, hi);
        }
        self.finish();
        let g: u64 = self.blk_gen[lo as usize..hi as usize].iter().map(|&x| x as u64).sum();
        let clut = if matches!(psm, 0x13 | 0x14 | 0x1b | 0x24 | 0x2c) { self.clut_hash } else { 0 };
        if !SEEN.get_or_init(Default::default).lock().unwrap().insert((tex0 ^ texa.rotate_left(17), g, clut)) {
            return;
        }
        let level = self.decode_level(tex0, texa, tbp, tbw, tw, th);
        super::pcsx2_textures::dump_content(&level);
    }

    pub fn tex_cache_len(&self) -> usize {
        self.tex_cache.len()
    }

    pub fn decode_tex(&mut self, tex0: u64, texa: u64) -> (u32, u32, Vec<u8>) {
        let tbp = (tex0 & 0x3fff) as u32;
        let tbw = ((tex0 >> 14) & 0x3f) as u32;
        let tw = 1u32 << ((tex0 >> 26) & 0xf).min(10);
        let th = 1u32 << ((tex0 >> 30) & 0xf).min(10);
        self.decode_level(tex0, texa, tbp, tbw, tw, th)
    }

    /// One mip level of `tex0`'s texture: base `tbp` / width `tbw`, size `tw` x `th` (palette as in `decode_tex`).
    pub fn decode_level(&mut self, tex0: u64, texa: u64, tbp: u32, tbw: u32, tw: u32, th: u32) -> (u32, u32, Vec<u8>) {
        self.sync_texture_vram();
        self.decode_level_ready(tex0, texa, tbp, tbw, tw.max(1), th.max(1))
    }

    fn sync_texture_vram(&mut self) {
        if self.any_pending(0, 0x4000) {
            self.flush(0, 0x4000);
        }
        self.finish();
    }

    fn decode_level_ready(&self, tex0: u64, texa: u64, tbp: u32, tbw: u32, tw: u32, th: u32) -> (u32, u32, Vec<u8>) {
        let psm = ((tex0 >> 20) & 0x3f) as u32;
        let l = luts();
        // The caller has drained the GS queue. Workers borrow VRAM only until
        // this decode returns, before the next command can write to it.
        let vram = self.vram.as_slice();
        let indexed = matches!(psm, 0x13 | 0x14 | 0x1b | 0x24 | 0x2c);
        let t4 = matches!(psm, 0x14 | 0x24 | 0x2c);
        let mut clut = [[0u8; 4]; 512];
        let mut off = 0usize;
        if indexed {
            let (cbp, cpsm, csa) = (((tex0 >> 37) & 0x3fff) as u32, ((tex0 >> 51) & 0xf) as u32, ((tex0 >> 56) & 0x1f) as usize);
            let cfmt = if cpsm & 2 != 0 { 0x02 } else { 0x00 };
            if t4 {
                off = if cfmt == 2 { csa * 16 } else { (csa & 15) * 16 };
            }
            if self.capture.is_some() || self.hw_only {
                clut.copy_from_slice(&self.clut_mirror);
            } else {
                unsafe { clut_read(vram.as_ptr(), &mut clut, cbp, cfmt, t4, off, texa) };
            }
        }
        let bw = tbw.max(1);
        let row_bytes = tw as usize * 4;
        let mut out = vec![0; row_bytes * th as usize];
        // Small mip levels cost less than dispatching another thread.
        static DECODE_WORKER: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
        let worker = (out.len() >= 128 * 1024 && th >= 2).then(|| {
            DECODE_WORKER.get_or_init(|| {
                if !std::env::var_os("DL_GS_DECODE_WORKER").is_some_and(|v| v == "1") {
                    return None;
                }
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .thread_name(|_| "gs-texture-decode".into())
                    .build()
                    .ok()
            }).as_ref()
        }).flatten();
        // A GS page has one swizzled offset table. Resolve its base and the
        // row of offsets once, then walk that row for each page across the mip.
        macro_rules! decode {
            ($format:literal, $indexed:literal, $lut:expr, $page_w:literal, $page_h:literal,
             $stride:expr, $nibble_shift:literal, $read:expr) => {{
                let stride = $stride;
                let base = tbp << (8 + $nibble_shift);
                let addr_mask = ((VRAM_SIZE as u32) << $nibble_shift) - 1;
                let decode_row = |y: usize, row: &mut [u8]| {
                    let lut_start = (y % $page_h) * $page_w;
                    let offsets = &$lut[lut_start..lut_start + $page_w];
                    let first_page = y as u32 / $page_h * stride;
                    for (x_page, pixels) in row.chunks_mut($page_w * 4).enumerate() {
                        let page = base + ((first_page + x_page as u32) << (13 + $nibble_shift));
                        for (&offset, pixel) in offsets.iter().zip(pixels.chunks_exact_mut(4)) {
                            let addr = ((page + offset) & addr_mask) as usize;
                            let raw = $read(addr);
                            let color = if $indexed { clut[(off + raw as usize) & 511] } else { unpack_col($format, raw, texa) };
                            pixel.copy_from_slice(&color);
                        }
                    }
                };
                if let Some(pool) = worker {
                    let mid = th as usize / 2;
                    let (top, bottom) = out.split_at_mut(mid * row_bytes);
                    pool.in_place_scope(|scope| {
                        let decode_row = &decode_row;
                        scope.spawn(move |_| {
                            for (y, row) in bottom.chunks_exact_mut(row_bytes).enumerate() {
                                decode_row(mid + y, row);
                            }
                        });
                        for (y, row) in top.chunks_exact_mut(row_bytes).enumerate() {
                            decode_row(y, row);
                        }
                    });
                } else {
                    for (y, row) in out.chunks_exact_mut(row_bytes).enumerate() {
                        decode_row(y, row);
                    }
                }
            }};
        }
        // Every LUT entry plus its page base uses the same wrapped address as rd_px.
        let read32 = |addr| unsafe { (vram.as_ptr().add(addr) as *const u32).read_unaligned() };
        let read16 = |addr| unsafe { (vram.as_ptr().add(addr) as *const u16).read_unaligned() as u32 };
        let read8 = |addr| unsafe { *vram.as_ptr().add(addr) as u32 };
        let indexed_stride = (bw / 2).max(1);
        match psm {
            0x00 => decode!(0x00, false, l.l32, 64, 32, bw, 0, read32),
            0x01 => decode!(0x01, false, l.l32, 64, 32, bw, 0, |a| read32(a) & 0xff_ffff),
            0x02 | 0x0a => decode!(0x02, false, l.l16, 64, 64, bw, 0, read16),
            0x13 => decode!(0x13, true, l.l8, 128, 64, indexed_stride, 0, read8),
            0x14 => decode!(0x14, true, l.l4, 128, 128, indexed_stride, 1, |a| (read8(a / 2) >> ((a & 1) * 4)) & 15),
            0x1b => decode!(0x1b, true, l.l32, 64, 32, bw, 0, |a| read8(a + 3)),
            0x24 => decode!(0x24, true, l.l32, 64, 32, bw, 0, |a| read8(a + 3) & 15),
            0x2c => decode!(0x2c, true, l.l32, 64, 32, bw, 0, |a| read8(a + 3) >> 4),
            _ => {
                // Unsupported formats used rd_px's zero value and unpack_col's RGBA fallback.
            }
        }
        (tw, th, out)
    }

    // ---------------- CLUT ----------------

    fn clut_load(&mut self, tex0: u64) {
        let psm = ((tex0 >> 20) & 0x3f) as u32;
        let (cbp, cpsm, csa, cld) = (((tex0 >> 37) & 0x3fff) as u32, ((tex0 >> 51) & 0xf) as u32, ((tex0 >> 56) & 0x1f) as usize, (tex0 >> 61) & 7);
        let t4 = matches!(psm, 0x14 | 0x24 | 0x2c);
        if !t4 && !matches!(psm, 0x13 | 0x1b) {
            return;
        }
        let load = match cld {
            1..=3 => true,
            4 => cbp != self.cbp0,
            5 => cbp != self.cbp1,
            _ => false,
        };
        if cld == 2 || cld == 4 {
            self.cbp0 = cbp;
        }
        if cld == 3 || cld == 5 {
            self.cbp1 = cbp;
        }
        let cfmt = if cpsm & 2 != 0 { 0x02 } else { 0x00 };
        if load {
            self.stats.clut_loads += 1;
            if self.any_pending(cbp, cbp + 4) {
                self.flush(cbp, cbp + 4);
            }
        }
        let texa = self.r[0x3b];
        if t4 {
            let off = if cfmt == 2 { csa * 16 } else { (csa & 15) * 16 };
            self.clut_off = off;
            if load && self.queue.clut(cbp, cfmt, true, off as u32, texa) {
                self.clut_ver += 1;
            }
        } else if load && self.queue.clut(cbp, cfmt, false, 0, texa) {
            self.clut_ver += 1;
        }
        if load && (self.capture.is_some() || self.hw_only) {
            self.finish();
            let mut b = [[0u8; 4]; 512];
            b.copy_from_slice(&self.clut_mirror);
            let off = if t4 { self.clut_off } else { 0 };
            unsafe { clut_read(self.vram.as_ptr(), &mut b, cbp, cfmt, t4, off, texa) };
            self.clut_mirror.copy_from_slice(&b);
            let words: &[u64] = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u64, 256) };
            self.clut_hash = words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w).wrapping_mul(0x0100_0000_01b3).rotate_left(29));
        }
    }

    // ---------------- drawing ----------------

    /// Prototype per-draw handling of deferred uploads: flush those the prim's texture or target touches.
    fn pending_for_draw(&mut self, at: u64) {
        if self.pend.is_empty() {
            return;
        }
        let c = ((at >> 9) & 1) as usize;
        if at & 0x10 != 0 {
            let tex0 = self.r[0x06 + c];
            let key = tex0 & 0xffff_ffff_ffff & !(0x3fffu64 << 37);
            let (lo, hi) = match self.span_cache.get(&key) {
                Some(&s) => s,
                None => {
                    let tbw = ((tex0 >> 14) & 0x3f) as u32;
                    let (tw, th) = (1u32 << ((tex0 >> 26) & 0xf).min(10), 1u32 << ((tex0 >> 30) & 0xf).min(10));
                    let s = span(((tex0 >> 20) & 0x3f) as u32, (tex0 & 0x3fff) as u32, tbw, 0, 0, tw, th);
                    self.span_cache.insert(key, s);
                    s
                }
            };
            if self.any_pending(lo, hi) {
                self.flush(lo, hi);
            }
        }
        let (flo, fhi) = self.fb_span(c);
        if self.any_pending(flo, fhi) {
            self.flush(flo, fhi);
        }
    }

    fn zplane(&mut self, key: (u32, u32)) -> u32 {
        if let Some(i) = self.zkeys.iter().position(|k| *k == key) {
            return i as u32;
        }
        let mut p = vec![0u32; 1024 * 1024].into_boxed_slice();
        self.queue.add_zplane(p.as_mut_ptr());
        self.zplanes.push(p);
        self.zkeys.push(key);
        (self.zkeys.len() - 1) as u32
    }

    /// Decode the drawing registers for a prim with attributes `at`; also returns the block range its
    /// texture sampling can reach.
    fn make_ctx(&mut self, at: u64) -> (Ctx, Option<(u32, u32)>) {
        let c = ((at >> 9) & 1) as usize;
        let frame = self.r[0x4c + c];
        let tme = at & 0x10 != 0;
        let tex0 = self.r[0x06 + c];
        let tex1 = self.r[0x14 + c];
        let clamp = self.r[0x08 + c];
        let test = self.r[0x47 + c];
        let zbuf = self.r[0x4e + c];
        let sc = self.r[0x40 + c];
        let xy = self.r[0x18 + c];
        let fpsm = ((frame >> 24) & 0x3f) as u32;
        let fbp = ((frame & 0x1ff) * 32) as u32;
        let fbw = ((frame >> 16) & 0x3f) as u32;
        let zpsm = ((zbuf >> 24) & 0xf) as u32;
        let zbp = (zbuf & 0x1ff) as u32;
        let zplane = self.zplane((zbp, fbw));
        let tpsm = ((tex0 >> 20) & 0x3f) as u32;
        let (tw, th) = (1u32 << ((tex0 >> 26) & 0xf).min(10), 1u32 << ((tex0 >> 30) & 0xf).min(10));
        let mut cx = Ctx {
            at,
            tme,
            fst: at & 0x100 != 0,
            iip: at & 8 != 0,
            fge: at & 0x20 != 0,
            abe: at & 0x40 != 0,
            bilinear: tex1 & 0x20 != 0,
            tex0,
            clamp,
            alpha: self.r[0x42 + c],
            test,
            tbp: (tex0 & 0x3fff) as u32,
            tbw: ((tex0 >> 14) & 0x3f) as u32,
            tpsm,
            tw,
            th,
            fpsm,
            fbp,
            fbw,
            fbmsk: (frame >> 32) as u32,
            fba: self.r[0x4a + c] & 1 != 0,
            zte: test & 0x10000 != 0,
            ztst: ((test >> 17) & 3) as u32,
            zwrite: (zbuf >> 32) & 1 == 0,
            zmask: match zpsm {
                0 => 0xffff_ffff,
                1 => 0xff_ffff,
                _ => 0xffff,
            },
            pabe: self.r[0x49] & 1 != 0,
            colclamp: self.r[0x46] & 1 != 0,
            fogcol: self.r[0x3d],
            texa: self.r[0x3b],
            ofx: (xy & 0xffff) as i32,
            ofy: ((xy >> 32) & 0xffff) as i32,
            sc: [(sc & 0x7ff) as i32, ((sc >> 16) & 0x7ff) as i32, ((sc >> 32) & 0x7ff) as i32, ((sc >> 48) & 0x7ff) as i32],
            clut_off: 0,
            clut_ver: 0,
            clut: 0,
            zplane,
            tex1,
            mip1: self.r[0x34 + c],
            mip2: self.r[0x36 + c],
            ..Ctx::default()
        };
        cx.derive();
        let info = (fbw, fpsm, (cx.sc[1] + 1) as u32, (cx.sc[3] + 1) as u32);
        if self.last_fb_info != Some((fbp, info)) {
            self.fb_info.insert(fbp, info);
            self.last_fb_info = Some((fbp, info));
        }
        let mut tex = None;
        if tme {
            if matches!(tpsm, 0x13 | 0x1b | 0x14 | 0x24 | 0x2c) {
                cx.clut_off = self.clut_off as u32;
                cx.clut_ver = self.clut_ver;
            }
            // Texels the sampler can reach (wrap modes 2/3 can go past the texture size).
            let ext = |m: u64, size: u32, lo: u32, hi: u32| match m & 3 {
                2 => size.max(hi + 1),
                3 => size.max((lo | hi) + 1),
                _ => size,
            };
            let xw = ext(clamp, tw, ((clamp >> 4) & 0x3ff) as u32, ((clamp >> 14) & 0x3ff) as u32);
            let yh = ext(clamp >> 2, th, ((clamp >> 24) & 0x3ff) as u32, ((clamp >> 34) & 0x3ff) as u32);
            let key = (tex0 & 0x3fff_ffff_ffff) ^ ((xw as u64) << 46) ^ ((yh as u64) << 57) ^ (1u64 << 63);
            let s = match self.span_cache.get(&key) {
                Some(&s) => s,
                None => {
                    let s = span(tpsm, cx.tbp, cx.tbw, 0, 0, xw, yh);
                    self.span_cache.insert(key, s);
                    s
                }
            };
            // Mip levels the LOD can pick widen the read range (one range: the union).
            let mut s = s;
            if cx.lodsel {
                for n in 1..=((tex1 >> 2) & 7) as u32 {
                    let (bp, bw) = cx.level_tbp(n);
                    let l = span(tpsm, bp, bw, 0, 0, (xw >> n).max(1), (yh >> n).max(1));
                    s = (s.0.min(l.0), s.1.max(l.1));
                }
            }
            tex = Some(s);
        }
        (cx, tex)
    }

    fn draw(&mut self, ty: u32, vs: &[Vtx; 3]) {
        static NODRAW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NODRAW.get_or_init(|| std::env::var("DL_PROF_NODRAW").is_ok()) {
            return;
        }
        if self.skip_prog == Some(self.prog) {
            return;
        }
        if false {
            self.note_texture(ty, vs); // [PC] DEV RAC_TEXNAMES (gs/texname.rs)
        }
        let at = self.attrs();
        if at & 0x10 != 0 && super::pcsx2_textures::dump_enabled() {
            self.dump_current_texture(((at >> 9) & 1) as usize);
        }
        if let Some((wlo, whi)) = watch() {
            let c = ((at >> 9) & 1) as usize;
            let fr = self.r[0x4c + c];
            let (fbp, fbw, fpsm, fmsk) = ((fr & 0x1ff) as u32, ((fr >> 16) & 0x3f) as u32, ((fr >> 24) & 0x3f) as u32, (fr >> 32) as u32);
            let (flo, fhi) = (fbp * 32, fbp * 32 + 32 * fbw.max(1) * 16);
            let a_wr = matches!(fpsm, 0 | 0x30) && fmsk >> 24 != 0xff;
            if flo < whi && wlo < fhi && (a_wr || std::env::var("DL_VWATCH_ALL").is_ok()) {
                let k = WATCH_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k < 4000 {
                    let tex0 = self.r[0x06 + c];
                    eprintln!(
                        "watch draw field {} ty {} fbp {:#x} fbw {} fpsm {:#x} fmsk {:#010x} tex {} tbp {:#x} tpsm {:#x} cbp {:#x} alpha {:#x} test {:#x} xy ({},{}) ({},{}) rgba {:?}",
                        WFIELD.load(std::sync::atomic::Ordering::Relaxed), ty, fbp, fbw, fpsm, fmsk, (at >> 4) & 1, tex0 & 0x3fff, (tex0 >> 20) & 0x3f, (tex0 >> 37) & 0x3fff,
                        self.r[0x42 + c], self.r[0x47 + c], (vs[0].x as i32 - (self.r[0x18 + c] & 0xffff) as i32) / 16, (vs[0].y as i32 - ((self.r[0x18 + c] >> 32) & 0xffff) as i32) / 16,
                        (vs[1].x as i32 - (self.r[0x18 + c] & 0xffff) as i32) / 16, (vs[1].y as i32 - ((self.r[0x18 + c] >> 32) & 0xffff) as i32) / 16, vs[0].rgba
                    );
                }
            }
        }
        let mut vs = *vs;
        let f = self.hud_squeeze;
        if f != 1.0 && (if self.hud_mask == 0 { self.hud } else { (self.hud_mask >> (self.path & 31)) & 1 != 0 }) {
            let c = ((at >> 9) & 1) as usize;
            let ofx = (self.r[0x18 + c] & 0xffff) as i32;
            let fb_copy = at & 0x10 != 0 && (self.r[0x06 + c] & 0x3fff) == (self.r[0x4c + c] & 0x1ff) * 32;
            if !fb_copy {
                for v in vs.iter_mut() {
                    let sx = (v.x as i32 - ofx) as f32 / 16.0;
                    let n = if sx < 256.0 { sx * f } else { 512.0 - (512.0 - sx) * f };
                    v.x = (ofx as f32 + n * 16.0).round().clamp(0.0, 65535.0) as u16;
                }
            }
        }
        self.stats.prims[ty as usize] += 1;
        if self.capture.is_some() {
            let si = self.cap_state(at);
            self.capture.as_mut().unwrap().prims.push((ty as u8, vs, si));
        }
        if self.hw_only {
            return;
        }
        if ty == 6 {
            self.stats.sprites_drawn += 1;
        } else if (3..=5).contains(&ty) {
            self.stats.tris_drawn += 1;
        }
        if self.ctx_dirty {
            self.ctx_dirty = false;
            self.stats.ctx_builds += 1;
            self.pending_for_draw(at);
            self.pend_seen = self.pend_gen;
            let (cx, tex) = self.make_ctx(at);
            // The sampler can read mip levels too: apply the deferred uploads of every level it can pick.
            if let Some((lo, hi)) = tex {
                if self.any_pending(lo, hi) {
                    self.flush(lo, hi);
                }
            }
            if cx != self.cur {
                self.cur = cx;
                self.queue.new_ctx();
            }
            self.cur_tex = tex;
        } else if !self.pend.is_empty() && self.pend_seen != self.pend_gen {
            self.pending_for_draw(at);
            if let Some((lo, hi)) = self.cur_tex {
                if self.any_pending(lo, hi) {
                    self.flush(lo, hi);
                }
            }
            self.pend_seen = self.pend_gen;
        }
        let Some(bb) = bbox(&self.cur, ty, &vs) else { return };
        self.queue.push(&self.cur, Prim { v: vs, ctx: 0, ty: ty as u8, bb }, self.cur_tex);
    }

    /// RGBA8 image of a frame buffer region.
    pub fn read_fb(&mut self, fbp_blocks: u32, fbw: u32, psm: u32, w: u32, h: u32) -> Vec<u8> {
        self.finish();
        let (l, m) = (luts(), self.vram.as_ptr());
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = unsafe { rd_px(m, l, psm, fbp_blocks, fbw, x, y) };
                let c = unpack_col(psm, v, 0x80);
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        out
    }

    /// RGBA8 of the w x h frame-buffer rectangle at (x0, y0) with the stored alpha (the CRTC's read); only the deferred
    /// uploads that touch the rectangle's blocks are applied.
    pub fn read_rect(&mut self, fbp_blocks: u32, fbw: u32, psm: u32, x0: u32, y0: u32, w: u32, h: u32) -> Vec<u8> {
        let (lo, hi) = span(psm, fbp_blocks, fbw, x0, y0, w, h);
        self.flush(lo, hi);
        self.finish();
        let (l, m) = (luts(), self.vram.as_ptr());
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = unsafe { rd_px(m, l, psm, fbp_blocks, fbw, x0 + x, y0 + y) };
                out.extend_from_slice(&unpack_col(psm, v, 0x80));
            }
        }
        out
    }

    /// Local memory with all deferred uploads applied (the state itself is not changed).
    pub fn vram_effective(&mut self) -> Vec<u8> {
        self.finish();
        let mut v = self.vram.clone();
        for p in &self.pend {
            let mut t = Trx::default();
            for &q in &p.data {
                unsafe { put(v.as_mut_ptr(), p.bb, p.pos, p.rr, &mut t, q) };
            }
        }
        v
    }

    /// Z planes: ((ZBP, FBW), 1024x1024 values, row-major).
    pub fn zplanes(&mut self) -> Vec<((u32, u32), &[u32])> {
        self.finish();
        self.zkeys.iter().copied().zip(self.zplanes.iter().map(|p| &p[..])).collect()
    }
}

impl Drop for Gs {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Block range written by the host->local transfer described by BITBLTBUF / TRXPOS / TRXREG.
fn trx_blocks(bb: u64, pos: u64, rr: u64) -> (u32, u32) {
    let (dbp, dbw, dpsm) = (((bb >> 32) & 0x3fff) as u32, ((bb >> 48) & 0x3f) as u32, ((bb >> 56) & 0x3f) as u32);
    let (dx, dy) = (((pos >> 32) & 0x7ff) as u32, ((pos >> 48) & 0x7ff) as u32);
    let (rw, rh) = ((rr & 0xfff) as u32, ((rr >> 32) & 0xfff) as u32);
    if rw == 0 || rh == 0 {
        return (0, 0);
    }
    span(dpsm, dbp, dbw, dx, dy, rw, rh)
}

/// Conservative pixel bounding box of a prim (inclusive, inside 0..1023); None when it covers nothing.
fn bbox(cx: &Ctx, ty: u32, vs: &[Vtx; 3]) -> Option<[i16; 4]> {
    let (ofx, ofy) = (cx.ofx, cx.ofy);
    let px = |v: &Vtx| (v.x as i32 - ofx, v.y as i32 - ofy);
    let clip = |x0: i32, y0: i32, x1: i32, y1: i32, sc: bool| -> Option<[i16; 4]> {
        let (mut x0, mut y0, mut x1, mut y1) = (x0.max(0), y0.max(0), x1.min(1023), y1.min(1023));
        if sc {
            x0 = x0.max(cx.sc[0]);
            x1 = x1.min(cx.sc[1]);
            y0 = y0.max(cx.sc[2]);
            y1 = y1.min(cx.sc[3]);
        }
        (x0 <= x1 && y0 <= y1).then_some([x0 as i16, y0 as i16, x1 as i16, y1 as i16])
    };
    match ty {
        0 => {
            let (x, y) = px(&vs[0]);
            let (x, y) = ((x + 8) >> 4, (y + 8) >> 4);
            clip(x, y, x, y, false)
        }
        1 | 2 => {
            let ((ax, ay), (bx, by)) = (px(&vs[0]), px(&vs[1]));
            clip((ax.min(bx) >> 4) - 1, (ay.min(by) >> 4) - 1, (ax.max(bx) >> 4) + 2, (ay.max(by) >> 4) + 2, true)
        }
        3..=5 => {
            let (p0, p1, p2) = (px(&vs[0]), px(&vs[1]), px(&vs[2]));
            let area = (p1.0 - p0.0) as i64 * (p2.1 - p0.1) as i64 - (p1.1 - p0.1) as i64 * (p2.0 - p0.0) as i64;
            if area == 0 {
                return None;
            }
            clip((p0.0.min(p1.0).min(p2.0) + 15) >> 4, (p0.1.min(p1.1).min(p2.1) + 15) >> 4, p0.0.max(p1.0).max(p2.0) >> 4, p0.1.max(p1.1).max(p2.1) >> 4, true)
        }
        6 => {
            let ((ax, ay), (bx, by)) = (px(&vs[0]), px(&vs[1]));
            clip((ax.min(bx) + 15) >> 4, (ay.min(by) + 15) >> 4, ((ax.max(bx) + 15) >> 4) - 1, ((ay.max(by) + 15) >> 4) - 1, true)
        }
        _ => None,
    }
}

/// The bytes a GS -> memory download hands the EE: pixels in transfer order at the format's size (24-bit: 3 bytes,
/// 4-bit: two per byte, low nibble first), cut or zero-padded to `len`.
pub fn pack_download(psm: u32, px: &[u32], len: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(len);
    match psm {
        0x00 | 0x30 => px.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes())),
        0x01 | 0x31 => px.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()[..3])),
        0x02 | 0x0a | 0x32 | 0x3a => px.iter().for_each(|v| b.extend_from_slice(&(*v as u16).to_le_bytes())),
        0x13 | 0x1b => px.iter().for_each(|v| b.push(*v as u8)),
        _ => px.chunks(2).for_each(|c| b.push((c[0] & 0xf) as u8 | ((c.get(1).copied().unwrap_or(0) & 0xf) as u8) << 4)),
    }
    b.resize(len, 0);
    b
}
