//! Hardware GS renderer: draws one field's captured prims (gsfull `Capture`) with the GPU rasterizer (wgpu) into
//! one render target, at any integer scale. Step 3 of the GPU GS plan (docs/port_strategy.md): checked against the
//! software GS at scale 1 (dl-shot DL_HW). Not yet: render-to-texture, framebuffer sampling, lines, points, DATE.

use dlcore::gsfull::gs::{Capture, Vtx, CAP_REGS};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufWriter, Write};
use std::sync::{Arc, Weak};
use wgpu::util::DeviceExt;

mod shadow_rov;
mod hd_textures;
use shadow_rov::ShadowRov;

/// Diagnostics line for dl-play.log (written by the GPU thread, read by the log).
pub static DIAG: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
pub static PRESENT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PRESENT_MAX_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Save the window renderer's resolved GPU image and the GIF input of that same field.
pub fn write_window_capture(cap: &Capture, target: Target, scale: u32, rgba: &[[u8; 4]]) -> io::Result<()> {
    let Some(dump) = &cap.gif_dump else { return Ok(()) };
    let dir = std::path::PathBuf::from(format!("window-capture-{:06}", dump.field));
    std::fs::create_dir(&dir)?;

    let mut gif = BufWriter::new(std::fs::File::create(dir.join("gs_field.bin"))?);
    for word in &dump.qwords {
        gif.write_all(&word.to_le_bytes())?;
    }
    gif.flush()?;

    let mut segments = BufWriter::new(std::fs::File::create(dir.join("gs_field_segs.txt"))?);
    for &(start, path, prog) in &dump.segments {
        writeln!(segments, "{start} {path} {prog}")?;
    }
    segments.flush()?;

    let (w, h) = (target.w * scale, target.h * scale);
    let mut ppm = BufWriter::new(std::fs::File::create(dir.join("frame.ppm"))?);
    write!(ppm, "P6\n{w} {h}\n255\n")?;
    for pixel in rgba {
        ppm.write_all(&pixel[..3])?;
    }
    ppm.flush()?;
    eprintln!("gpu: captured field {} in {}", dump.field, dir.display());
    Ok(())
}

/// One expanded vertex (hw.wgsl `VIn`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct V {
    pos: [f32; 2],
    z: f32,
    fog: f32,
    rgba: [u8; 4],
    stq: [f32; 3],
    st: u32,
}

/// hw.wgsl `St`.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct St([u32; 12]);

/// Fixed-function state of a draw: blend (A, B, D codes, C source), z test, z write, colour write mask.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    blend: Option<(u8, u8, u8, u8)>,
    shadow_count: bool,
    ztst: u8,
    zw: bool,
    mask: u8,
    /// Destination alpha test: 0 off, 1 + DATM (draw only where the target's alpha bit equals DATM, via the stencil).
    date: u8,
    samples: u32,
}

impl Key {
    /// A blend the fixed-function table cannot express: the shader reads the destination color.
    fn reads_blend_dst(self) -> bool {
        shader_blend(self.blend)
    }
}

/// GS blends (A - B) * C + D with no fixed-function form, done in the shader from the destination color: for example
/// (Cd - Cs) * As + Cd, and Cd * As + Cd (the Magma Cannon's flame, drawn white when it fell back to "write Cs").
/// C = FIX reaches the shader in St a.y bits 16-23.
fn shader_blend(blend: Option<(u8, u8, u8, u8)>) -> bool {
    blend.is_some_and(|(a, b, c, d)| {
        a != b && c != 3
            && !matches!((a, b, d), (0, 1, 1) | (0, 2, 1) | (0, 2, 2) | (2, 0, 1) | (1, 0, 0) | (1, 2, 0) | (1, 2, 2) | (0, 1, 2) | (2, 1, 0) | (2, 1, 1))
    })
}

#[derive(Clone)]
struct Draw {
    key: Key,
    tex: i32,
    sc: [u32; 4],
    fix: f64,
    first: u32,
    n: u32,
    /// 1: the AFAIL pass (alpha test inverted)
    inst: u32,
    /// Bounding box of the vertices in GS pixels (x0, y0, x1, y1).
    bb: [f32; 4],
    /// Target FBP.
    fbp: u32,
    /// Every prim samples its own target just under itself (texel = pixel within 2): the game's redraw of a model
    /// through the frame (Ratchet, 133 runs a field). A run of such draws shares one snapshot (see `render`).
    under: bool,
    /// Safe to reorder across disjoint framebuffer-feedback draws.
    reorder_under: bool,
    shadow_rov: bool,
}

struct DrawState {
    blend: Option<(u8, u8, u8, u8)>,
    date: u8,
    ztst: u8,
    fix: f64,
    sc: [u32; 4],
    passes: [(u32, bool, u8); 2],
    pass_count: usize,
}

impl DrawState {
    fn new(at: u64, frame: u64, test: u64, zbuf: u64, alpha: u64, scissor: u64) -> Self {
        let blend = (at & 0x40 != 0).then_some(((alpha & 3) as u8, ((alpha >> 2) & 3) as u8, ((alpha >> 4) & 3) as u8, ((alpha >> 6) & 3) as u8));
        let date = if test & 0x4000 != 0 && (frame >> 24) & 0x3f == 0 { 1 + ((test >> 15) & 1) as u8 } else { 0 };
        let fbmsk = (frame >> 32) as u32;
        let mut mask = 0u8;
        for i in 0..4 {
            if (fbmsk >> (8 * i)) & 0xff != 0xff {
                mask |= 1 << i;
            }
        }
        let z_enabled = test & 0x10000 != 0;
        let zw = (zbuf >> 32) & 1 == 0 && z_enabled;
        let ztst = if z_enabled { ((test >> 17) & 3) as u8 } else { 1 };
        let ate = test & 1 != 0;
        let atst = (test >> 1) & 7;
        let afail = (test >> 12) & 3;
        let mut passes = [(0, false, 0); 2];
        let mut pass_count = 0;
        if !ate || afail == 0 || atst != 0 {
            passes[0] = (0, zw, mask);
            pass_count = 1;
        }
        if ate && atst != 1 && afail != 0 {
            passes[pass_count] = match afail {
                1 => (1, false, mask),
                2 => (1, zw, 0),
                _ => (1, false, mask & 7),
            };
            pass_count += 1;
        }
        let fix = ((alpha >> 32) & 0xff) as f64 / 128.0;
        let sc = [(scissor & 0x7ff) as u32, ((scissor >> 32) & 0x7ff) as u32, ((scissor >> 16) & 0x7ff) as u32, ((scissor >> 48) & 0x7ff) as u32];
        Self { blend, date, ztst, fix, sc, passes, pass_count }
    }
}

fn boxes_overlap(a: &[f32; 4], b: &[f32; 4], margin: f32) -> bool {
    a[0] <= b[2] + margin && b[0] <= a[2] + margin
        && a[1] <= b[3] + margin && b[1] <= a[3] + margin
}

/// Group disjoint draws into layers without changing the order of draws that share pixels.
/// Leave nonlocal draws and uploads in place. The bound caps the pairwise comparisons per run.
fn order_feedback_draws(draws: &mut [Draw], barriers: &[(usize, usize)], movable: impl Fn(&Draw) -> bool) {
    let mut start = 0;
    let mut barrier = 0;
    while start < draws.len() {
        if !movable(&draws[start]) {
            start += 1;
            continue;
        }
        while barrier < barriers.len() && barriers[barrier].0 <= start {
            barrier += 1;
        }
        let limit = barriers.get(barrier).map_or(draws.len(), |b| b.0).min(start + 256);
        let mut end = start + 1;
        while end < limit && movable(&draws[end]) {
            end += 1;
        }
        let run = &mut draws[start..end];
        if run.len() > 1 {
            let mut layers = [0u8; 256];
            for j in 1..run.len() {
                for k in 0..j {
                    if layers[j] <= layers[k] && boxes_overlap(&run[j].bb, &run[k].bb, 2.0) {
                        layers[j] = layers[k] + 1;
                    }
                }
            }
            if !layers[..run.len()].is_sorted() {
                let mut sorted: Vec<_> = layers.into_iter().zip(run.iter().cloned()).collect();
                sorted.sort_by_key(|(layer, _)| *layer);
                for (draw, (_, sorted_draw)) in run.iter_mut().zip(sorted) {
                    *draw = sorted_draw;
                }
            }
        }
        start = end;
    }
}

/// The target a field is drawn into: FBP, FBW (64-pixel units), size in GS pixels.
#[derive(Clone, Copy)]
pub struct Target {
    pub fbp: u32,
    pub fbw: u32,
    pub w: u32,
    pub h: u32,
}

// On PAL discs in 60 Hz widescreen mode the single-player radar bezel arrives
// in the upper half of the 416-line buffer. Its map and markers are already
// positioned correctly. Match the first triangle of the fixed HUD mesh so
// unrelated HUD draws, 50 Hz and alternative radar layouts are left alone.
fn misplaced_radar_bezel(cap: &Capture, target: Target) -> [Option<u32>; 2] {
    let mut states = [None; 2];
    if target.w != 512 || target.h != 416 {
        return states;
    }
    let first_triangles = [
        [(36240, 31406), (36240, 31440), (35728, 31440)],
        [(35352, 32328), (35352, 31794), (35288, 31863)],
    ];
    for (ty, vertices, state) in cap.prims.iter().rev() {
        if !matches!(ty, 3..=5) || vertices[0].z != u32::MAX {
            continue;
        }
        let Some(layer) = first_triangles.iter().position(|triangle| {
            vertices.iter().zip(triangle).all(|(v, &(x, y))| v.x == x && v.y == y && v.z == u32::MAX)
        }) else { continue };
        let regs = &cap.states[*state as usize];
        let context = ((regs[0] >> 9) & 1) as usize;
        if regs[0] & 0x7ff == 0x44
            && reg(regs, 0x4c + context) & 0x1ff == u64::from(target.fbp)
            && reg(regs, 0x18 + context) == 0x7300_0000_7000
        {
            states[layer] = Some(*state);
            if states.iter().all(Option::is_some) {
                break;
            }
        }
    }
    states
}

#[derive(Default, Debug)]
pub struct Stats {
    pub prims: u32,
    pub other_fb: u32,
    pub lines: u32,
    pub draws: u32,
    pub odd_blend: u32,
    pub fb_tex: u32,
    pub fb_copies: u32,
    pub date_setups: u32,
    pub tex_uploads: u32,
    pub ms_build: f32,
    pub ms_tex: f32,
    pub ms_gpu: f32,
    pub ms_render_setup: f32,
    pub ms_encoder_finish: f32,
    pub ms_submit: f32,
    /// render passes begun this field (each ends with an MSAA resolve of its target when it has samples)
    pub passes: u32,
    /// of those, passes on a multisampled target (each one a full-target resolve)
    pub ms_passes: u32,
    /// depth copies into a glow target (one full-screen draw per pass on it)
    pub zcopies: u32,
    /// runs of `Draw::under` draws sharing one snapshot
    pub under_runs: u32,
    pub shadow_rov_runs: u32,
}

type EncoderResult = std::sync::mpsc::Receiver<wgpu::CommandBuffer>;
type EncoderJob = (wgpu::CommandEncoder, std::sync::mpsc::Sender<wgpu::CommandBuffer>);

fn encoder_worker() -> Option<&'static std::sync::mpsc::SyncSender<EncoderJob>> {
    static WORKER: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<EncoderJob>>> =
        std::sync::OnceLock::new();
    WORKER.get_or_init(|| {
        if !std::env::var_os("DL_HW_ENCODER_WORKER").is_some_and(|v| v == "1") {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<EncoderJob>(1);
        std::thread::Builder::new().name("gs-gpu-encode".into()).spawn(move || {
            while let Ok((encoder, done)) = rx.recv() {
                let _ = done.send(encoder.finish());
            }
        }).ok()?;
        Some(tx)
    }).as_ref()
}

/// A GPU render target: colour (GS units), depth, a snapshot for draws sampling their own target, bind groups of both.
struct Tg {
    w: u32,
    h: u32,
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    ms_color_view: Option<wgpu::TextureView>,
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_only_view: wgpu::TextureView,
    snap: wgpu::Texture,
    /// Alternate resolve destinations so a pass can sample its predecessor without a copy.
    resolve_snapshots: Option<[(wgpu::TextureView, wgpu::BindGroup); 2]>,
    color_bg: wgpu::BindGroup,
    snap_bg: wgpu::BindGroup,
    ms_date_bg: Option<wgpu::BindGroup>,
    window_bg: Option<wgpu::BindGroup>,
}

struct TargetReadback {
    buffer: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
    width: u32,
    height: u32,
    row_bytes: u32,
    gs_words: bool,
}

impl TargetReadback {
    fn finish(self, device: &wgpu::Device, lw: u32, lh: u32) -> Option<Vec<u32>> {
        let start = std::env::var_os("DL_GS_READBACK_TRACE").is_some_and(|v| v != "0")
            .then(std::time::Instant::now);
        device.poll(wgpu::PollType::Wait { submission_index: Some(self.submission), timeout: None }).ok()?;
        if let Some(start) = start {
            eprintln!("gs readback bytes={} packed={} wait_ms={:.3}",
                self.buffer.size(), self.gs_words, start.elapsed().as_secs_f64() * 1e3);
        }
        let data = self.buffer.slice(..).get_mapped_range().ok()?;
        if self.gs_words {
            return Some(bytemuck::cast_slice::<u8, u32>(&data).to_vec());
        }
        let (w, h, bpr) = (self.width, self.height, self.row_bytes);
        let mut out = vec![0u32; (lw * lh) as usize];
        let cl = |v: f32| v.floor().clamp(0.0, 255.0) as u32;
        for y in 0..lh {
            let sy = (y * h / lh).min(h - 1);
            let row: &[u16] = bytemuck::cast_slice(&data[(sy * bpr) as usize..(sy * bpr + w * 8) as usize]);
            for x in 0..lw {
                let p = &row[((x * w / lw).min(w - 1) * 4) as usize..][..4];
                out[(y * lw + x) as usize] = cl(f32_of(p[0])) | cl(f32_of(p[1])) << 8 | cl(f32_of(p[2])) << 16 | cl(f32_of(p[3]) * 128.0) << 24;
            }
        }
        Some(out)
    }
}

pub struct FrameDownloads {
    source: Option<TargetReadback>,
    target: Target,
    requests: Vec<(u64, u64, u64, u32, u32)>,
}

impl FrameDownloads {
    pub fn finish(self, device: &wgpu::Device) -> Vec<(u32, Vec<u8>)> {
        let t = self.target;
        let img = self.source.and_then(|source| source.finish(device, t.w, t.h));
        let downloads: Vec<_> = self.requests.into_iter().map(|(bb, pos, rr, madr, qwc)| {
            let (sbp, sbw, spsm) = ((bb & 0x3fff) as u32, ((bb >> 16) & 0x3f) as u32, ((bb >> 24) & 0x3f) as u32);
            let Some(img) = img.as_ref().filter(|_| sbp % 32 == 0 && matches!(spsm, 0 | 1)) else {
                return (madr, vec![0; qwc as usize * 16]);
            };
            let (sx, sy) = ((pos & 0x7ff) as u32, ((pos >> 16) & 0x7ff) as u32);
            let (rw, rh) = ((rr & 0xfff) as u32, ((rr >> 32) & 0xfff) as u32);
            let px: Vec<u32> = (0..rw * rh).map(|i| {
                let (x, y) = (sx + i % rw, sy + i / rw);
                // 32-bit and 24-bit sources share the GS page layout.
                let page = (sbp / 32 + (y / 32) * sbw.max(1) + x / 64) as i64 - t.fbp as i64;
                if page < 0 {
                    return 0;
                }
                let (fx, fy) = ((page as u32 % t.fbw) * 64 + x % 64, (page as u32 / t.fbw) * 32 + y % 32);
                if fx < t.w && fy < t.h { img[(fy * t.w + fx) as usize] } else { 0 }
            }).collect();
            (madr, dlcore::gsfull::gs::pack_download(spsm, &px, qwc as usize * 16))
        }).collect();
        if std::env::var_os("DL_GS_READBACK_TRACE").is_some_and(|v| v != "0") {
            for (address, bytes) in &downloads {
                eprintln!("gs download result {address:#x} bytes={} hash={:016x}",
                    bytes.len(), dlcore::gsfull::pipe::hash(bytes));
            }
        }
        downloads
    }
}

/// CPU-side draw data for one capture. It can be prepared while the GPU thread records the previous field.
pub struct PreparedFrame {
    target: Target,
    scale: u32,
    stats: Stats,
    states: Vec<St>,
    palettes: Vec<u32>,
    vertices: Vec<V>,
    draws: Vec<Draw>,
    dimensions: HashMap<u32, (u32, u32)>,
    depth_remaps: HashMap<u32, u32>,
    barriers: Vec<(usize, usize)>,
    limit: Option<usize>,
    show: Option<String>,
    share_snapshots: bool,
    exact_snapshots: bool,
    reorder_feedback: bool,
    /// Targets drawn at scale 1 whatever `scale` is: the bloom chain's buffers, narrower than the main target
    /// (PCSX2's native scaling for this game). Their half-texel steps then add up as on the console instead of
    /// shifting the glow up and left at 2x (field 5100: 14 buffer pixels).
    native: std::collections::HashSet<u32>,
}

/// Hero skin swap pass (path B, Doc): hero_pass.rs.
pub mod hero_pass;
/// On-screen FPS and game speed counters (DL_OSD=0 off, F10 toggles).
pub mod osd;

pub struct Hw {
    failed: Arc<std::sync::atomic::AtomicBool>,
    failure_wake: Arc<std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>>,
    /// The replacement hero for the next render (hero_pass.rs); taken by render_prepared.
    /// a movie picture shown instead of the game's target (`present_movie`): texture, its bind group, size
    pub movie: Option<(wgpu::Texture, wgpu::BindGroup, u32, u32)>,
    pub movie_active: bool,
    /// On-screen counters (osd.rs): the picture to draw in the window's top-right corner on the next present
    /// (width, height, 0..255 half floats as the blit shader reads them), and its texture.
    pub osd: Option<(u32, u32, Vec<u16>)>,
    osd_tex: Option<(wgpu::Texture, wgpu::BindGroup, u32, u32)>,
    /// Draw the counters (the last picture given in `osd`).
    pub osd_show: bool,
    pub hero: Option<hero_pass::HeroFrame>,
    hero_pass: Option<hero_pass::HeroPass>,
    anisotropy: f64,
    samples: u32,
    dev: wgpu::Device,
    q: wgpu::Queue,
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    bgl0: wgpu::BindGroupLayout,
    bgl1: wgpu::BindGroupLayout,
    dummy_bg: wgpu::BindGroup,
    view_uniforms: HashMap<u32, wgpu::Buffer>,
    readback_pack: Option<wgpu::ComputePipeline>,
    readback_pack_failed: bool,
    ms_date_layout: wgpu::BindGroupLayout,
    pipes: HashMap<Key, wgpu::RenderPipeline>,
    /// The window's surface and its configuration + blit pipeline for that format (made at the first present).
    surface: Option<(wgpu::Surface<'static>, Option<(wgpu::SurfaceConfiguration, wgpu::RenderPipeline)>)>,
    instance: wgpu::Instance,
    window_handle: Option<wgpu::rwh::Win32WindowHandle>,
    surface_recovery_attempted: bool,
    adapter: wgpu::Adapter,
    /// GPU textures by `Tex::key`: bind group, last field used, HD replacement flag.
    texs: HashMap<u64, (Arc<wgpu::BindGroup>, u64, u32)>,
    /// Match HD uploads across GS keys without extending the regular texture cache lifetime.
    hd_texs: HashMap<String, Weak<wgpu::BindGroup>>,
    hd_pack: Option<hd_textures::Pack>,
    hd_pngs: hd_textures::PngCache,
    frame: u64,
    /// Render targets by FBP (kept across fields, as the GS keeps its buffers) and the one shown.
    targets: HashMap<u32, Tg>,
    main_fbp: u32,
    /// DATE set-up pipelines (DATM 0, 1): stencil 1 where the snapshot's alpha bit equals DATM.
    date_pipes: HashMap<u32, [wgpu::RenderPipeline; 2]>,
    ms_load: Option<wgpu::RenderPipeline>,
    shadow_rov: Option<ShadowRov>,
    /// Z re-layout: a target drawn with the main scene's Z buffer (same ZBP, another FBW) gets that depth, pages rearranged.
    zcopy: Option<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
    blit: Option<(wgpu::BindGroupLayout, wgpu::RenderPipeline, wgpu::Sampler)>,
    pub stats: Stats,
}

/// Index in a captured state of each GS register (0: not captured).
const REG_IX: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0;
    while i < CAP_REGS.len() {
        t[CAP_REGS[i]] = (i + 1) as u8;
        i += 1;
    }
    t[0x4f] = 32;
    t
};

#[inline(always)]
pub fn reg(st: &[u64; 33], r: usize) -> u64 {
    match REG_IX[r & 127] {
        0 => 0,
        i => st[i as usize],
    }
}

fn is_shadow_volume(d: &Draw, verts: &[V], cap: &Capture, target: Target, size: [u32; 2], scale: u32) -> bool {
    if d.fbp != target.fbp || d.tex != -(1000 + target.fbp as i32) || d.inst != 1
        || d.key.mask != 8 || d.key.zw || d.key.date != 0 || d.key.ztst != 2
    {
        return false;
    }
    let vertices = &verts[d.first as usize..(d.first + d.n) as usize];
    let st = &cap.states[(vertices[0].st / 2) as usize];
    let at = st[0];
    let c = ((at >> 9) & 1) as usize;
    let tx = reg(st, 0x06 + c);
    if !matches!(at & 7, 4 | 5) || at & 0x150 != 0x50
        || reg(st, 0x4c + c) >> 24 != 0x00ff_ffff00
        || tx & 0x3fff != u64::from(target.fbp * 32)
        || (tx >> 14) & 63 != u64::from(target.fbw)
        || (tx >> 20) & 63 != 0 || (tx >> 34) & 7 != 1
        || reg(st, 0x47 + c) != 0x51001 || reg(st, 0x42 + c) != 0x8000000044
        || reg(st, 0x14 + c) != 1 || reg(st, 0x08 + c) != 0 || reg(st, 0x4a + c) != 0
        || reg(st, 0x46) != 1 || vertices.len() % 3 != 0
    {
        return false;
    }
    let tw = (1u32 << ((tx >> 26) & 15).min(10)) as f32;
    let th = (1u32 << ((tx >> 30) & 15).min(10)) as f32;
    vertices.chunks_exact(3).all(|tri| {
        let [_, _, q] = tri[0].stq;
        tri.iter().all(|v| {
            let native = |axis: usize| {
                ((v.pos[axis] + 1.0) * size[axis] as f32 * 0.5 - 0.5) / scale as f32 + 0.5
            };
            q.is_finite() && q != 0.0 && v.stq[2] == q && v.rgba[3] == tri[0].rgba[3]
                && v.st == tri[0].st
                && (v.stq[0] / q * tw - native(0)).abs() < 0.125
                && (v.stq[1] / q * th - native(1)).abs() < 0.125
        })
    })
}

/// f32 -> IEEE half (values here are small non-negative integers and fractions; round to nearest).
/// A host -> local PSMCT32 upload into the main target (`Capture::uploads`): written into the target's texture; the
/// pixels go through the page layout (BITBLTBUF base / width) to the target's own (FBP, FBW) layout.
fn write_upload(q: &wgpu::Queue, color: &wgpu::Texture, t: Target, scale: u32, lim: (u32, u32), u: &(u64, u64, u64, Vec<u128>, usize)) {
    let (bb, pos, rr, data) = (&u.0, &u.1, &u.2, &u.3);
    let (dbp, dbw) = (((bb >> 32) & 0x3fff) as u32, ((bb >> 48) & 0x3f) as u32);
    let (dx, dy) = (((pos >> 32) & 0x7ff) as u32, ((pos >> 48) & 0x7ff) as u32);
    let (rw, rh) = ((rr & 0xfff) as u32, ((rr >> 32) & 0xfff) as u32);
    if rw == 0 || dbw == 0 || t.fbw == 0 {
        return;
    }
    let (lim_w, lim_h) = lim;
    let n = (rw * rh).min(data.len() as u32 * 4);
    let mut pts: Vec<(u32, u32, u32)> = Vec::with_capacity(n as usize);
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    for i in 0..n {
        let (x, y) = (dx + i % rw, dy + i / rw);
        let page = (dbp / 32 + (y / 32) * dbw + x / 64) as i64 - t.fbp as i64;
        if page < 0 {
            continue;
        }
        let (fx, fy) = ((page as u32 % t.fbw) * 64 + x % 64, (page as u32 / t.fbw) * 32 + y % 32);
        if fx >= lim_w || fy >= lim_h {
            continue;
        }
        let px = (data[(i / 4) as usize] >> (32 * (i % 4))) as u32;
        pts.push((fx, fy, px));
        (x0, y0, x1, y1) = (x0.min(fx), y0.min(fy), x1.max(fx), y1.max(fy));
    }
    if std::env::var("DL_HW_UPLOG").is_ok() {
        eprintln!("hw upload at prim {}: bb {bb:x} {} px, {} placed, bbox ({x0},{y0})-({x1},{y1})", u.4, n, pts.len());
    }
    if pts.is_empty() {
        return;
    }
    let (bw, bh) = ((x1 - x0 + 1) * scale, (y1 - y0 + 1) * scale);
    let mut patch = vec![0u16; (bw * bh * 4) as usize];
    for &(fx, fy, p) in &pts {
        for sy in 0..scale {
            for sx in 0..scale {
                let o = ((((fy - y0) * scale + sy) * bw + (fx - x0) * scale + sx) * 4) as usize;
                patch[o] = f16((p & 0xff) as f32);
                patch[o + 1] = f16(((p >> 8) & 0xff) as f32);
                patch[o + 2] = f16(((p >> 16) & 0xff) as f32);
                patch[o + 3] = f16((p >> 24) as f32 / 128.0);
            }
        }
    }
    q.write_texture(
        wgpu::TexelCopyTextureInfo { texture: color, mip_level: 0, origin: wgpu::Origin3d { x: x0 * scale, y: y0 * scale, z: 0 }, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&patch),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bw * 8), rows_per_image: Some(bh) },
        wgpu::Extent3d { width: bw, height: bh, depth_or_array_layers: 1 },
    );
}

fn f16(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        return s;
    }
    if e >= 31 {
        return s | 0x7c00;
    }
    let h = ((e as u32) << 10) | (m >> 13);
    let h = h + ((m >> 12) & 1);
    s | h as u16
}

fn f32_of(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    if e == 0 {
        return s * m * (2.0f32).powi(-24);
    }
    if e == 31 {
        return s * f32::INFINITY;
    }
    s * (1.0 + m / 1024.0) * (2.0f32).powi(e - 15)
}

/// True when the adapter the game will use (high performance preference) is an integrated or software GPU: the defaults
/// that cost fill rate and bandwidth (internal scale 2, MSAA, ROV shadows) are lowered there; explicit DL_* settings still win.
pub fn adapter_is_integrated() -> bool {
    use std::sync::OnceLock;
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(ad) = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })) else { return false };
        let t = ad.get_info().device_type;
        eprintln!("hw: adapter class {t:?}");
        matches!(t, wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu)
    })
}

fn fallback_backends(primary: wgpu::Backends, selected: Option<wgpu::Backend>) -> Vec<wgpu::Backends> {
    let same = selected.map(wgpu::Backends::from).unwrap_or(primary);
    let mut attempts = vec![same];
    if cfg!(target_os = "windows") {
        for backend in [wgpu::Backends::DX12, wgpu::Backends::VULKAN, wgpu::Backends::GL] {
            if backend != same { attempts.push(backend); }
        }
    }
    attempts
}

fn claim_surface_recovery(attempted: &mut bool, device_failed: bool) -> bool {
    !device_failed && !std::mem::replace(attempted, true)
}

#[cfg(test)]
mod startup_tests {
    use super::*;

    #[test]
    fn surface_recovery_is_bounded_and_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Hw>();
        assert_send::<wgpu::rwh::Win32WindowHandle>();
        let mut attempted = false;
        assert!(!claim_surface_recovery(&mut attempted, true));
        assert!(!attempted);
        assert!(claim_surface_recovery(&mut attempted, false));
        // A successful present, timeout or outdated surface never resets this budget.
        assert!(!claim_surface_recovery(&mut attempted, false));
        assert!(!claim_surface_recovery(&mut attempted, true));
    }

    #[test]
    fn fallback_order_and_boundaries() {
        let plan = fallback_backends(wgpu::Backends::all(), Some(wgpu::Backend::Dx12));
        assert_eq!(plan[0], wgpu::Backends::DX12);
        if cfg!(target_os = "windows") {
            assert_eq!(plan, [wgpu::Backends::DX12, wgpu::Backends::VULKAN, wgpu::Backends::GL]);
            assert_eq!(fallback_backends(wgpu::Backends::VULKAN, Some(wgpu::Backend::Vulkan)),
                [wgpu::Backends::VULKAN, wgpu::Backends::DX12, wgpu::Backends::GL]);
        }
        assert_eq!(fallback_backends(wgpu::Backends::GL, None)[0], wgpu::Backends::GL);
    }
}

fn gpu_scopes(dev: &wgpu::Device) -> [wgpu::ErrorScopeGuard; 3] {
    [dev.push_error_scope(wgpu::ErrorFilter::OutOfMemory),
     dev.push_error_scope(wgpu::ErrorFilter::Internal),
     dev.push_error_scope(wgpu::ErrorFilter::Validation)]
}

fn finish_gpu_scopes(scopes: [wgpu::ErrorScopeGuard; 3]) -> Option<String> {
    let mut error = None;
    for scope in scopes.into_iter().rev() {
        if let Some(e) = pollster::block_on(scope.pop()) {
            error.get_or_insert_with(|| e.to_string());
        }
    }
    error
}

impl Hw {
    pub fn new() -> Option<Hw> {
        Hw::with_window(None)
    }

    /// With `win`: the picture goes to that window's swapchain (`present_window`), no read back.
    pub fn with_window(win: Option<wgpu::SurfaceTargetUnsafe>) -> Option<Hw> {
        Self::try_window(win, None, false, &mut None).map_err(|e| eprintln!("hw: startup failed: {e}")).ok()
    }

    /// The caller keeps the Win32 window alive until the render thread stops.
    /// No unsafe Send wrapper is needed: Hw itself must satisfy Send.
    pub fn window_with_fallback(mut target: impl FnMut() -> wgpu::SurfaceTargetUnsafe) -> Option<Hw> {
        let primary = wgpu::InstanceDescriptor::new_without_display_handle_from_env().backends;
        let mut selected = None;
        match Self::try_window(Some(target()), Some(primary), false, &mut selected) {
            Ok(hw) => return Some(hw),
            Err(e) => eprintln!("hw: requested graphics failed: {e}"),
        }
        for backend in fallback_backends(primary, selected) {
            eprintln!("hw: trying {backend:?} without ROV/MSAA");
            match Self::try_window(Some(target()), Some(backend), true, &mut selected) {
                Ok(hw) => return Some(hw),
                Err(e) => eprintln!("hw: fallback {backend:?} failed: {e}"),
            }
        }
        eprintln!("hw: GPU startup exhausted; using software GS");
        None
    }

    fn try_window(win: Option<wgpu::SurfaceTargetUnsafe>, backend: Option<wgpu::Backends>, simple: bool, selected: &mut Option<wgpu::Backend>) -> Result<Hw, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        if let Some(backend) = backend { desc.backends = backend; }
        let inst = wgpu::Instance::new(desc);
        let window_handle = match &win {
            Some(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(wgpu::rwh::RawDisplayHandle::Windows(_)),
                raw_window_handle: wgpu::rwh::RawWindowHandle::Win32(handle),
            }) => Some(*handle),
            _ => None,
        };
        let surface = match win {
            Some(t) => Some(unsafe { inst.create_surface_unsafe(t) }.map_err(|e| format!("surface: {e}"))?),
            None => None,
        };
        let ad = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface.as_ref(),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("adapter: {e}"))?;
        *selected = Some(ad.get_info().backend);
        eprintln!("hw: adapter {:?} ({:?})", ad.get_info().name, ad.get_info().backend);
        let windowed = surface.is_some();
        let requested = if simple { 1 } else { std::env::var("DL_MSAA").ok().and_then(|v| v.parse::<u32>().ok())
            // 16x by default on discrete GPUs (the best the adapter supports is picked below); the ordered (ROV) shadow
            // volumes work at any sample count
            .unwrap_or(if surface.is_some() && !adapter_is_integrated() { 16 } else { 1 }) };
        let feature = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        let color = ad.get_texture_format_features(wgpu::TextureFormat::Rgba16Float).flags;
        let depth = ad.get_texture_format_features(wgpu::TextureFormat::Depth24PlusStencil8).flags;
        let samples = [16, 8, 4, 2].into_iter().find(|&n| n <= requested
            && ad.features().contains(feature) && color.sample_count_supported(n)
            && depth.sample_count_supported(n)
            && color.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)).unwrap_or(1);
        let request_rov = !simple && std::env::var_os("DL_SHADOW_ROV").is_none_or(|v| v == "1");
        let use_rov = request_rov && samples > 1 && ad.get_info().backend == wgpu::Backend::Dx12
            && ad.features().contains(wgpu::Features::PASSTHROUGH_SHADERS)
            && ad.get_texture_format_features(wgpu::TextureFormat::R32Uint).flags
                .contains(wgpu::TextureFormatFeatureFlags::STORAGE_READ_WRITE);
        // packed alpha: four 8-bit samples per word; the smallest format that holds every sample first
        let rov_formats = [wgpu::TextureFormat::R32Uint, wgpu::TextureFormat::Rg32Uint, wgpu::TextureFormat::Rgba32Uint]
            .into_iter().filter(|&format| use_rov && ShadowRov::format_words(format) >= samples.div_ceil(4)
                && ad.get_texture_format_features(format).flags
                    .contains(wgpu::TextureFormatFeatureFlags::STORAGE_READ_WRITE));
        if request_rov && rov_formats.clone().next().is_none() {
            let rw = |f: wgpu::TextureFormat| ad.get_texture_format_features(f).flags.contains(wgpu::TextureFormatFeatureFlags::STORAGE_READ_WRITE);
            eprintln!("hw: ROV off: dx12 {} passthrough {} r32 rw {} rg32 rw {} rgba32 rw {}", ad.get_info().backend == wgpu::Backend::Dx12,
                ad.features().contains(wgpu::Features::PASSTHROUGH_SHADERS), rw(wgpu::TextureFormat::R32Uint),
                rw(wgpu::TextureFormat::Rg32Uint), rw(wgpu::TextureFormat::Rgba32Uint));
        }
        let mut required_features = if samples > 1 { feature } else { wgpu::Features::empty() };
        if rov_formats.clone().next().is_some() {
            required_features |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
        eprintln!("hw: MSAA {samples}x (requested {requested}x)");
        let (dev, q) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("hw gs"), required_features, ..Default::default() })).map_err(|e| format!("device: {e}"))?;
        let failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let failure_wake: Arc<std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>> = Arc::new(std::sync::OnceLock::new());
        let errors = failed.clone();
        let wake = failure_wake.clone();
        dev.on_uncaptured_error(Arc::new(move |e| {
            if !errors.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("hw: unrecoverable GPU error: {e}; restart required (GS VRAM cannot be migrated live)");
            }
            if let Some(wake) = wake.get() { wake(); }
        }));
        let lost = failed.clone();
        let wake = failure_wake.clone();
        dev.set_device_lost_callback(move |reason, message| {
            if reason != wgpu::DeviceLostReason::Destroyed {
                if !lost.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("hw: device lost: {reason:?}: {message}; restart required");
                }
                if let Some(wake) = wake.get() { wake(); }
            }
        });
        let scopes = gpu_scopes(&dev);
        let shadow_rov = rov_formats.into_iter().find_map(|format| ShadowRov::new(&dev, format, samples));
        if request_rov {
            eprintln!("hw: DX12 ROV shadow {}", if shadow_rov.is_some() { "enabled" } else { "unavailable" });
        }
        if std::env::var_os("DL_SOFT_SHADOWS").is_some_and(|v| v == "1") {
            eprintln!("hw: soft shadows {}", if shadow_rov.is_some() { "on" } else { "off (they need the DX12 ROV shadow path)" });
        }
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hw.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("hw.wgsl").into()) });
        let bgl0 = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hw states"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let bgl1 = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hw texture"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            }],
        });
        let dummy = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("hw dummy"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_view = dummy.create_view(&Default::default());
        let dummy_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hw dummy"),
            layout: &bgl1,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&dummy_view) }],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw"), bind_group_layouts: &[Some(&bgl0), Some(&bgl1), Some(&bgl1)], immediate_size: 0 });
        let ms_date_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hw multisampled DATE source"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, count: None,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: true },
            }],
        });
        let anisotropy = std::env::var("DL_ANISO").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(if windowed && !adapter_is_integrated() { 4 } else { 1 }).clamp(1, 16) as f64;
        let mut hw = Hw { failed, failure_wake, movie: None, movie_active: false, osd: None, osd_tex: None, osd_show: false, hero: None, hero_pass: None, anisotropy, samples, dev, q, module, layout, bgl0, bgl1, dummy_bg, view_uniforms: HashMap::new(), readback_pack: None, readback_pack_failed: false, ms_date_layout, instance: inst, window_handle, surface_recovery_attempted: false, surface: surface.map(|s| (s, None)), adapter: ad, pipes: HashMap::new(), texs: HashMap::new(), hd_texs: HashMap::new(), hd_pack: hd_textures::Pack::from_env(), hd_pngs: hd_textures::PngCache::new(), frame: 0, targets: HashMap::new(), main_fbp: 0, date_pipes: HashMap::new(), ms_load: None, shadow_rov, zcopy: None, blit: None, stats: Stats::default() };
        hw.ensure_pipeline(Key { blend: None, shadow_count: false, ztst: 1, zw: true, mask: 15, date: 0, samples });
        hw.ensure_blit();
        let surface_result = hw.configure_window(640, 448);
        let errors = finish_gpu_scopes(scopes);
        surface_result?;
        if let Some(error) = errors { return Err(error); }
        if hw.failed.load(std::sync::atomic::Ordering::Relaxed) { return Err("device lost during initialization".into()); }
        Ok(hw)
    }

    fn ensure_pipeline(&mut self, k: Key) {
        if !self.pipes.contains_key(&k) {
            let compile = std::env::var_os("DL_HW_PSO_LOG").is_some_and(|v| v != "0");
            let started = compile.then(std::time::Instant::now);
            use wgpu::{BlendComponent as BC, BlendFactor as F, BlendOperation as O};
            let blend = k.blend.filter(|_| !k.reads_blend_dst()).map(|(a, b, c, d)| {
                let cf = match c {
                    0 => F::SrcAlpha,
                    1 => F::DstAlpha,
                    _ => F::Constant,
                };
                let icf = match c {
                    0 => F::OneMinusSrcAlpha,
                    1 => F::OneMinusDstAlpha,
                    _ => F::OneMinusConstant,
                };
                // (A - B) * C + D with A, B, D in {Cs 0, Cd 1, 0 2}
                let (s, dd, op) = match (a, b, d) {
                    (0, 1, 1) => (cf, icf, O::Add),
                    (0, 2, 1) => (cf, F::One, O::Add),
                    (0, 2, 2) => (cf, F::Zero, O::Add),
                    (2, 0, 1) => (cf, F::One, O::ReverseSubtract),
                    (1, 0, 0) => (icf, cf, O::Add),
                    (1, 2, 0) => (F::One, cf, O::Add),
                    (1, 2, 2) => (F::Zero, cf, O::Add),
                    (0, 1, 2) => (cf, cf, O::Subtract),
                    (2, 1, 0) => (F::One, cf, O::Subtract),
                    (2, 1, 1) => (F::Zero, icf, O::Add),
                    (_, _, 1) if a == b => (F::Zero, F::One, O::Add),
                    (_, _, 0) if a == b => (F::One, F::Zero, O::Add),
                    _ => (F::One, F::Zero, O::Add),
                };
                wgpu::BlendState { color: BC { src_factor: s, dst_factor: dd, operation: op }, alpha: BC { src_factor: F::One, dst_factor: if k.shadow_count { F::One } else { F::Zero }, operation: O::Add } }
            });
            let mut wm = wgpu::ColorWrites::empty();
            for (i, w) in [wgpu::ColorWrites::RED, wgpu::ColorWrites::GREEN, wgpu::ColorWrites::BLUE, wgpu::ColorWrites::ALPHA].into_iter().enumerate() {
                if k.mask & (1 << i) != 0 {
                    wm |= w;
                }
            }
            let cmp = match k.ztst {
                0 => wgpu::CompareFunction::Never,
                2 => wgpu::CompareFunction::GreaterEqual,
                3 => wgpu::CompareFunction::Greater,
                _ => wgpu::CompareFunction::Always,
            };
            let attrs = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32, 2 => Float32, 3 => Uint8x4, 4 => Float32x3, 5 => Uint32];
            let p = self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hw gs"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<V>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some(if k.shadow_count { "fs_shadow_count" } else { "fs" }),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("gs_anisotropy", self.anisotropy)],
                        ..Default::default()
                    },
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend, write_mask: wm })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth24PlusStencil8,
                    depth_write_enabled: Some(k.zw),
                    depth_compare: Some(cmp),
                    stencil: if k.date != 0 {
                        let f = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Keep };
                        wgpu::StencilState { front: f, back: f, read_mask: 0xff, write_mask: 0 }
                    } else {
                        Default::default()
                    },
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: k.samples, ..Default::default() },
                multiview_mask: None,
                cache: None,
            });
            if let Some(started) = started {
                eprintln!("hw pipeline: render {} {:?} {:.2} ms", self.frame, k, started.elapsed().as_secs_f64() * 1000.0);
            }
            self.pipes.insert(k, p);
        }
    }

    /// Draw `cap`'s prims aimed at `t` over `init` (the target's PSMCT32 pixels at the field's start, w x h) at
    /// `scale`. Returns RGBA8 (alpha in GS units) of (w * scale) x (h * scale).
    /// One-line resource summary (cached GPU textures / pipelines / targets and the last field's phase times).
    pub fn diag(&self) -> String {
        let tb: u64 = self.targets.values().map(|g| {
            let samples = u64::from(g.depth.sample_count());
            let ms_color = if g.ms_color_view.is_some() { 8 * samples } else { 0 };
            let resolve_snapshots = if g.resolve_snapshots.is_some() { 16 } else { 0 };
            let bytes_per_pixel = 16 + 4 * samples + ms_color + resolve_snapshots;
            u64::from(g.w) * u64::from(g.h) * bytes_per_pixel
        }).sum();
        let s = &self.stats;
        format!(
            "texs {} pipes {} targets {} ({} MB) uploads {} draws {} build {:.1} tex {:.1} gpu {:.1} | passes {} ms {} copies {} runs {} date {} zcopy {} prims {} rov {}",
            self.texs.len(),
            self.pipes.len(),
            self.targets.len(),
            tb >> 20,
            s.tex_uploads,
            s.draws,
            s.ms_build,
            s.ms_tex,
            s.ms_gpu,
            s.passes,
            s.ms_passes,
            s.fb_copies,
            s.under_runs,
            s.date_setups,
            s.zcopies,
            s.prims,
            s.shadow_rov_runs
        )
    }

    /// Convert captured GS primitives to GPU vertices and draw state without accessing the device.
    pub fn prepare(cap: &Capture, t: Target, scale: u32, samples: u32) -> PreparedFrame {
        let t0 = std::time::Instant::now();
        let mut stats = Stats::default();
        let align_shadow = std::env::var_os("DL_SHADOW_ALIGN").is_none_or(|v| v != "0");
        let count_shadow = std::env::var_os("DL_SHADOW_COUNT").is_some_and(|v| v != "0");
        let exact_shadow_feedback = std::env::var_os("DL_SHADOW_EXACT_FEEDBACK").is_some_and(|v| v == "1");
        // states: entry 2 i normal, 2 i + 1 with the alpha test inverted (AFAIL pass)
        let mut sts = Vec::with_capacity(cap.states.len() * 2);
        for st in &cap.states {
            let at = st[0];
            let c = ((at >> 9) & 1) as usize;
            let (tex0, tex1, clamp, test) = (reg(st, 0x06 + c), reg(st, 0x14 + c), reg(st, 0x08 + c), reg(st, 0x47 + c));
            let fl = ((at >> 4) & 1) as u32
                | (((at >> 8) & 1) as u32) << 1
                | (((at >> 5) & 1) as u32) << 2
                | (((tex0 >> 34) & 1) as u32) << 3
                | (((tex0 >> 35) & 3) as u32) << 4
                | ((test & 1) as u32) << 6
                | (((test >> 1) & 7) as u32) << 7
                | (((test >> 4) & 0xff) as u32) << 10
                | ((tex1 & 1) as u32) << 19
                | (((tex1 >> 19) & 3) as u32) << 20
                | (((tex1 >> 2) & 7) as u32) << 22
                | (((tex1 >> 6) & 7) as u32) << 25
                | (((tex1 >> 5) & 1) as u32) << 28
                | ((reg(st, 0x4a + c) & 1) as u32) << 29;
            // a.y: LOD K (12-bit signed, low 16 bits) and the blend's FIX (bits 16-23, for the shader blend)
            let k = (((((tex1 >> 32) & 0xfff) as i32) << 20 >> 20) as u32 & 0xffff) | (((reg(st, 0x42 + c) >> 32) & 0xff) as u32) << 16;
            let (tw, th) = (1u32 << ((tex0 >> 26) & 15).min(10), 1u32 << ((tex0 >> 30) & 15).min(10));
            let mut fog = reg(st, 0x3d) as u32 & 0xff_ffff;
            // c.z bits 24-31: the blend's A, B, C, D codes for the shader blend (nonzero: A != B)
            let alpha = reg(st, 0x42 + c);
            let blend = (at & 0x40 != 0).then_some(((alpha & 3) as u8, ((alpha >> 2) & 3) as u8, ((alpha >> 4) & 3) as u8, ((alpha >> 6) & 3) as u8));
            if shader_blend(blend) {
                fog |= ((alpha & 0xff) as u32) << 24;
            }
            let mut s = St([fl, k, tw, th, (clamp & 3) as u32, ((clamp >> 2) & 3) as u32, ((clamp >> 4) & 0x3ff) as u32, ((clamp >> 14) & 0x3ff) as u32, ((clamp >> 24) & 0x3ff) as u32, ((clamp >> 34) & 0x3ff) as u32, fog, 0]);
            sts.push(s);
            s.0[0] |= 1 << 18;
            sts.push(s);
        }
        // a field without any prim (the first fields of a cold boot): a storage binding cannot be empty
        if sts.is_empty() {
            sts.push(St([0; 12]));
        }
        // PSMT8H palettes of states that read a target's alpha byte as an index (RGBA8 words, 256 per palette)
        let mut cluts: Vec<u32> = Vec::new();
        let mut verts: Vec<V> = Vec::with_capacity(cap.prims.len() * 3);
        let lim: Option<usize> = std::env::var("DL_HW_LIMIT").ok().and_then(|v| v.parse().ok());
        let show = std::env::var("DL_HW_SHOW").ok();
        let run_under = std::env::var_os("DL_HW_SNAPEACH").is_none();
        let exact_under = std::env::var("DL_HW_SHADOW").map_or(true, |v| v != "fast");
        let reorder_under = std::env::var_os("DL_HW_UNDER_ORDER").is_some_and(|value| value != "0")
            && lim.is_none() && show.is_none() && run_under && exact_under;
        let mut draws: Vec<Draw> = Vec::with_capacity(cap.states.len() * 2);
        let mut pend: Option<(u32, Draw)> = None;
        // Offscreen 16-bit surfaces only need a GPU target when they are also
        // sampled as 16-bit textures, for example by the heat haze pass.
        let mut sampled_16 = [false; 512];
        for st in &cap.states {
            let context = ((st[0] >> 9) & 1) as usize;
            let tex0 = reg(st, 0x06 + context);
            let base = (tex0 & 0x3fff) as usize;
            if st[0] & 0x10 != 0 && base % 32 == 0 && matches!((tex0 >> 20) & 0x3f, 0x02 | 0x0a) {
                sampled_16[base / 32] = true;
            }
        }
        // Targets drawn this field: FBP -> (FBW, rows).
        let mut tdim: HashMap<u32, (u32, u32)> = HashMap::new();
        tdim.insert(t.fbp, (t.fbw, t.h));
        for st in &cap.states {
            let c = ((st[0] >> 9) & 1) as usize;
            let fr = reg(st, 0x4c + c);
            let fbp = (fr & 0x1ff) as u32;
            let format = (fr >> 24) & 0x3f;
            if fbp == t.fbp || (format > 1 && !(sampled_16[fbp as usize] && matches!(format, 0x02 | 0x0a))) {
                continue;
            }
            let y1 = (((reg(st, 0x40 + c) >> 48) & 0x7ff) as u32 + 1).min(1024);
            // The game draws the same buffer (glow pyramid: 0x1BC / 0x1DC / 0x1FC) with changing FBW and reads it with the TBW of its
            // last write: a logical image of that width in the top left corner. So the target is as wide as the widest FBW used.
            let e = tdim.entry(fbp).or_insert((1, 0));
            // a GS frame is at most 2048 wide (FBW 32): wider FBWs (cutscene effects) would exceed the GPU's texture size at scale 3
            e.0 = e.0.max(((fr >> 16) & 0x3f).clamp(1, 32) as u32);
            e.1 = e.1.max(y1);
        }
        // Both FRAME and page-aligned texture addresses select one of 512 GS pages.
        let mut target_sizes = [None; 512];
        for (&fbp, &size) in &tdim {
            if let Some(entry) = target_sizes.get_mut(fbp as usize) {
                *entry = Some(size);
            }
        }
        // the bloom chain's buffers (narrower than the main target) at scale 1; DL_HW_GLOW_NATIVE=0: all at `scale`
        let native: std::collections::HashSet<u32> = if scale > 1 && std::env::var_os("DL_HW_GLOW_NATIVE").is_none_or(|v| v != "0") {
            tdim.iter().filter(|(&f, &(fbw, _))| f != t.fbp && fbw < t.fbw).map(|(&f, _)| f).collect()
        } else {
            Default::default()
        };
        let ts = |f: u32| if native.contains(&f) { 1 } else { scale };
        // targets drawn as PSMCT24: their alpha byte is not theirs (Ratchet's own PSMT8H texture lives there, at FBP 0)
        let ct24: std::collections::HashSet<u32> = cap.states.iter().filter_map(|st| { let c = ((st[0] >> 9) & 1) as usize; let fr = reg(st, 0x4c + c); ((fr >> 24) & 0x3f == 1).then_some((fr & 0x1ff) as u32) }).collect();
        // The GS has one Z buffer per ZBP: other targets that test against the main scene's ZBP (glow masks) read the main depth
        // with their own FBW. zfix: target FBP -> its FBW in those draws; main_z: ZBP of the main target.
        let mut main_z: Option<u32> = None;
        let mut zfix: HashMap<u32, u32> = HashMap::new();
        for st in &cap.states {
            let c = ((st[0] >> 9) & 1) as usize;
            let (fr, zb, te) = (reg(st, 0x4c + c), reg(st, 0x4e + c), reg(st, 0x47 + c));
            if (fr & 0x1ff) as u32 == t.fbp && (te >> 16) & 1 != 0 && main_z.is_none() {
                main_z = Some((zb & 0x1ff) as u32);
            }
        }
        if let Some(mzbp) = main_z {
            for st in &cap.states {
                let c = ((st[0] >> 9) & 1) as usize;
                let (fr, zb, te) = (reg(st, 0x4c + c), reg(st, 0x4e + c), reg(st, 0x47 + c));
                let fbp = (fr & 0x1ff) as u32;
                if fbp != t.fbp && (te >> 16) & 1 != 0 && (zb & 0x1ff) as u32 == mzbp && tdim.contains_key(&fbp) {
                    zfix.insert(fbp, (((fr >> 16) & 0x3f) as u32).max(1));
                }
            }
        }
        if std::env::var("DL_HW_NOZFIX").is_ok() {
            zfix.clear();
        }
        // uploads into the main target happen between prims (the front end clears the buffer, uploads its backdrop, then draws the menu):
        // `barriers` = (draw index, upload index); draws never merge across one
        let mut barriers: Vec<(usize, usize)> = Vec::new();
        let mut next_up = 0usize;
        let mut bar = 0usize;
        // debug: DL_HW_LIMIT=N draws only the first N prims of the field (finding which draw makes a wrong pixel)
        let prim_limit = std::env::var("DL_HW_LIMIT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
        // debug: DL_HW_PRIMLOG=a,b prints the state of prims a..b
        let prim_log = std::env::var("DL_HW_PRIMLOG").ok().and_then(|v| v.split_once(',').map(|(a, b)| (a.parse::<usize>().unwrap_or(0), b.parse::<usize>().unwrap_or(0))));
        let enable_t8h = std::env::var("DL_HW_NO_T8H").is_err();
        let radar_bezel = misplaced_radar_bezel(cap, t);
        let mut last_target_layout = [None; 512];
        let mut draw_state: Option<(u32, DrawState)> = None;
        for (pi, &(ty, vs, si)) in cap.prims.iter().enumerate() {
            if pi >= prim_limit {
                break;
            }
            while next_up < cap.uploads.len() && cap.uploads[next_up].4 <= pi {
                if let Some((_, d)) = pend.take() {
                    draws.push(d);
                }
                barriers.push((draws.len(), next_up));
                bar = draws.len();
                next_up += 1;
            }
            stats.prims += 1;
            let st = &cap.states[si as usize];
            let at = st[0];
            let c = ((at >> 9) & 1) as usize;
            let frame = reg(st, 0x4c + c);
            let fbp = (frame & 0x1ff) as u32;
            let Some((tfbw, trows)) = target_sizes[fbp as usize] else {
                stats.other_fb += 1;
                continue;
            };
            let pscale = ts(fbp);
            let layout = ((frame >> 24) & 0x3f, (frame >> 16) & 0x3f);
            if layout.0 > 1 && !(sampled_16[fbp as usize] && matches!(layout.0, 0x02 | 0x0a)) {
                stats.other_fb += 1;
                continue;
            }
            let (gw, gh) = ((tfbw * 64 * pscale) as f32, (trows * pscale) as f32);
            if ty < 3 {
                stats.lines += 1;
                continue;
            }
            let (test, zbuf, alpha) = (reg(st, 0x47 + c), reg(st, 0x4e + c), reg(st, 0x42 + c));
            let xyo = reg(st, 0x18 + c);
            let (ofx, mut ofy) = ((xyo & 0xffff) as f32, ((xyo >> 32) & 0xffff) as f32);
            if radar_bezel.contains(&Some(si)) {
                // The bezel's 50 Hz vertices differ by 230 GS pixels after XYOFFSET.
                // Scale that layout to the 416-line radar viewport.
                ofy -= 202.0 * 16.0;
            }
            // The depth divisors are powers of two, so these reciprocals are exact.
            let (zmax, inv_z) = match (zbuf >> 24) & 0xf {
                0 => (u32::MAX, 1.0 / 4294967296.0),
                1 => (0x00ff_ffff, 1.0 / 16777216.0),
                _ => (0xffff, 1.0 / 65536.0),
            };
            let zn = |z: u32| (z.min(zmax) as f64 * inv_z) as f32;
            let tme = at & 0x10 != 0;
            let fst = at & 0x100 != 0;
            let tex0 = reg(st, 0x06 + c);
            let shadow_mask = (align_shadow || count_shadow) && tme && !fst && fbp == t.fbp
                && tex0 & 0x3fff == (fbp * 32) as u64 && tex0 >> 14 & 0x3f == tfbw as u64
                && tex0 >> 20 & 0x3f == 0 && tex0 >> 34 & 7 == 1
                && frame >> 32 == 0x00ff_ffff && test == 0x51001 && alpha == 0x8000000044
                && reg(st, 0x14 + c) == 1 && reg(st, 0x08 + c) == 0;
            // Experimental for the volume pass: 127 and 130 step the alpha counter by
            // one after decoding the positive and negative halves around 128.
            let shadow_count = count_shadow && shadow_mask && at & 0x40 != 0 && matches!(ty, 4 | 5)
                && matches!(vs[0].rgba[3], 127 | 130) && vs.iter().all(|v| v.rgba[3] == vs[0].rgba[3]);
            let mut tex = if tme && !shadow_count { cap.state_tex[si as usize] } else { -1 };
            if tme && !shadow_count {
                // a texture at a target drawn this field: sampled from that GPU target (tex -(1000 + FBP); its own: a snapshot)
                let tbp = (tex0 & 0x3fff) as u32;
                let tpsm = (tex0 >> 20) & 0x3f;
                // PSMT8H (0x1b) of a PSMCT32 target: the alpha byte of its pixels indexes the palette (the glow chain starts so)
                // debug switches: DL_HW_NO_T8H / DL_HW_NO_REMAP turn the PSMT8H palette read / the TBW != FBW page remap off
                let t8h = enable_t8h && tpsm == 0x1b && tex >= 0 && cap.textures[tex as usize].clut.len() == 256 && !ct24.contains(&(tbp / 32));
                // (the TBW is not compared with the target's FBW: see `tdim`)
                let source = (tbp / 32) as usize;
                let source_is_16 = last_target_layout[source].is_some_and(|(psm, _)| matches!(psm, 0x02 | 0x0a));
                let t16 = matches!(tpsm, 0x02 | 0x0a)
                    && last_target_layout[source] == Some((tpsm, (tex0 >> 14) & 0x3f));
                if (t16 || (!source_is_16 && (tpsm <= 1 || t8h))) && tbp % 32 == 0 && target_sizes[source].is_some() {
                    if t8h && sts[si as usize * 2].0[0] & (1 << 31) == 0 {
                        let n = (cluts.len() / 256) as u32;
                        cluts.extend(cap.textures[tex as usize].clut.iter().map(|c| u32::from_le_bytes(*c)));
                        for k in 0..2 {
                            sts[si as usize * 2 + k].0[0] |= 1 << 31;
                            sts[si as usize * 2 + k].0[11] |= n & 0xffff;
                        }
                    }
                    if t16 {
                        let texa = reg(st, 0x3b);
                        let alpha = (texa & 0xff) as u32 | (((texa >> 32) & 0xff) as u32) << 8;
                        let aem = ((texa >> 15) & 1) as u32;
                        for k in 0..2 {
                            sts[si as usize * 2 + k].0[11] |= (1 << 23) | (aem << 24) | alpha;
                        }
                    }
                    tex = -(1000 + (tbp / 32) as i32);
                    sts[si as usize * 2].0[0] |= 1 << 30;
                    sts[si as usize * 2 + 1].0[0] |= 1 << 30;
                    // the source target's own scale (bits 20-21 of word 11; the shader reads it in texels of that target)
                    let src_scale = ts(tbp / 32).min(3);
                    for k in 0..2 {
                        sts[si as usize * 2 + k].0[11] = (sts[si as usize * 2 + k].0[11] & !(3 << 20)) | src_scale << 20;
                    }
                    // The shadow volume updates only alpha through a screen-aligned read.
                    // Let the shader preserve that alignment on the enlarged framebuffer.
                    if align_shadow && scale > 1 && shadow_mask {
                        sts[si as usize * 2].0[11] |= 1 << 19;
                        sts[si as usize * 2 + 1].0[11] |= 1 << 19;
                    }
                    stats.fb_tex += 1;
                    if stats.fb_tex <= 3 && std::env::var("DL_HW_DBG").is_ok() {
                        eprintln!("fbtex prim ty {ty} at {at:#x} tex0 {tex0:#x} tex1 {:#x} clamp {:#x} test {:#x} alpha {:#x} vs {:?}", reg(st, 0x14 + c), reg(st, 0x08 + c), reg(st, 0x47 + c), reg(st, 0x42 + c), &vs[..if ty == 6 { 2 } else { 3 }]);
                    }
                }
            }
            last_target_layout[fbp as usize] = Some(layout);
            if tme && tex >= 0 {
                let t0 = &cap.textures[tex as usize];
                let mx = (t0.levels.len() as u32).min(32 - t0.levels[0].0.max(t0.levels[0].1).max(1).leading_zeros()) - 1;
                let fl = &mut sts[si as usize * 2].0[0];
                let cur = (*fl >> 22) & 7;
                if cur > mx {
                    *fl = (*fl & !(7 << 22)) | (mx << 22);
                    sts[si as usize * 2 + 1].0[0] = (sts[si as usize * 2 + 1].0[0] & !(7 << 22)) | (mx << 22);
                }
            }
            if let Some((a, b)) = prim_log {
                if pi >= a && pi < b {
                    let t0 = reg(st, 0x06 + c);
                    let n = if ty == 6 { 2 } else { 3 };
                    let xy: Vec<(f32, f32)> = vs[..n].iter().map(|v| ((v.x as f32 - ofx) / 16.0, (v.y as f32 - ofy) / 16.0)).collect();
                    // texel coordinates of each vertex (UV / 16, or S/Q, T/Q times the texture size)
                    let (ltw, lth) = ((1u32 << ((t0 >> 26) & 15).min(10)) as f32, (1u32 << ((t0 >> 30) & 15).min(10)) as f32);
                    let uv: Vec<(f32, f32)> = vs[..n]
                        .iter()
                        .map(|v| if fst { (v.u as f32 / 16.0, v.v as f32 / 16.0) } else { let q = if v.q != 0.0 { v.q } else { 1.0 }; (v.s / q * ltw, v.t / q * lth) })
                        .collect();
                    eprintln!(
                        "prim {pi} ty {ty} state {si} frame fbp {fbp:#x} psm {:#x} fbw {} | tme {tme} tex id {tex} tex0 tbp {:#x} tbw {} psm {:#x} tw {} th {} | flags {:#x} alpha {alpha:#x} test {test:#x} zbuf {zbuf:#x} | xy {xy:?} uv {uv:?} sc {:?}",
                        (frame >> 24) & 0x3f,
                        (frame >> 16) & 0x3f,
                        t0 & 0x3fff,
                        (t0 >> 14) & 0x3f,
                        (t0 >> 20) & 0x3f,
                        1u32 << ((t0 >> 26) & 15).min(10),
                        1u32 << ((t0 >> 30) & 15).min(10),
                        sts[si as usize * 2].0[0],
                        {
                            let sc = reg(st, 0x40 + c);
                            [sc & 0x7ff, (sc >> 16) & 0x7ff, (sc >> 32) & 0x7ff, (sc >> 48) & 0x7ff]
                        }
                    );
                }
            }
            let tw = sts[si as usize * 2].0[2] as f32;
            let th = sts[si as usize * 2].0[3] as f32;
            let mk = |v: &Vtx, col: [u8; 4], z: u32, f: u8, stq: Option<[f32; 3]>| -> V {
                let stq = stq.unwrap_or(if fst { [v.u as f32 / 16.0, v.v as f32 / 16.0, 1.0] } else { [v.s, v.t, if v.q != 0.0 { v.q } else { 1.0 }] });
                V {
                    pos: [((v.x as f32 - ofx) / 16.0 * pscale as f32 + 0.5) * 2.0 / gw - 1.0, ((v.y as f32 - ofy) / 16.0 * pscale as f32 + 0.5) * 2.0 / gh - 1.0],
                    z: zn(z),
                    fog: f as f32,
                    rgba: col,
                    stq,
                    st: si * 2,
                }
            };
            let first = verts.len() as u32;
            if ty == 6 {
                let (a, b) = (vs[0], vs[1]);
                let uv = |v: &Vtx| if fst { (v.u as f32 / 16.0, v.v as f32 / 16.0) } else { let q = if v.q != 0.0 { v.q } else { 1.0 }; (v.s / q * tw, v.t / q * th) };
                let ((ua, va), (ub, vb)) = (uv(&a), uv(&b));
                let q = if b.q != 0.0 { b.q } else { 1.0 };
                let corner = |x: &Vtx, y: &Vtx, u: f32, vv: f32| {
                    let mut p = Vtx { x: x.x, y: y.y, ..b };
                    p.x = x.x;
                    let stq = if fst { [u, vv, 1.0] } else { [u / tw * q, vv / th * q, q] };
                    mk(&p, b.rgba, b.z, b.f, Some(stq))
                };
                let (p00, p10, p01, p11) = (corner(&a, &a, ua, va), corner(&b, &a, ub, va), corner(&a, &b, ua, vb), corner(&b, &b, ub, vb));
                verts.extend_from_slice(&[p00, p10, p01, p10, p11, p01]);
            } else {
                let iip = at & 8 != 0;
                let area = (vs[1].x as i64 - vs[0].x as i64) * (vs[2].y as i64 - vs[0].y as i64) - (vs[1].y as i64 - vs[0].y as i64) * (vs[2].x as i64 - vs[0].x as i64);
                if area == 0 {
                    continue;
                }
                let flat = if area < 0 { vs[1].rgba } else { vs[2].rgba };
                for v in &vs {
                    verts.push(mk(v, if iip { v.rgba } else { flat }, v.z, v.f, None));
                }
            }
            let n = verts.len() as u32 - first;
            if draw_state.as_ref().is_none_or(|(previous, _)| *previous != si) {
                draw_state = Some((si, DrawState::new(at, frame, test, zbuf, alpha, reg(st, 0x40 + c))));
            }
            let state = &draw_state.as_ref().unwrap().1;
            let blend = state.blend;
            let reads_blend_dst = shader_blend(blend);
            let date = state.date;
            let mut bb = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
            let mut under = tex == -(1000 + fbp as i32) && ty != 6;
            let st_flags = sts[si as usize * 2].0[0];
            let clamp = reg(st, 0x08 + c);
            // A mip tap or region repeat can read a texel away from the geometry's bounding box.
            // Same-sign Q keeps the perspective UV inside the range of its vertex values.
            let mut movable = reorder_under && under && fbp == t.fbp
                && ((st_flags >> 22) & 7 == 0 || !matches!((st_flags >> 25) & 7, 2..=5))
                && clamp & 3 != 3 && (clamp >> 2) & 3 != 3
                && (fst || vs.iter().all(|v| v.q.is_finite() && v.q >= 0.0)
                    || vs.iter().all(|v| v.q.is_finite() && v.q < 0.0));
            let span = |mode, lo, hi, extent: f32, target_extent: u32| {
                let (lo, hi) = if mode == 2 { (lo, hi) } else { (0, extent as u32 - 1) };
                // Repeat stays local while the taps remain inside one texture period.
                // A coordinate beyond the physical target is clamped to its edge by texel().
                let hi = if mode == 0 { hi } else { hi.min(target_extent - 1) };
                (lo as f32 + 1.0, hi as f32 - 1.0)
            };
            let uv_interior = if movable {
                let (umin, umax) = span(clamp & 3, ((clamp >> 4) & 0x3ff) as u32, ((clamp >> 14) & 0x3ff) as u32, tw, tfbw * 64);
                let (vmin, vmax) = span((clamp >> 2) & 3, ((clamp >> 24) & 0x3ff) as u32, ((clamp >> 34) & 0x3ff) as u32, th, trows);
                [umin, vmin, umax, vmax]
            } else {
                [0.0; 4]
            };
            let bounds_vertices = if tex == -(1000 + fbp as i32) || reads_blend_dst || date != 0 {
                if ty == 6 { 2 } else { 3 }
            } else {
                0
            };
            for v in &vs[..bounds_vertices] {
                let (x, y) = ((v.x as f32 - ofx) / 16.0, (v.y as f32 - ofy) / 16.0);
                bb = [bb[0].min(x), bb[1].min(y), bb[2].max(x), bb[3].max(y)];
                if tex <= -1000 {
                    // a draw sampling a target reads where its texture coordinates point: cover those too
                    let (u, w) = if fst { (v.u as f32 / 16.0, v.v as f32 / 16.0) } else { let q = if v.q != 0.0 { v.q } else { 1.0 }; (v.s / q * tw, v.t / q * th) };
                    if u.is_finite() && w.is_finite() {
                        bb = [bb[0].min(u), bb[1].min(w), bb[2].max(u), bb[3].max(w)];
                        under &= (u - x).abs() <= 2.0 && (w - y).abs() <= 2.0;
                        movable &= under
                            && u >= uv_interior[0] && w >= uv_interior[1]
                            && u <= uv_interior[2] && w <= uv_interior[3];
                    } else {
                        under = false;
                        movable = false;
                    }
                }
            }
            if reads_blend_dst {
                let flags = (1 << 16) | (((reg(st, 0x46) & 1) as u32) << 17) | (((reg(st, 0x49) & 1) as u32) << 18);
                sts[si as usize * 2].0[11] |= flags;
                sts[si as usize * 2 + 1].0[11] |= flags;
            }
            if let Some((a, b, _, d)) = blend {
                if !reads_blend_dst && !matches!((a, b, d), (0, 1, 1) | (0, 2, 1) | (0, 2, 2) | (2, 0, 1) | (1, 0, 0) | (1, 2, 0) | (1, 2, 2) | (0, 1, 2) | (2, 1, 0) | (2, 1, 1)) && a != b {
                    stats.odd_blend += 1;
                }
            }
            // Each blend outside the fixed-function table, once per process (the shader blend, or C = FIX drawn as Cs).
            if let Some(bl @ (a, b, c, d)) = blend {
                if reads_blend_dst || (a != b && !matches!((a, b, d), (0, 1, 1) | (0, 2, 1) | (0, 2, 2) | (2, 0, 1) | (1, 0, 0) | (1, 2, 0) | (1, 2, 2) | (0, 1, 2) | (2, 1, 0) | (2, 1, 1))) {
                    static SEEN: std::sync::Mutex<Vec<(u8, u8, u8, u8)>> = std::sync::Mutex::new(Vec::new());
                    let mut seen = SEEN.lock().unwrap();
                    if !seen.contains(&bl) {
                        seen.push(bl);
                        let how = if reads_blend_dst { "shader blend" } else { "NOT SUPPORTED, drawn as Cs" };
                        eprintln!("hw: blend A{a} B{b} C{c} D{d} (fix {}): {how}", state.fix * 128.0);
                    }
                }
            }
            let (fix, sc, ztst) = (state.fix, state.sc, state.ztst);
            if pend.as_ref().is_some_and(|(psi, _)| *psi != si) {
                draws.push(pend.take().unwrap().1);
            }
            for &(inv, zw, mask) in &state.passes[..state.pass_count] {
                let samples = if fbp == t.fbp { samples } else { 1 };
                let key = Key { blend, shadow_count, ztst, zw, mask, date, samples };
                // A shadow volume replaces alpha with a value sampled from the
                // current target. Overlapping triangles must see earlier writes.
                let ordered_alpha = exact_shadow_feedback && mask == 8 && tex == -(1000 + fbp as i32);
                if inv == 1 {
                    // the fail pass draws the same vertices as instance 1 (state entry 2 i + 1), once per run of the state
                    match pend.as_mut() {
                        Some((_, d)) if !reads_blend_dst && d.key == key && d.tex == tex && d.first + d.n == first
                            && (!ordered_alpha || !boxes_overlap(&d.bb, &bb, 1.0)) => {
                            d.n += n;
                            d.bb = [d.bb[0].min(bb[0]), d.bb[1].min(bb[1]), d.bb[2].max(bb[2]), d.bb[3].max(bb[3])];
                            d.under &= under;
                            d.reorder_under &= movable;
                        }
                        _ => {
                            if let Some((_, d)) = pend.take() {
                                draws.push(d);
                            }
                            pend = Some((si, Draw { key, tex, sc, fix, first, n, inst: 1, bb, fbp, under, reorder_under: movable, shadow_rov: false }));
                        }
                    }
                    continue;
                }
                let draws_len_gt_bar = draws.len() > bar;
                match draws.last_mut() {
                    Some(d) if !reads_blend_dst && draws_len_gt_bar && d.inst == 0 && d.fbp == fbp && d.key == key && d.tex == tex && d.sc == sc && d.fix == fix && d.first + d.n == first
                        && (!ordered_alpha || !boxes_overlap(&d.bb, &bb, 1.0)) => {
                        d.n += n;
                        d.bb = [d.bb[0].min(bb[0]), d.bb[1].min(bb[1]), d.bb[2].max(bb[2]), d.bb[3].max(bb[3])];
                        d.under &= under;
                        d.reorder_under &= movable;
                    }
                    _ => draws.push(Draw { key, tex, sc, fix, first, n, inst: 0, bb, fbp, under, reorder_under: movable, shadow_rov: false }),
                }
            }
        }
        if let Some((_, d)) = pend.take() {
            draws.push(d);
        }
        while next_up < cap.uploads.len() {
            barriers.push((draws.len(), next_up));
            next_up += 1;
        }
        stats.draws = draws.len() as u32;
        stats.ms_build = t0.elapsed().as_secs_f32() * 1e3;
        PreparedFrame {
            target: t, scale, stats, states: sts, palettes: cluts, vertices: verts, draws,
            dimensions: tdim, depth_remaps: zfix, barriers, limit: lim, show,
            share_snapshots: run_under, exact_snapshots: exact_under, reorder_feedback: reorder_under, native,
        }
    }

    pub fn sample_count(&self) -> u32 {
        self.samples
    }

    pub fn render(&mut self, cap: &Capture, t: Target, init: Option<&[u32]>, scale: u32, readback: bool) -> Option<Vec<[u8; 4]>> {
        let frame = Self::prepare(cap, t, scale, self.samples);
        self.render_prepared(cap, frame, init, readback)
    }

    pub fn render_prepared(&mut self, cap: &Capture, frame: PreparedFrame, init: Option<&[u32]>, readback: bool) -> Option<Vec<[u8; 4]>> {
        let PreparedFrame {
            target: t, scale, stats, states: mut sts, palettes: mut cluts, vertices: verts,
            mut draws, dimensions: tdim, depth_remaps: zfix, barriers, limit: lim, show,
            share_snapshots: run_under, exact_snapshots: exact_under, reorder_feedback: reorder_under, native,
        } = frame;
        let ts = |f: u32| if native.contains(&f) { 1 } else { scale };
        let (w, h) = (t.w * scale, t.h * scale);
        self.stats = stats;
        // Draws reference the capture's dense texture indices.
        let mut gtex = vec![None; cap.textures.len()];
        let mut hd = vec![0; cap.textures.len()];
        let mut has_hd = false;
        let t1 = std::time::Instant::now();
        self.frame += 1;
        for d in &draws {
            let index = d.tex as usize;
            if d.tex >= 0 && gtex[index].is_none() {
                let t = &cap.textures[index];
                if !self.texs.contains_key(&t.key) {
                    let custom = self.hd_pack.as_ref().and_then(|pack| pack.find(t));
                    let pcsx2 = t.pcsx2_replacement.filter(|_| custom.is_none());
                    let extended = t.pcsx2_extended.as_ref().filter(|_| pcsx2.is_some());
                    let source = extended.unwrap_or(&t.levels);
                    let mut hd_flags = 1 << 22;
                    if let Some(levels) = extended {
                        let (w, h, _) = levels[0];
                        hd_flags |= (1 << 23) | w.ilog2() << 24 | h.ilog2() << 28;
                    }
                    let pcsx2_key = pcsx2.map(|entry| {
                        format!("{}:{:?}:{}", entry.path.display(), entry.rect, hd_textures::content_key(source))
                    });
                    let matched = custom.map(|(key, path)| (key, path, None)).or_else(|| {
                        pcsx2.zip(pcsx2_key.as_deref()).map(|(entry, key)| (key, entry.path, Some(entry.rect)))
                    });
                    if let Some(bg) = matched
                        .and_then(|(key, _, _)| self.hd_texs.get(key))
                        .and_then(Weak::upgrade)
                    {
                        gtex[index] = Some(bg.as_ref().clone());
                        self.texs.insert(t.key, (bg, self.frame, hd_flags));
                        hd[index] = hd_flags;
                        has_hd = true;
                        continue;
                    }
                    let replacement = matched.and_then(|(_, path, rect)| {
                        self.hd_pngs.load(path, source, self.dev.limits().max_texture_dimension_2d.min(4096), rect)
                    });
                    let levels = replacement.as_ref().unwrap_or(&t.levels);
                    let (tw, th, _) = levels[0];
                    // the GS allows MXL 6 on any size; the GPU only as many levels as halvings of the larger side (+1)
                    let nl = (levels.len() as u32).min(32 - tw.max(th).max(1).leading_zeros());
                    let tx = self.dev.create_texture(&wgpu::TextureDescriptor {
                        label: Some("hw tex"),
                        size: wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
                        mip_level_count: nl,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    });
                    for (lv, (w, h, px)) in levels.iter().enumerate().take(nl as usize) {
                        self.q.write_texture(
                            wgpu::TexelCopyTextureInfo { texture: &tx, mip_level: lv as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                            px,
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(*h) },
                            wgpu::Extent3d { width: *w, height: *h, depth_or_array_layers: 1 },
                        );
                    }
                    let view = tx.create_view(&Default::default());
                    let bg = Arc::new(self.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl1, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }] }));
                    if let Some((key, _, _)) = matched.filter(|_| replacement.is_some()) {
                        self.hd_texs.insert(key.to_owned(), Arc::downgrade(&bg));
                    }
                    self.texs.insert(t.key, (bg, 0, if replacement.is_some() { hd_flags } else { 0 }));
                    self.stats.tex_uploads += 1;
                }
                let e = self.texs.get_mut(&t.key).unwrap();
                e.1 = self.frame;
                if e.2 != 0 {
                    hd[index] = e.2;
                    has_hd = true;
                }
                gtex[index] = Some(e.0.as_ref().clone());
            }
        }
        if has_hd {
            for (index, &texture) in cap.state_tex.iter().enumerate() {
                if let Some(&flags) = hd.get(texture as usize) {
                    sts[index * 2].0[11] |= flags;
                    sts[index * 2 + 1].0[11] |= flags;
                }
            }
        }
        // forget textures unused for 120 fields
        let f = self.frame;
        self.texs.retain(|_, e| f - e.1 < 120);
        if f % 120 == 0 {
            self.hd_texs.retain(|_, texture| texture.strong_count() > 0);
        }
        self.stats.ms_tex = t1.elapsed().as_secs_f32() * 1e3;
        let t2 = std::time::Instant::now();
        static TRACE_RENDER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace_render = !readback && *TRACE_RENDER.get_or_init(|| {
            std::env::var_os("DL_TRACE_SLOW_PRESENT").is_some_and(|v| v != "0")
        });
        let mut ms_encoder_finish = 0.0;
        let mut ms_submit = 0.0;
        let mut submit = |queue: &wgpu::Queue, encoder: wgpu::CommandEncoder, pending: Option<EncoderResult>| {
            let finish = || {
                let commands = encoder.finish();
                let first = pending.map(|done| done.recv().expect("GS command encoder worker stopped"));
                first.into_iter().chain(std::iter::once(commands))
            };
            if trace_render {
                let start = std::time::Instant::now();
                let commands = finish();
                let finished = std::time::Instant::now();
                queue.submit(commands);
                ms_encoder_finish += (finished - start).as_secs_f32() * 1e3;
                ms_submit += finished.elapsed().as_secs_f32() * 1e3;
            } else {
                queue.submit(finish());
            }
        };
        let direct_snapshots = std::env::var_os("DL_HW_RESOLVE_SNAPSHOT").is_some_and(|v| v != "0");
        // targets: created (zeroed) when new or resized; the main one initialised from VRAM when `init` is given
        for (&fbp, &(fbw, rows)) in &tdim {
            let (tw_, th_) = (fbw * 64 * ts(fbp), rows.max(1) * ts(fbp));
            let samples = if fbp == t.fbp { self.samples } else { 1 };
            if self.targets.get(&fbp).is_some_and(|g| g.w == tw_ && g.h == th_ && g.depth.sample_count() == samples) {
                continue;
            }
            let mk = |label, format, usage, sample_count| {
                self.dev.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: tw_, height: th_, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
            };
            let color = mk("hw target", wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING, 1);
            let ms_color = (samples > 1).then(|| mk("hw MSAA color", wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, samples));
            let depth = mk("hw depth", wgpu::TextureFormat::Depth24PlusStencil8, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, samples);
            let snap = mk("hw snapshot", wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, 1);
            let color_view = color.create_view(&Default::default());
            let ms_color_view = ms_color.map(|tx| tx.create_view(&Default::default()));
            let depth_view = depth.create_view(&Default::default());
            let depth_only_view = depth.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
            let snap_view = snap.create_view(&Default::default());
            let bgv = |view: &wgpu::TextureView| {
                self.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl1, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }] })
            };
            let (color_bg, snap_bg) = (bgv(&color_view), bgv(&snap_view));
            let resolve_snapshots = (direct_snapshots && samples > 1).then(|| {
                std::array::from_fn(|_| {
                    let texture = mk("hw resolved snapshot", wgpu::TextureFormat::Rgba16Float,
                        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, 1);
                    let view = texture.create_view(&Default::default());
                    let bg = bgv(&view);
                    (view, bg)
                })
            });
            let ms_date_bg = ms_color_view.as_ref().map(|view| self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hw multisampled DATE source"),
                layout: &self.ms_date_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }],
            }));
            self.targets.insert(fbp, Tg {
                w: tw_, h: th_, color, color_view, ms_color_view, depth, depth_view, depth_only_view,
                snap, resolve_snapshots, color_bg, snap_bg, ms_date_bg, window_bg: None,
            });
        }
        self.main_fbp = t.fbp;
        let color = self.targets[&t.fbp].color.clone();
        let mut zclear: std::collections::HashSet<u32> = std::collections::HashSet::new();
        if let Some(init) = init {
            zclear.insert(t.fbp);
            let mut init16 = vec![0u16; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let p = init[((y / scale) * t.w + x / scale) as usize];
                    let o = ((y * w + x) * 4) as usize;
                    init16[o] = f16((p & 0xff) as f32);
                    init16[o + 1] = f16(((p >> 8) & 0xff) as f32);
                    init16[o + 2] = f16(((p >> 16) & 0xff) as f32);
                    init16[o + 3] = f16((p >> 24) as f32 / 128.0);
                }
            }
            self.q.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &color, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&init16),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
        let sbuf = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hw states"), contents: bytemuck::cast_slice(&sts), usage: wgpu::BufferUsages::STORAGE });
        // view uniforms: one for the scaled targets, one (scale 1) for the native bloom buffers
        for sc in [scale, 1] {
            if !self.view_uniforms.contains_key(&sc) {
                let view = [0.0, 0.0, sc as f32, 0.0];
                let ub = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hw view"),
                    contents: bytemuck::cast_slice(&view),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                self.view_uniforms.insert(sc, ub);
            }
        }
        let ubuf = &self.view_uniforms[&scale];
        let ubuf_native = &self.view_uniforms[&1];
        if cluts.is_empty() {
            cluts.resize(256, 0); // a storage binding cannot be empty
        }
        let cbuf = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hw palettes"), contents: bytemuck::cast_slice(&cluts), usage: wgpu::BufferUsages::STORAGE });
        let bg0 = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cbuf.as_entire_binding() },
            ],
        });
        let bg0_native = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ubuf_native.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cbuf.as_entire_binding() },
            ],
        });
        let vbuf = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hw verts"),
            contents: if verts.is_empty() { &[0u8; 64] } else { bytemuck::cast_slice(&verts) },
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mut last_key = None;
        for draw in &draws {
            if last_key != Some(draw.key) {
                self.ensure_pipeline(draw.key);
                last_key = Some(draw.key);
            }
        }
        for samples in [1, self.samples] {
            if self.date_pipes.contains_key(&samples) {
                continue;
            }
            let source_layout = if samples == 1 { &self.bgl1 } else { &self.ms_date_layout };
            let layout = self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw date"), bind_group_layouts: &[Some(source_layout)], immediate_size: 0 });
            let mk = |entry: &str| {
                let f = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Always, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Replace };
                self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("hw date setup"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
                    fragment: Some(wgpu::FragmentState { module: &self.module, entry_point: Some(entry), compilation_options: Default::default(), targets: &[] }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth24PlusStencil8,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::Always),
                        stencil: wgpu::StencilState { front: f, back: f, read_mask: 0xff, write_mask: 0xff },
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                    multiview_mask: None,
                    cache: None,
                })
            };
            let entries = if samples == 1 { ["fs_date0", "fs_date1"] } else { ["fs_date_ms0", "fs_date_ms1"] };
            self.date_pipes.insert(samples, entries.map(mk));
        }
        if !zfix.is_empty() && self.zcopy.is_none() {
            let bgl = self.dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hw zcopy"),
                entries: &[
                    wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: self.samples > 1 }, count: None },
                    wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                ],
            });
            let layout = self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw zcopy"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let f = wgpu::StencilFaceState::IGNORE;
            let pipe = self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hw zcopy"),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState { module: &self.module, entry_point: Some(if self.samples > 1 { "fs_zcopy_ms" } else { "fs_zcopy" }), compilation_options: Default::default(), targets: &[] }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth24PlusStencil8,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState { front: f, back: f, read_mask: 0, write_mask: 0 },
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            self.zcopy = Some((bgl, pipe));
        }
        let mut zbgs: HashMap<u32, (wgpu::BindGroup, wgpu::Buffer)> = HashMap::new();
        for (&f, &dfbw) in &zfix {
            if f == t.fbp || !self.targets.contains_key(&f) {
                continue;
            }
            let mv = &self.targets[&t.fbp].depth_only_view;
            let par = [t.fbw, dfbw, scale, ts(f)];
            let ub = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hw zcopy par"), contents: bytemuck::cast_slice(&par), usage: wgpu::BufferUsages::UNIFORM });
            let bg = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.zcopy.as_ref().unwrap().0,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(mv) }, wgpu::BindGroupEntry { binding: 1, resource: ub.as_entire_binding() }],
            });
            zbgs.insert(f, (bg, ub));
        }
        let mut enc = self.dev.create_command_encoder(&Default::default());
        if trace_render {
            self.stats.ms_render_setup = t2.elapsed().as_secs_f32() * 1e3;
        }
        if init.is_some() {
            self.seed_ms_color(&mut enc, t.fbp);
        }
        let src_of = |d: &Draw| if d.tex <= -1000 { Some((-d.tex - 1000) as u32) } else { None };
        let needs_snapshot = |d: &Draw| src_of(d) == Some(d.fbp) || d.key.date != 0 || d.key.reads_blend_dst();
        let omit_fb_sampling = std::env::var_os("DL_HW_NOFB").is_some();
        if self.shadow_rov.is_some() && !omit_fb_sampling && scale == 2 && lim.is_none() && show.is_none() {
            let g = &self.targets[&t.fbp];
            for d in &mut draws {
                d.shadow_rov = is_shadow_volume(d, &verts, cap, t, [g.w, g.h], scale);
            }
        }
        let mut i = 0usize;
        let mut resolved_snapshot: Option<usize> = None;
        if let Some(v) = show {
            let k: usize = v.parse().unwrap_or(0);
            if let Some(d) = draws.get(k) {
                let st = &cap.states[(verts[d.first as usize].st / 2) as usize];
                eprintln!("draw {k}: key {:?} tex {} n {} inst {} fbp {:#x} st {:x?}", d.key, d.tex, d.n, d.inst, d.fbp, &st[..]);
            }
        }
        // A resolved depth copy remains valid until either attachment gets a depth write.
        let mut depth_copies = HashSet::new();
        let mut bi = 0usize;
        // shared snapshots for runs of `Draw::under` draws (DL_HW_SNAPEACH=1: one per draw, as before)
        let is_under = |d: &Draw| d.under && !d.shadow_rov && d.key.date == 0 && !d.key.reads_blend_dst() && src_of(d) == Some(d.fbp);
        if reorder_under {
            order_feedback_draws(&mut draws, &barriers, |d| d.reorder_under && is_under(d));
        }
        let mut feedback_bounds = Vec::new();
        let mut worker = (draws.len() >= 2048).then(encoder_worker).flatten();
        let mut pending = None;
        let lim_t = { let g = &self.targets[&t.fbp]; (g.w / scale, g.h / scale) };
        // hero skin (hero_pass.rs): drawn right after the last depth-tested, depth-writing draw into the main target
        // (the end of the 3D scene), so later effects and the HUD land on top; a field without one (menus) has no hero
        let mut hero = self.hero.take();
        // ...but a menu drawn over the world (shop, skins, pause with a 3D preview) ends the scene: the first large
        // untested overlay after the world cuts the search, so the hero stays under the menu like the game's own models
        let hero_at = hero.as_ref().and_then(|_| {
            let is_world = |d: &Draw| d.fbp == t.fbp && d.key.zw && d.key.ztst != 1;
            let (mut world, mut last) = (0usize, None);
            let area = (t.w * t.h) as f32;
            for (k, d) in draws.iter().enumerate() {
                if is_world(d) {
                    world += 1;
                    last = Some(k);
                } else if world >= 50 && d.fbp == t.fbp && d.key.ztst == 1 && !d.key.zw
                    && (d.bb[2] - d.bb[0]) * (d.bb[3] - d.bb[1]) > 0.6 * area
                {
                    break;
                }
            }
            last
        }).map(|k| k + 1);
        while i < draws.len() || bi < barriers.len() {
            // an upload into the main target (a barrier at this draw): what was recorded so far runs first
            while bi < barriers.len() && barriers[bi].0 <= i {
                let e = std::mem::replace(&mut enc, self.dev.create_command_encoder(&Default::default()));
                submit(&self.q, e, pending.take());
                write_upload(&self.q, &color, t, scale, lim_t, &cap.uploads[barriers[bi].1]);
                self.seed_ms_color(&mut enc, t.fbp);
                bi += 1;
            }
            if i >= draws.len() {
                break;
            }
            if i >= draws.len() / 2 {
                if let Some(worker) = worker.take() {
                    // Split only between render passes. Submit both buffers in
                    // order, including before any intervening texture upload.
                    let first = std::mem::replace(&mut enc, self.dev.create_command_encoder(&Default::default()));
                    let (done, result) = std::sync::mpsc::channel();
                    match worker.send((first, done)) {
                        Ok(()) => pending = Some(result),
                        Err(std::sync::mpsc::SendError((first, _))) => enc = first,
                    }
                }
            }
            let fbp = draws[i].fbp;
            if zclear.contains(&fbp) {
                depth_copies.clear();
            }
            let g = &self.targets[&fbp];
            let limit = barriers.get(bi).map_or(draws.len(), |b| b.0);
            if draws[i].shadow_rov && !zclear.contains(&fbp) {
                let mut end = i + 1;
                while end < limit && draws[end].shadow_rov && draws[end].fbp == fbp {
                    end += 1;
                }
                self.shadow_rov.as_mut().unwrap().render(&self.dev, &mut enc, g, &vbuf, &draws[i..end], scale);
                self.stats.shadow_rov_runs += 1;
                self.stats.passes += 2;
                self.stats.ms_passes += 1;
                // The alpha writeback resolves current MSAA color into the normal target.
                resolved_snapshot = None;
                i = end;
                continue;
            }
            let mut run_end = i + 1;
            if needs_snapshot(&draws[i]) {
                // snapshot the part of the target the draw can read (its box, with a margin)
                let d = &draws[i];
                let mut bb = d.bb;
                // a run of draws that each sample just under themselves (the game redrawing a model through the frame)
                // shares this one snapshot: the later draws read the frame from before the run, not the earlier draws'
                // output (those blend the pixel with itself: the same picture), and the pass is not cut per draw
                if run_under && is_under(d) {
                    // the run stops at a draw whose box meets an earlier one of the run: there it must read their output
                    // (overlapping pieces of the model darken twice), so the result is the same as one snapshot per draw
                    feedback_bounds.clear();
                    feedback_bounds.push((d.bb, d.reorder_under));
                    // exact (default): a new snapshot where pieces overlap, the console's result; DL_HW_SHADOW=fast: the
                    // whole run reads one snapshot, overlapping pieces darken once (the console darkens them twice;
                    // visibly lighter overlaps of large shadows), 202 -> 27 passes on the heaviest field measured
                    let mut j = i + 1;
                    while j < draws.len() && is_under(&draws[j]) && draws[j].fbp == fbp && !(bi < barriers.len() && barriers[bi].0 <= j) && !(exact_under && feedback_bounds.iter().any(|(b, movable)| boxes_overlap(b, &draws[j].bb, if *movable && draws[j].reorder_under { 2.0 } else { 1.0 }))) {
                        let e = draws[j].bb;
                        feedback_bounds.push((e, draws[j].reorder_under));
                        bb = [bb[0].min(e[0]), bb[1].min(e[1]), bb[2].max(e[2]), bb[3].max(e[3])];
                        j += 1;
                    }
                    run_end = j;
                    self.stats.under_runs += 1;
                }
                let m = 4.0;
                let gs = ts(fbp);
                let cx0 = ((bb[0] - m).max(0.0) as u32 * gs).min(g.w);
                let cy0 = ((bb[1] - m).max(0.0) as u32 * gs).min(g.h);
                let cx1 = (((bb[2] + m).max(0.0) as u32 + 1) * gs).min(g.w);
                let cy1 = (((bb[3] + m).max(0.0) as u32 + 1) * gs).min(g.h);
                if resolved_snapshot.is_none() && cx1 > cx0 && cy1 > cy0 && (src_of(d) == Some(fbp) || d.key.reads_blend_dst()) {
                    enc.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo { texture: &g.color, mip_level: 0, origin: wgpu::Origin3d { x: cx0, y: cy0, z: 0 }, aspect: wgpu::TextureAspect::All },
                        wgpu::TexelCopyTextureInfo { texture: &g.snap, mip_level: 0, origin: wgpu::Origin3d { x: cx0, y: cy0, z: 0 }, aspect: wgpu::TextureAspect::All },
                        wgpu::Extent3d { width: cx1 - cx0, height: cy1 - cy0, depth_or_array_layers: 1 },
                    );
                    self.stats.fb_copies += 1;
                }
                if d.key.date != 0 && cx1 > cx0 && cy1 > cy0 {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("hw date setup"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &g.depth_view,
                            depth_ops: Some(wgpu::Operations { load: if zclear.remove(&fbp) { wgpu::LoadOp::Clear(0.0) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store }),
                            stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Store }),
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_scissor_rect(cx0, cy0, cx1 - cx0, cy1 - cy0);
                    pass.set_pipeline(&self.date_pipes[&d.key.samples][(d.key.date - 1) as usize]);
                    pass.set_bind_group(0, g.ms_date_bg.as_ref().unwrap_or(&g.color_bg), &[]);
                    pass.set_stencil_reference(1);
                    pass.draw(0..3, 0..1);
                    self.stats.date_setups += 1;
                }
            }
            if let Some((zbg, _)) = zbgs.get(&fbp).filter(|_| depth_copies.insert(fbp)) {
                let mut zp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("hw zcopy"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &g.depth_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                zp.set_pipeline(&self.zcopy.as_ref().unwrap().1);
                zp.set_bind_group(0, zbg, &[]);
                zp.draw(0..3, 0..1);
                self.stats.zcopies += 1;
            }
            self.stats.passes += 1;
            if g.ms_color_view.is_some() {
                self.stats.ms_passes += 1;
            }
            let cview = g.ms_color_view.as_ref().unwrap_or(&g.color_view);
            let mut end = run_end;
            while end < limit && draws[end].fbp == fbp && !needs_snapshot(&draws[end]) && Some(end) != hero_at {
                end += 1;
            }
            // Resolve to alternating snapshots within one target's sequence of passes.
            // Publish the final resolve to color before an upload, target change or presentation.
            let next_snapshot = (end < limit && draws[end].fbp == fbp && g.resolve_snapshots.is_some())
                .then(|| resolved_snapshot.map_or(0, |slot| 1 - slot));
            let resolve = g.ms_color_view.as_ref().map(|_| {
                next_snapshot.map_or(&g.color_view, |slot| &g.resolve_snapshots.as_ref().unwrap()[slot].0)
            });
            let snapshot_bg = resolved_snapshot.map_or(&g.snap_bg, |slot| &g.resolve_snapshots.as_ref().unwrap()[slot].1);
            resolved_snapshot = next_snapshot;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hw field"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: cview, resolve_target: resolve, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &g.depth_view,
                    depth_ops: Some(wgpu::Operations { load: if zclear.remove(&fbp) { wgpu::LoadOp::Clear(0.0) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store }),
                    stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_stencil_reference(1);
            pass.set_bind_group(0, if ts(fbp) == 1 && scale > 1 { &bg0_native } else { &bg0 }, &[]);
            pass.set_bind_group(2, snapshot_bg, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            let mut wrote_depth = false;
            let (mut bound_key, mut bound_tex, mut bound_rect, mut bound_fix) = (None, None, None, None);
            while i < end {
                let d = &draws[i];
                let src = src_of(d);
                i += 1;
                if lim.is_some_and(|l| i > l) {
                    continue;
                }
                if src.is_some() && omit_fb_sampling {
                    continue;
                }
                let gs = ts(fbp);
                let x0 = (d.sc[0] * gs).min(g.w);
                let y0 = (d.sc[1] * gs).min(g.h);
                let x1 = ((d.sc[2] + 1) * gs).min(g.w);
                let y1 = ((d.sc[3] + 1) * gs).min(g.h);
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                let rect = (x0, y0, x1 - x0, y1 - y0);
                if bound_rect != Some(rect) {
                    pass.set_scissor_rect(rect.0, rect.1, rect.2, rect.3);
                    bound_rect = Some(rect);
                }
                if bound_key != Some(d.key) {
                    pass.set_pipeline(&self.pipes[&d.key]);
                    bound_key = Some(d.key);
                }
                if bound_tex != Some(d.tex) {
                    let tb = match src {
                        Some(s) if s == fbp => snapshot_bg,
                        Some(s) => self.targets.get(&s).map_or(&self.dummy_bg, |t| &t.color_bg),
                        None if d.tex >= 0 => gtex[d.tex as usize].as_ref().expect("prepared texture binding"),
                        None => &self.dummy_bg,
                    };
                    pass.set_bind_group(1, tb, &[]);
                    bound_tex = Some(d.tex);
                }
                if bound_fix != Some(d.fix) {
                    pass.set_blend_constant(wgpu::Color { r: d.fix, g: d.fix, b: d.fix, a: d.fix });
                    bound_fix = Some(d.fix);
                }
                pass.draw(d.first..d.first + d.n, d.inst..d.inst + 1);
                wrote_depth |= d.key.zw;
            }
            drop(pass);
            if wrote_depth {
                if fbp == t.fbp {
                    depth_copies.clear();
                } else {
                    depth_copies.remove(&fbp);
                }
            }
            if hero_at.is_some_and(|k| i >= k) {
                if let (Some(h), Some(hp), Some(tg)) = (hero.take(), self.hero_pass.as_ref(), self.targets.get(&t.fbp)) {
                    hp.draw(&self.dev, &mut enc, tg, ts(t.fbp), &h);
                    depth_copies.clear();
                    resolved_snapshot = None; // the hero pass resolved into color: later frame reads copy from there
                }
            }
        }
        if !readback {
            submit(&self.q, enc, pending);
            self.stats.ms_encoder_finish = ms_encoder_finish;
            self.stats.ms_submit = ms_submit;
            self.stats.ms_gpu = t2.elapsed().as_secs_f32() * 1e3;
            return None;
        }
        let bpr = (w * 8).div_ceil(256) * 256;
        let rb = self.dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hw readback"), size: (bpr * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &color, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        submit(&self.q, enc, pending);
        rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        self.stats.ms_gpu = t2.elapsed().as_secs_f32() * 1e3;
        let data = rb.slice(..).get_mapped_range().unwrap();
        let mut out = vec![[0u8; 4]; (w * h) as usize];
        for y in 0..h {
            let row: &[u16] = bytemuck::cast_slice(&data[(y * bpr) as usize..(y * bpr + w * 8) as usize]);
            for x in 0..w {
                let p = &row[(x * 4) as usize..][..4];
                let cl = |v: f32| v.floor().clamp(0.0, 255.0) as u8;
                out[(y * w + x) as usize] = [cl(f32_of(p[0])), cl(f32_of(p[1])), cl(f32_of(p[2])), cl(f32_of(p[3]) * 128.0)];
            }
        }
        Some(out)
    }

    /// An upload changes the resolved image directly. Restore it to the samples before drawing.
    fn seed_ms_color(&mut self, enc: &mut wgpu::CommandEncoder, fbp: u32) {
        let g = &self.targets[&fbp];
        let Some(view) = &g.ms_color_view else { return };
        let pipe = self.ms_load.get_or_insert_with(|| {
            let layout = self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hw MSAA seed"), bind_group_layouts: &[Some(&self.bgl1)], immediate_size: 0,
            });
            self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hw MSAA seed"),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &self.module, entry_point: Some("fs_ms_seed"), compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState { count: self.samples, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hw MSAA seed"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &g.color_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Size (scaled pixels) of the GPU target at `fbp` (debug).
    /// Uploads the replacement hero's textures (hero_pass.rs); `(width, height, RGBA8)` per texture index.
    pub fn set_hero_textures(&mut self, textures: &[(u32, u32, Vec<u8>)]) {
        let scopes = gpu_scopes(&self.dev);
        let pass = hero_pass::HeroPass::new(&self.dev, &self.q, self.samples, textures);
        if let Some(e) = finish_gpu_scopes(scopes) {
            eprintln!("hw: optional hero initialization failed: {e}; keeping GS draws");
            self.hero_pass = None;
        } else if !self.failed.load(std::sync::atomic::Ordering::Relaxed) {
            self.hero_pass = Some(pass);
        }
    }

    pub fn target_dims(&self, fbp: u32) -> Option<(u32, u32)> {
        self.targets.get(&fbp).map(|t| (t.w, t.h))
    }

    /// The render target at `fbp` read back as GS pixels (PSMCT32 words, alpha in GS units), `lw` x `lh` at 1x
    /// (nearest sample of the scaled target). None: no such target yet.
    pub fn read_target(&mut self, fbp: u32, lw: u32, lh: u32) -> Option<Vec<u32>> {
        self.begin_target_read(fbp)?.finish(&self.dev, lw, lh)
    }

    fn begin_target_read(&self, fbp: u32) -> Option<TargetReadback> {
        let tg = self.targets.get(&fbp)?;
        let (w, h) = (tg.w, tg.h);
        let bpr = (w * 8).div_ceil(256) * 256;
        let rb = self.dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hw target read"), size: (bpr * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut enc = self.dev.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &tg.color, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let submission = self.q.submit([enc.finish()]);
        rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        Some(TargetReadback { buffer: rb, submission, width: w, height: h, row_bytes: bpr, gs_words: false })
    }

    fn begin_packed_target_read(&mut self, t: Target) -> Option<TargetReadback> {
        let target = self.targets.get(&t.fbp)?;
        if t.w == 0 || t.h == 0 {
            return None;
        }
        if self.readback_pack_failed { return self.begin_target_read(t.fbp); }
        if self.readback_pack.is_none() {
            let scopes = gpu_scopes(&self.dev);
            let module = self.dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Pack GS readback"),
                source: wgpu::ShaderSource::Wgsl(r"
                    @group(0) @binding(0) var color: texture_2d<f32>;
                    @group(0) @binding(1) var<storage, read_write> words: array<u32>;
                    @group(0) @binding(2) var<uniform> size: vec2<u32>;

                    @compute @workgroup_size(16, 8)
                    fn pack(@builtin(global_invocation_id) id: vec3<u32>) {
                        if any(id.xy >= size) { return; }
                        let p = id.xy * textureDimensions(color) / size;
                        let rgba = textureLoad(color, vec2<i32>(p), 0);
                        let negative = (bitcast<vec4<u32>>(rgba) & vec4(0x80000000u)) != vec4(0u);
                        // Match the CPU reader's signed infinity fallback for non-finite half floats.
                        let clean = select(rgba * vec4(1.0, 1.0, 1.0, 128.0),
                            select(vec4(255.0), vec4(0.0), negative), rgba != rgba);
                        let c = vec4<u32>(clamp(floor(clean), vec4(0.0), vec4(255.0)));
                        words[id.y * size.x + id.x] = c.x | (c.y << 8u) | (c.z << 16u) | (c.w << 24u);
                    }
                ".into()),
            });
            let pipeline = self.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Pack GS readback"), layout: None, module: &module, entry_point: Some("pack"),
                compilation_options: Default::default(), cache: None,
            });
            if let Some(e) = finish_gpu_scopes(scopes) {
                eprintln!("hw: optional packed readback pipeline failed: {e}; using texture readback");
                self.readback_pack_failed = true;
                if self.failed.load(std::sync::atomic::Ordering::Relaxed) { return None; }
                return self.begin_target_read(t.fbp);
            }
            if self.failed.load(std::sync::atomic::Ordering::Relaxed) { return None; }
            self.readback_pack = Some(pipeline);
        }
        let pipeline = self.readback_pack.as_ref().unwrap();
        let size = u64::from(t.w) * u64::from(t.h) * 4;
        let make_buffer = |label, usage| self.dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage, mapped_at_creation: false,
        });
        let words = make_buffer("Packed GS words", wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let buffer = make_buffer("Packed GS readback", wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let dimensions = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("GS readback size"), contents: bytemuck::cast_slice(&[t.w, t.h]), usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&target.color_view) },
                wgpu::BindGroupEntry { binding: 1, resource: words.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dimensions.as_entire_binding() },
            ],
        });
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(t.w.div_ceil(16), t.h.div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(&words, 0, &buffer, 0, size);
        let submission = self.q.submit([enc.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        Some(TargetReadback { buffer, submission, width: t.w, height: t.h, row_bytes: t.w * 4, gs_words: true })
    }

    /// The capture's GS -> memory downloads (`Capture::downloads`) served from the GPU target `t` as it is now (before
    /// this capture is drawn): (EE address, bytes). Only page-aligned 32/24-bit sources inside `t` are read; the
    /// rest come back as zeros.
    pub fn downloads(&mut self, cap: &Capture, t: Target) -> Vec<(u32, Vec<u8>)> {
        self.begin_downloads(cap, t).map_or_else(Vec::new, |batch| batch.finish(&self.dev))
    }

    pub fn download_device(&self) -> wgpu::Device {
        self.dev.clone()
    }

    pub fn begin_downloads(&mut self, cap: &Capture, t: Target) -> Option<FrameDownloads> {
        if cap.downloads.is_empty() {
            return None;
        }
        let needs_color = cap.downloads.iter().any(|&(bb, _, rr, _, qwc)| {
            bb & 31 == 0 && (bb >> 24) & 63 <= 1
                && rr & 0xfff != 0 && (rr >> 32) & 0xfff != 0 && qwc != 0
        });
        let source = if !needs_color {
            None
        } else if std::env::var_os("DL_GS_PACKED_READBACK").is_some_and(|v| v != "0") {
            self.begin_packed_target_read(t)
        } else {
            self.begin_target_read(t.fbp)
        };
        Some(FrameDownloads { source, target: t, requests: cap.downloads.clone() })
    }

    /// The blit pipeline (to Bgra8Unorm), its bind group layout and sampler.
    fn ensure_blit(&mut self) {
        if self.blit.is_none() {
            let bgl = self.dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hw blit"),
                entries: &[
                    wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                    wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                ],
            });
            let layout = self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw blit"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let pipe = self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hw blit"),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState { module: &self.module, entry_point: Some("fs_blit"), compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("display_gain", std::env::var("DL_DISPLAY_GAIN").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(1.0).clamp(0.5, 2.0))],
                    ..Default::default()
                }, targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Bgra8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            let sampler = self.dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
            self.blit = Some((bgl, pipe, sampler));
        }
    }

    pub fn failure_flag(&self) -> Arc<std::sync::atomic::AtomicBool> { self.failed.clone() }

    /// Also release capture/download waits if a callback reports loss while rendering is idle.
    pub fn wake_on_failure(&self, wake: impl Fn() + Send + Sync + 'static) {
        let _ = self.failure_wake.set(Box::new(wake));
        if self.failed.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(wake) = self.failure_wake.get() { wake(); }
        }
    }

    fn fail(&self, message: &str) {
        if !self.failed.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("hw: {message}; stopping without live GS migration");
        }
        if let Some(wake) = self.failure_wake.get() { wake(); }
    }

    fn recover_window(&mut self, w: u32, h: u32) -> Result<(), String> {
        if !claim_surface_recovery(&mut self.surface_recovery_attempted,
            self.failed.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err("surface lost again or device failed; restart required".into());
        }
        let handle = self.window_handle.ok_or("surface recovery requires the original Win32 handle")?;
        // No acquired SurfaceTexture exists on Lost. Drain earlier submissions before
        // dropping the old swapchain (DX12 allows only one flip swapchain per HWND).
        self.dev.poll(wgpu::PollType::Wait {
            submission_index: None, timeout: Some(std::time::Duration::from_secs(2)),
        }).map_err(|e| format!("surface recovery GPU wait: {e}"))?;
        if self.failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("device failed before surface recovery".into());
        }
        let scopes = gpu_scopes(&self.dev);
        // Vulkan HAL can panic on native creation failure; never retry a partial recovery.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
            drop(self.surface.take());
            // SAFETY: this is the original handle, captured on the window's owner thread.
            // Windows HALs use its HWND directly; RenderThread joins before GameWin drops.
            // No window messages or owner-thread-only window operations are performed here.
            let surface = unsafe { self.instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(wgpu::rwh::RawDisplayHandle::Windows(wgpu::rwh::WindowsDisplayHandle::new())),
                raw_window_handle: wgpu::rwh::RawWindowHandle::Win32(handle),
            }) }.map_err(|e| format!("recreate surface: {e}"))?;
            self.surface = Some((surface, None));
            self.configure_window(w, h)
        }));
        let error = finish_gpu_scopes(scopes);
        result.map_err(|_| "surface recovery panicked; restart required".to_string())??;
        if let Some(e) = error { return Err(format!("surface recovery: {e}")); }
        if self.failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("device failed during surface recovery".into());
        }
        eprintln!("hw: surface recreated on the same device; GS resources preserved (one attempt only)");
        Ok(())
    }

    fn configure_window(&mut self, w: u32, h: u32) -> Result<(), String> {
        self.ensure_blit();
        let Some((surface, cfg)) = self.surface.as_mut() else { return Ok(()) };
        if cfg.as_ref().is_none_or(|(c, _)| c.width != w || c.height != h) {
            let caps = surface.get_capabilities(&self.adapter);
            let fmt = caps.formats.iter().copied().find(|f| !f.is_srgb()).or_else(|| caps.formats.first().copied()).ok_or("surface has no formats")?;
            let alpha_mode = *caps.alpha_modes.first().ok_or("surface has no alpha modes")?;
            let mode = [wgpu::PresentMode::Immediate, wgpu::PresentMode::Mailbox].into_iter().find(|m| caps.present_modes.contains(m)).unwrap_or(wgpu::PresentMode::Fifo);
            let c = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: fmt,
                width: w,
                height: h,
                present_mode: mode,
                desired_maximum_frame_latency: std::env::var("DL_PRESENT_LATENCY").ok()
                    .and_then(|value| value.parse::<u32>().ok()).filter(|value| (1..=3).contains(value)).unwrap_or(1),
                alpha_mode,
                color_space: Default::default(),
                view_formats: vec![],
            };
            surface.configure(&self.dev, &c);
            let (bgl, _, _) = self.blit.as_ref().unwrap();
            let layout = self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw window"), bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
            let pipe = self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hw window blit"),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState { module: &self.module, entry_point: Some("fs_blit"), compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("display_gain", std::env::var("DL_DISPLAY_GAIN").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(1.0).clamp(0.5, 2.0))],
                    ..Default::default()
                }, targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            *cfg = Some((c, pipe));
        }
        Ok(())
    }

    /// The target stretched over the window's swapchain, size `w` x `h`.
    pub fn present_window(&mut self, w: u32, h: u32) -> bool {
        if w == 0 || h == 0 {
            return false;
        }
        let movie_on = self.movie_active && self.movie.is_some();
        if self.surface.is_none() || (!movie_on && !self.targets.contains_key(&self.main_fbp)) {
            return false;
        }
        if self.failed.load(std::sync::atomic::Ordering::Relaxed) { return false; }
        if self.surface.as_ref().is_some_and(|(_, cfg)| cfg.as_ref().is_none_or(|(c, _)| c.width != w || c.height != h)) {
            let scopes = gpu_scopes(&self.dev);
            let result = self.configure_window(w, h);
            let error = finish_gpu_scopes(scopes);
            if let Err(e) = result { self.fail(&e); return false; }
            if let Some(e) = error { self.fail(&e); return false; }
        }
        let Some((surface, cfg)) = self.surface.as_mut() else { return false };
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return false,
            wgpu::CurrentSurfaceTexture::Outdated => {
                let scopes = gpu_scopes(&self.dev);
                if let Some((c, _)) = cfg.as_ref() { surface.configure(&self.dev, c); }
                if let Some(e) = finish_gpu_scopes(scopes) { self.fail(&e); }
                return false;
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                if let Err(e) = self.recover_window(w, h) { self.fail(&e); }
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.fail("surface acquisition validation error");
                return false;
            }
        };
        let (bgl, _, sampler) = self.blit.as_ref().unwrap();
        let bg: &wgpu::BindGroup = if movie_on {
            &self.movie.as_ref().unwrap().1
        } else {
            let g = self.targets.get_mut(&self.main_fbp).unwrap();
            g.window_bg.get_or_insert_with(|| self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&g.color_view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) }],
            }))
        };
        let oview = frame.texture.create_view(&Default::default());
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hw window"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &oview, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&cfg.as_ref().unwrap().1);
            pass.set_bind_group(0, bg, &[]);
            if movie_on {
                // the picture at 4:3 (as the TV showed it), centered, black bars around it
                let (fw, fh) = (w as f32, h as f32);
                let (vw, vh) = if fw / fh > 4.0 / 3.0 { (fh * 4.0 / 3.0, fh) } else { (fw, fw * 3.0 / 4.0) };
                pass.set_viewport((fw - vw) * 0.5, (fh - vh) * 0.5, vw, vh, 0.0, 1.0);
            }
            pass.draw(0..3, 0..1);
            if !movie_on && self.osd_show {
                if let Some((ow, oh, px)) = self.osd.take() {
                    if self.osd_tex.as_ref().is_none_or(|t| t.2 != ow || t.3 != oh) {
                        let tex = self.dev.create_texture(&wgpu::TextureDescriptor {
                            label: Some("osd"),
                            size: wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba16Float,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                            view_formats: &[],
                        });
                        let view = tex.create_view(&Default::default());
                        let obg = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: bgl,
                            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) }],
                        });
                        self.osd_tex = Some((tex, obg, ow, oh));
                    }
                    let t = self.osd_tex.as_ref().unwrap();
                    self.q.write_texture(
                        wgpu::TexelCopyTextureInfo { texture: &t.0, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        bytemuck::cast_slice(&px),
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(ow * 8), rows_per_image: Some(oh) },
                        wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
                    );
                }
                if let Some(t) = self.osd_tex.as_ref().filter(|t| t.2 + 8 <= w && t.3 + 8 <= h) {
                    // 1:1 pixels in the corner (whole-pixel viewport: the linear sampler hits texel centres, sharp text)
                    pass.set_bind_group(0, &t.1, &[]);
                    pass.set_viewport((w - t.2 - 8) as f32, 8.0, t.2 as f32, t.3 as f32, 0.0, 1.0);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        self.q.submit([enc.finish()]);
        self.q.present(frame);
        true
    }

    /// Shows a movie picture (RGBA8, `mw` x `mh`) in the window until the next game field is presented.
    pub fn present_movie(&mut self, w: u32, h: u32, mw: u32, mh: u32, rgba: &[u8]) -> bool {
        self.ensure_blit();
        if self.movie.as_ref().is_none_or(|m| m.2 != mw || m.3 != mh) {
            let tex = self.dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("movie"),
                size: wgpu::Extent3d { width: mw, height: mh, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let (bgl, _, sampler) = self.blit.as_ref().unwrap();
            let view = tex.create_view(&Default::default());
            let bg = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) }],
            });
            self.movie = Some((tex, bg, mw, mh));
        }
        let m = self.movie.as_ref().unwrap();
        // the blit shader reads colors in the game target's scale (0..255 floats): u8 -> half float, exact
        let lut: Vec<u16> = (0..256u32)
            .map(|v| if v == 0 { 0 } else { let b = (v as f32).to_bits(); ((((b >> 23) & 0xff) - 127 + 15) << 10 | ((b >> 13) & 0x3ff)) as u16 })
            .collect();
        let half: Vec<u16> = rgba.iter().map(|&v| lut[v as usize]).collect();
        self.q.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &m.0, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&half),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(mw * 8), rows_per_image: Some(mh) },
            wgpu::Extent3d { width: mw, height: mh, depth_or_array_layers: 1 },
        );
        self.movie_active = true;
        let ok = self.present_window(w, h);
        if std::env::var_os("DL_MOVIE_LOG").is_some() {
            eprintln!("movie present {mw}x{mh} in {w}x{h}: {ok}, first px {:?}", &rgba[..8]);
        }
        ok
    }

    /// The target scaled to `ow` x `oh` (linear filter, clamped to 0..255) as 0RGB words for a window.
    pub fn present(&mut self, ow: u32, oh: u32) -> Vec<u32> {
        let Some(g) = self.targets.get(&self.main_fbp) else { return vec![0; (ow * oh) as usize] };
        let view = g.color_view.clone();
        self.ensure_blit();
        let (bgl, pipe, sampler) = self.blit.as_ref().unwrap();
        let bg = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) }],
        });
        let out = self.dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("hw out"),
            size: wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let oview = out.create_view(&Default::default());
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hw blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &oview, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        let bpr = (ow * 4).div_ceil(256) * 256;
        let rb = self.dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hw out readback"), size: (bpr * oh) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &out, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(oh) } },
            wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
        );
        self.q.submit([enc.finish()]);
        rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = rb.slice(..).get_mapped_range().unwrap();
        let mut px = Vec::with_capacity((ow * oh) as usize);
        for y in 0..oh {
            let row: &[u32] = bytemuck::cast_slice(&data[(y * bpr) as usize..(y * bpr + ow * 4) as usize]);
            px.extend(row.iter().map(|p| p & 0xff_ffff));
        }
        px
    }
}
