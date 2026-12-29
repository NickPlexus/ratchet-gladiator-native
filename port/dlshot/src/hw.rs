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
mod pipe_cache;
use shadow_rov::ShadowRov;

/// Diagnostics line for dl-play.log (written by the GPU thread, read by the log).
pub static DIAG: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
pub static PRESENT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// DL_FPS: presents that showed the last frame again (no new field yet)
pub static REPEAT_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SYNTH_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PRESENT_MAX_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Window client width / height (f32 bits, 0 = not known yet) and the game's widescreen option: inputs of `hud_edges`.
pub static WINDOW_ASPECT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub static GAME_WIDESCREEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Save the window renderer's resolved GPU image and the GIF input of that same field.
/// `camera`: this field's world -> clip matrix (row vectors, play.rs FIELD_CAMS), written as camera.txt (4 rows of 4).
pub fn write_window_capture(cap: &Capture, target: Target, scale: u32, rgba: &[[u8; 4]], camera: Option<[[f32; 4]; 4]>) -> io::Result<()> {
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

    // TWEEN-1: the camera of this field (missing: none known, a menu)
    if let Some(m) = camera {
        let rows: Vec<String> = m.iter().map(|r| r.iter().map(|v| format!("{v:e}")).collect::<Vec<_>>().join(" ")).collect();
        std::fs::write(dir.join("camera.txt"), rows.join("\n") + "\n")?;
    }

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
    /// DL_DRAW_EARLYZ=1 (DRAW-4): the draw's state cannot fail the alpha test, so the pipeline has no `discard` compiled in
    /// (hw.wgsl gs_no_atst) and the GPU tests and writes depth before shading. Only set with a depth write.
    nd: bool,
    /// DL_DRAW_FSCLASS=1 (DRAW-5): hw.wgsl gs_cls, the paths the draw's states need (`fs_class`); 0 = every path (as before).
    cls: u8,
}

impl Key {
    /// A blend the fixed-function table cannot express: the shader reads the destination color.
    fn reads_blend_dst(self) -> bool {
        shader_blend(self.blend)
    }
}

/// DL_HW_WGSL=<file>: hw.wgsl read from this file instead of the built-in copy (offline shader probes without a rebuild).
fn hw_wgsl() -> std::borrow::Cow<'static, str> {
    match std::env::var("DL_HW_WGSL") {
        Ok(p) => std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("DL_HW_WGSL {p}: {e}")).into(),
        Err(_) => include_str!("hw.wgsl").into(),
    }
}

/// hw.wgsl gs_aniso_hw: 1 = the GPU sampler filters anisotropically where it can (default), DL_ANISO_HW=0 = shader loop.
fn aniso_hw() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| if std::env::var_os("DL_ANISO_HW").is_some_and(|v| v == "0") { 0.0 } else { 1.0 })
}

fn aniso_sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }
}

/// The pipeline of fixed-function state `k` (on the render thread, or on the warm-up thread: pipe_cache.rs).
fn build_pipeline(b: &pipe_cache::Builder, k: Key) -> wgpu::RenderPipeline {
    build_pipeline_for(b, k, &b.layout, "vs", if k.shadow_count { "fs_shadow_count" } else { "fs" }, true)
}

/// The pipeline of state `k` of kind `kind` (pipe_cache::PK_*), with `b` that kind's layout (and module): the warm-up
/// and class threads build every kind through this.
fn build_pipeline_kind(b: &pipe_cache::Builder, k: Key, kind: u8) -> wgpu::RenderPipeline {
    match kind {
        pipe_cache::PK_MAIN => build_pipeline(b, k),
        pipe_cache::PK_ARR => build_pipeline_for(b, k, &b.layout, "vs", "fs", true),
        pipe_cache::PK_TIE => build_pipeline_for(b, k, &b.layout, "vs_tie", "fs_tie", false),
        _ => build_pipeline_for(b, k, &b.layout, "vs_tie_m", "fs_tie", false),
    }
}

/// DRAW-6: a pipeline compiled on the render thread that took this long is reported (a stall the warm-up missed).
fn report_render_compile(kind: u8, k: Key, started: std::time::Instant) {
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    if ms >= 30.0 || std::env::var_os("DL_HW_PSO_LOG").is_some_and(|v| v != "0") {
        eprintln!("hw pipeline: render-thread compile kind {kind} {k:?} {ms:.1} ms");
    }
}

/// A pipeline of fixed-function state `k` with these entry points (the tie pass: vs_tie / fs_tie, no vertex buffer).
fn build_pipeline_for(b: &pipe_cache::Builder, k: Key, layout: &wgpu::PipelineLayout, vs: &str, fs: &str, vertex_buffer: bool) -> wgpu::RenderPipeline {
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
    let vb = [Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<V>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })];
    b.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("hw gs"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &b.module,
            entry_point: Some(vs),
            compilation_options: Default::default(),
            buffers: if vertex_buffer { &vb[..] } else { &[] },
        },
        fragment: Some(wgpu::FragmentState {
            module: &b.module,
            entry_point: Some(fs),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("gs_anisotropy", b.anisotropy), ("gs_aniso_hw", aniso_hw()), ("gs_no_atst", if k.nd { 1.0 } else { 0.0 }), ("gs_cls", k.cls as f64)],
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
        cache: b.cache.as_ref(),
    })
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
    /// DL_DRAW_MERGE: merged from draws with different textures (only the texture array draws it right)
    multi_tex: bool,
    /// Native ties: 1 + index into PreparedFrame::ties (0: an ordinary draw of `first`..`first + n`).
    tie: u32,
    /// DL_DRAW_FSCLASS: the lowest and highest state index (`si`, St entries 2 si and 2 si + 1) among the draw's prims.
    st_lo: u32,
    st_hi: u32,
    /// DL_TWEEN (tween_class): 0 stays where it is in a tween draw, 1 moves with the camera, 2 moves and its texture
    /// coordinates follow the screen (it samples its own target under itself)
    tw: u8,
}

/// DL_TWEEN=1 (TWEEN-1, off by default): `Hw::render_tween` draws a prepared field again for another camera.
pub fn tween_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DL_TWEEN").is_some_and(|v| v == "1"))
}

/// DL_TWEEN: what moves in a tween draw. The world: prims into the main target before the HUD (`hud_start`; none in a
/// menu) that are not one covering most of the target (a full-screen effect): everything VU1 drew (PATH1: models, the
/// level, particles), and of the rest the triangles (the sky dome the EE draws first with ZTST ALWAYS, shadow volumes)
/// and the depth-tested sprites (glows in the world); untested sprites (fades, 2D) stay. VU1 also draws the glow
/// buffers (0x1BC / 0x1DC / 0x1FC, 32-bit Z): those stay and are made again from the moved picture. 2: the draw samples
/// the main target under itself (feedback, the hero's redraw).
fn tween_class(in_path1: bool, main: bool, before_hud: bool, ty: u8, depth_tested: bool, area: f32, target_area: f32, own_target: bool) -> u8 {
    let world = main && before_hud && area <= 0.5 * target_area && (in_path1 || ty != 6 || depth_tested);
    if !world { 0 } else if own_target { 2 } else { 1 }
}

/// DL_TWEEN: `f_px` (GS window pixels x, y, raw Z, 1 -> the same for the other camera) as the matrix hw.wgsl Tw applies to a
/// target's vertices (NDC x, y down, depth z * inv_z): M^-1 f M, M from that NDC to pixels.
fn tween_ndc(f_px: &[[f64; 4]; 4], gw: u32, gh: u32, pscale: u32, inv_z: f64) -> [[f64; 4]; 4] {
    let (gw, gh, ps) = (gw as f64, gh as f64, pscale as f64);
    let m = [[gw / (2.0 * ps), 0.0, 0.0, (gw / 2.0 - 0.5) / ps], [0.0, gh / (2.0 * ps), 0.0, (gh / 2.0 - 0.5) / ps], [0.0, 0.0, 1.0 / inv_z, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let mi = mat_inv64(&m).expect("tween: NDC map");
    mat_mul64(&mi, &mat_mul64(f_px, &m))
}

/// hw.wgsl / shadow_rov.hlsl Tw: the matrix by columns, then `on`.
fn tween_uniform(f: &[[f64; 4]; 4], on: [f32; 4]) -> [f32; 20] {
    let mut u = [0f32; 20];
    for c in 0..4 {
        for r in 0..4 {
            u[c * 4 + r] = f[r][c] as f32;
        }
    }
    u[16..].copy_from_slice(&on);
    u
}

/// DL_TWEEN: how far (GS pixels) `f_px` moves the screen at most, over its corners and centre at the depths this game's
/// scenes use (Z / 2^24 about 0.00003..0.01): the margin of snapshot copies and ROV bounds around a moved draw (at most 64).
fn tween_margin(f_px: &[[f64; 4]; 4], w: u32, h: u32) -> f32 {
    let mut m = 0f64;
    for &x in &[0.0, w as f64 * 0.5, w as f64] {
        for &y in &[0.0, h as f64 * 0.5, h as f64] {
            for &z in &[3e-5, 3e-4, 3e-3, 1e-2] {
                let p = [x, y, z * 16777216.0, 1.0];
                let q: [f64; 4] = std::array::from_fn(|r| (0..4).map(|k| f_px[r][k] * p[k]).sum());
                if q[3] > 1e-9 {
                    m = m.max((q[0] / q[3] - x).abs()).max((q[1] / q[3] - y).abs());
                }
            }
        }
    }
    (m.min(64.0) + 2.0).ceil() as f32
}

/// One tween draw (render_tween): the main target's matrix (hw.wgsl Tw) and the margin (tween_margin).
struct TweenRun {
    main_ndc: [[f64; 4]; 4],
    margin: f32,
}

/// DL_DRAW_STATS (DRAW-6): the diag line's part of SegStats: record ms per part (and finish + submit per part with =split),
/// tie draw calls, the D3D12 commands the field's encoding produced (and per part with =split).
fn seg_line(s: &SegStats) -> String {
    let v = |a: &[f32; SEGS]| SEG_NAMES.iter().zip(a).map(|(n, x)| format!("{n} {x:.2}")).collect::<Vec<_>>().join(" ");
    let h = |a: &[u64; HAL_N]| format!("passes {} pipes {} bgroups {} draws {} barrier-calls {} barriers {} copies {}", a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
    let mut out = format!(" | record by part: {} | tie calls {} | d3d12 {}", v(&s.rec), s.tie_calls, h(&s.hal));
    if !s.core_passes.is_empty() {
        let total: f32 = s.core_passes.iter().map(|p| p.1).sum();
        out += &format!(" | core pass encode {total:.2} ms: {}", s.core_passes.iter().map(|(l, ms, n, c)| format!("'{l}' {ms:.2} ms {n} passes {c} cmds")).collect::<Vec<_>>().join(", "));
    }
    if s.split {
        out += &format!(" | split finish+submit by part: {}", v(&s.fin));
        for (k, n) in SEG_NAMES.iter().enumerate() {
            if s.hal_by[k].iter().any(|&x| x != 0) {
                out += &format!(" | {n}: {}", h(&s.hal_by[k]));
            }
        }
    }
    out
}

/// DL_DRAW_STATS=1: draw calls, state changes, merge potential and the split of the GPU encode time in the diag line.
/// DL_DRAW_STATS=split (DRAW-6): also finish + submit per part of the field (each part submitted on its own: a diagnostic
/// mode, slower, no encode worker).
fn draw_stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DL_DRAW_STATS").is_some_and(|v| v != "0"))
}

/// A draw that must stay alone: it reads a target (a snapshot or another buffer), tests DATE, blends in the shader,
/// or belongs to a feedback / shadow run.
fn draw_alone(d: &Draw) -> bool {
    d.tex <= -1000 || d.key.date != 0 || d.key.reads_blend_dst() || d.under || d.shadow_rov
}

/// Neighbours `a`, `b` could be one draw: same target, pipeline, scissor, blend constant and AFAIL pass, neither alone,
/// both ordinary with contiguous vertices or both ties; `any_tex`: the texture may differ.
fn draws_joinable(a: &Draw, b: &Draw, any_tex: bool) -> bool {
    a.fbp == b.fbp && a.key == b.key && a.sc == b.sc && a.fix == b.fix && a.inst == b.inst
        && !draw_alone(a) && !draw_alone(b)
        && (any_tex || a.tex == b.tex)
        && if a.tie == 0 { b.tie == 0 && a.first + a.n == b.first } else { b.tie != 0 }
}

/// DL_DRAW_STATS: draws left if neighbours merged, never across an upload barrier: (same texture, any texture).
fn merge_potential(draws: &[Draw], barriers: &[(usize, usize)]) -> (u32, u32) {
    let (mut same, mut any) = (0u32, 0u32);
    for (k, d) in draws.iter().enumerate() {
        let cut = k == 0 || barriers.iter().any(|b| b.0 == k);
        same += (cut || !draws_joinable(&draws[k - 1], d, false)) as u32;
        any += (cut || !draws_joinable(&draws[k - 1], d, true)) as u32;
    }
    (same, any)
}

/// The state index (as `V::st`) of a draw.
fn draw_st(d: &Draw, verts: &[V], ties: &[tie_pass::TieDraw]) -> u32 {
    if d.tie != 0 { ties[d.tie as usize - 1].params[0] } else { verts[d.first as usize].st }
}

struct DrawState {
    blend: Option<(u8, u8, u8, u8)>,
    date: u8,
    ztst: u8,
    fix: f64,
    sc: [u32; 4],
    passes: [(u32, bool, u8); 2],
    pass_count: usize,
    /// TEST: ATE, ATST
    ate: bool,
    atst: u64,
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
        Self { blend, date, ztst, fix, sc, passes, pass_count, ate, atst }
    }

    /// DL_DRAW_EARLYZ: pass `inv` of this state can fail the alpha test (hw.wgsl discards). ATST ALWAYS passes every pixel
    /// in the normal pass; the AFAIL pass (inv 1) always tests.
    fn discards(&self, inv: u32) -> bool {
        self.ate && !(inv == 0 && self.atst == 1)
    }
}

/// DL_DRAW_FSCLASS=1 (DRAW-5, off by default): see `Key::cls`.
/// None: off; Some(false) = 1: a class not compiled yet is compiled in the background (ClassWarm) and its draws keep the
/// full shader meanwhile (ties too since DRAW-6); Some(true) = sync: compiled when first met, on the render thread
/// (offline measurements; a new tie class costs ~0.9 s once).
fn fs_class_mode() -> Option<bool> {
    match std::env::var("DL_DRAW_FSCLASS").as_deref() {
        Ok("1") => Some(false),
        Ok("sync") => Some(true),
        _ => None,
    }
}

/// DL_DRAW_FSCLASS=1: class pipelines compiled on a background thread, so switching classes on adds no stall. Kind of
/// pipeline: 0 the main one, 1 through the texture array.
struct ClassWarm {
    tx: std::sync::mpsc::Sender<(Key, u8, pipe_cache::Builder)>,
    rx: std::sync::mpsc::Receiver<(Key, u8, wgpu::RenderPipeline)>,
    asked: HashSet<(Key, u8)>,
    /// keys whose class pipelines are all in place (checked once, then looked up here with the cheaper hash)
    ready: draw_merge::FxMap<Key, ()>,
}

impl ClassWarm {
    fn new() -> Option<ClassWarm> {
        let (tx, jobs) = std::sync::mpsc::channel::<(Key, u8, pipe_cache::Builder)>();
        let (done, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new().name("pipe-class".into()).spawn(move || {
            let log = std::env::var_os("DL_HW_PSO_LOG").is_some_and(|v| v != "0");
            for (k, kind, b) in jobs {
                let t = std::time::Instant::now();
                let p = build_pipeline_kind(&b, k, kind);
                if log {
                    eprintln!("hw pipeline: class thread kind {kind} {k:?} {:.2} ms", t.elapsed().as_secs_f64() * 1000.0);
                }
                if done.send((k, kind, p)).is_err() {
                    return;
                }
            }
        }).ok()?;
        Some(ClassWarm { tx, rx, asked: HashSet::new(), ready: Default::default() })
    }

    fn ask(&mut self, k: Key, kind: u8, b: impl FnOnce() -> pipe_cache::Builder) {
        if self.asked.insert((k, kind)) {
            if std::env::var_os("DL_HW_PSO_LOG").is_some_and(|v| v != "0") {
                eprintln!("hw pipeline: class thread asked kind {kind} {k:?}");
            }
            let _ = self.tx.send((k, kind, b()));
        }
    }
}

/// DL_DRAW_FSCLASS: how much of hw.wgsl a state needs, ordered so a draw of several states takes the largest:
/// 1 no texture, 2 a game texture, 3 a game texture with an HD replacement, 4 everything (a target read as a texture,
/// a palette through the target, the shadow pixel path, the shader blend).
fn fs_class(s: &St) -> u8 {
    let (fl, cw) = (s.0[0], s.0[11]);
    if fl & (3 << 30) != 0 || cw & ((1 << 16) | (1 << 19)) != 0 {
        4
    } else if fl & 1 == 0 {
        1
    } else if cw & (1 << 22) != 0 {
        3
    } else {
        2
    }
}

/// DL_DRAW_EARLYZ=1 (DRAW-4, off by default): see `Key::nd`.
fn early_z_on() -> bool {
    std::env::var_os("DL_DRAW_EARLYZ").is_some_and(|v| v == "1")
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
fn misplaced_radar_bezel(cap: &Capture, target: Target) -> [Option<u32>; 4] {
    let mut states = [None; 4];
    if target.w != 512 || target.h != 416 {
        return states;
    }
    // the radar bezel (two layers) and the full map's frame (L5 Kronos, field 3600 with SELECT: same 202-line lift)
    let first_triangles = [
        [(36240, 31406), (36240, 31440), (35728, 31440)],
        [(35352, 32328), (35352, 31794), (35288, 31863)],
        [(36240, 27029), (36240, 27064), (31248, 27064)],
        [(30872, 32328), (30872, 27434), (30808, 27503)],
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

/// Widescreen HUD: the game draws its 2D layer for 4:3 and the window stretches it. Per HUD prim, the x (GS pixels)
/// its element is squeezed toward by `k` = (4/3) / window aspect; NaN leaves the prim alone.
struct HudEdges {
    start: usize,
    k: f32,
    anchor: Vec<f32>,
    /// a menu's 3D model: moved by this x (GS pixels) instead of narrowed toward its anchor; NaN: not a model
    shift: Vec<f32>,
    /// the field is a menu narrowed to a centred 4:3 box (the target width `w`)
    menu: bool,
    w: f32,
    /// split screen: the upper player's HUD, drawn between the two worlds (before `start`): (its first prim, anchors)
    split: Option<(usize, Vec<f32>)>,
}

impl HudEdges {
    fn anchor(&self, pi: usize) -> Option<f32> {
        if pi < self.start {
            return self.split.as_ref().and_then(|(s, a)| pi.checked_sub(*s).and_then(|i| a.get(i))).copied().filter(|a| !a.is_nan());
        }
        pi.checked_sub(self.start).and_then(|i| self.anchor.get(i)).copied().filter(|a| !a.is_nan())
    }
    fn shift(&self, pi: usize) -> Option<f32> {
        pi.checked_sub(self.start).and_then(|i| self.shift.get(i)).copied().filter(|a| !a.is_nan())
    }
}

/// Bounded menu mode: `true` while a full-screen menu outline was seen in the last `limit` fields. The shop's
/// outline comes and goes from frame to frame, so one field under the threshold must not flip the whole layout.
fn menu_hold(hold: &std::sync::atomic::AtomicU32, limit: u32, evidence: bool) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let held = hold.load(Relaxed);
    if evidence {
        hold.store(limit, Relaxed);
        true
    } else if held > 0 {
        hold.store(held - 1, Relaxed);
        true
    } else {
        false
    }
}

/// DL_HUD_EDGES=0 turns the rule off.
fn hud_edges(cap: &Capture, t: Target, radar_bezel: &[Option<u32>; 4]) -> Option<HudEdges> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // A field without a 3D pass (the full map over a frozen picture, menus) is all 2D: from its first prim. Full-width
    // layers, frame copies and the like are left alone below anyway. DL_HUD_EDGES=world: only fields with a 3D pass.
    // Menus without a map window narrow around the centre (below).
    static WORLD_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SINCE_WORLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    let start = match cap.hud_start {
        Some(s) => {
            SINCE_WORLD.store(0, std::sync::atomic::Ordering::Relaxed);
            s
        }
        None if !*WORLD_ONLY.get_or_init(|| std::env::var_os("DL_HUD_EDGES").is_some_and(|v| v == "world")) => {
            SINCE_WORLD.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| Some(n.saturating_add(1))).ok();
            0
        }
        None => return None,
    };
    if !*ON.get_or_init(|| std::env::var_os("DL_HUD_EDGES").is_none_or(|v| v != "0"))
        || !GAME_WIDESCREEN.load(std::sync::atomic::Ordering::Relaxed)
    {
        return None;
    }
    // DL_WINDOW_ASPECT=16:9 (or 1.78): the aspect to fit, for hidden test runs whose window is not 16:9
    static FORCED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| {
        let v = std::env::var("DL_WINDOW_ASPECT").ok()?;
        match v.split_once(':') {
            Some((a, b)) => Some(a.trim().parse::<f32>().ok()? / b.trim().parse::<f32>().ok()?),
            None => v.trim().parse().ok(),
        }
        .filter(|a: &f32| *a > 0.0)
    });
    let aspect = forced.unwrap_or_else(|| f32::from_bits(WINDOW_ASPECT.load(std::sync::atomic::Ordering::Relaxed)));
    let aspect = if aspect > 0.0 { aspect } else { 16.0 / 9.0 };
    let k = (4.0 / 3.0) / aspect;
    static LOGGED_K: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOGGED_K.swap(k.to_bits(), std::sync::atomic::Ordering::Relaxed) != k.to_bits() {
        eprintln!("hud: edges k={k:.3} (aspect {aspect:.3}{})", if forced.is_some() { ", DL_WINDOW_ASPECT" } else { "" });
    }
    if k > 0.99 {
        return None;
    }
    let w = t.w as f32;
    // the box of a 2D-layer piece (GS pixels); None: other targets, frame copies and destination-alpha layers, which
    // stay as they are
    let piece = |ty: u8, vs: &[Vtx; 3], si: u32| -> Option<[f32; 4]> {
        let st = &cap.states[si as usize];
        let at = st[0];
        let c = ((at >> 9) & 1) as usize;
        let frame = reg(st, 0x4c + c);
        let fbp = (frame & 0x1ff) as u32;
        let tex0 = reg(st, 0x06 + c);
        let alpha = reg(st, 0x42 + c);
        if fbp != t.fbp || (frame >> 24) & 0x3f > 1 || ty < 3
            || (at & 0x10 != 0 && tex0 & 0x3fff == u64::from(fbp * 32))
            || (at & 0x40 != 0 && (alpha >> 4) & 3 == 1)
        {
            return None;
        }
        let xyo = reg(st, 0x18 + c);
        let (ofx, mut ofy) = ((xyo & 0xffff) as f32, ((xyo >> 32) & 0xffff) as f32);
        if radar_bezel.contains(&Some(si)) {
            ofy -= 202.0 * 16.0;
        }
        let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for v in &vs[..if ty == 6 { 2 } else { 3 }] {
            let (x, y) = ((v.x as f32 - ofx) / 16.0, (v.y as f32 - ofy) / 16.0);
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
        // what is drawn: a scissor narrower than the target clips the box (the map's tiles run far past its window while
        // it opens: their group grew wider than half the screen and the map stayed stretched for a field or two).
        // Full-target scissors leave it alone (pieces reaching below the screen stay such).
        let sc = reg(st, 0x40 + c);
        let (sx0, sx1, sy0, sy1) = ((sc & 0x7ff) as f32, ((sc >> 16) & 0x7ff) as f32, ((sc >> 32) & 0x7ff) as f32, ((sc >> 48) & 0x7ff) as f32);
        if sx0 > 0.0 || sx1 + 1.0 < t.w as f32 {
            b[0] = b[0].max(sx0);
            b[2] = b[2].min(sx1 + 1.0);
        }
        if !radar_bezel.contains(&Some(si)) && (sy0 > 0.0 || sy1 + 1.0 < t.h as f32) {
            b[1] = b[1].max(sy0);
            b[3] = b[3].min(sy1 + 1.0);
        }
        (b[0] <= b[2] && b[1] <= b[3]).then_some(b)
    };
    // The game's own menu state (Capture::ui, ee_oracle::cold::ui_state; mode 1 = the pause root, left to the outline
    // rule below), and the closing animation of a menu: it still draws its panel for a few fields after the game left
    // the mode (the station vendor: 6..8 fields, its frame stretched across the screen over the game), so the menu
    // layout is kept for DL_MENU_AFTER fields (default 8) after the last menu field.
    static AFTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static AFTER_LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let after = *AFTER_LIMIT.get_or_init(|| std::env::var("DL_MENU_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(8));
    let ui_open = cap.ui.is_some_and(|m| m > 1);
    let ui_menu = if ui_open {
        AFTER.store(after, std::sync::atomic::Ordering::Relaxed);
        true
    } else {
        cap.ui.is_some() && AFTER.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| n.checked_sub(1)).is_ok()
    };
    // A menu with 3D models over its panels (bot shop, EQUIPMENT, SKINS) draws them last, after its 2D layer: the HUD
    // would start after them (hud_start = after the last PATH1 segment) and the panels stayed stretched. In a menu the
    // layout starts at the field's first 2D panel instead (not PATH1, not the full width); the world still drawn
    // before it on fading fields stays as it is, and the models drawn after it move with their panel (below).
    // DL_MENU_MODELS=0: from hud_start as before.
    static MODELS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let models_on = ui_menu && *MODELS.get_or_init(|| std::env::var_os("DL_MENU_MODELS").is_none_or(|v| v != "0"));
    let in_path1 = |i: usize| cap.path1.iter().any(|r| r.0 <= i && i < r.1);
    let start = if models_on {
        (cap.field_start..cap.prims.len())
            .find(|&i| {
                let (ty, vs, si) = &cap.prims[i];
                !in_path1(i) && piece(*ty, vs, *si).is_some_and(|b| menu_panel(&b, w))
            })
            .unwrap_or(start)
    } else {
        start
    };
    let mut boxes = Vec::with_capacity(cap.prims.len().saturating_sub(start));
    let mut draws = Vec::with_capacity(boxes.capacity());
    // (index from start, box) of the PATH1 prims after start: a menu's 3D models
    let mut models: Vec<(usize, [f32; 4])> = Vec::new();
    for (i, &(ty, vs, si)) in cap.prims.iter().enumerate().skip(start) {
        let st = &cap.states[si as usize];
        let at = st[0];
        let tex0 = reg(st, 0x06 + ((at >> 9) & 1) as usize);
        // one draw = the same texture in a row: text alternates its shadow and glyph states letter by letter
        draws.push(if at & 0x10 != 0 { (tex0 & 0x3fff) as u32 } else { u32::MAX });
        let b = piece(ty, &vs, si);
        if models_on && in_path1(i) {
            if let Some(b) = b {
                models.push((boxes.len(), b));
            }
            boxes.push(None);
        } else {
            boxes.push(b);
        }
    }
    // DL_HUD_DEBUG=a,b: dump the grouping of the a-th, b-th call (about one per field) to stderr
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // (or p:N: the first five calls with at least N prims)
    static BIG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let dbg = std::env::var("DL_HUD_DEBUG").is_ok_and(|v| match v.strip_prefix("p:") {
        _ if v.starts_with("f:") => v[2..].split(',').any(|s| s.parse::<u64>().is_ok_and(|f| f == cap.seq || f + 1 == cap.seq)),
        Some(n) => n.parse().is_ok_and(|n: usize| boxes.len() >= n && BIG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5),
        None if v == "n" => true,
        None => v.split(',').any(|s| s.parse() == Ok(call)),
    });
    // Split screen: a view is half the screen tall, and so is the full map's window in it (co-op 28/33: 146 lines, under
    // the single player's 0.3 w); without a window its frame came apart (sides to the edges, top and bottom lines to the
    // centre, the picture left stretched).
    let split_view = cap.hud_start.is_some() && split_hud_range(cap, t, start, false).is_some();
    let win_h = if split_view { 0.15 } else { 0.3 };
    let (anchor, windows) = hud_anchors_windows(&boxes, &draws, w, win_h);
    let window = !windows.is_empty();
    // a field without a 3D pass: only the full map (a window over the frozen picture); pause and other menus as before
    if dbg {
        let moved = anchor.iter().filter(|a| !a.is_nan()).count();
        eprintln!("hud debug call {call} seq {}: {} prims from {start} world {} moved {moved} windows {windows:?} ui {:?} path1 {:?} models {}", cap.seq, boxes.len(), cap.hud_start.is_some(), cap.ui, cap.path1, models.len());
        if !std::env::var("DL_HUD_DEBUG").is_ok_and(|v| v == "n") {
            for (i, (b, a)) in boxes.iter().zip(&anchor).enumerate() {
                if let Some(b) = b {
                    eprintln!("  {i} draw {:x} box {:.0},{:.0}-{:.0},{:.0} anchor {a}", draws[i], b[0], b[1], b[2], b[3]);
                }
            }
        }
    }
    let mut anchor = anchor;
    let mut shift = vec![f32::NAN; anchor.len()];
    // (front-end menus have no 3D pass for long; their outlines are no map window)
    let front_end = SINCE_WORLD.load(std::sync::atomic::Ordering::Relaxed) >= 600;
    // a full-screen menu over a 3D preview (station vendor, bot shop: a rotating model makes a 3D pass): its outline
    // covers nearly the whole 4:3 screen, unlike the full map (Kronos map window 0.72 w x 0.66 w). Treated as a menu.
    // The outline meets that size on some fields only (its pieces regroup from frame to frame), so the mode is held
    // for a bounded number of fields after the last one instead of flipping the whole layout per frame;
    // DL_MENU_HOLD sets the bound. The mode is entered only after the evidence held for a few
    // consecutive fields (enter margin); the exit margin is the hold bound after the last evidence.
    static MENU_HOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static MENU_HOLD_LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let limit = *MENU_HOLD_LIMIT.get_or_init(|| std::env::var("DL_MENU_HOLD").ok().and_then(|v| v.parse().ok()).unwrap_or(20));
    // The full-screen menu evidence is a window candidate meeting the size rule; near the dimensions
    // threshold its pieces regroup from frame to frame, so count consecutive fields with evidence.
    static FULL_STREAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let full = windows.iter().any(|v| v[2] - v[0] >= w * 0.85 && v[3] - v[1] >= w * 0.7);
    let streak = if full {
        FULL_STREAK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    } else {
        FULL_STREAK.store(0, std::sync::atomic::Ordering::Relaxed);
        0
    };
    // a map frame resets the hysteresis
    if window && !full {
        FULL_STREAK.store(0, std::sync::atomic::Ordering::Relaxed);
        MENU_HOLD.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    // The game's own menu state (Capture::ui, ee_oracle::cold::ui_state) decides from the menu's first field: the
    // outline rule above needs three fields, and the stretched first ones stayed in the frame copies the menus draw
    // behind their panels (a "ghost"). Unknown (other levels, front end): the outline rule. DL_UI_STATE=0: outline only.
    // The pause root (mode 1) has no 3D pass of its own; its fade-in fields still draw the world and the game HUD,
    // which keeps its edges: left to the rule above.
    // A menu's closing animation still draws its panel for a few fields after the game left the mode (the station
    // vendor: 6..8 fields, its frame stretched across the screen over the game): the menu layout is kept for
    // DL_MENU_AFTER fields (default 8) after the last menu field.
    // (ui_menu above)
    let full_menu = if ui_open {
        FULL_STREAK.store(0, std::sync::atomic::Ordering::Relaxed);
        MENU_HOLD.store(0, std::sync::atomic::Ordering::Relaxed);
        true
    } else if ui_menu {
        true
    } else {
        menu_hold(&MENU_HOLD, limit, streak >= 3)
    };
    let mut menu = false;
    if (cap.hud_start.is_none() && (!window || front_end)) || full_menu {
        // menus (no 3D pass, no map window): the whole 4:3 layout narrows around the screen centre, as if drawn in a
        // centred 4:3 box; per-element edges would tear their panels apart. DL_MENU_EDGES=0: menus as drawn.
        static MENU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*MENU.get_or_init(|| std::env::var_os("DL_MENU_EDGES").is_none_or(|v| v != "0")) {
            return None;
        }
        menu = true;
        // every piece short of the full width: panels wider than half the screen too, only the full-screen
        // background stays; so do pieces as tall as the screen (the pause menu's black fill and dimmer are 32-px
        // strips 416 high: squeezed, they left a 4:3 box with the game showing at the sides)
        for (a, b) in anchor.iter_mut().zip(&boxes) {
            if b.is_some_and(|b| menu_panel(&b, w)) {
                *a = w * 0.5;
            }
        }
        for (i, dx) in menu_models(&models, w, k) {
            anchor[i] = w * 0.5;
            shift[i] = dx;
        }
    }
    // Pieces reaching below the screen are no element of their own (hud_anchors_windows: `usable`), but the radar's
    // corner pieces are such (x 376..536, y 354..450 on Kronos; with the map open they fly to its corners): left as
    // drawn, they stayed at their 4:3 place beside the squeezed radar (the minimap "out of its frame", worst at 8:1).
    // Such a piece takes the anchor of the elements it overlaps when they agree. DL_HUD_BELOW=0: left as drawn.
    static BELOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *BELOW.get_or_init(|| std::env::var_os("DL_HUD_BELOW").is_none_or(|v| v != "0")) {
        for i in 0..boxes.len() {
            let Some(l) = boxes[i].filter(|l| anchor[i].is_nan() && l[3] > w * 0.83 && l[2] - l[0] <= w * 0.5 && l[3] - l[1] <= w * 0.6) else {
                continue;
            };
            let mut found = None;
            let mut agree = true;
            for (b, &a) in boxes.iter().zip(&anchor) {
                if b.is_some_and(|b| !a.is_nan() && b[0] < l[2] && l[0] < b[2] && b[1] < l[3] && l[1] < b[3]) {
                    agree &= found.is_none_or(|f| f == a);
                    found = Some(a);
                }
            }
            if let (true, Some(a)) = (agree, found) {
                anchor[i] = a;
            }
            if dbg {
                eprintln!("  below {i} box {:.0},{:.0}-{:.0},{:.0} anchor {}", l[0], l[1], l[2], l[3], anchor[i]);
            }
        }
    }
    // Split screen (co-op): each half draws its world, then its HUD: world P1, HUD P1, world P2, HUD P2. Only the
    // last HUD lies after hud_start; the upper one stayed stretched (P1's bars a third wider than P2's). Its prims
    // (the run between the worlds) get their own groups and anchors, so the halves never join. DL_HUD_SPLIT=0: off.
    static SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let split = if menu || models_on || cap.hud_start.is_none() || !*SPLIT.get_or_init(|| std::env::var_os("DL_HUD_SPLIT").is_none_or(|v| v != "0")) {
        None
    } else {
        split_hud_range(cap, t, start, dbg).map(|(lo, hi)| {
            let mut b1 = Vec::with_capacity(hi - lo);
            let mut d1 = Vec::with_capacity(hi - lo);
            for &(ty, vs, si) in &cap.prims[lo..hi] {
                let st = &cap.states[si as usize];
                let at = st[0];
                let tex0 = reg(st, 0x06 + ((at >> 9) & 1) as usize);
                d1.push(if at & 0x10 != 0 { (tex0 & 0x3fff) as u32 } else { u32::MAX });
                b1.push(piece(ty, &vs, si));
            }
            let (a1, _) = hud_anchors_windows(&b1, &d1, w, 0.15);
            if dbg {
                eprintln!("  split: upper HUD {lo}..{hi}, {} moved", a1.iter().filter(|a| !a.is_nan()).count());
                for (i, (b, a)) in b1.iter().zip(&a1).enumerate() {
                    if let Some(b) = b {
                        eprintln!("  s{} draw {:x} box {:.0},{:.0}-{:.0},{:.0} anchor {a}", lo + i, d1[i], b[0], b[1], b[2], b[3]);
                    }
                }
            }
            (lo, a1)
        })
    };
    Some(HudEdges { start, k, anchor, shift, menu, w, split })
}

/// Split screen: the prims of the upper half's HUD, from the end of the upper world to the start of the lower one.
/// The halves are told apart by their scissor: a split world draws to the display target with a scissor of its own
/// half (the upper one ending above 0.65 h, the lower one starting below 0.35 h); a full-screen world (single player)
/// never meets it. None: no split.
fn split_hud_range(cap: &Capture, t: Target, start: usize, dbg: bool) -> Option<(usize, usize)> {
    let h = t.h as f32;
    // (y0, y1) of the scissor of the first prim in a PATH1 range that draws to the display target
    let half = |r: &(usize, usize)| -> Option<(f32, f32)> {
        (r.0..r.1.min(start)).find_map(|i| {
            let st = &cap.states[cap.prims[i].2 as usize];
            let c = ((st[0] >> 9) & 1) as usize;
            ((reg(st, 0x4c + c) & 0x1ff) as u32 == t.fbp).then(|| {
                let sc = reg(st, 0x40 + c);
                (((sc >> 32) & 0x7ff) as f32, ((sc >> 48) & 0x7ff) as f32)
            })
        })
    };
    let segs: Vec<(usize, usize, Option<(f32, f32)>)> = cap.path1.iter().filter(|r| r.0 < start).map(|r| (r.0, r.1, half(r))).collect();
    if dbg {
        for s in &segs {
            eprintln!("  path1 {}..{} scissor y {:?}", s.0, s.1, s.2);
        }
    }
    split_between_worlds(&segs, h, cap.field_start)
}

/// `split_hud_range` on (PATH1 range, scissor y0..y1 on the display target; None: drawn elsewhere) in draw order;
/// `first`: the field's first prim.
fn split_between_worlds(segs: &[(usize, usize, Option<(f32, f32)>)], h: f32, first: usize) -> Option<(usize, usize)> {
    let mut upper_end = None;
    for &(a, b, y) in segs {
        match y {
            // A slow frame cut by the vblank after the upper world (co-op 33 under load, field 4499): this field begins
            // with the upper HUD, then the lower world. The upper HUD is everything before that world.
            Some((y0, _)) if y0 >= h * 0.35 && upper_end.is_none() => return (first < a).then_some((first, a)),
            Some((y0, _)) if y0 >= h * 0.35 => return upper_end.filter(|&e| e < a).map(|e| (e, a)),
            Some((_, y1)) if y1 + 1.0 <= h * 0.65 => upper_end = Some(b),
            Some(_) => return None,
            None => {}
        }
    }
    // A field cut short after the upper HUD (co-op 33, field 4500): the lower world had only begun, with a PATH1 pass
    // that draws elsewhere (prog 5, before any prim on the display), so no lower scissor came. The upper HUD still lies
    // between the upper world and that pass.
    let e = upper_end?;
    segs.iter().find(|s| s.0 >= e).map(|s| (e, s.0)).filter(|&(e, a)| e < a)
}

/// A piece the menu layout narrows: short of the full width (the full-screen background stays) and of the screen's
/// height (the pause menu's black fill and dimmer are 32-px strips 416 high: squeezed, they left a 4:3 box with the
/// game showing at the sides).
fn menu_panel(b: &[f32; 4], w: f32) -> bool {
    b[2] - b[0] < w * 0.98 && b[3] - b[1] < w * 0.78
}

/// A menu's 3D models (PATH1 prims drawn over its panels: (index, box)): each model (the prims whose boxes overlap)
/// moves with the panel it lies on, which narrows around the screen centre; it is not narrowed itself, the game's
/// widescreen projection already drew it in proportion (narrowed, it came out thin). Anything wider than half the
/// screen (the world) stays. Returns (index, x shift in GS pixels).
fn menu_models(models: &[(usize, [f32; 4])], w: f32, k: f32) -> Vec<(usize, f32)> {
    let n = models.len();
    let mut p: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| models[a].1[0].total_cmp(&models[b].1[0]));
    for x in 0..n {
        let ba = models[order[x]].1;
        for &y in order[x + 1..].iter().take_while(|&&y| models[y].1[0] <= ba[2] + 1.0) {
            let bb = models[y].1;
            if bb[1] <= ba[3] + 1.0 && ba[1] <= bb[3] + 1.0 {
                let (ra, rb) = (find(&mut p, order[x]), find(&mut p, y));
                p[rb] = ra;
            }
        }
    }
    let mut groups: HashMap<usize, [f32; 4]> = HashMap::new();
    for i in 0..n {
        let r = find(&mut p, i);
        let b = models[i].1;
        let e = groups.entry(r).or_insert(b);
        *e = [e[0].min(b[0]), e[1].min(b[1]), e[2].max(b[2]), e[3].max(b[3])];
    }
    (0..n)
        .filter_map(|i| {
            let g = groups[&find(&mut p, i)];
            if g[2] - g[0] > w * 0.5 {
                return None;
            }
            let cx = (g[0] + g[2]) * 0.5;
            Some((models[i].0, (w * 0.5 + (cx - w * 0.5) * k) - cx))
        })
        .collect()
}

/// Groups HUD prims into elements and picks each element's anchor: the left edge, the centre or the right edge,
/// by the third of the screen its middle is in. Layers wider than half the screen are left alone (NaN).
/// grouping thresholds as in hdglifezach/OpenRAC place_hud
fn hud_anchors(boxes: &[Option<[f32; 4]>], draws: &[u32], w: f32) -> Vec<f32> {
    hud_anchors_windows(boxes, draws, w, 0.3).0
}

/// `hud_anchors` and whether the field has a window (the full map's outline).
/// `win_h`: the least height of a window as a fraction of w (half in a split view; there it must lie on the screen:
/// world pieces of the lower view drawn before it, co-op 33 field 4497, made an outline reaching past the right edge).
fn hud_anchors_windows(boxes: &[Option<[f32; 4]>], draws: &[u32], w: f32, win_h: f32) -> (Vec<f32>, Vec<[f32; 4]>) {
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let n = boxes.len();
    let mut p: Vec<usize> = (0..n).collect();
    // a prim wider than half the screen is a layer piece; one nearly screen-tall too (the weapon menu dims the screen in
    // 32-pixel strips drawn with the frames), but tall lines still outline a window (the full map's sides)
    let narrow = |b: &Option<[f32; 4]>| b.filter(|b| b[2] - b[0] <= w * 0.5);
    // and nothing reaching below the screen (416 = 0.8125 w): with the full map open the hidden radar frame lies at
    // x 96-182, y 354-448, touches the bot command cross's bracket and chained the cross and the weapon menu to the
    // map's frame (a group wider than half the screen: left stretched)
    let usable = |b: &Option<[f32; 4]>| narrow(b).filter(|b| b[3] - b[1] <= w * 0.6 && b[3] <= w * 0.83);
    // pairs of boxes sorted by x0 whose x ranges come within `reach` of each other
    fn sweep(list: &mut [(usize, [f32; 4])], reach: f32, mut pair: impl FnMut(usize, &[f32; 4], usize, &[f32; 4])) {
        list.sort_by(|a, b| a.1[0].total_cmp(&b.1[0]));
        for x in 0..list.len() {
            let (a, ba) = list[x];
            for &(b, bb) in list[x + 1..].iter().take_while(|e| e.1[0] <= ba[2] + reach) {
                pair(a, &ba, b, &bb);
            }
        }
    }
    // one draw (the same texture in a row): glyphs of a line of text join with a word gap; untextured pieces
    // (frames, bars: one draw even when they belong to neighbouring panels) only where they touch
    fn join_runs(p: &mut [usize], boxes: &[Option<[f32; 4]>], draws: &[u32], w: f32, keep: &dyn Fn(&Option<[f32; 4]>) -> Option<[f32; 4]>) {
        let n = boxes.len();
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && draws[j] == draws[i] {
                j += 1;
            }
            let mut run: Vec<(usize, [f32; 4])> = (i..j).filter_map(|k| keep(&boxes[k]).map(|b| (k, b))).collect();
            let (mx, my) = if draws[i] == u32::MAX { (1.0, 1.0) } else { (w * 0.04, w * 0.01) };
            sweep(&mut run, mx, |a, ba, b, bb| {
                if ba[0] <= bb[2] + mx && bb[0] <= ba[2] + mx && ba[1] <= bb[3] + my && bb[1] <= ba[3] + my {
                    let (ra, rb) = (find(p, a), find(p, b));
                    p[rb] = ra;
                }
            });
            i = j;
        }
    }
    // windows (wide layers short of the full width) from all pieces short of the full width, tall ones and the
    // window's own long edges included (the full map's top and bottom lines join its sides and corners into one outline)
    let framed = |b: &Option<[f32; 4]>| b.filter(|b| b[2] - b[0] < w * 0.98);
    join_runs(&mut p, boxes, draws, w, &framed);
    let mut outline: HashMap<usize, [f32; 4]> = HashMap::new();
    for k in 0..n {
        if let Some(b) = framed(&boxes[k]) {
            let r = find(&mut p, k);
            let e = outline.entry(r).or_insert(b);
            *e = [e[0].min(b[0]), e[1].min(b[1]), e[2].max(b[2]), e[3].max(b[3])];
        }
    }
    // (and tall: a long bar along the bottom with its end pieces is no window)
    // (or narrower than half the screen when pressed against its edge: the full map while it opens out of the radar,
    // whose markers were torn off it until it grew past half the screen)
    let wide = |b: &[f32; 4]| b[2] - b[0] > w * 0.5 || (b[2] - b[0] > w * 0.3 && (w - b[2] <= w * 0.04 || b[0] <= w * 0.04));
    let windows: Vec<[f32; 4]> = outline.values().filter(|b| wide(b) && b[3] - b[1] > w * win_h && (win_h >= 0.3 || (b[0] >= -1.0 && b[2] <= w + 1.0)) && (b[0] > w * 0.02 || b[2] < w * 0.98)).copied().collect();
    // elements from the usable pieces only
    p = (0..n).collect();
    join_runs(&mut p, boxes, draws, w, &usable);
    // different draws join only when they really overlap (a panel and its icons), not when they touch
    let mut parts: HashMap<usize, [f32; 4]> = HashMap::new();
    for k in 0..n {
        if let Some(b) = usable(&boxes[k]) {
            let r = find(&mut p, k);
            let e = parts.entry(r).or_insert(b);
            *e = [e[0].min(b[0]), e[1].min(b[1]), e[2].max(b[2]), e[3].max(b[3])];
        }
    }
    // a part wider than half the screen is a layer (a dimmer drawn in strips), not a panel: it joins nothing.
    // Elements inside a window (the full map's markers) stay with it.
    let inside = |a: &[f32; 4], b: &[f32; 4]| a[0] >= b[0] - 1.0 && a[2] <= b[2] + 1.0 && a[1] >= b[1] - 1.0 && a[3] <= b[3] + 1.0;
    // a window's own decoration: parts in a ring just around it that stick out across one of its corners (the full
    // map's corner pieces, a ring 96..536 x 26..448 around the map at 134..502 x 70..408) belong to no element; they
    // chained the weapon menu and the EXP bar into one group wider than half the screen, left stretched. A HUD frame
    // that only meets one side of the window (the quick select beside the map, N3) stays an element.
    let corner_of = |b: &[f32; 4]| {
        windows.iter().find(|v| {
            let m = w * 0.09;
            inside(b, &[v[0] - m, v[1] - m, v[2] + m, v[3] + m])
                && b[0] < v[2] && b[2] > v[0] && b[1] < v[3] && b[3] > v[1]
                && (b[0] < v[0] || b[2] > v[2]) && (b[1] < v[1] || b[3] > v[3])
        })
    };
    let corner = |b: &[f32; 4]| corner_of(b).is_some();
    // A window keeps the edge it is pressed against: the full map (134..502 on Kronos) grows out of the radar in the
    // bottom-right corner, which as a small element already goes to the right edge; narrowed around the centre once it
    // counted as a window, it jumped left mid-animation. Pressed right (right gap <= 0.04 w, left gap >= 0.15 w): the
    // right edge, mirrored the left one, otherwise the centre ("challenge complete", menus).
    let window_anchor = |v: &[f32; 4]| {
        if w - v[2] <= w * 0.04 && v[0] >= w * 0.15 {
            w
        } else if v[0] <= w * 0.04 && w - v[2] >= w * 0.15 {
            0.0
        } else {
            w * 0.5
        }
    };
    let in_window = |b: &[f32; 4]| windows.iter().any(|v| inside(b, v));
    let mut parts: Vec<(usize, [f32; 4])> = parts.into_iter().filter(|&(r, b)| b[2] - b[0] <= w * 0.5 && !(draws[r] == u32::MAX && corner(&b))).collect();
    let min_overlap = w * 0.015;
    // a marker (small) and a big frame (the full map while it opens, still short of a window) do not join: a star on
    // the map's left line made its group wider than half the screen and the map stayed stretched for a field. The
    // marker takes the frame's anchor below when its middle is inside it.
    let small = |b: &[f32; 4]| b[2] - b[0] <= w * 0.1 && b[3] - b[1] <= w * 0.1;
    let large = |b: &[f32; 4]| b[2] - b[0] > w * 0.3 && b[3] - b[1] > w * 0.3;
    sweep(&mut parts, 0.0, |a, ba, b, bb| {
        // the window's contents and outline stay apart from the elements around it
        if in_window(ba) != in_window(bb) || (small(ba) && large(bb)) || (small(bb) && large(ba)) {
            return;
        }
        let overlap = ba[2].min(bb[2]) - ba[0].max(bb[0]) > min_overlap && ba[3].min(bb[3]) - ba[1].max(bb[1]) > min_overlap;
        // or one lies inside the other (a small ornament on a frame drawn after the panel's text)
        if overlap || inside(ba, bb) || inside(bb, ba) {
            let (ra, rb) = (find(&mut p, a), find(&mut p, b));
            p[rb] = ra;
        }
    });
    let mut groups: HashMap<usize, [f32; 4]> = HashMap::new();
    for &(a, b) in &parts {
        let r = find(&mut p, a);
        let e = groups.entry(r).or_insert(b);
        *e = [e[0].min(b[0]), e[1].min(b[1]), e[2].max(b[2]), e[3].max(b[3])];
    }
    let anchors = (0..n)
        .map(|k| {
            // A window (the full map: outline, corners, markers, text) is a 4:3 panel: it narrows around the screen
            // centre as a whole, like a menu, instead of staying stretched (NaN). HUD elements outside it keep their edges.
            // (across the width, and by its centre across the height: the player's marker sits on the map's bottom line;
            // the quick select's icon beside the map's top-left corner, half in it, stays with the quick select)
            let centre_in = |b: &[f32; 4]| windows.iter().find(|v| inside(&[b[0], (b[1] + b[3]) * 0.5, b[2], (b[1] + b[3]) * 0.5], v));
            // a line of text that only reaches into the window (the weapon's name beside the split view's map: "V5"
            // went with the map) stays with its line: its group is wider than a marker and centred outside the window
            // split view: the reticle sits at the centre of its view and stays there when the map opens over it (it went
            // with the map's window, x 320 instead of 256)
            if win_h < 0.3 {
                if let Some(b) = boxes[k].filter(|b| b[2] - b[0] <= w * 0.1 && b[3] - b[1] <= w * 0.1) {
                    let (cx, cy) = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5);
                    if (cx - w * 0.5).abs() < w * 0.02 && ((cy - w * 0.203).abs() < w * 0.02 || (cy - w * 0.609).abs() < w * 0.02) {
                        return w * 0.5;
                    }
                }
            }
            let outside = groups.get(&find(&mut p, k)).is_some_and(|g| {
                let (gx, gy) = ((g[0] + g[2]) * 0.5, (g[1] + g[3]) * 0.5);
                g[2] - g[0] > w * 0.1 && !windows.iter().any(|v| gx > v[0] && gx < v[2] && gy > v[1] && gy < v[3])
            });
            // (not a piece as tall as the screen: the dimmer behind "challenge complete" is 32-px strips 416 high;
            // those inside the panel narrowed, those outside stayed, gaps of game between them)
            if let Some(v) = framed(&boxes[k])
                .filter(|b| b[3] - b[1] < w * 0.78 && !outside)
                .and_then(|b| centre_in(&b).or_else(|| if draws[k] == u32::MAX { corner_of(&b) } else { None }))
            {
                return window_anchor(v);
            }
            let Some(b) = usable(&boxes[k]) else { return f32::NAN };
            // a marker on the window's edge (the full map's stars and arrows on its left line stick out of it): a small
            // piece whose middle lies inside the window goes with it. Not one whose middle is on the edge itself (the
            // quick select's icon over the map's left side, N3)
            let (cx, cy) = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5);
            if b[2] - b[0] <= w * 0.1 && b[3] - b[1] <= w * 0.1 && !outside {
                if let Some(v) = windows.iter().find(|v| cx > v[0] + 0.5 && cx < v[2] - 0.5 && cy > v[1] && cy < v[3]) {
                    return window_anchor(v);
                }
            }
            // (a wide layer has no group)
            let Some(&g) = groups.get(&find(&mut p, k)) else { return f32::NAN };
            let thirds = |g: &[f32; 4]| {
                if g[2] - g[0] > w * 0.5 {
                    return f32::NAN;
                }
                let mid = ((g[0] + g[2]) * 0.5 - w * 0.5) / (w * 0.5);
                if mid < -1.0 / 3.0 { 0.0 } else if mid > 1.0 / 3.0 { w } else { w * 0.5 }
            };
            if small(&g) {
                let (gx, gy) = ((g[0] + g[2]) * 0.5, (g[1] + g[3]) * 0.5);
                if let Some(f) = groups.values().find(|f| large(f) && gx > f[0] && gx < f[2] && gy > f[1] && gy < f[3]) {
                    return thirds(f);
                }
                // an off-map pointer (a star with its arrow) clamped just outside the map's edge goes with the map too, when
                // no other HUD element is next to it (the quick select's icon by the map's corner sits by its own frame, N3)
                let (m, n) = (w * 0.03, w * 0.02);
                let near = |a: &[f32; 4], b: &[f32; 4]| a[0] < b[2] + n && a[2] > b[0] - n && a[1] < b[3] + n && a[3] > b[1] - n;
                let union = |a: &[f32; 4], b: &[f32; 4]| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                // (the star and its arrow are two such pieces: neighbours that stay a small cluster together count as one;
                // the quick select's icon and frame together are no longer small)
                let mut cl = g;
                for o in groups.values() {
                    if *o != g && small(o) && near(o, &g) && small(&union(o, &cl)) {
                        cl = union(o, &cl);
                    }
                }
                let cy = (cl[1] + cl[3]) * 0.5;
                let by = |f: &[f32; 4]| cl[0] < f[2] + m && cl[2] > f[0] - m && cy > f[1] && cy < f[3];
                // (a neighbour whose middle is inside a window goes with it anyway: the arrow beside the map's star)
                let lonely = !groups.values().any(|o| {
                    let (ox, oy) = ((o[0] + o[2]) * 0.5, (o[1] + o[3]) * 0.5);
                    !large(o) && near(o, &cl) && !(o[0] >= cl[0] && o[2] <= cl[2] && o[1] >= cl[1] && o[3] <= cl[3])
                        && !(small(o) && windows.iter().any(|v| ox > v[0] + 0.5 && ox < v[2] - 0.5 && oy > v[1] && oy < v[3]))
                });
                if lonely {
                    if let Some(v) = windows.iter().find(|v| by(v)) {
                        return window_anchor(v);
                    } else if let Some(f) = groups.values().find(|f| large(f) && by(f)) {
                        return thirds(f);
                    }
                }
            }
            thirds(&g)
        })
        .collect::<Vec<f32>>();
    (subtitle_lines(boxes, anchors, w), windows)
}

/// A subtitle line (cut scenes, the hosts) is one 4:3 element: a plate wider than half the screen low in it, centred,
/// with its end caps and text drawn next to it in the prim order. Left to the rules above the plate stayed stretched
/// (wider than half the screen), the caps went to the edges and long lines of text stayed stretched too, short ones
/// narrowed. All of them narrow around the centre together. DL_HUD_SUBS=0: as before.
fn subtitle_lines(boxes: &[Option<[f32; 4]>], mut anchors: Vec<f32>, w: f32) -> Vec<f32> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("DL_HUD_SUBS").is_none_or(|v| v != "0")) {
        return anchors;
    }
    for (a, on) in anchors.iter_mut().zip(subtitle_pieces(boxes, w)) {
        if on {
            *a = w * 0.5;
        }
    }
    anchors
}

/// The pieces of subtitle lines (`subtitle_lines`): the plates and what is drawn on them next to them.
fn subtitle_pieces(boxes: &[Option<[f32; 4]>], w: f32) -> Vec<bool> {
    let n = boxes.len();
    let mut out = vec![false; n];
    for k in 0..n {
        // (a plate 40..471 x about 344..372 for one line; the top bar's EXP frame and the bosses' bars are high up)
        let Some(p) = boxes[k].filter(|b| {
            b[2] - b[0] > w * 0.5 && b[2] - b[0] < w * 0.98 && b[3] - b[1] <= w * 0.12
                && (b[1] + b[3]) * 0.5 > w * 0.5 && ((b[0] + b[2]) * 0.5 - w * 0.5).abs() < w * 0.03
        }) else {
            continue;
        };
        let m = w * 0.02;
        let near = |b: &[f32; 4]| b[0] >= p[0] - m && b[2] <= p[2] + m && b[1] >= p[1] - m && b[3] <= p[3] + m;
        out[k] = true;
        // the pieces drawn right before and after it, as long as they lie on it (other targets in between are skipped)
        for j in (0..k).rev() {
            match boxes[j] {
                Some(b) if near(&b) => out[j] = true,
                Some(_) => break,
                None => {}
            }
        }
        for j in k + 1..n {
            match boxes[j] {
                Some(b) if near(&b) => out[j] = true,
                Some(_) => break,
                None => {}
            }
        }
    }
    out
}

/// F7 menu "Hide HUD" (dlshot dbg_menu.rs).
pub static HIDE_HUD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Prims to skip for HIDE_HUD (empty: none): on fields with a 3D pass while the game says no menu is open (ui 0 or 1:
/// the game runs in mode 1 after its intro, F7-MENU-5; the pause root is mode 1 too but has no 3D pass; a
/// menu's closing animation keeps DL_MENU_AFTER fields more, unknown = drawn), the 2D layer after the world on the
/// display target (and, split screen, the upper half's HUD). Kept: full-width pieces (fades, bars, frame copies) and
/// subtitle lines. Fields without a 3D pass (pause menu, map, front end) and movies are never touched.
fn hidden_hud(cap: &Capture, t: Target) -> Vec<bool> {
    static AFTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !HIDE_HUD.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    if !matches!(cap.ui, Some(0) | Some(1)) {
        let after = std::env::var("DL_MENU_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        AFTER.store(after, std::sync::atomic::Ordering::Relaxed);
        return Vec::new();
    }
    if AFTER.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| n.checked_sub(1)).is_ok() {
        return Vec::new();
    }
    let Some(start) = cap.hud_start else { return Vec::new() };
    let w = t.w as f32;
    let bx = |i: usize| -> Option<[f32; 4]> {
        let (ty, vs, si) = &cap.prims[i];
        let st = &cap.states[*si as usize];
        let c = ((st[0] >> 9) & 1) as usize;
        if *ty < 3 || (reg(st, 0x4c + c) & 0x1ff) as u32 != t.fbp {
            return None;
        }
        let xyo = reg(st, 0x18 + c);
        let (ofx, ofy) = ((xyo & 0xffff) as f32, ((xyo >> 32) & 0xffff) as f32);
        let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for v in &vs[..if *ty == 6 { 2 } else { 3 }] {
            let (x, y) = ((v.x as f32 - ofx) / 16.0, (v.y as f32 - ofy) / 16.0);
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
        Some(b)
    };
    let mut hide = vec![false; cap.prims.len()];
    let ranges = [Some((start, cap.prims.len())), split_hud_range(cap, t, start, false)];
    for (lo, hi) in ranges.into_iter().flatten() {
        let boxes: Vec<Option<[f32; 4]>> = (lo..hi).map(bx).collect();
        for (k, (b, sub)) in boxes.iter().zip(subtitle_pieces(&boxes, w)).enumerate() {
            hide[lo + k] = !sub && b.is_some_and(|b| b[2] - b[0] < w * 0.98);
        }
    }
    hide
}

#[cfg(test)]
mod hud_edges_tests {
    use super::{hud_anchors, menu_hold, menu_models, menu_panel, split_between_worlds};

    #[test]
    fn split_screen_upper_hud_lies_between_the_worlds() {
        let h = 448.0;
        // world P1 (scissor 0..223, with a shadow pass elsewhere), HUD P1, world P2 (224..447), HUD P2 after hud_start
        let segs = [(10, 500, Some((0.0, 223.0))), (500, 520, None), (530, 900, Some((0.0, 223.0))), (1200, 2000, Some((224.0, 447.0))), (2010, 2100, Some((224.0, 447.0)))];
        assert_eq!(split_between_worlds(&segs, h, 0), Some((900, 1200)));
        // single player: the world's scissor is the whole screen (a radar drawn low on the screen after it changes nothing)
        let segs = [(10, 500, Some((0.0, 447.0))), (700, 720, Some((354.0, 447.0)))];
        assert_eq!(split_between_worlds(&segs, h, 0), None);
        // only the upper half drawn so far, or the lower world right after the upper one: no HUD between them
        assert_eq!(split_between_worlds(&[(10, 500, Some((0.0, 223.0)))], h, 0), None);
        assert_eq!(split_between_worlds(&[(10, 500, Some((0.0, 223.0))), (500, 900, Some((224.0, 447.0)))], h, 0), None);
        // a field cut short: upper world, upper HUD, then only the lower world's first pass (drawn elsewhere)
        assert_eq!(split_between_worlds(&[(10, 400, Some((0.0, 207.0))), (420, 500, Some((0.0, 207.0))), (900, 950, None)], h, 0), Some((500, 900)));
        assert_eq!(split_between_worlds(&[(10, 400, Some((0.0, 207.0))), (900, 950, None), (960, 990, None)], h, 0), Some((400, 900)));
        // no upper HUD gap, or no upper world: nothing
        assert_eq!(split_between_worlds(&[(10, 400, Some((0.0, 207.0))), (400, 450, None)], h, 0), None);
        assert_eq!(split_between_worlds(&[(10, 400, None), (420, 500, None)], h, 0), None);
        // a single-player world (full scissor) followed by an offscreen pass stays alone
        assert_eq!(split_between_worlds(&[(10, 400, Some((0.0, 415.0))), (900, 950, None)], h, 0), None);
        // the halves' HUDs grouped apart come out alike: P1's bars at the top, P2's the same 224 lower
        let x = u32::MAX;
        let p1 = [Some([8.0, 13.0, 128.0, 41.0]), Some([200.0, 13.0, 312.0, 25.0]), Some([400.0, 13.0, 500.0, 41.0])];
        let p2: Vec<Option<[f32; 4]>> = p1.iter().map(|b| b.map(|b| [b[0], b[1] + 224.0, b[2], b[3] + 224.0])).collect();
        assert_eq!(hud_anchors(&p1, &[x, 3, x], 512.0), hud_anchors(&p2, &[x, 3, x], 512.0));
        assert_eq!(hud_anchors(&p1, &[x, 3, x], 512.0), vec![0.0, 256.0, 512.0]);
    }

    /// Real segment lists (qword offset, PATH, VU1 program) of co-op 33 fields, ui6b_coop33/window-capture-*/gs_field_segs.txt,
    /// as (PATH1 segment, scissor): programs 5 and 6 draw elsewhere, the others on their half (qword offsets stand for prims).
    fn real_segs(list: &str, lower_from: usize) -> Vec<(usize, usize, Option<(f32, f32)>)> {
        let s: Vec<[usize; 3]> = list.split(',').map(|e| {
            let v: Vec<usize> = e.split_whitespace().map(|x| x.parse().unwrap()).collect();
            [v[0], v[1], v[2]]
        }).collect();
        (0..s.len()).filter(|&i| s[i][1] == 1).map(|i| {
            let end = s.get(i + 1).map_or(s[i][0] + 1, |n| n[0]);
            let y = match s[i][2] { 5 | 6 => None, _ if s[i][0] >= lower_from => Some((208.0, 415.0)), _ => Some((0.0, 207.0)) };
            (s[i][0], end, y)
        }).collect()
    }

    #[test]
    fn split_screen_field_cut_after_the_upper_world() {
        let h = 416.0;
        // 4497: P1's world, HUD P1 (198605, PATH2 program 10), P2's world from 200826: HUD P1 between them
        const F4497: &str = "
            0 2 10, 20405 1 5, 40889 1 6, 42818 2 6, 42820 2 15, 57394 1 15, 60898 2 15, 60900 1 15,
            61302 2 15, 61304 1 15, 78362 2 15, 78364 1 15, 80233 2 15, 80235 1 15, 98518 2 15, 98520 1 15,
            101064 2 15, 101066 1 15, 124457 2 15, 124459 1 15, 125884 2 15, 125886 1 15, 173336 2 15, 173338 1 15,
            175528 2 15, 175530 1 15, 194805 2 15, 194807 1 15, 195374 2 15, 195376 1 15, 198598 2 15, 198605 2 10,
            200816 2 15, 200826 1 15";
        assert_eq!(split_between_worlds(&real_segs(F4497, 200826), h, 0), Some((198598, 200826)));
        // 4499: P1's world went with the previous field, this one begins with HUD P1 (7, program 10) and P2's world
        // follows from 2228: HUD P1 = everything before it (it stayed stretched, P2's was right)
        const F4499: &str = "
            0 2 15, 7 2 10, 2218 2 15, 2228 1 15, 85846 2 15, 86255 2 3, 86264 1 3, 128190 2 3,
            128192 1 3, 142966 2 3, 142969 2 15, 147603 1 15, 147676 2 15, 147678 1 15, 147751 2 15, 147753 1 15,
            147826 2 15, 147828 1 15, 150081 2 15, 150083 1 15, 152336 2 15, 152338 1 15, 154591 2 15, 154593 1 15,
            156846 2 15, 156848 1 15, 159101 2 15, 159103 1 15, 161356 2 15, 161358 1 15, 165291 2 15, 165293 1 15,
            169226 2 15, 169228 1 15, 173161 2 15, 173163 1 15, 177096 2 15, 177098 1 15, 181031 2 15, 181033 1 15,
            184966 2 15, 184968 1 15, 187221 2 15, 187223 1 15, 189476 2 15, 189478 1 15, 191731 2 15, 191733 1 15,
            193986 2 15, 193988 1 15, 196241 2 15, 196243 1 15, 200176 2 15, 200178 1 15, 204111 2 15, 204113 1 15,
            208134 2 15, 208136 1 15, 212157 2 15, 212161 1 15, 215466 2 15, 215470 1 15, 221039 2 15, 221043 1 15,
            222946 2 15, 222948 1 15, 226269 2 15, 226271 1 15, 229592 2 15, 229596 1 15, 235488 2 15, 235490 1 15,
            237051 2 15, 237055 1 15, 237074 2 15, 237078 1 15, 237097 2 15, 237101 1 15, 237120 2 15, 237124 1 15,
            237143 2 15, 240760 1 15, 268597 2 15, 268746 1 15, 299985 2 15, 299989 1 15, 301882 2 15, 301884 1 15,
            304920 2 15, 304922 1 15, 308832 2 15, 308834 1 15, 311408 2 15, 311412 1 15, 314704 2 15, 314706 2 15,
            316402 2 10, 316427 2 15, 316430 1 15, 317510 2 15, 317519 2 10, 317536 1 10, 317622 2 10, 317627 1 10,
            317670 2 10, 317672 1 10, 317715 2 10, 317717 1 10, 317730 2 10, 317737 1 10, 317815 2 10, 317817 1 10,
            317843 2 10, 317845 1 10, 317923 2 10, 317925 1 10, 317951 2 10, 317953 1 10, 319293 2 10, 319298 1 10,
            319399 2 10, 319471 1 10, 320104 2 10";
        assert_eq!(split_between_worlds(&real_segs(F4499, 0), h, 0), Some((0, 2228)));
        // the same from a later first prim; nothing before the lower world: no upper HUD
        assert_eq!(split_between_worlds(&real_segs(F4499, 0), h, 100), Some((100, 2228)));
        assert_eq!(split_between_worlds(&[(0, 500, Some((208.0, 415.0)))], h, 0), None);
    }

    #[test]
    fn menu_models_move_with_their_panel() {
        let (w, k) = (512.0, 0.75);
        // panel, model in its left half, panel, model last (EQUIPMENT: Ratchet left, the bot right, both drawn last)
        let left = [(1, [60.0, 80.0, 140.0, 300.0]), (2, [70.0, 90.0, 130.0, 290.0])];
        let right = [(5, [330.0, 60.0, 450.0, 320.0])];
        let models: Vec<(usize, [f32; 4])> = left.iter().chain(&right).copied().collect();
        let s = menu_models(&models, w, k);
        let shift = |i: usize| s.iter().find(|e| e.0 == i).map(|e| e.1);
        // one model = one shift: its centre goes where the narrowed panel puts that x, its width is kept
        assert_eq!(shift(1), shift(2));
        let c = 100.0;
        assert!((shift(1).unwrap() - ((256.0 + (c - 256.0) * k) - c)).abs() < 1e-3);
        let c = 390.0;
        assert!((shift(5).unwrap() - ((256.0 + (c - 256.0) * k) - c)).abs() < 1e-3);
        // the world (one piece wider than half the screen) stays
        let s = menu_models(&[(0, [0.0, 0.0, 512.0, 416.0]), (3, [200.0, 100.0, 300.0, 200.0])], w, k);
        assert!(s.is_empty());
        // panels: short of the full width and height
        assert!(menu_panel(&[20.0, 20.0, 490.0, 400.0], w));
        assert!(!menu_panel(&[0.0, 0.0, 512.0, 100.0], w));
        assert!(!menu_panel(&[0.0, 0.0, 32.0, 416.0], w));
    }

    #[test]
    fn opening_map_with_a_marker_on_its_edge_is_not_left_stretched() {
        // the map at 248..495 x 178..408 (short of a window), a star on its left line sticking out to 242
        let x = u32::MAX;
        let boxes = [Some([248.0, 178.0, 495.0, 180.0]), Some([248.0, 406.0, 495.0, 408.0]), Some([248.0, 178.0, 252.0, 408.0]), Some([493.0, 178.0, 495.0, 408.0]), Some([242.0, 250.0, 262.0, 266.0]), Some([226.0, 300.0, 240.0, 312.0]), Some([216.0, 302.0, 225.0, 310.0])];
        let a = hud_anchors(&boxes, &[x, x, x, x, 3, 4, 5], 512.0);
        // (and an off-map pointer just outside its left line: a star and its arrow)
        assert!(a.iter().all(|&v| v == 512.0), "{a:?}");
    }

    #[test]
    fn markers_on_the_map_edge_go_with_it() {
        // the full map 225..501 x 150..408 (four untextured lines), a star on its left line sticking out of it, the
        // quick select's icon whose middle is the line itself (N3), a HUD panel on the left
        let x = u32::MAX;
        let boxes = [Some([225.0, 150.0, 501.0, 152.0]), Some([225.0, 406.0, 501.0, 408.0]), Some([225.0, 150.0, 227.0, 408.0]), Some([499.0, 150.0, 501.0, 408.0]), Some([220.0, 250.0, 236.0, 266.0]), Some([219.0, 300.0, 231.0, 310.0]), Some([8.0, 13.0, 128.0, 71.0])];
        let a = hud_anchors(&boxes, &[x, x, x, x, 3, 4, 5], 512.0);
        assert!(a[..4].iter().all(|&v| v == 512.0));
        assert_eq!(a[4], 512.0);
        assert_ne!(a[5], 512.0);
        assert_eq!(a[6], 0.0);
    }

    #[test]
    fn full_map_keeps_its_right_edge_while_it_opens() {
        // the map's outline (four untextured lines, one draw) grows from the radar's size to 134..502 x 70..408,
        // pressed against the right edge: the narrowed right edge must not jump when the outline becomes a window
        let (w, k) = (512.0f32, 0.75f32);
        let mut edges = Vec::new();
        for step in 0..=10 {
            let t = step as f32 / 10.0;
            let (x0, y0, x1, y1) = (420.0 - 286.0 * t, 330.0 - 260.0 * t, 502.0, 408.0);
            let boxes = [Some([x0, y0, x1, y0 + 2.0]), Some([x0, y1 - 2.0, x1, y1]), Some([x0, y0, x0 + 2.0, y1]), Some([x1 - 2.0, y0, x1, y1])];
            let a = hud_anchors(&boxes, &[u32::MAX; 4], w);
            assert!(a.iter().all(|&x| x == a[0]), "step {step}: {a:?}");
            edges.push(a[0] + (x1 - a[0]) * k);
        }
        assert!(edges.iter().all(|&e| (e - edges[0]).abs() < 0.5), "{edges:?}");
        // a centred window ("challenge complete") still narrows around the centre
        let boxes = [Some([100.0, 100.0, 412.0, 102.0]), Some([100.0, 300.0, 412.0, 302.0]), Some([100.0, 100.0, 102.0, 302.0]), Some([410.0, 100.0, 412.0, 302.0])];
        assert!(hud_anchors(&boxes, &[u32::MAX; 4], w).iter().all(|&a| a == 256.0));
    }

    #[test]
    fn menu_hold_survives_a_missing_field_but_is_bounded() {
        let hold = std::sync::atomic::AtomicU32::new(0);
        // a full-screen outline (or none yet) ...
        assert!(menu_hold(&hold, 2, true));
        // ... keeps the menu layout through fields that miss it ...
        assert!(menu_hold(&hold, 2, false));
        assert!(menu_hold(&hold, 2, false));
        // ... but only for the bounded number of fields, then the game layout is back
        assert!(!menu_hold(&hold, 2, false));
        // and it re-arms at once
        assert!(menu_hold(&hold, 2, true));
    }

    #[test]
    fn elements_keep_together_and_go_to_their_edges() {
        let b = |x0: f32, x1: f32| Some([x0, 10.0, x1, 30.0]);
        // a line of text across the middle (one draw), a left icon, a right panel with an icon over it, a dimmer
        let boxes = [b(200.0, 230.0), b(240.0, 270.0), b(280.0, 310.0), b(20.0, 50.0), b(52.0, 80.0), b(430.0, 500.0), b(440.0, 470.0), b(0.0, 512.0)];
        let draws = [1, 1, 1, 2, 3, 4, 5, 6];
        let a = hud_anchors(&boxes, &draws, 512.0);
        assert_eq!(&a[..3], &[256.0; 3]);
        // touching draws stay separate elements, both on the left third
        assert_eq!(&a[3..5], &[0.0, 0.0]);
        assert_eq!(&a[5..7], &[512.0, 512.0]);
        assert!(a[7].is_nan());
        // a text line straddling the left third boundary moves as one element
        let boxes = [b(150.0, 170.0), b(175.0, 195.0)];
        let a = hud_anchors(&boxes, &[7, 7], 512.0);
        assert_eq!(a[0], a[1]);
    }

    #[test]
    fn weapon_menu_dimmer_strips() {
        // the weapon menu dims the screen in 32x416 strips inside the same untextured draw as the frames
        let x = u32::MAX;
        let mut boxes: Vec<Option<[f32; 4]>> = vec![Some([146.0, 12.0, 356.0, 51.0]), Some([8.0, 13.0, 128.0, 71.0])];
        boxes.extend((0..16).map(|i| Some([i as f32 * 32.0, 0.0, i as f32 * 32.0 + 32.0, 416.0])));
        let a = hud_anchors(&boxes, &vec![x; boxes.len()], 512.0);
        assert_eq!(a[0], 256.0);
        assert_eq!(a[1], 0.0);
        assert!(a[2..].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn map_markers_stay_on_the_map() {
        // the full map: a frame 96..496 in one untextured draw, a marker inside it (left third), a panel outside it
        let x = u32::MAX;
        let boxes = [Some([96.0, 26.0, 300.0, 30.0]), Some([300.0, 26.0, 496.0, 30.0]), Some([96.0, 30.0, 100.0, 400.0]), Some([150.0, 330.0, 162.0, 342.0]), Some([8.0, 13.0, 128.0, 71.0])];
        let a = hud_anchors(&boxes, &[x, x, x, 3, 4], 512.0);
        // the map is one 4:3 panel: frame and marker together, toward the right edge it is pressed against (UI-2 p.7)
        assert!(a[..4].iter().all(|&v| v == 512.0));
        assert_eq!(a[4], 0.0);
    }

    #[test]
    fn map_corners_go_with_the_map_hud_beside_it_keeps_its_edge() {
        // the map's frame 96..496 x 26..400, a corner piece sticking out across its top-left corner, and a quick
        // select frame (untextured, left third) that only meets the map's left side (N3)
        let x = u32::MAX;
        // (the frame, a marker, then the corner and the quick select in another untextured draw)
        // and an icon of the quick select half over the map's left side, a marker sticking out below the map
        let boxes = [Some([96.0, 26.0, 300.0, 30.0]), Some([300.0, 26.0, 496.0, 30.0]), Some([96.0, 30.0, 100.0, 400.0]), Some([150.0, 330.0, 162.0, 342.0]), Some([60.0, 0.0, 130.0, 60.0]), Some([60.0, 100.0, 98.0, 150.0]), Some([90.0, 80.0, 102.0, 90.0]), Some([200.0, 392.0, 212.0, 406.0])];
        let a = hud_anchors(&boxes, &[x, x, x, 3, x, x, 5, 6], 512.0);
        assert!(a[..5].iter().all(|&v| v == 512.0));
        assert_eq!(a[5], 0.0);
        assert_eq!(a[6], 0.0);
        assert_eq!(a[7], 512.0);
    }

    #[test]
    fn station_top_bar() {
        // field 2450 of the station: a dimmer in 32-pixel strips, the centre EXP frame (146..356, crossing the right
        // third) and the right bolts frame 4 px away in the same untextured draw, a small ornament drawn later
        let x = u32::MAX;
        let mut boxes: Vec<Option<[f32; 4]>> = (0..16).map(|i| Some([i as f32 * 32.0, 0.0, i as f32 * 32.0 + 32.0, 416.0])).collect();
        let mut draws = vec![9; 16];
        for b in [[146.0, 23.0, 160.0, 39.0], [160.0, 23.0, 342.0, 27.0], [342.0, 23.0, 356.0, 39.0], [360.0, 18.0, 456.0, 22.0], [456.0, 12.0, 502.0, 17.0]] {
            boxes.push(Some(b));
            draws.push(x);
        }
        // text "10/10", then the ornament (its own untextured draw, inside the EXP frame, middle in the left third)
        boxes.extend([Some([292.0, 32.0, 342.0, 45.0]), Some([162.0, 24.0, 174.0, 30.0])]);
        draws.extend([5, x]);
        let a = hud_anchors(&boxes, &draws, 512.0);
        assert!(a[..16].iter().all(|v| v.is_nan()));
        assert_eq!(&a[16..19], &[256.0; 3]);
        assert_eq!(&a[19..21], &[512.0; 2]);
        assert_eq!(a[21], 256.0);
        assert_eq!(a[22], 256.0);
    }

    #[test]
    fn challenge_complete_dimmer_strips_stay_whole() {
        // "challenge complete": a 4:3 panel (a window 120..400 x 20..340 in one untextured draw) over a dimmer of
        // 32x416 strips; the strips whose x fell inside the panel narrowed with it, the others stayed: gaps of game
        let x = u32::MAX;
        let mut boxes = vec![Some([120.0, 20.0, 400.0, 24.0]), Some([120.0, 336.0, 400.0, 340.0]), Some([120.0, 24.0, 124.0, 336.0]), Some([396.0, 24.0, 400.0, 336.0])];
        let mut draws = vec![x; 4];
        boxes.extend((0..16).map(|i| Some([i as f32 * 32.0, 0.0, i as f32 * 32.0 + 32.0, 416.0])));
        draws.extend([9; 16]);
        let a = hud_anchors(&boxes, &draws, 512.0);
        assert!(a[..4].iter().all(|&v| v == 256.0));
        assert!(a[4..].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn subtitle_line_is_one_element() {
        // a cut scene subtitle: the plate 40..471, its end caps 37..40 and 471..474, a long line of text (one draw,
        // wider than half the screen) and a short second line; the top bar's EXP frame stays as it was
        let x = u32::MAX;
        let mut boxes = vec![Some([146.0, 23.0, 160.0, 39.0]), Some([160.0, 23.0, 342.0, 27.0]), Some([342.0, 23.0, 356.0, 39.0])];
        let mut draws = vec![x; 3];
        boxes.extend([Some([40.0, 336.0, 471.0, 382.0]), Some([37.0, 340.0, 40.0, 378.0]), Some([471.0, 340.0, 474.0, 378.0])]);
        draws.extend([x, 4, 4]);
        boxes.extend((0..30).map(|i| Some([50.0 + i as f32 * 14.0, 344.0, 62.0 + i as f32 * 14.0, 356.0])));
        draws.extend([5; 30]);
        boxes.extend((0..8).map(|i| Some([200.0 + i as f32 * 14.0, 362.0, 212.0 + i as f32 * 14.0, 374.0])));
        draws.extend([5; 8]);
        // then the radar in the bottom-right corner (drawn after the subtitle, partly in its rows)
        boxes.push(Some([400.0, 354.0, 500.0, 448.0]));
        draws.push(6);
        let a = hud_anchors(&boxes, &draws, 512.0);
        assert_eq!(&a[..3], &[256.0; 3]);
        assert!(a[3..44].iter().all(|&v| v == 256.0));
        assert!(a[44].is_nan() || a[44] == 512.0);
        // a wide bar high up (a boss's health) is no subtitle
        let a = hud_anchors(&[Some([60.0, 40.0, 452.0, 52.0])], &[x], 512.0);
        assert!(a[0].is_nan());
    }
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
    /// DL_DRAW_STATS: draw calls and the pipeline / texture / scissor / blend constant / tie group 3 changes recorded
    pub calls: u32,
    pub set_pipe: u32,
    pub set_tex: u32,
    pub set_sc: u32,
    pub set_fix: u32,
    pub set_g3: u32,
    /// DL_DRAW_STATS: the draws left if neighbours merged (`merge_potential`): same texture / any texture
    pub merge_same: u32,
    pub merge_any: u32,
    /// DL_DRAW_STATS: draws actually merged away by DL_DRAW_MERGE this field
    pub merged: u32,
    /// DL_DRAW_MERGE (DRAW-2): texture array binds; textures of the field left without an array slot and their draws (old
    /// path); slots taken from textures unused the longest
    pub set_arr: u32,
    pub slot_miss: u32,
    pub slot_miss_draws: u32,
    pub slot_evict: u32,
    /// DL_DRAW_STATS (DRAW-2): what ended each `hw field` pass: field end, upload, other target, hero / relight, worker
    /// split, the next draw reads its target (an "under" run / another frame read), DATE, shader blend
    pub cuts: [u32; 9],
    /// DL_PASS_MERGE: passes ended without resolving the whole MSAA target; rectangles resolved for a frame read
    pub lazy_passes: u32,
    pub part_resolves: u32,
    /// DL_DRAW_STATS (DRAW-6): the encode split by part of the field
    pub seg: SegStats,
    /// DL_DRAW_MERGE: texture views in the array bind group (each one tracked by wgpu-core every time the group is set)
    pub arr_bound: u32,
}

/// DL_DRAW_STATS (DRAW-6): parts of a field's GPU encode on the render thread: scene passes (ties' draws included), uploads
/// into the target, ROV shadow runs, what a scene pass needs first (snapshot copy / rectangle resolve, DATE set-up, depth
/// copy), the hero skin, relight, the end (timestamps, last submit).
pub const SEG_NAMES: [&str; SEGS] = ["scene", "upload", "rov", "prep", "hero", "relight", "end"];
pub const SEGS: usize = 7;
const SEG_SCENE: usize = 0;
const SEG_UPLOAD: usize = 1;
const SEG_ROV: usize = 2;
const SEG_PREP: usize = 3;
const SEG_HERO: usize = 4;
const SEG_RELIGHT: usize = 5;
const SEG_END: usize = 6;
const HAL_N: usize = 7;

#[derive(Default, Debug, Clone)]
pub struct SegStats {
    /// recording per part, ms (finish and submit taken out)
    pub rec: [f32; SEGS],
    /// DL_DRAW_STATS=split only (each part finished and submitted on its own, no encode worker): finish + submit per part
    pub fin: [f32; SEGS],
    /// wgpu-hal DX12 counts of the field (wgpu::hal::dx12::port_counters: passes, pipelines, bind groups, draws, barrier
    /// calls, barriers, copies; 0 on other backends), and per part with =split
    pub hal: [u64; HAL_N],
    pub hal_by: [[u64; HAL_N]; SEGS],
    /// draw calls of native ties (in "scene")
    pub tie_calls: u32,
    pub split: bool,
    /// wgpu-core's encoding of render passes at finish (wgpu::wgc::port_timing), by pass label: (label, ms, passes,
    /// commands); covers every encoder finished since the last field (worker threads, present / OSD too)
    pub core_passes: Vec<(String, f32, u32, u64)>,
}

fn hal_counts() -> [u64; HAL_N] {
    #[cfg(windows)]
    {
        wgpu::hal::dx12::port_counters::read()
    }
    #[cfg(not(windows))]
    {
        [0; HAL_N]
    }
}

struct SegProf {
    on: bool,
    split: bool,
    cur: usize,
    t: std::time::Instant,
    fin_mark: f32,
    hal_mark: [u64; HAL_N],
    hal0: [u64; HAL_N],
    s: SegStats,
}

impl SegProf {
    fn new(on: bool, split: bool) -> SegProf {
        #[cfg(windows)]
        if on {
            wgpu::hal::dx12::port_counters::enable();
        }
        if on {
            wgpu::wgc::port_timing::enable();
        }
        let h = if on { hal_counts() } else { [0; HAL_N] };
        SegProf { on, split, cur: SEG_PREP, t: std::time::Instant::now(), fin_mark: 0.0, hal_mark: h, hal0: h, s: SegStats::default() }
    }

    /// The time since the last switch goes to the current part; `fin_sub`: finish + submit time of the field so far.
    fn close(&mut self, fin_sub: f32) {
        let now = std::time::Instant::now();
        let dfin = fin_sub - self.fin_mark;
        self.s.rec[self.cur] += ((now - self.t).as_secs_f32() * 1e3 - dfin).max(0.0);
        if self.split {
            self.s.fin[self.cur] += dfin;
            let h = hal_counts();
            for k in 0..HAL_N {
                self.s.hal_by[self.cur][k] += h[k] - self.hal_mark[k];
            }
            self.hal_mark = h;
        }
        (self.t, self.fin_mark) = (now, fin_sub);
    }

    fn switch(&mut self, next: usize, fin_sub: f32) {
        if self.on && next != self.cur {
            self.close(fin_sub);
            self.cur = next;
        }
    }

    fn done(mut self, fin_sub: f32) -> SegStats {
        if self.on {
            self.close(fin_sub);
            let h = hal_counts();
            self.s.hal = core::array::from_fn(|k| h[k] - self.hal0[k]);
            self.s.split = self.split;
            self.s.core_passes = wgpu::wgc::port_timing::take().into_iter().map(|(l, ns, n, c)| (l, ns as f32 / 1e6, n, c)).collect();
            self.s.core_passes.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        self.s
    }
}

type EncoderResult = std::sync::mpsc::Receiver<wgpu::CommandBuffer>;
type EncoderJob = (wgpu::CommandEncoder, std::sync::mpsc::Sender<wgpu::CommandBuffer>);

/// DL_DRAW_ENCODE_PARTS=n (DRAW-4; default 2, at most 8): a large field is recorded in n parts; the first n - 1 are finished
/// (wgpu encodes a pass's commands at finish) on n - 1 `gs-gpu-encode` threads while the render thread records the next
/// part, and all are submitted in order. 2 = one worker, as before.
fn encode_parts() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DL_DRAW_ENCODE_PARTS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(2, 8))
}

fn encoder_worker() -> Option<&'static std::sync::mpsc::SyncSender<EncoderJob>> {
    static WORKER: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<EncoderJob>>> =
        std::sync::OnceLock::new();
    WORKER.get_or_init(|| {
        // DL_DRAW_MERGE turns it on too (and cuts the middle pass for it), unless DL_HW_ENCODER_WORKER=0
        let env = std::env::var_os("DL_HW_ENCODER_WORKER");
        if !(env.as_ref().is_some_and(|v| v == "1") || (draw_merge::requested() && !env.is_some_and(|v| v == "0"))) {
            return None;
        }
        let workers = encode_parts() - 1;
        let (tx, rx) = std::sync::mpsc::sync_channel::<EncoderJob>(workers);
        let rx = Arc::new(std::sync::Mutex::new(rx));
        for k in 0..workers {
            let rx = rx.clone();
            std::thread::Builder::new().name(format!("gs-gpu-encode{}", if k == 0 { String::new() } else { k.to_string() })).spawn(move || loop {
                // the lock is held only while taking a job: the workers finish their parts at the same time
                let job = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                let Ok((encoder, done)) = job else { break };
                let _ = done.send(encoder.finish());
            }).ok()?;
        }
        Some(tx)
    }).as_ref()
}

/// A GPU render target: colour (GS units), depth, a snapshot for draws sampling their own target, bind groups of both.
type SharedSurface = Arc<std::sync::Mutex<Option<(wgpu::Surface<'static>, Option<(wgpu::SurfaceConfiguration, wgpu::RenderPipeline)>)>>>;

fn lock_surface(s: &SharedSurface) -> std::sync::MutexGuard<'_, Option<(wgpu::Surface<'static>, Option<(wgpu::SurfaceConfiguration, wgpu::RenderPipeline)>)>> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the window shows: drawn again by the presenter thread between fields.
#[derive(Clone)]
struct Shown {
    pipe: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    w: u32,
    h: u32,
    viewport: Option<[f32; 4]>,
    /// the OSD picture and the plain window pipeline it is drawn with
    osd: Option<(wgpu::BindGroup, u32, u32, wgpu::RenderPipeline)>,
    /// DL_REPROJECT: drawn for the camera extrapolated to the moment of the repeat
    rp: Option<RpShown>,
}

#[derive(Clone)]
struct RpShown {
    ubuf: wgpu::Buffer,
    inv: [[f64; 4]; 4],
    vp: [[f32; 4]; 4],
    /// camera change per field (zero after a cut or a gap)
    vel: [[f32; 4]; 4],
    at: std::time::Instant,
    size: [f32; 4],
    mask: [u32; 8],
    hz: f32,
}

fn mat_inv(m: &[[f32; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    mat_inv64(&m.map(|r| r.map(|v| v as f64)))
}

pub(crate) fn mat_mul64(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

pub(crate) fn mat_inv64(m: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut a: [[f64; 8]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| if c < 4 { m[r][c] } else if c - 4 == r { 1.0 } else { 0.0 }));
    for col in 0..4 {
        let piv = (col..4).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        let d = a[col][col];
        for c in 0..8 {
            a[col][c] /= d;
        }
        for r in 0..4 {
            if r != col {
                let f = a[r][col];
                for c in 0..8 {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    Some(std::array::from_fn(|r| std::array::from_fn(|c| a[r][c + 4])))
}

/// The uniform of fs_reproject: rows of inv . vp (row vectors) and the target size / scale.
fn rp_uniform(inv: &[[f64; 4]; 4], vp: &[[f32; 4]; 4], size: [f32; 4], mask: [u32; 8]) -> [f32; 28] {
    let mut u = [0f32; 28];
    for r in 0..4 {
        for c in 0..4 {
            u[r * 4 + c] = (0..4).map(|k| inv[r][k] * vp[k][c] as f64).sum::<f64>() as f32;
        }
    }
    u[16..20].copy_from_slice(&size);
    for (dst, bits) in u[20..].iter_mut().zip(mask) { *dst = f32::from_bits(bits); }
    u
}

/// Debug (DL_REPROJECT_SHOT): `pipe` with `bg` drawn at `w` x `h` into a PPM file.
fn offscreen_ppm(dev: &wgpu::Device, q: &wgpu::Queue, fmt: wgpu::TextureFormat, pipe: &wgpu::RenderPipeline, bg: &wgpu::BindGroup, w: u32, h: u32, path: &str) {
    let out = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("rp shot"), size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: fmt, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    });
    let oview = out.create_view(&Default::default());
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rp shot"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &oview, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
    let bpr = (w * 4).div_ceil(256) * 256;
    let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("rp shot readback"), size: (bpr * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: &out, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    q.submit([enc.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    if dev.poll(wgpu::PollType::wait_indefinitely()).is_err() {
        return;
    }
    let Ok(data) = rb.slice(..).get_mapped_range() else { return };
    let bgra = matches!(fmt, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
    let mut f = format!("P6\n{w} {h}\n255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            let o = (y * bpr + x * 4) as usize;
            if bgra { f.extend_from_slice(&[data[o + 2], data[o + 1], data[o]]); } else { f.extend_from_slice(&data[o..o + 3]); }
        }
    }
    let _ = std::fs::write(path, f);
}

/// DL_REPROJECT state on the render thread.
struct Rp {
    bgl: wgpu::BindGroupLayout,
    ubuf: wgpu::Buffer,
    depth: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    depth_pipe: Option<(u32, wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
    pipe: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    bg: Option<wgpu::BindGroup>,
    last: Option<([[f32; 4]; 4], std::time::Instant)>,
    presents: u32,
    shots: Vec<u32>,
}

/// DL_FPS presenter: shares the window's swapchain with the render thread (under the surface lock).
pub struct Repeat {
    dev: wgpu::Device,
    q: wgpu::Queue,
    surface: SharedSurface,
    failed: Arc<std::sync::atomic::AtomicBool>,
    shown: std::sync::Mutex<Option<Shown>>,
    /// a field was presented since the last output slot (that slot needs no repeat)
    fresh: std::sync::atomic::AtomicBool,
    pub stop: std::sync::atomic::AtomicBool,
}

impl Repeat {
    fn present_again(&self) -> Option<bool> {
        let Some(s) = self.shown.lock().ok().and_then(|g| g.clone()) else { return None };
        let mut guard = lock_surface(&self.surface);
        let Some((surface, Some((c, _)))) = guard.as_mut() else { return None };
        if c.width != s.w || c.height != s.h {
            return None;
        }
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            _ => return None,
        };
        if let Some(r) = &s.rp {
            let a = (r.at.elapsed().as_secs_f32() * r.hz).clamp(0.0, 1.0);
            let vp: [[f32; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|c| r.vp[i][c] + r.vel[i][c] * a));
            self.q.write_buffer(&r.ubuf, 0, bytemuck::cast_slice(&rp_uniform(&r.inv, &vp, r.size, r.mask)));
        }
        let oview = frame.texture.create_view(&Default::default());
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hw window repeat"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &oview, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&s.pipe);
            pass.set_bind_group(0, &s.bg, &[]);
            if let Some([x, y, vw, vh]) = s.viewport {
                pass.set_viewport(x, y, vw, vh, 0.0, 1.0);
            }
            pass.draw(0..3, 0..1);
            if let Some((bg, ow, oh, pipe)) = &s.osd {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                let (ox, oy) = osd::place(s.w, s.h, *ow, *oh);
                pass.set_viewport(ox, oy, *ow as f32, *oh as f32, 0.0, 1.0);
                pass.draw(0..3, 0..1);
            }
        }
        self.q.submit([enc.finish()]);
        self.q.present(frame);
        Some(s.rp.as_ref().is_some_and(|r| r.mask.iter().any(|v| *v != u32::MAX) && r.vel.iter().flatten().any(|v| *v != 0.0)))
    }

    /// Presents the last picture again on a `hz` grid, skipping slots that already got a new field, until `stop`.
    pub fn run(&self, hz: f64) {
        use std::sync::atomic::Ordering::Relaxed;
        let dt = std::time::Duration::from_secs_f64(1.0 / hz);
        let mut next = std::time::Instant::now() + dt;
        while !self.stop.load(Relaxed) && !self.failed.load(Relaxed) {
            let now = std::time::Instant::now();
            if now < next {
                std::thread::sleep(next - now);
                continue;
            }
            next += dt;
            if now > next + std::time::Duration::from_millis(100) {
                next = now + dt;
            }
            if self.fresh.swap(false, Relaxed) {
                continue;
            }
            if let Some(synth) = self.present_again() {
                if synth { SYNTH_FRAMES.fetch_add(1, Relaxed); }
                else { REPEAT_FRAMES.fetch_add(1, Relaxed); }
            }
        }
    }
}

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
    rp_mask: [u32; 8],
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
    /// Native tie draws (Draw::tie).
    ties: Vec<tie_pass::TieDraw>,
    /// DL_TWEEN: the main scene's Z unit (1 / 2^24 for a 24-bit Z buffer)
    tw_inv_z: f64,
}

/// Hero skin swap pass (path B, Doc): hero_pass.rs.
pub mod hero_pass;
/// RELIGHT-1 soft shadows (ambient occlusion): relight.rs.
pub mod relight;
/// On-screen FPS and game speed counters (hidden at start, DL_OSD=1 shows them, F10 toggles).
pub mod osd;
pub mod gpu_check;
/// Native ties (DL_NATIVE_TIES): buffers and pipelines of the tie pass.
mod tie_pass;
mod draw_merge;
mod gpu_timing;

pub struct Hw {
    failed: Arc<std::sync::atomic::AtomicBool>,
    failure_wake: Arc<std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>>,
    /// The replacement hero for the next render (hero_pass.rs); taken by render_prepared.
    /// a movie picture shown instead of the game's target (`present_movie`): texture, its bind group, size
    pub movie: Option<(wgpu::Texture, wgpu::BindGroup, u32, u32)>,
    pub movie_active: bool,
    /// the movie's own window pipeline (DL_MOVIE_UPSCALE) and the swapchain format it was built for
    movie_pipe: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    /// On-screen counters (osd.rs): the picture to draw in the window's top-right corner on the next present
    /// (width, height, 0..255 half floats as the blit shader reads them), and its texture.
    pub osd: Option<(u32, u32, Vec<u16>)>,
    osd_tex: Option<(wgpu::Texture, wgpu::BindGroup, u32, u32)>,
    /// Draw the counters (the last picture given in `osd`).
    pub osd_show: bool,
    /// The F7 menu picture (osd::CENTER) is blended over the frame: its pipeline for the window format.
    osd_blend: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    pub hero: Option<hero_pass::HeroFrame>,
    /// one per uploaded hero asset (set_hero_textures)
    hero_pass: Vec<Option<hero_pass::HeroPass>>,
    /// RELIGHT-1: the camera of the next render (None: no soft shadows this field) and the pass, made on first use.
    pub relight: Option<relight::Frame>,
    relight_pass: Option<relight::RelightPass>,
    anisotropy: f64,
    samples: u32,
    dev: wgpu::Device,
    q: wgpu::Queue,
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    bgl0: wgpu::BindGroupLayout,
    bgl1: wgpu::BindGroupLayout,
    /// Anisotropic samplers for hw.wgsl group 0 bindings 3..6 (u, v wrap: repeat/repeat, repeat/clamp, clamp/repeat, clamp/clamp).
    aniso_samplers: [wgpu::Sampler; 4],
    dummy_bg: wgpu::BindGroup,
    view_uniforms: HashMap<u32, wgpu::Buffer>,
    readback_pack: Option<wgpu::ComputePipeline>,
    readback_pack_failed: bool,
    ms_date_layout: wgpu::BindGroupLayout,
    pipes: HashMap<Key, wgpu::RenderPipeline>,
    /// DL_PIPE_CACHE: the list of states met and their background warm-up (windowed play only).
    pipe_warm: Option<pipe_cache::Warm>,
    /// The window's surface and its configuration + blit pipeline for that format (made at the first present).
    surface: SharedSurface,
    /// DL_FPS: the presenter thread's shared state (`start_repeat`) and the copy of the last presented field it shows
    repeat: Option<Arc<Repeat>>,
    /// DL_REPROJECT: the camera (world -> clip) the field about to be presented was drawn with
    pub field_camera: Option<[[f32; 4]; 4]>,
    /// the game's field number at this present (DL_REPROJECT_SHOT)
    pub rp_field: u64,
    rp_mask: [u32; 8],
    pub rp_hz: f32,
    rp: Option<Rp>,
    retained: Option<(wgpu::Texture, wgpu::BindGroup, u32, u32)>,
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
    hd_async: Option<hd_textures::AsyncLoader>,
    hd_pending: HashSet<u64>,
    frame: u64,
    /// Render targets by FBP (kept across fields, as the GS keeps its buffers) and the one shown.
    targets: HashMap<u32, Tg>,
    main_fbp: u32,
    /// DATE set-up pipelines (DATM 0, 1): stencil 1 where the snapshot's alpha bit equals DATM.
    date_pipes: HashMap<u32, [wgpu::RenderPipeline; 2]>,
    ms_load: Option<wgpu::RenderPipeline>,
    /// DL_PASS_MERGE: `fs_ms_resolve` (the MSAA target resolved inside a rectangle)
    ms_resolve: Option<wgpu::RenderPipeline>,
    shadow_rov: Option<ShadowRov>,
    /// Z re-layout: a target drawn with the main scene's Z buffer (same ZBP, another FBW) gets that depth, pages rearranged.
    zcopy: Option<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
    blit: Option<(wgpu::BindGroupLayout, wgpu::RenderPipeline, wgpu::Sampler)>,
    pub stats: Stats,
    /// Native ties (tie_pass.rs), made at the first field that has some.
    tie: Option<tie_pass::TieGpu>,
    /// DL_DRAW_MERGE (draw_merge.rs): texture array, merged draws, ties' group 3 without a dynamic offset
    merge: Option<draw_merge::Merge>,
    /// DL_DRAW_FSCLASS=1: the background compiler of class pipelines.
    class_warm: Option<ClassWarm>,
    /// DL_GPU_TIMING (gpu_timing.rs): pass timestamps
    gts: Option<gpu_timing::GpuTiming>,
    /// DL_TWEEN: hw.wgsl Tw switched off (every draw of an ordinary field)
    tw_off: wgpu::Buffer,
    /// DL_TWEEN: the targets tween draws go into (a second set, so the next field finds the GS buffers as the last
    /// ordinary field left them), the hero and soft-shadow camera of the last ordinary field, the last tween's stats
    tw_targets: HashMap<u32, Tg>,
    tw_hero: Option<hero_pass::HeroFrame>,
    tw_relight: Option<relight::Frame>,
    pub tw_stats: Stats,
    /// test: a tween draw leaves out what does not move (the gaps the moved world leaves show as the init picture)
    pub tw_world_only: bool,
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
    shadow_volume_check(d, verts, cap, target, size, scale).is_ok()
}

/// DL_SHADOW_ROV_SCALE=any: the ROV shadow path at every render scale; otherwise (or =2) at scale 2 only, as before DRAW-3.
fn shadow_rov_scale_ok(scale: u32) -> bool {
    scale == 2 || std::env::var_os("DL_SHADOW_ROV_SCALE").is_some_and(|v| v == "any")
}

/// Why a draw is not taken as a shadow volume: Err("not") for draws that are not alpha-only self-textured draws into the
/// target at all, otherwise the first check that fails (DRAW-3 counts these).
fn shadow_volume_check(d: &Draw, verts: &[V], cap: &Capture, target: Target, size: [u32; 2], scale: u32) -> Result<(), &'static str> {
    if d.fbp != target.fbp || d.tex != -(1000 + target.fbp as i32) || d.key.mask != 8 {
        return Err("not");
    }
    if d.inst != 1 || d.tie != 0 {
        return Err("inst/tie");
    }
    if d.key.zw || d.key.date != 0 || d.key.ztst != 2 {
        return Err("zw/date/ztst");
    }
    let vertices = &verts[d.first as usize..(d.first + d.n) as usize];
    let st = &cap.states[(vertices[0].st / 2) as usize];
    let at = st[0];
    let c = ((at >> 9) & 1) as usize;
    let tx = reg(st, 0x06 + c);
    if !matches!(at & 7, 4 | 5) || at & 0x150 != 0x50 {
        return Err("prim");
    }
    if reg(st, 0x4c + c) >> 24 != 0x00ff_ffff00 {
        return Err("frame");
    }
    if tx & 0x3fff != u64::from(target.fbp * 32) || (tx >> 14) & 63 != u64::from(target.fbw)
        || (tx >> 20) & 63 != 0 || (tx >> 34) & 7 != 1
    {
        return Err("tex0");
    }
    if reg(st, 0x47 + c) != 0x51001 || reg(st, 0x42 + c) != 0x8000000044 {
        return Err("test/alpha");
    }
    if reg(st, 0x14 + c) != 1 || reg(st, 0x08 + c) != 0 || reg(st, 0x4a + c) != 0 || reg(st, 0x46) != 1 {
        return Err("tex1/clamp/fba/pabe");
    }
    if vertices.len() % 3 != 0 {
        return Err("count");
    }
    let tw = (1u32 << ((tx >> 26) & 15).min(10)) as f32;
    let th = (1u32 << ((tx >> 30) & 15).min(10)) as f32;
    let ok = vertices.chunks_exact(3).all(|tri| {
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
    });
    if ok { Ok(()) } else { Err("stq") }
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
            force_fallback_adapter: gpu_check::warp(),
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

/// DRAW-1 offline: a recorded field (DL_PACKET_CAPTURE: vif1.bin, vif1_jobs.txt) through VIF1 with native ties, the GS
/// capture and `Hw::prepare`; then drawn on a headless device (scale 3, MSAA 8) with DL_DRAW_STATS timings.
/// cargo test --release -p dlhw field_draw_stats -- --ignored --nocapture (DL_DRAW_FIELDS=dir,dir: other fields)
#[cfg(test)]
pub(crate) mod draw_stats_tests {
    use super::*;
    use dlcore::gsfull::{gs::Gs, vif::{Out, Vif1}, vu1::Vu1};

    /// `noise`: VRAM starts as pseudo-random bytes, so every texture resident from earlier fields differs (picture checks).
    pub(crate) fn field_capture(dir: &str, noise: bool) -> (Capture, Target) {
        field_capture_with(dir, noise, false)
    }

    /// `paths`: PATH1 ranges, the HUD start and the HUD flag as pipe::raster marks them in play (TWEEN-1).
    pub(crate) fn field_capture_with(dir: &str, noise: bool, paths: bool) -> (Capture, Target) {
        // a window capture (DL_GPU_CAPTURE_FIELD): the field's GS input as recorded, without native ties' geometry
        if !std::path::Path::new(&format!("{dir}/vif1.bin")).exists() {
            let b = std::fs::read(format!("{dir}/gs_field.bin")).expect("vif1.bin or gs_field.bin");
            let mut out = Out::default();
            out.qs = b.chunks_exact(16).map(|c| u128::from_le_bytes(c.try_into().unwrap())).collect();
            for l in std::fs::read_to_string(format!("{dir}/gs_field_segs.txt")).expect("gs_field_segs.txt").lines() {
                let v: Vec<u32> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
                out.segs.push((v[0], v[1] as u8, v[2] as u8));
            }
            return capture_of(out, noise, paths);
        }
        let b = std::fs::read(format!("{dir}/vif1.bin")).expect("vif1.bin");
        let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let t = std::fs::read_to_string(format!("{dir}/vif1_jobs.txt")).expect("vif1_jobs.txt");
        let mut vif = Vif1::new();
        vif.tie.on = 1;
        let mut vu = Vu1::new(&[], &[]);
        let mut out = Out::default();
        for l in t.lines() {
            let Some(rest) = l.split_once(" VIF1 word_offset ").map(|x| x.1) else { continue };
            let mut it = rest.split_whitespace();
            let off: usize = it.next().unwrap().parse().unwrap();
            it.next();
            let n: usize = it.next().unwrap().parse().unwrap();
            let m = &l[l.find("marks [").unwrap() + 7..l.rfind(']').unwrap()];
            let marks: Vec<(usize, u32)> = m.split("), (").map(|p| {
                let p = p.trim_matches(|c| c == '(' || c == ')');
                let (a, b) = p.split_once(", ").unwrap();
                (a.parse().unwrap(), b.parse().unwrap())
            }).collect();
            vif.feed(&w[off..off + n], &marks, &mut vu, &mut out);
        }
        capture_of(out, noise, paths)
    }

    fn capture_of(out: Out, noise: bool, paths: bool) -> (Capture, Target) {
        // pipe::raster without downloads (VRAM starts empty: textures resident from earlier fields read as blank)
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let vram = (0..4 << 20).map(|_| if noise { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 } else { 0 }).collect();
        let mut g = Gs::new(vram, 0);
        g.hw_only = true;
        let mut cap = Capture::default();
        cap.seq = 1;
        g.tie_base = cap.ties.append(&out.ties);
        g.capture = Some(cap);
        let last1 = out.segs.iter().rposition(|s| s.1 == 1).map(|x| x as i64).unwrap_or(-1);
        for (i, seg) in out.segs.iter().enumerate() {
            if paths && last1 >= 0 && i as i64 == last1 + 1 {
                let c = g.capture.as_mut().unwrap();
                c.hud_start = Some(c.prims.len());
            }
            if seg.1 == dlcore::gsfull::pipe::PATH_DOWNLOAD {
                continue;
            }
            if paths {
                g.hud = (i as i64) > last1;
            }
            let end = out.segs.get(i + 1).map(|s| s.0 as usize).unwrap_or(out.qs.len());
            g.path = seg.1;
            g.prog = seg.2;
            let before = g.capture.as_ref().unwrap().prims.len();
            g.gif_slice(&out.qs[seg.0 as usize..end]);
            if paths && seg.1 == 1 {
                let c = g.capture.as_mut().unwrap();
                let n = c.prims.len();
                match c.path1.last_mut() {
                    _ if n <= before => {}
                    Some(r) if r.1 == before => r.1 = n,
                    _ => c.path1.push((before, n)),
                }
            }
        }
        if paths && last1 >= 0 && last1 as usize + 1 == out.segs.len() {
            let c = g.capture.as_mut().unwrap();
            c.hud_start = Some(c.prims.len());
        }
        let mut cap = g.capture.take().unwrap();
        // the main target: the one most prims draw into
        let mut n: HashMap<u32, usize> = HashMap::new();
        for &(_, _, si) in &cap.prims {
            let st = &cap.states[si as usize];
            *n.entry((reg(st, 0x4c + ((st[0] >> 9) & 1) as usize) & 0x1ff) as u32).or_default() += 1;
        }
        let fbp = n.into_iter().max_by_key(|x| x.1).map_or(dlcore::gsfull::MAIN_FBP, |x| x.0);
        cap.main_fbp = Some(fbp);
        let t = Target { fbp, fbw: dlcore::gsfull::MAIN_FBW, w: dlcore::gsfull::MAIN_W, h: dlcore::gsfull::main_height(fbp) };
        (cap, t)
    }

    pub(crate) fn fields() -> Vec<String> {
        std::env::var("DL_DRAW_FIELDS").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_else(|_| {
            ["f003500", "f003900"].iter().map(|f| format!("{}/../../run_watch/skin_depth/pk1_packets/{f}", env!("CARGO_MANIFEST_DIR"))).collect()
        })
    }

    /// Every vertex in the same order with the same pipeline, pass, scissor, blend constant and target, and every tie
    /// batch in place: merging only joins neighbours.
    fn flat(draws: &[Draw]) -> Vec<(Key, u32, [u32; 4], u64, u32, u32, u32)> {
        draws.iter().flat_map(|d| {
            let one = |v: u32| (d.key, d.inst, d.sc, d.fix.to_bits(), d.fbp, d.tie, v);
            if d.tie != 0 { vec![one(0)] } else { (d.first..d.first + d.n).map(one).collect() }
        }).collect()
    }




    /// DRAW-4: modes on their own devices with the base flags of the game (DL_DRAW_MERGE, DL_PASS_MERGE, ROV at any scale,
    /// DL_HW_UNDER_ORDER, DL_HW_RESOLVE_SNAPSHOT, MSAA 8, aniso 16, scale 3). DL_DRAW4_MODES="name:K=V,K=V;name2:..." (first =
    /// reference picture); prints calls, pipeline changes, setup / record / finish / submit, GPU (with DL_GPU_TIMING=1) and the
    /// picture difference against the first mode; DL_DRAW4_OUT=<dir> writes <mode>_<field>.ppm.
    /// DL_DRAW_FIELDS=<dirs> WGPU_BACKEND=dx12 cargo test --release -p dlhw draw4 -- --ignored --nocapture --exact draw_stats_tests::draw4
    #[test]
    #[ignore]
    fn draw4() {
        for (k, v) in [("DL_DRAW_STATS", "1"), ("DL_MSAA", "8"), ("DL_DRAW_MERGE", "1"), ("DL_PASS_MERGE", "1"), ("DL_SHADOW_ROV_SCALE", "any"),
            ("DL_HW_UNDER_ORDER", "1"), ("DL_HW_RESOLVE_SNAPSHOT", "1"), ("DL_NATIVE_TIES", "1"), ("DL_ANISO", "16")] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
        let caps: Vec<(String, Capture, Target)> = fields().into_iter().map(|d| { let (c, t) = field_capture(&d, true); (d, c, t) }).collect();
        let out = std::env::var("DL_DRAW4_OUT").ok();
        let spec = std::env::var("DL_DRAW4_MODES").unwrap_or("base".into());
        let reps: usize = std::env::var("DL_DRAW4_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(14);
        let mut shots: Vec<(String, Vec<Vec<[u8; 4]>>)> = Vec::new();
        let mut set: Vec<String> = Vec::new();
        for m in spec.split(';') {
            let (name, vars) = m.split_once(':').unwrap_or((m, ""));
            for k in set.drain(..) {
                std::env::remove_var(k);
            }
            for kv in vars.split(',').filter(|s| !s.is_empty()) {
                let (k, v) = kv.split_once('=').unwrap();
                std::env::set_var(k, v);
                set.push(k.to_owned());
            }
            let Some(mut hw) = Hw::new() else { panic!("no device") };
            let mut run = Vec::new();
            for (dir, cap, t) in &caps {
                let mut ms = Vec::new();
                for k in 0..reps {
                    let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                    let t0 = std::time::Instant::now();
                    hw.render_prepared(cap, frame, None, false);
                    let total = t0.elapsed().as_secs_f32() * 1e3;
                    hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if k >= 4 {
                        let s = &hw.stats;
                        ms.push([total, s.ms_render_setup, (s.ms_gpu - s.ms_render_setup - s.ms_encoder_finish - s.ms_submit).max(0.0), s.ms_encoder_finish, s.ms_submit,
                            hw.gts.as_ref().map_or(0.0, |g| g.last.total), s.ms_gpu]);
                    }
                }
                let med = |i: usize| { let mut v: Vec<f32> = ms.iter().map(|m| m[i]).collect(); v.sort_by(f32::total_cmp); v[v.len() / 2] };
                // DL_DRAW4_TPUT=n (without DL_GPU_TIMING): n fields prepared beforehand, then drawn back to back with one wait at
                // the end, the GPU kept busy as in play; best of 3 rounds, per field
                let tput: usize = std::env::var("DL_DRAW4_TPUT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                let mut per_field = f32::MAX;
                for _ in 0..if tput > 0 { 3 } else { 0 } {
                    let frames: Vec<PreparedFrame> = (0..tput).map(|_| Hw::prepare(cap, *t, 3, hw.sample_count())).collect();
                    let t0 = std::time::Instant::now();
                    for frame in frames {
                        hw.render_prepared(cap, frame, None, false);
                    }
                    hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    per_field = per_field.min(t0.elapsed().as_secs_f32() * 1e3 / tput as f32);
                }
                if tput > 0 {
                    println!("   back to back: {per_field:.2} ms a field (best of 3 x {tput})");
                }
                let s = &hw.stats;
                let short = std::path::Path::new(dir);
                let short = format!("{}/{}", short.parent().and_then(|q| q.file_name()).unwrap_or_default().to_string_lossy(), short.file_name().unwrap().to_string_lossy());
                println!("== {name} {short}: calls {} pipe {} passes {} | render_prepared {:.2} gpuenc {:.2}: setup {:.2} record {:.2} finish {:.2} submit {:.2} | GPU {:.2} (median of {})",
                    s.calls, s.set_pipe, s.passes, med(0), med(6), med(1), med(2), med(3), med(4), med(5), ms.len());
                if std::env::var_os("DL_DRAW4_DIAG").is_some() {
                    println!("   {}", hw.diag());
                } else if let Some(g) = &hw.gts {
                    println!("   {}", g.last);
                }
                let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                let px = hw.render_prepared(cap, frame, None, true).unwrap_or_default();
                assert!(!hw.failed.load(std::sync::atomic::Ordering::Relaxed), "GPU error in {name}");
                if let Some(out) = &out {
                    let w = (t.w * 3) as usize;
                    let h = px.len() / w.max(1);
                    let mut b = format!("P6\n{w} {h}\n255\n").into_bytes();
                    b.extend(px.iter().flat_map(|p| [p[0], p[1], p[2]]));
                    std::fs::write(format!("{out}/{name}_{}.ppm", short.replace('/', "_")), b).unwrap();
                }
                run.push(px);
            }
            shots.push((name.to_owned(), run));
        }
        for k in set.drain(..) {
            std::env::remove_var(k);
        }
        for (name, run) in shots.iter().skip(1) {
            for (k, (dir, _, _)) in caps.iter().enumerate() {
                let a = &shots[0].1[k];
                let diff: Vec<i32> = a.iter().zip(&run[k]).map(|(x, y)| (0..4).map(|c| (x[c] as i32 - y[c] as i32).abs()).max().unwrap()).collect();
                let n = diff.iter().filter(|&&d| d != 0).count();
                let n8 = diff.iter().filter(|&&d| d > 8).count();
                println!("picture {name} vs {}: {dir}: {} px, {n} differ ({n8} by more than 8), max {}", shots[0].0, diff.len(), diff.iter().max().copied().unwrap_or(0));
            }
        }
    }

/// TWEEN-1: each recorded triple (tw_L02/L04/L06_old, fields 3750 and 4000): field N drawn again with F(N -> N+1)
    /// (port/run_watch/live_1228/tween1/F.txt from tween1_fit.py) against the real N+1, the plain repeat of N beside it;
    /// F = identity against the ordinary N (0 px); the ordinary N+1 after a tween against N+1 after N alone (0 px); the gaps
    /// the moved world leaves (only the moving draws, over a marker colour); time of the tween draw. Writes
    /// tween1/<triple>.ppm (repeat | tween | real). DL_TWEEN_FIELDS=<dirs>: native-tie fields (identity check and a picture).
    /// DXC in PATH, WGPU_BACKEND=dx12 cargo test --release -p dlhw tween1 -- --ignored --nocapture --exact draw_stats_tests::tween1
    #[test]
    #[ignore]
    fn tween1() {
        for (k, v) in [("DL_DRAW_STATS", "1"), ("DL_MSAA", "8"), ("DL_DRAW_MERGE", "1"), ("DL_PASS_MERGE", "1"), ("DL_SHADOW_ROV_SCALE", "any"),
            ("DL_HW_UNDER_ORDER", "1"), ("DL_HW_RESOLVE_SNAPSHOT", "1"), ("DL_NATIVE_TIES", "1"), ("DL_ANISO", "16"), ("DL_DRAW_EARLYZ", "1"),
            ("DL_DRAW_DATE_MASK", "1"), ("DL_DRAW_FSCLASS", "sync"), ("DL_SHADOW_ROV_LITE", "1"), ("DL_SHADER_CACHE", "1"), ("DL_TWEEN", "1")] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
        let root = format!("{}/../../run_watch", env!("CARGO_MANIFEST_DIR"));
        let out = format!("{root}/live_1228/tween1");
        let ident: [[f64; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| (r == c) as u32 as f64));
        // tween_cam.py's H = ((X - 256) / 256, (Y - 224) / 224, Z / 2^23 - 1, 1) -> GS window pixels and raw Z
        let mh = [[256.0, 0.0, 0.0, 256.0], [0.0, 224.0, 0.0, 224.0], [0.0, 0.0, 8388608.0, 8388608.0], [0.0, 0.0, 0.0, 1.0]];
        let mhi = mat_inv64(&mh).unwrap();
        let fs: Vec<(String, [[f64; 4]; 4])> = std::fs::read_to_string(format!("{out}/F.txt")).expect("F.txt (tween1_fit.py)").lines().filter_map(|l| {
            let mut it = l.split_whitespace();
            let k = it.next()?.to_owned();
            let v: Vec<f64> = it.map(|x| x.parse().unwrap()).collect();
            let f: [[f64; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| v[r * 4 + c]));
            Some((k, mat_mul64(&mh, &mat_mul64(&f, &mhi))))
        }).collect();
        let diff = |a: &[[u8; 4]], b: &[[u8; 4]]| -> (f64, f64, usize) {
            let mut sum = 0u64;
            let (mut big, mut any) = (0usize, 0usize);
            for (x, y) in a.iter().zip(b) {
                let d: Vec<i32> = (0..3).map(|c| (x[c] as i32 - y[c] as i32).abs()).collect();
                sum += d.iter().sum::<i32>() as u64;
                big += (d.iter().max().copied().unwrap_or(0) > 24) as usize;
                any += (x != y) as usize;
            }
            (sum as f64 / (a.len() * 3).max(1) as f64, 100.0 * big as f64 / a.len().max(1) as f64, any)
        };
        let ms = |v: &mut Vec<f32>| { v.sort_by(f32::total_cmp); v.get(v.len() / 2).copied().unwrap_or(0.0) };
        let scale = 3u32;
        let only = std::env::var("DL_TWEEN_ONLY").ok();
        let timing = std::env::var_os("DL_TWEEN_NOTIME").is_none();
        for (key, f) in fs.iter().filter(|(k, _)| only.as_ref().is_none_or(|o| o.split(',').any(|x| x == k))) {
            let (l, fld) = key.split_once('_').unwrap();
            let fld: u32 = fld.parse().unwrap();
            let dir = |n: u32| format!("{root}/skin_depth/tw_{l}_old/window-capture-{n:06}");
            let (c0, t0) = field_capture_with(&dir(fld), false, true);
            let (c1, _) = field_capture_with(&dir(fld + 1), false, true);
            // device A: N, then N+1 (the reference)
            let mut a = Hw::new().expect("no device");
            let mut f0 = Hw::prepare(&c0, t0, scale, a.sample_count());
            let real0 = a.render_prepared_mut(&c0, &mut f0, None, true).unwrap();
            let real1 = a.render(&c1, t0, None, scale, true).unwrap();
            drop(a);
            // device B: N, tween identity, tween F, then N+1
            let mut b = Hw::new().expect("no device");
            let mut f0 = Hw::prepare(&c0, t0, scale, b.sample_count());
            let n0 = b.render_prepared_mut(&c0, &mut f0, None, true).unwrap();
            let classes: [usize; 3] = std::array::from_fn(|k| f0.draws.iter().filter(|d| d.tw as usize == k).count());
            if std::env::var_os("DL_TWEEN_DIAG").is_some() {
                // main-target prims before the HUD outside PATH1, by (prim type, ZTE, ZTST, TME): count, summed box area
                let mut agg: Vec<((u8, u64, u64, u64, bool), usize, f32, usize)> = Vec::new();
                let hud = c0.hud_start.unwrap_or(0);
                for (pi, &(ty, vs, si)) in c0.prims.iter().enumerate().take(hud) {
                    let st = &c0.states[si as usize];
                    let c = ((st[0] >> 9) & 1) as usize;
                    if (reg(st, 0x4c + c) & 0x1ff) as u32 != t0.fbp {
                        continue;
                    }
                    let p1 = c0.path1.iter().any(|r| r.0 <= pi && pi < r.1);
                    let test = reg(st, 0x47 + c);
                    let k = (ty as u8, (test >> 16) & 1, (test >> 17) & 3, (st[0] >> 4) & 1, p1);
                    let n = if ty == 6 { 2 } else { 3 };
                    let xo = (reg(st, 0x18 + c) & 0xffff) as f32;
                    let yo = ((reg(st, 0x18 + c) >> 32) & 0xffff) as f32;
                    let xs: Vec<f32> = vs[..n].iter().map(|v| (v.x as f32 - xo) / 16.0).collect();
                    let ys: Vec<f32> = vs[..n].iter().map(|v| (v.y as f32 - yo) / 16.0).collect();
                    let area = (xs.iter().copied().fold(f32::MIN, f32::max) - xs.iter().copied().fold(f32::MAX, f32::min)) * (ys.iter().copied().fold(f32::MIN, f32::max) - ys.iter().copied().fold(f32::MAX, f32::min));
                    match agg.iter_mut().find(|a| a.0 == k) { Some(a) => { a.1 += 1; a.2 += area; a.3 = pi; } None => agg.push((k, 1, area, pi)) }
                }
                for a in &agg {
                    println!("   diag (ty, zte, ztst, tme, path1) {:?}: {} prims, box area {:.0} ({:.1} screens), last prim {}", a.0, a.1, a.2, a.2 / (t0.w * t0.h) as f32, a.3);
                }
            }
            let verts: [u32; 3] = std::array::from_fn(|k| f0.draws.iter().filter(|d| d.tw as usize == k && d.tie == 0).map(|d| d.n).sum());
            let tid = b.render_tween(&c0, &mut f0, &ident, None, true).unwrap();
            let tw = b.render_tween(&c0, &mut f0, f, None, true).unwrap();
            assert!(!b.failed.load(std::sync::atomic::Ordering::Relaxed), "GPU error");
            let next1 = b.render(&c1, t0, None, scale, true).unwrap();
            // gaps: only the moving draws over a marker colour, F against identity
            let marker = vec![0x80ff_00ffu32; (t0.w * t0.h) as usize];
            b.tw_world_only = true;
            let gi = b.render_tween(&c0, &mut f0, &ident, Some(&marker), true).unwrap();
            let gf = b.render_tween(&c0, &mut f0, f, Some(&marker), true).unwrap();
            b.tw_world_only = false;
            let w = (t0.w * scale) as usize;
            let h = real0.len() / w;
            let is_m = |p: &[u8; 4]| p[0] == 255 && p[1] == 0 && p[2] == 255;
            let gap: Vec<bool> = gf.iter().zip(&gi).map(|(x, y)| is_m(x) && !is_m(y)).collect();
            let n_gap = gap.iter().filter(|&&g| g).count();
            let run = |it: &mut dyn Iterator<Item = usize>| it.take_while(|&i| gap[i]).count();
            let mut bands: [Vec<f32>; 4] = Default::default();
            for y in 0..h {
                bands[0].push(run(&mut (0..w).map(|x| y * w + x)) as f32 / scale as f32);
                bands[1].push(run(&mut (0..w).rev().map(|x| y * w + x)) as f32 / scale as f32);
            }
            for x in 0..w {
                bands[2].push(run(&mut (0..h).map(|y| y * w + x)) as f32 / scale as f32);
                bands[3].push(run(&mut (0..h).rev().map(|y| y * w + x)) as f32 / scale as f32);
            }
            let band = |v: &Vec<f32>| { let mut s = v.clone(); let mx = s.iter().copied().fold(0f32, f32::max); (ms(&mut s), mx) };
            // time: B draws N back to back, then N + its tween back to back (GPU kept busy), best of 3
            let reps = 12usize;
            let mut per = [f32::MAX; 2];
            for _ in 0..if timing { 3 } else { 0 } {
                for (m, p) in per.iter_mut().enumerate() {
                    let t1 = std::time::Instant::now();
                    for _ in 0..reps {
                        b.render_prepared_mut(&c0, &mut f0, None, false);
                        if m == 1 {
                            b.render_tween(&c0, &mut f0, f, None, false);
                        }
                    }
                    b.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    *p = p.min(t1.elapsed().as_secs_f32() * 1e3 / reps as f32);
                }
            }
            let (mut enc_n, mut enc_t, mut wall_t) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..if timing { reps } else { 0 } {
                b.render_prepared_mut(&c0, &mut f0, None, false);
                enc_n.push(b.stats.ms_gpu);
                b.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let t1 = std::time::Instant::now();
                b.render_tween(&c0, &mut f0, f, None, false);
                wall_t.push(t1.elapsed().as_secs_f32() * 1e3);
                enc_t.push(b.tw_stats.ms_gpu);
                b.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            let (rep, twd) = (diff(&real0, &real1), diff(&tw, &real1));
            println!("== {key}: prims {} hud_start {:?} path1 {} ranges; draws stay/move/move+uv {classes:?} (verts {verts:?}), margin {} px", c0.prims.len(), c0.hud_start, c0.path1.len(), tween_margin(f, t0.w, t0.h));
            println!("   repeat vs real N+1: mean {:.2}, >24: {:.2}% | tween vs real N+1: mean {:.2}, >24: {:.2}%", rep.0, rep.1, twd.0, twd.1);
            println!("   identity tween vs ordinary N: {} px differ (ordinary N on A vs B: {}) | N+1 after a tween vs after N: {} px differ",
                diff(&tid, &real0).2, diff(&n0, &real0).2, diff(&next1, &real1).2);
            let (l_, r_, t_, b_) = (band(&bands[0]), band(&bands[1]), band(&bands[2]), band(&bands[3]));
            let edge: f32 = bands[0].iter().chain(&bands[1]).sum::<f32>() * scale as f32;
            println!("   gaps: {:.2}% of the screen ({:.2}% in bands from the left / right edge); edge band px (median, max): left {:?} right {:?} top {:?} bottom {:?}",
                100.0 * n_gap as f64 / gap.len() as f64, 100.0 * edge as f64 / gap.len() as f64, l_, r_, t_, b_);
            println!("   time: back to back N {:.2} ms, N + tween {:.2} ms -> tween {:.2} ms a field | gpuenc N {:.2}, tween {:.2} (render_tween call {:.2})",
                per[0], per[1], per[1] - per[0], ms(&mut enc_n), ms(&mut enc_t), ms(&mut wall_t));
            let mut ppm = format!("P6\n{} {h}\n255\n", w * 3).into_bytes();
            for y in 0..h {
                for img in [&real0, &tw, &real1] {
                    ppm.extend(img[y * w..(y + 1) * w].iter().flat_map(|p| [p[0], p[1], p[2]]));
                }
            }
            std::fs::write(format!("{out}/{key}.ppm"), ppm).unwrap();
            let mut gp = format!("P6\n{w} {h}\n255\n").into_bytes();
            gp.extend(gf.iter().zip(&gap).flat_map(|(p, &g)| if g { [255, 0, 255] } else { [p[0] / 2, p[1] / 2, p[2] / 2] }));
            std::fs::write(format!("{out}/{key}_gaps.ppm"), gp).unwrap();
        }
        // native ties (pk1 fields): identity, and a picture with the L04 4000 turn
        if let Some(dirs) = std::env::var("DL_TWEEN_FIELDS").ok().filter(|d| !d.is_empty()) {
            let turn = fs.iter().find(|(k, _)| k == "L04_4000").map(|x| x.1).unwrap_or(ident);
            for d in dirs.split(',') {
                let (c, t) = field_capture_with(d, false, true);
                let mut a = Hw::new().expect("no device");
                let mut f = Hw::prepare(&c, t, scale, a.sample_count());
                let ord = a.render_prepared_mut(&c, &mut f, None, true).unwrap();
                drop(a);
                let mut b = Hw::new().expect("no device");
                let mut f = Hw::prepare(&c, t, scale, b.sample_count());
                b.render_prepared_mut(&c, &mut f, None, true).unwrap();
                let tid = b.render_tween(&c, &mut f, &ident, None, true).unwrap();
                let tt = b.render_tween(&c, &mut f, &turn, None, true).unwrap();
                let ties = f.draws.iter().filter(|d| d.tie != 0).count();
                println!("== ties {d}: {ties} tie draws ({} moving), identity tween vs ordinary: {} px differ", f.draws.iter().filter(|d| d.tie != 0 && d.tw != 0).count(), diff(&tid, &ord).2);
                let w = (t.w * scale) as usize;
                let h = ord.len() / w;
                let mut ppm = format!("P6\n{} {h}\n255\n", w * 2).into_bytes();
                for y in 0..h {
                    for img in [&ord, &tt] {
                        ppm.extend(img[y * w..(y + 1) * w].iter().flat_map(|p| [p[0], p[1], p[2]]));
                    }
                }
                let name = std::path::Path::new(d).file_name().unwrap().to_string_lossy().to_string();
                std::fs::write(format!("{out}/ties_{name}.ppm"), ppm).unwrap();
            }
        }
    }

/// DRAW-6: the first field of each capture on a fresh device, all its pipelines compiled on this thread (what a field
    /// meets with nothing warmed); with DL_SHADER_CACHE=1 run it twice: the second run takes the shaders from disk.
    /// DL_SHADER_CACHE=1 DL_SHADER_CACHE_DIR=<dir> WGPU_BACKEND=dx12 cargo test --release -p dlhw draw6_first -- --ignored --nocapture
    #[test]
    #[ignore]
    fn draw6_first_field() {
        for (k, v) in [("DL_MSAA", "8"), ("DL_DRAW_MERGE", "1"), ("DL_PASS_MERGE", "1"), ("DL_SHADOW_ROV_SCALE", "any"),
            ("DL_HW_UNDER_ORDER", "1"), ("DL_HW_RESOLVE_SNAPSHOT", "1"), ("DL_NATIVE_TIES", "1"), ("DL_ANISO", "16")] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
        let caps: Vec<(String, Capture, Target)> = fields().into_iter().map(|d| { let (c, t) = field_capture(&d, true); (d, c, t) }).collect();
        let t0 = std::time::Instant::now();
        let Some(mut hw) = Hw::new() else { panic!("no device") };
        println!("draw6: device {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
        for (dir, cap, t) in &caps {
            let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
            let t0 = std::time::Instant::now();
            hw.render_prepared(cap, frame, None, false);
            hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let first = t0.elapsed().as_secs_f64() * 1000.0;
            let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
            let t0 = std::time::Instant::now();
            hw.render_prepared(cap, frame, None, false);
            hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let next = t0.elapsed().as_secs_f64() * 1000.0;
            let ties = hw.tie.as_ref().map_or((0, 0), |g| (g.pipes.len(), g.m.as_ref().map_or(0, |m| m.pipes.len())));
            println!("draw6: {dir}: first field {first:.0} ms, next {next:.1} ms; pipelines main {} array {} tie {} tie-array {}",
                hw.pipes.len(), hw.merge.as_ref().map_or(0, |m| m.pipes.len()), ties.0, ties.1);
        }
        assert!(!hw.failed.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// DRAW-6: tie pipelines (both kinds) and main ones compiled off the render thread, by the warm-up thread from a list
    /// and by the class thread on request, while this thread keeps submitting frames; each round on a fresh device (no
    /// shader in memory), DL_DRAW6_ROUNDS (default 24). Fails when a round has not got every pipeline in DL_DRAW6_LIMIT_S
    /// (default 900 s).
    /// WGPU_BACKEND=dx12 cargo test --release -p dlhw draw6_background -- --ignored --nocapture
    #[test]
    #[ignore]
    fn draw6_background_ties() {
        for (k, v) in [("DL_MSAA", "8"), ("DL_DRAW_MERGE", "1"), ("DL_ANISO", "16")] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
        let rounds: usize = std::env::var("DL_DRAW6_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
        let limit: u64 = std::env::var("DL_DRAW6_LIMIT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(900);
        let dir = std::env::temp_dir().join(format!("dl-draw6-{}", std::process::id()));
        let mut worst = 0.0f64;
        for round in 0..rounds {
            let Some(mut hw) = Hw::new() else { panic!("no device") };
            hw.ensure_tie_gpu();
            assert!(hw.merge.is_some() && hw.tie.as_ref().is_some_and(|t| t.m.is_some()));
            let s = hw.samples;
            let key = |blend, ztst, nd, cls| Key { blend, shadow_count: false, ztst, zw: true, mask: 15, date: 0, samples: s, nd, cls };
            // the warm-up list: full-shader states of every kind (the expensive compiles), varied a little each round
            let blend = [None, Some((0, 1, 0, 1)), Some((0, 2, 0, 1))][round % 3];
            let mut listed = Vec::new();
            for kind in 0..pipe_cache::KINDS as u8 {
                for nd in [false, true] {
                    listed.push((key(blend, 2, nd, 0), kind));
                }
            }
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("keys.txt"), pipe_cache::format(&listed)).unwrap();
            std::env::set_var("DL_PIPE_CACHE_DIR", &dir);
            let b = pipe_cache::Builder { dev: hw.dev.clone(), layout: hw.layout.clone(), module: hw.module.clone(), anisotropy: hw.anisotropy, cache: None };
            let builders = hw.kind_builders(&b);
            let mut warm = pipe_cache::Warm::start(&hw.dev, &hw.adapter, s, builders, build_pipeline_kind);
            // the class thread: tie class variants of both kinds, and main ones, as a field asks for them
            let mut cw = ClassWarm::new().expect("class thread");
            let mut asked = Vec::new();
            for cls in 1..=3u8 {
                for nd in [false, true] {
                    let k = key(Some((0, 1, 0, 1)), 3, nd, cls);
                    let tg = hw.tie.as_ref().unwrap();
                    let m = hw.merge.as_ref().unwrap();
                    cw.ask(k, pipe_cache::PK_TIE, || pipe_cache::Builder { layout: tg.layout.clone(), ..b.clone() });
                    cw.ask(k, pipe_cache::PK_TIE_M, || pipe_cache::Builder { layout: tg.m.as_ref().unwrap().layout.clone(), ..m.builder(&b) });
                    cw.ask(k, pipe_cache::PK_MAIN, || b.clone());
                    asked.extend([(k, pipe_cache::PK_TIE), (k, pipe_cache::PK_TIE_M), (k, pipe_cache::PK_MAIN)]);
                }
            }
            let want: Vec<(Key, u8)> = listed.iter().copied().chain(asked).collect();
            let tex = hw.dev.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 256, height: 256, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] });
            let view = tex.create_view(&Default::default());
            let started = std::time::Instant::now();
            let (mut frames, mut gap) = (0u32, 0.0f64);
            loop {
                let t = std::time::Instant::now();
                let mut enc = hw.dev.create_command_encoder(&Default::default());
                drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], ..Default::default() }));
                hw.q.submit([enc.finish()]);
                hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let mut got = Vec::new();
                warm.poll(|k, kind, p| got.push((k, kind, p)));
                got.extend(cw.rx.try_iter());
                for (k, kind, p) in got {
                    hw.take_pipe(k, kind, p);
                }
                gap = gap.max(t.elapsed().as_secs_f64() * 1000.0);
                frames += 1;
                let has = |&(k, kind): &(Key, u8)| match kind {
                    pipe_cache::PK_MAIN => hw.pipes.contains_key(&k),
                    pipe_cache::PK_ARR => hw.merge.as_ref().unwrap().pipes.contains_key(&k),
                    pipe_cache::PK_TIE => hw.tie.as_ref().unwrap().pipes.contains_key(&k),
                    _ => hw.tie.as_ref().unwrap().m.as_ref().unwrap().pipes.contains_key(&k),
                };
                let missing = want.iter().filter(|e| !has(e)).count();
                if missing == 0 {
                    break;
                }
                // FXC (no dxcompiler.dll on PATH) takes 10-40 s on a full or HD-class shader here: not a hang
                assert!(started.elapsed().as_secs() < limit, "round {round}: {missing} of {} pipelines still not built after {limit} s", want.len());
            }
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            worst = worst.max(ms);
            println!("draw6 round {round}: {} pipelines (4 kinds, ties included) in {ms:.0} ms off the render thread; {frames} frames meanwhile, longest {gap:.1} ms", want.len());
            assert!(!hw.failed.load(std::sync::atomic::Ordering::Relaxed), "GPU error in round {round}");
        }
        std::env::remove_var("DL_PIPE_CACHE_DIR");
        let _ = std::fs::remove_dir_all(&dir);
        println!("draw6: {rounds} rounds, none hung; slowest round {worst:.0} ms");
    }

    /// DRAW-6: what one render pass costs at command encoder finish (wgpu-core + D3D12), by kind: empty pass on one target,
    /// ping-pong between two targets, MSAA 8 target with a resolve, read of the other target as a texture in between.
    /// WGPU_BACKEND=dx12 cargo test --release -p dlhw draw6_pass_cost -- --ignored --nocapture
    #[test]
    #[ignore]
    fn draw6_pass_cost() {
        let Some(hw) = Hw::new() else { panic!("no device") };
        let mk = |samples: u32| hw.dev.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 1920, height: 1344, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: samples, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | if samples == 1 { wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() }, view_formats: &[] });
        let (a, b, ms) = (mk(1), mk(1), mk(8));
        let (av, bv, msv) = (a.create_view(&Default::default()), b.create_view(&Default::default()), ms.create_view(&Default::default()));
        let n = 200u32;
        let run = |name: &str, f: &dyn Fn(&mut wgpu::CommandEncoder, u32)| {
            let mut best = f64::MAX;
            for _ in 0..8 {
                let mut enc = hw.dev.create_command_encoder(&Default::default());
                for i in 0..n {
                    f(&mut enc, i);
                }
                let t = std::time::Instant::now();
                let cb = enc.finish();
                best = best.min(t.elapsed().as_secs_f64() * 1e6 / n as f64);
                hw.q.submit([cb]);
                hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            println!("draw6 pass cost: {name}: {best:.1} us a pass at finish (best of 8 x {n})");
        };
        let pass = |enc: &mut wgpu::CommandEncoder, v: &wgpu::TextureView, resolve: Option<&wgpu::TextureView>| {
            drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("p"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: v, depth_slice: None, resolve_target: resolve, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })], ..Default::default() }));
        };
        run("empty, same target", &|e, _| pass(e, &av, None));
        run("empty, two targets in turn", &|e, i| pass(e, if i % 2 == 0 { &av } else { &bv }, None));
        run("MSAA 8, no resolve", &|e, _| pass(e, &msv, None));
        run("MSAA 8 with resolve", &|e, _| pass(e, &msv, Some(&av)));
        run("MSAA 8 with resolve, then a copy out of it", &|e, _| {
            pass(e, &msv, Some(&av));
            e.copy_texture_to_texture(a.as_image_copy(), b.as_image_copy(), wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 });
        });
    }

    /// DRAW-4 p.1: which Key fields change between neighbouring draws of one target (CPU only, no device).
    /// DL_DRAW_FIELDS=<dirs> cargo test --release -p dlhw draw4_keys -- --ignored --nocapture
    #[test]
    #[ignore]
    fn draw4_keys() {
        for (k, v) in [("DL_MSAA", "8"), ("DL_DRAW_MERGE", "1"), ("DL_PASS_MERGE", "1"), ("DL_SHADOW_ROV_SCALE", "any"), ("DL_HW_UNDER_ORDER", "1"), ("DL_HW_RESOLVE_SNAPSHOT", "1")] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
        for dir in fields() {
            let (cap, t) = field_capture(&dir, false);
            let frame = Hw::prepare(&cap, t, 3, 8);
            let draws = &frame.draws;
            let names = ["blend", "shadow_count", "ztst", "zw", "mask", "date", "samples", "tie"];
            let mut field_n = [0u32; 8];
            let mut changes = 0u32;
            let mut pairs: HashMap<String, u32> = HashMap::new();
            let mut combo: HashMap<String, u32> = HashMap::new();
            let mut keys: HashMap<Key, u32> = HashMap::new();
            for k in 1..draws.len() {
                let (a, b) = (&draws[k - 1], &draws[k]);
                *keys.entry(b.key).or_default() += 1;
                if a.fbp != b.fbp || a.shadow_rov || b.shadow_rov {
                    continue;
                }
                if a.key == b.key && (a.tie != 0) == (b.tie != 0) {
                    continue;
                }
                changes += 1;
                let d = [a.key.blend != b.key.blend, a.key.shadow_count != b.key.shadow_count, a.key.ztst != b.key.ztst, a.key.zw != b.key.zw,
                    a.key.mask != b.key.mask, a.key.date != b.key.date, a.key.samples != b.key.samples, (a.tie != 0) != (b.tie != 0)];
                let mut c = String::new();
                for (i, &x) in d.iter().enumerate() {
                    if x {
                        field_n[i] += 1;
                        c += names[i];
                        c += "+";
                    }
                }
                *combo.entry(c).or_default() += 1;
                *pairs.entry(format!("{:?}/{} inst{} -> {:?}/{} inst{}", a.key, a.tie != 0, a.inst, b.key, b.tie != 0, b.inst)).or_default() += 1;
            }
            let dates: Vec<String> = draws.iter().filter(|d| d.key.date != 0).map(|d| format!("{:.0}x{:.0}", d.bb[2] - d.bb[0], d.bb[3] - d.bb[1])).collect();
            println!("   DATE draws (box, GS px): {dates:?}");
            let inst1 = draws.iter().filter(|d| d.inst == 1).count();
            println!("== {dir}: {} draws ({} ties, {inst1} AFAIL inst 1), {} distinct keys, {changes} key changes between same-target neighbours", draws.len(), draws.iter().filter(|d| d.tie != 0).count(), keys.len());
            for (i, n) in field_n.iter().enumerate() {
                println!("   {:>12}: {n}", names[i]);
            }
            let mut v: Vec<_> = combo.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            for (c, n) in v.iter().take(8) {
                println!("   combo {c}: {n}");
            }
            let mut v: Vec<_> = pairs.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            for (c, n) in v.iter().take(12) {
                println!("   {n:>5} {c}");
            }
        }
    }

    #[test]
    #[ignore]
    fn merge_keeps_sequence() {
        for dir in fields() {
            let (cap, t) = field_capture(&dir, false);
            let frame = Hw::prepare(&cap, t, 3, 8);
            let (mut draws, mut barriers) = (frame.draws.clone(), frame.barriers.clone());
            let merged = draw_merge::merge_draws(&mut draws, &mut barriers, |d| d.tex >= -1);
            assert_eq!(flat(&frame.draws), flat(&draws), "{dir}");
            assert_eq!(barriers.len(), frame.barriers.len());
            println!("{dir}: {} draws -> {} ({merged} merged), sequence of {} vertices / tie batches identical", frame.draws.len(), draws.len(), flat(&draws).len());
        }
    }

    #[test]
    #[ignore]
    fn field_draw_stats() {
        std::env::set_var("DL_DRAW_STATS", "1");
        if std::env::var_os("DL_MSAA").is_none() {
            std::env::set_var("DL_MSAA", "8");
        }
        let modes: Vec<&str> = std::env::var("DL_DRAW_MODES").map(|v| v.split(',').map(|s| if s == "1" { "1" } else { "0" }).collect()).unwrap_or(vec!["0", "1"]);
        let caps: Vec<(String, Capture, Target)> = fields().into_iter().map(|d| { let (c, t) = field_capture(&d, true); (d, c, t) }).collect();
        let mut pictures: Vec<Vec<Vec<[u8; 4]>>> = Vec::new();
        for mode in &modes {
            std::env::set_var("DL_DRAW_MERGE", mode);
            let Some(mut hw) = Hw::new() else { panic!("no device with DL_DRAW_MERGE={mode}") };
            let mut shots = Vec::new();
            for (dir, cap, t) in &caps {
                let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                let (same, any) = merge_potential(&frame.draws, &frame.barriers);
                let ties = frame.draws.iter().filter(|d| d.tie != 0).count();
                println!("== DL_DRAW_MERGE={mode} {dir}: target {:#x}, {} prims, {} textures, {} draws ({ties} ties), barriers {}; merging leaves same-tex {same}, any-tex {any}",
                    t.fbp, cap.prims.len(), cap.textures.len(), frame.draws.len(), frame.barriers.len());
                let mut ms = Vec::new();
                for k in 0..14 {
                    let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                    let t0 = std::time::Instant::now();
                    hw.render_prepared(cap, frame, None, false);
                    let total = t0.elapsed().as_secs_f32() * 1e3;
                    hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if k >= 4 {
                        let s = &hw.stats;
                        ms.push([total, s.ms_tex, s.ms_render_setup, (s.ms_gpu - s.ms_render_setup - s.ms_encoder_finish - s.ms_submit).max(0.0), s.ms_encoder_finish, s.ms_submit]);
                    }
                }
                let med = |i: usize| { let mut v: Vec<f32> = ms.iter().map(|m| m[i]).collect(); v.sort_by(f32::total_cmp); v[v.len() / 2] };
                println!("   render_prepared {:.2} ms (tex {:.2}, gpuenc: setup {:.2} record {:.2} finish {:.2} submit {:.2}), median of {}",
                    med(0), med(1), med(2), med(3), med(4), med(5), ms.len());
                println!("   {}", hw.diag());
                let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                shots.push(hw.render_prepared(cap, frame, None, true).unwrap_or_default());
                assert!(!hw.failed.load(std::sync::atomic::Ordering::Relaxed), "GPU error with DL_DRAW_MERGE={mode}");
            }
            pictures.push(shots);
        }
        if pictures.len() == 2 {
            for (k, (dir, _, _)) in caps.iter().enumerate() {
                let (a, b) = (&pictures[0][k], &pictures[1][k]);
                let diff: Vec<i32> = a.iter().zip(b).map(|(x, y)| (0..4).map(|c| (x[c] as i32 - y[c] as i32).abs()).max().unwrap()).collect();
                let n = diff.iter().filter(|&&d| d != 0).count();
                println!("picture {dir}: {} px, {n} differ, max {}", a.len(), diff.iter().max().copied().unwrap_or(0));
                assert_eq!(a.len(), b.len());
                assert_eq!(n, 0, "{dir}: the merged path must draw the same picture");
            }
        }
    }

    /// DRAW-2: DL_PASS_MERGE=0 against 1 (with DL_DRAW_MERGE=1, DL_HW_UNDER_ORDER=1 as replay.ps1 runs the game): timings,
    /// GPU timestamps (DL_GPU_TIMING=1) and the picture difference.
    /// DL_DRAW_FIELDS=<dirs> cargo test --release -p dlhw pass_merge -- --ignored --nocapture
    #[test]
    #[ignore]
    fn pass_merge() {
        std::env::set_var("DL_DRAW_STATS", "1");
        std::env::set_var("DL_DRAW_MERGE", "1");
        for (k, v) in [("DL_MSAA", "8"), ("DL_HW_UNDER_ORDER", "1"), ("DL_GPU_TIMING", "1")] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
        let caps: Vec<(String, Capture, Target)> = fields().into_iter().map(|d| { let (c, t) = field_capture(&d, true); (d, c, t) }).collect();
        // one device per run, the same sequence of renders in each (targets keep earlier fields' pictures)
        let mut shots: Vec<Vec<Vec<[u8; 4]>>> = Vec::new();
        for mode in ["0", "0", "1"] {
            std::env::set_var("DL_PASS_MERGE", mode);
            let Some(mut hw) = Hw::new() else { panic!("no device") };
            let mut run = Vec::new();
            for (dir, cap, t) in &caps {
                let mut ms = Vec::new();
                for k in 0..14 {
                    let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                    let t0 = std::time::Instant::now();
                    hw.render_prepared(cap, frame, None, false);
                    let total = t0.elapsed().as_secs_f32() * 1e3;
                    hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if k >= 4 {
                        ms.push([total, hw.gts.as_ref().map_or(0.0, |g| g.last.total)]);
                    }
                }
                let med = |i: usize| { let mut v: Vec<f32> = ms.iter().map(|m| m[i]).collect(); v.sort_by(f32::total_cmp); v[v.len() / 2] };
                println!("== DL_PASS_MERGE={mode} {dir}: render_prepared {:.2} ms, GPU {:.2} ms (median of {})", med(0), med(1), ms.len());
                println!("   {}", hw.diag());
                let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                run.push(hw.render_prepared(cap, frame, None, true).unwrap_or_default());
                assert!(!hw.failed.load(std::sync::atomic::Ordering::Relaxed), "GPU error");
            }
            shots.push(run);
        }
        for (k, (dir, _, _)) in caps.iter().enumerate() {
            for (m, what) in [(1, "old path again"), (2, "DL_PASS_MERGE=1")] {
                let diff: Vec<i32> = shots[0][k].iter().zip(&shots[m][k]).map(|(x, y)| (0..4).map(|c| (x[c] as i32 - y[c] as i32).abs()).max().unwrap()).collect();
                let n = diff.iter().filter(|&&d| d != 0).count();
                let n8 = diff.iter().filter(|&&d| d > 8).count();
                println!("picture {dir}, {what} vs old path: {} px, {n} differ ({n8} by more than 8), max {}", diff.len(), diff.iter().max().copied().unwrap_or(0));
            }
        }
    }

    /// DRAW-3: shadow volumes through the ROV path at render scale 3 (DL_SHADOW_ROV_SCALE=any) against the old scale-3 path
    /// and against scale 2 (the reference look). Every mode on its own device. Prints passes, ROV runs, timings, why
    /// alpha-only self-textured draws were not taken as volumes, and the picture difference of old and new scale 3;
    /// DL_SHADOW_OUT=<dir> also writes each picture as <mode>_<field>.ppm.
    /// DL_DRAW_FIELDS=<dirs> [DL_SHADOW_MODES=s2,s3,s3any,s1any,s3slow] cargo test --release -p dlhw shadow_scale -- --ignored --nocapture
    #[test]
    #[ignore]
    fn shadow_scale() {
        std::env::set_var("DL_DRAW_STATS", "1");
        for (k, v) in [("DL_MSAA", "8"), ("DL_GPU_TIMING", "1")] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
        let caps: Vec<(String, Capture, Target)> = fields().into_iter().map(|d| { let (c, t) = field_capture(&d, true); (d, c, t) }).collect();
        let out = std::env::var("DL_SHADOW_OUT").ok();
        let modes: Vec<String> = std::env::var("DL_SHADOW_MODES").map(|v| v.split(',').map(str::to_owned).collect())
            .unwrap_or(vec!["s2".into(), "s3".into(), "s3any".into()]);
        let mut shots: HashMap<String, Vec<Vec<[u8; 4]>>> = HashMap::new();
        for mode in &modes {
            let scale: u32 = mode[1..2].parse().unwrap();
            std::env::set_var("DL_SHADOW_ROV", if mode.ends_with("slow") { "0" } else { "1" });
            if mode.ends_with("any") { std::env::set_var("DL_SHADOW_ROV_SCALE", "any") } else { std::env::remove_var("DL_SHADOW_ROV_SCALE") }
            let Some(mut hw) = Hw::new() else { panic!("no device") };
            let mut run = Vec::new();
            for (dir, cap, t) in &caps {
                let frame = Hw::prepare(cap, *t, scale, hw.sample_count());
                let mut why: std::collections::BTreeMap<&str, usize> = Default::default();
                let size = [t.w * scale, t.h * scale];
                for d in &frame.draws {
                    let r = shadow_volume_check(d, &frame.vertices, cap, *t, size, scale);
                    let k = match r { Ok(()) => "ok", Err(e) => e };
                    if k != "not" {
                        if k != "ok" && !why.contains_key(k) {
                            let st = &cap.states[(draw_st(d, &frame.vertices, &frame.ties) / 2) as usize];
                            println!("   rejected ({k}): inst {} tie {} n {} key {:?} prim {:#x}", d.inst, d.tie, d.n, d.key, st[0]);
                        }
                        *why.entry(k).or_default() += 1;
                    }
                }
                let mut ms = Vec::new();
                for k in 0..14 {
                    let frame = Hw::prepare(cap, *t, scale, hw.sample_count());
                    let t0 = std::time::Instant::now();
                    hw.render_prepared(cap, frame, None, false);
                    let total = t0.elapsed().as_secs_f32() * 1e3;
                    hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if k >= 4 {
                        let s = &hw.stats;
                        ms.push([total, s.ms_build, s.ms_gpu, hw.gts.as_ref().map_or(0.0, |g| g.last.total)]);
                    }
                }
                let med = |i: usize| { let mut v: Vec<f32> = ms.iter().map(|m| m[i]).collect(); v.sort_by(f32::total_cmp); v[v.len() / 2] };
                println!("== {mode} {dir}: render_prepared {:.2} ms, build {:.2}, gpuenc {:.2}, GPU {:.2} (median of {}); candidate draws {why:?}",
                    med(0), med(1), med(2), med(3), ms.len());
                println!("   {}", hw.diag());
                let frame = Hw::prepare(cap, *t, scale, hw.sample_count());
                let px = hw.render_prepared(cap, frame, None, true).unwrap_or_default();
                assert!(!hw.failed.load(std::sync::atomic::Ordering::Relaxed), "GPU error in {mode}");
                if let Some(out) = &out {
                    let w = (t.w * scale) as usize;
                    let h = px.len() / w.max(1);
                    let p = std::path::Path::new(dir);
                    let name = format!("{}_{}", p.parent().and_then(|q| q.file_name()).unwrap_or_default().to_string_lossy(), p.file_name().unwrap().to_string_lossy());
                    let mut b = format!("P6\n{w} {h}\n255\n").into_bytes();
                    b.extend(px.iter().flat_map(|p| [p[0], p[1], p[2]]));
                    std::fs::write(format!("{out}/{mode}_{name}.ppm"), b).unwrap();
                }
                run.push(px);
            }
            shots.insert(mode.clone(), run);
        }
        std::env::remove_var("DL_SHADOW_ROV_SCALE");
        if let (Some(a), Some(b)) = (shots.get("s3"), shots.get("s3any")) {
            for (k, (dir, _, _)) in caps.iter().enumerate() {
                let diff: Vec<i32> = a[k].iter().zip(&b[k]).map(|(x, y)| (0..4).map(|c| (x[c] as i32 - y[c] as i32).abs()).max().unwrap()).collect();
                let n = diff.iter().filter(|&&d| d != 0).count();
                let n8 = diff.iter().filter(|&&d| d > 8).count();
                println!("picture {dir}, s3any vs s3: {} px, {n} differ ({n8} by more than 8), max {}", diff.len(), diff.iter().max().copied().unwrap_or(0));
            }
        }
    }

    /// DRAW-2: a texture array already full of live textures that this field does not use (Torval past ~4100 cached
    /// textures). Modes: old path; array with slots kept (DL_DRAW_EVICT=0, DRAW-1); array with eviction. The picture must
    /// equal the old path's; prints timings and the array binds / slotless draws per field.
    /// DL_DRAW_FIELDS=<window-capture dirs> DL_DRAW_PREFILL=4000 cargo test --release -p dlhw slot_overflow -- --ignored --nocapture
    #[test]
    #[ignore]
    fn slot_overflow() {
        std::env::set_var("DL_DRAW_STATS", "1");
        if std::env::var_os("DL_MSAA").is_none() {
            std::env::set_var("DL_MSAA", "8");
        }
        let prefill: usize = std::env::var("DL_DRAW_PREFILL").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
        let caps: Vec<(String, Capture, Target)> = fields().into_iter().map(|d| { let (c, t) = field_capture(&d, true); (d, c, t) }).collect();
        let mut pictures: Vec<Vec<Vec<[u8; 4]>>> = Vec::new();
        for (mode, evict) in [("0", "1"), ("1", "0"), ("1", "1")] {
            std::env::set_var("DL_DRAW_MERGE", mode);
            std::env::set_var("DL_DRAW_EVICT", evict);
            let Some(mut hw) = Hw::new() else { panic!("no device") };
            let _hold = hw.merge.as_mut().map(|m| m.fill(&hw.dev, &hw.bgl1, prefill));
            let mut shots = Vec::new();
            for (dir, cap, t) in &caps {
                let mut ms = Vec::new();
                for k in 0..14 {
                    let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                    let t0 = std::time::Instant::now();
                    hw.render_prepared(cap, frame, None, false);
                    let total = t0.elapsed().as_secs_f32() * 1e3;
                    hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if k >= 4 {
                        let s = &hw.stats;
                        ms.push([total, s.ms_tex, s.ms_gpu, s.ms_encoder_finish]);
                    }
                }
                let med = |i: usize| { let mut v: Vec<f32> = ms.iter().map(|m| m[i]).collect(); v.sort_by(f32::total_cmp); v[v.len() / 2] };
                println!("== DL_DRAW_MERGE={mode} DL_DRAW_EVICT={evict} prefill {prefill} {dir}: {} textures; render_prepared {:.2} ms (tex {:.2}, gpu {:.2}, finish {:.2}), median of {}",
                    cap.textures.len(), med(0), med(1), med(2), med(3), ms.len());
                println!("   {}", hw.diag());
                let frame = Hw::prepare(cap, *t, 3, hw.sample_count());
                shots.push(hw.render_prepared(cap, frame, None, true).unwrap_or_default());
                assert!(!hw.failed.load(std::sync::atomic::Ordering::Relaxed), "GPU error");
            }
            pictures.push(shots);
        }
        for m in 1..pictures.len() {
            for (k, (dir, _, _)) in caps.iter().enumerate() {
                let (a, b) = (&pictures[0][k], &pictures[m][k]);
                let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
                println!("picture mode {m} vs old path {dir}: {} px, {n} differ", a.len());
                assert_eq!(n, 0, "{dir}: mode {m} must draw the old path's picture");
            }
        }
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
        Self::try_window(win, None, None, &mut None).map_err(|e| eprintln!("hw: startup failed: {e}")).ok()
    }

    /// The caller keeps the Win32 window alive until the render thread stops.
    /// No unsafe Send wrapper is needed: Hw itself must satisfy Send.
    /// With the GPU check on (DL_GPU_CHECK unset or not 0) the modes are tried in order and the first one that draws the
    /// self-check scene right is kept (gpu_check.rs); explicit WGPU_BACKEND / DL_MSAA / DL_SHADOW_ROV are only checked.
    pub fn window_with_fallback(mut target: impl FnMut() -> wgpu::SurfaceTargetUnsafe) -> Option<Hw> {
        if !gpu_check::enabled() {
            return Self::window_fixed(&mut target);
        }
        if !gpu_check::explicit() {
            return gpu_check::pick(&mut target);
        }
        let mut hw = Self::window_fixed(&mut target);
        if let Some(h) = hw.as_mut() {
            gpu_check::verify_explicit(h);
        }
        hw
    }

    fn window_fixed(target: &mut dyn FnMut() -> wgpu::SurfaceTargetUnsafe) -> Option<Hw> {
        // DX12 unless WGPU_BACKEND asks otherwise: with every backend open wgpu picks Vulkan, which has no ROV shadows here.
        let primary = if cfg!(target_os = "windows") && std::env::var_os("WGPU_BACKEND").is_none() { wgpu::Backends::DX12 }
            else { wgpu::InstanceDescriptor::new_without_display_handle_from_env().backends };
        let mut selected = None;
        match Self::try_window(Some(target()), Some(primary), None, &mut selected) {
            Ok(hw) => return Some(hw),
            Err(e) => eprintln!("hw: requested graphics failed: {e}"),
        }
        for backend in fallback_backends(primary, selected) {
            eprintln!("hw: trying {backend:?} without ROV/MSAA");
            match Self::try_window(Some(target()), Some(backend), Some(gpu_check::Mode::simple(backend)), &mut selected) {
                Ok(hw) => return Some(hw),
                Err(e) => eprintln!("hw: fallback {backend:?} failed: {e}"),
            }
        }
        eprintln!("hw: GPU startup exhausted; using software GS");
        None
    }

    /// `mode`: MSAA and ROV as that mode says; None: as DL_MSAA / DL_SHADOW_ROV (or the defaults) say.
    fn try_window(win: Option<wgpu::SurfaceTargetUnsafe>, backend: Option<wgpu::Backends>, mode: Option<gpu_check::Mode>, selected: &mut Option<wgpu::Backend>) -> Result<Hw, String> {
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
            force_fallback_adapter: gpu_check::warp(),
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("adapter: {e}"))?;
        *selected = Some(ad.get_info().backend);
        eprintln!("hw: adapter {:?} ({:?})", ad.get_info().name, ad.get_info().backend);
        let windowed = surface.is_some();
        let requested = if mode.is_some_and(|m| !m.msaa()) { 1 } else { std::env::var("DL_MSAA").ok().and_then(|v| v.parse::<u32>().ok())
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
        let request_rov = match mode {
            Some(m) => m.rov(),
            None => std::env::var_os("DL_SHADOW_ROV").is_none_or(|v| v == "1"),
        };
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
        if windowed && pipe_cache::wants_driver_cache(&ad) {
            required_features |= wgpu::Features::PIPELINE_CACHE;
        }
        eprintln!("hw: MSAA {samples}x (requested {requested}x)");
        // DL_DRAW_MERGE: a non-uniformly indexed texture array; without it the old path, unchanged
        let merge_dev = draw_merge::requested() && draw_merge::supported(&ad);
        if draw_merge::requested() && !merge_dev {
            eprintln!("hw: draw merge unavailable (texture binding arrays: {:?}, elements {}): old path", ad.features() & draw_merge::features(), ad.limits().max_binding_array_elements_per_shader_stage);
        }
        let mut required_limits = wgpu::Limits::default();
        // DL_DRAW6_FULL_ARRAY=1 (probe): all 4096 views bound, as on adapters without partly bound arrays
        let merge_partial = merge_dev && !draw_merge::partial(&ad).is_empty() && !std::env::var_os("DL_DRAW6_FULL_ARRAY").is_some_and(|v| v == "1");
        if merge_dev {
            required_features |= draw_merge::features() | draw_merge::partial(&ad);
            required_limits.max_binding_array_elements_per_shader_stage = draw_merge::SLOTS;
        }
        // DRAW-2 (DL_GPU_TIMING=1): pass timestamps
        if gpu_timing::requested() {
            if ad.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                required_features |= wgpu::Features::TIMESTAMP_QUERY;
            } else {
                eprintln!("hw: DL_GPU_TIMING: the adapter has no timestamp queries");
            }
        }
        let (dev, q) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("hw gs"), required_features, required_limits, ..Default::default() })).map_err(|e| format!("device: {e}"))?;
        let failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let failure_wake: Arc<std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>> = Arc::new(std::sync::OnceLock::new());
        let errors = failed.clone();
        let wake = failure_wake.clone();
        dev.on_uncaptured_error(Arc::new(move |e| {
            if !errors.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("hw: unrecoverable GPU error: {e}; restart required (GS VRAM cannot be migrated live)");
            }
            gpu_check::note_error(format!("GPU error: {e}"));
            if let Some(wake) = wake.get() { wake(); }
        }));
        let lost = failed.clone();
        let wake = failure_wake.clone();
        dev.set_device_lost_callback(move |reason, message| {
            if reason != wgpu::DeviceLostReason::Destroyed {
                if !lost.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("hw: device lost: {reason:?}: {message}; restart required");
                }
                gpu_check::note_error(format!("device lost: {reason:?}: {message}"));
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
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hw.wgsl"), source: wgpu::ShaderSource::Wgsl(hw_wgsl()) });
        let bgl0 = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hw states"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    // the vertex stage too: a tween draw moves texture coordinates by the state (hw.wgsl vs)
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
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
                aniso_sampler_entry(3),
                aniso_sampler_entry(4),
                aniso_sampler_entry(5),
                aniso_sampler_entry(6),
                // DL_TWEEN: hw.wgsl Tw
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let bgl1 = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hw texture"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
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
        let merge = merge_dev.then(|| draw_merge::Merge::new(&dev, &hw_wgsl(), &bgl0, &bgl1, dummy_view.clone(), merge_partial)).flatten();
        if merge_dev {
            eprintln!("hw: draw merge {}", if merge.is_some() { if merge_partial { "on (texture array, partly bound)" } else { "on (texture array of 4096)" } } else { "off: shader transform failed" });
        }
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
        let aniso_samplers = [(true, true), (true, false), (false, true), (false, false)].map(|(ru, rv)| {
            let mode = |repeat: bool| if repeat { wgpu::AddressMode::Repeat } else { wgpu::AddressMode::ClampToEdge };
            dev.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("hw aniso"),
                address_mode_u: mode(ru),
                address_mode_v: mode(rv),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: anisotropy as u16,
                ..Default::default()
            })
        });
        let gts = gpu_timing::requested().then(|| gpu_timing::GpuTiming::new(&dev, &q)).flatten();
        let tw_off = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hw tween off"), contents: &[0u8; 80], usage: wgpu::BufferUsages::UNIFORM });
        let mut hw = Hw { gts, failed, failure_wake, movie: None, movie_active: false, movie_pipe: None, osd: None, osd_tex: None, osd_show: false, osd_blend: None, hero: None, hero_pass: Vec::new(), relight: None, relight_pass: None, anisotropy, samples, dev, q, module, layout, bgl0, bgl1, aniso_samplers, dummy_bg, view_uniforms: HashMap::new(), readback_pack: None, readback_pack_failed: false, ms_date_layout, instance: inst, window_handle, surface_recovery_attempted: false, surface: Arc::new(std::sync::Mutex::new(surface.map(|s| (s, None)))), repeat: None, field_camera: None, rp_field: 0, rp_mask: [0; 8], rp_hz: 59.94, rp: None, retained: None, adapter: ad, pipes: HashMap::new(), pipe_warm: None, texs: HashMap::new(), hd_texs: HashMap::new(), hd_pack: hd_textures::Pack::from_env(), hd_pngs: hd_textures::PngCache::new(), hd_async: std::env::var_os("DL_HD_ASYNC").is_some_and(|v| v == "1").then(hd_textures::AsyncLoader::new), hd_pending: HashSet::new(), frame: 0, targets: HashMap::new(), main_fbp: 0, date_pipes: HashMap::new(), ms_load: None, ms_resolve: None, shadow_rov, zcopy: None, blit: None, stats: Stats::default(), tie: None, merge, class_warm: None, tw_off, tw_targets: HashMap::new(), tw_hero: None, tw_relight: None, tw_stats: Stats::default(), tw_world_only: false };
        if windowed && pipe_cache::enabled() {
            let b = pipe_cache::Builder { dev: hw.dev.clone(), layout: hw.layout.clone(), module: hw.module.clone(), anisotropy: hw.anisotropy, cache: None };
            // DRAW-6: the texture-array and tie pipelines are listed and warmed too (their layouts made now, not at the first
            // field with ties)
            hw.ensure_tie_gpu();
            let builders = hw.kind_builders(&b);
            hw.pipe_warm = Some(pipe_cache::Warm::start(&hw.dev, &hw.adapter, samples, builders, build_pipeline_kind));
        }
        hw.ensure_pipeline(Key { blend: None, shadow_count: false, ztst: 1, zw: true, mask: 15, date: 0, samples, nd: false, cls: 0 });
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
            let started = std::time::Instant::now();
            let b = pipe_cache::Builder { dev: self.dev.clone(), layout: self.layout.clone(), module: self.module.clone(), anisotropy: self.anisotropy, cache: self.pipe_warm.as_ref().and_then(|w| w.cache().cloned()) };
            let p = build_pipeline(&b, k);
            report_render_compile(pipe_cache::PK_MAIN, k, started);
            if let Some(w) = &mut self.pipe_warm { w.met(k, pipe_cache::PK_MAIN); }
            self.pipes.insert(k, p);
        }
    }

    /// The native-tie GPU state (and its texture-array layout with DL_DRAW_MERGE), made once.
    fn ensure_tie_gpu(&mut self) {
        if self.tie.is_none() {
            self.tie = Some(tie_pass::TieGpu::new(&self.dev, &self.bgl0, &self.bgl1));
        }
        if let (Some(tg), Some(m)) = (&mut self.tie, &self.merge) {
            tg.enable_merge(&self.dev, &self.bgl0, &m.bgl, &self.bgl1);
        }
    }

    /// The builder of each pipeline kind (pipe_cache::PK_*) from the main one `b`; None where that kind's layout is not made.
    fn kind_builders(&self, b: &pipe_cache::Builder) -> [Option<pipe_cache::Builder>; pipe_cache::KINDS] {
        let with = |b: &pipe_cache::Builder, layout: &wgpu::PipelineLayout| pipe_cache::Builder { layout: layout.clone(), ..b.clone() };
        let arr = self.merge.as_ref().map(|m| m.builder(b));
        let tie = self.tie.as_ref().map(|t| with(b, &t.layout));
        let tie_m = match (&arr, self.tie.as_ref().and_then(|t| t.m.as_ref())) {
            (Some(a), Some(m)) => Some(with(a, &m.layout)),
            _ => None,
        };
        [Some(b.clone()), arr, tie, tie_m]
    }

    /// A pipeline compiled off the render thread (warm-up or class thread) into its kind's table; an existing one stays.
    fn take_pipe(&mut self, k: Key, kind: u8, p: wgpu::RenderPipeline) {
        match kind {
            pipe_cache::PK_MAIN => { self.pipes.entry(k).or_insert(p); }
            pipe_cache::PK_ARR => if let Some(m) = &mut self.merge { m.pipes.entry(k).or_insert(p); },
            pipe_cache::PK_TIE => if let Some(t) = &mut self.tie { t.pipes.entry(k).or_insert(p); },
            _ => if let Some(m) = self.tie.as_mut().and_then(|t| t.m.as_mut()) { m.pipes.entry(k).or_insert(p); },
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
        ) + &if draw_stats_on() {
            let record = (s.ms_gpu - s.ms_render_setup - s.ms_encoder_finish - s.ms_submit).max(0.0);
            format!(" | draw-stats calls {} pipe {} tex {} sc {} fix {} g3 {} merged {} | could merge: same-tex {} any-tex {} | gpuenc setup {:.2} record {:.2} finish {:.2} submit {:.2} | array binds {} slotless tex {} draws {} evicted {}",
                s.calls, s.set_pipe, s.set_tex, s.set_sc, s.set_fix, s.set_g3, s.merged, s.merge_same, s.merge_any,
                s.ms_render_setup, record, s.ms_encoder_finish, s.ms_submit, s.set_arr, s.slot_miss, s.slot_miss_draws, s.slot_evict)
                + &format!(" | pass cuts end/upload/target/hero-relight/split/under/fb-read/date/blend {:?} | pass merge: no resolve {} rect resolves {}", s.cuts, s.lazy_passes, s.part_resolves)
                + &seg_line(&s.seg) + &format!(" | array views bound {}", s.arr_bound)
        } else {
            String::new()
        } + &self.gts.as_ref().map_or(String::new(), |g| format!(" | {}", g.last))
    }

    /// Shader disk cache (DL_SHADER_CACHE=1, wgpu-hal): taken from disk, compiled, ms compiling, this run so far.
    pub fn shader_cache_counts() -> (u32, u32, f64) {
        #[cfg(windows)]
        {
            wgpu::hal::dx12::port_counters::shader_cache()
        }
        #[cfg(not(windows))]
        {
            (0, 0, 0.0)
        }
    }

    /// Convert captured GS primitives to GPU vertices and draw state without accessing the device.
    pub fn prepare(cap: &Capture, t: Target, scale: u32, samples: u32) -> PreparedFrame {
        let t0 = std::time::Instant::now();
        let mut stats = Stats::default();
        let align_shadow = std::env::var_os("DL_SHADOW_ALIGN").is_none_or(|v| v != "0");
        let count_shadow = std::env::var_os("DL_SHADOW_COUNT").is_some_and(|v| v != "0");
        let exact_shadow_feedback = std::env::var_os("DL_SHADOW_EXACT_FEEDBACK").is_some_and(|v| v == "1");
        let early_z = early_z_on();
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
        static RP_MASK_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let rp_mask_on = *RP_MASK_ON.get_or_init(|| std::env::var_os("DL_REPROJECT").is_some_and(|v| v == "1"));
        let mut rp_mask = if cap.hud_start.is_none() { [u32::MAX; 8] } else { [0u32; 8] };
        // The player usually occupies the centre foreground; retain it conservatively until a per-pixel hero mask exists.
        if rp_mask_on && cap.hud_start.is_some() {
            for y in 6..16 { for x in 5..11 { let bit = y * 16 + x; rp_mask[bit / 32] |= 1 << (bit % 32); } }
        }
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
        // DL_TWEEN: the main scene's Z unit (its first depth-tested state; 1 / 2^24 for a 24-bit Z buffer)
        let tw_inv_z = cap.states.iter().find_map(|st| {
            let c = ((st[0] >> 9) & 1) as usize;
            let (fr, zb, te) = (reg(st, 0x4c + c), reg(st, 0x4e + c), reg(st, 0x47 + c));
            ((fr & 0x1ff) as u32 == t.fbp && (te >> 16) & 1 != 0).then(|| match (zb >> 24) & 0xf { 0 => 1.0 / 4294967296.0, 1 => 1.0 / 16777216.0, _ => 1.0 / 65536.0 })
        }).unwrap_or(1.0 / 16777216.0);
        let tween = tween_on();
        let mut path1_at = 0usize;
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
        let sc_stat = std::env::var("DL_SC_STAT").ok().and_then(|v| v.parse::<u64>().ok());
        let radar_bezel = misplaced_radar_bezel(cap, t);
        let hud = hud_edges(cap, t, &radar_bezel);
        let hide_hud = hidden_hud(cap, t);
        let mut last_target_layout = [None; 512];
        let mut draw_state: Option<(u32, u64, DrawState)> = None;
        // native ties (tie_pass.rs): a marker draws its batch where it stands in the prims, with the GS state of that point
        let mut tie_draws: Vec<tie_pass::TieDraw> = Vec::new();
        let mut mi = 0usize;
        let mut tie_ns = 0u64;
        macro_rules! tie_marks {
            ($upto:expr) => {
                while mi < cap.tie_marks.len() && cap.tie_marks[mi].0 as usize <= $upto {
                    let tm = std::time::Instant::now();
                    let (mark_pi, si, b) = cap.tie_marks[mi];
                    mi += 1;
                    // DL_TWEEN: a tie is world geometry
                    let tie_tw = (tween && cap.hud_start.is_some_and(|h| (mark_pi as usize) < h)) as u8;
                    let Some(&batch) = cap.ties.batches.get(b as usize) else { continue };
                    let st = &cap.states[si as usize];
                    let at = st[0];
                    let c = ((at >> 9) & 1) as usize;
                    let frame = reg(st, 0x4c + c);
                    let fbp = (frame & 0x1ff) as u32;
                    let Some((tfbw, trows)) = target_sizes[fbp as usize] else {
                        stats.other_fb += 1;
                        continue;
                    };
                    let layout = ((frame >> 24) & 0x3f, (frame >> 16) & 0x3f);
                    if layout.0 > 1 {
                        stats.other_fb += 1;
                        continue;
                    }
                    let pscale = ts(fbp);
                    let (gw, gh) = ((tfbw * 64 * pscale) as f32, (trows * pscale) as f32);
                    let (test, zbuf, alpha, scissor, xyo) = (reg(st, 0x47 + c), reg(st, 0x4e + c), reg(st, 0x42 + c), reg(st, 0x40 + c), reg(st, 0x18 + c));
                    let (zmax, inv_z) = match (zbuf >> 24) & 0xf {
                        0 => (u32::MAX, 1.0 / 4294967296.0f64),
                        1 => (0x00ff_ffff, 1.0 / 16777216.0),
                        _ => (0xffff, 1.0 / 65536.0),
                    };
                    let tme = at & 0x10 != 0;
                    let tex = if tme { cap.state_tex[si as usize].max(-1) } else { -1 };
                    if tme && tex >= 0 {
                        let t0 = &cap.textures[tex as usize];
                        let mx = (t0.levels.len() as u32).min(32 - t0.levels[0].0.max(t0.levels[0].1).max(1).leading_zeros()) - 1;
                        for k in 0..2 {
                            let fl = &mut sts[si as usize * 2 + k].0[0];
                            if (*fl >> 22) & 7 > mx {
                                *fl = (*fl & !(7 << 22)) | (mx << 22);
                            }
                        }
                    }
                    last_target_layout[fbp as usize] = Some(layout);
                    if draw_state.as_ref().is_none_or(|(previous, sc, _)| *previous != si || *sc != scissor) {
                        draw_state = Some((si, scissor, DrawState::new(at, frame, test, zbuf, alpha, scissor)));
                    }
                    let state = &draw_state.as_ref().unwrap().2;
                    if shader_blend(state.blend) {
                        let flags = (1 << 16) | (((reg(st, 0x46) & 1) as u32) << 17) | (((reg(st, 0x49) & 1) as u32) << 18);
                        sts[si as usize * 2].0[11] |= flags;
                        sts[si as usize * 2 + 1].0[11] |= flags;
                    }
                    if let Some((_, d)) = pend.take() {
                        draws.push(d);
                    }
                    // the whole target: snapshot and feedback logic stay conservative around a tie draw
                    let bb = [0.0, 0.0, (tfbw * 64) as f32, trows as f32];
                    let f = |x: f32| x.to_bits();
                    for &(inv, zw, mask) in &state.passes[..state.pass_count] {
                        let samples = if fbp == t.fbp { samples } else { 1 };
                        let nd = early_z && zw && !state.discards(inv);
                        let key = Key { blend: state.blend, shadow_count: false, ztst: state.ztst, zw, mask, date: state.date, samples, nd, cls: 0 };
                        let params = [si * 2 + inv, zmax, 0, 0, f((xyo & 0xffff) as f32), f(((xyo >> 32) & 0xffff) as f32), f(pscale as f32), f(inv_z as f32), f(2.0 / gw), f(2.0 / gh), 0, 0];
                        tie_draws.push(tie_pass::TieDraw { batch, params });
                        draws.push(Draw { key, tex, sc: state.sc, fix: state.fix, first: 0, n: 0, inst: inv, bb, fbp, under: false, reorder_under: false, shadow_rov: false, multi_tex: false, tie: tie_draws.len() as u32, st_lo: si as u32, st_hi: si as u32, tw: tie_tw });
                    }
                    tie_ns += tm.elapsed().as_nanos() as u64;
                }
            };
        }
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
            tie_marks!(pi);
            if hide_hud.get(pi).copied().unwrap_or(false) {
                continue;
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
            let mut vs = vs;
            let mut scissor = reg(st, 0x40 + c);
            if let Some((a, k, boxed)) = hud.as_ref().and_then(|h| h.anchor(pi).map(|a| (a, h.k, h.menu.then_some(h.w).filter(|&w| a == w * 0.5)))) {
                let ax = move |x: f32| a + (x - a) * k;
                let dx = hud.as_ref().and_then(|h| h.shift(pi));
                for v in vs.iter_mut() {
                    let x = (v.x as f32 - ofx) / 16.0;
                    v.x = (ofx + dx.map_or_else(|| ax(x), |d| x + d) * 16.0).round().clamp(0.0, 65535.0) as u16;
                }
                // a panel's scissor (the radar) moves with it. In a menu the narrowed pieces keep to the 4:3 box, as the
                // screen's edge clipped them on the PS2: the vendor's animated lines lie beyond it (x -43 and past 512)
                // and showed beside the menu (DL_MENU_CLIP=0: not clipped)
                static CLIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let boxed = boxed.filter(|_| *CLIP.get_or_init(|| std::env::var_os("DL_MENU_CLIP").is_none_or(|v| v != "0")));
                let (x0, x1) = ((scissor & 0x7ff) as f32, ((scissor >> 16) & 0x7ff) as f32);
                if boxed.is_some() || x0 > 0.0 || x1 + 1.0 < tfbw as f32 * 64.0 {
                    let (mut nx0, mut nx1) = (ax(x0).round().max(0.0), (ax(x1 + 1.0).round() - 1.0).max(0.0));
                    if let Some(w) = boxed {
                        nx0 = nx0.max(ax(0.0).round());
                        nx1 = nx1.min(ax(w).round() - 1.0);
                    }
                    scissor = (scissor & !0x07ff_07ff) | (nx0 as u64 & 0x7ff) | (nx1 as u64 & 0x7ff) << 16;
                }
            }
            // debug: DL_SC_STAT=1 prints each scissor narrower than the target (x0..x1 of 512) with its prim count, every
            // 300 fields
            static SC_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let sc_n = if pi == 0 { SC_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) } else { SC_N.load(std::sync::atomic::Ordering::Relaxed) };
            if sc_stat.is_some_and(|m| sc_n >= m) && fbp == t.fbp {
                let (x0, x1) = ((scissor & 0x7ff) as u32, ((scissor >> 16) & 0x7ff) as u32);
                if x0 > 0 || x1 + 1 < t.w {
                    eprintln!("sc field {} prim {pi} ty {ty} x {x0}..{x1} y {}..{} tme {}", sc_n, (scissor >> 32) & 0x7ff, (scissor >> 48) & 0x7ff, at & 0x10 != 0);
                }
                let n = if ty == 6 { 2 } else { 3 };
                let xy: Vec<(f32, f32)> = vs[..n].iter().map(|v| ((v.x as f32 - ofx) / 16.0, (v.y as f32 - ofy) / 16.0)).collect();
                if ty >= 3 && xy.iter().any(|p| (p.0 - 64.0).abs() < 0.6) && xy.iter().any(|p| p.0 > 80.0) {
                    eprintln!("x64 field {sc_n} prim {pi} ty {ty} state {si} tme {} tex0 {:#x} xy {xy:?}", at & 0x10 != 0, reg(st, 0x06 + c) & 0x3fff);
                }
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
            let twc = if tween {
                while path1_at < cap.path1.len() && cap.path1[path1_at].1 <= pi {
                    path1_at += 1;
                }
                let in_path1 = cap.path1.get(path1_at).is_some_and(|r| r.0 <= pi);
                let nv = if ty == 6 { 2 } else { 3 };
                let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
                for v in &vs[..nv] {
                    let (x, y) = ((v.x as f32 - ofx) / 16.0, (v.y as f32 - ofy) / 16.0);
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                }
                tween_class(in_path1, fbp == t.fbp, cap.hud_start.is_some_and(|h| pi < h), ty, (test >> 16) & 1 != 0 && (test >> 17) & 3 != 1,
                    (x1 - x0).max(0.0) * (y1 - y0).max(0.0), (tfbw * 64 * trows) as f32, tex == -(1000 + fbp as i32))
            } else {
                0
            };
            if rp_mask_on && cap.hud_start.is_some_and(|start| pi >= start) && fbp == t.fbp
                && !(at & 0x10 != 0 && tex0 & 0x3fff == u64::from(fbp * 32))
                && !(at & 0x40 != 0 && (alpha >> 4) & 3 == 1) {
                let mut bounds = [16i32, 16i32, -1i32, -1i32];
                for v in &verts[first as usize..] {
                    let x = (((v.pos[0] + 1.0) * 8.0).floor() as i32).clamp(0, 15);
                    let y = (((v.pos[1] + 1.0) * 8.0).floor() as i32).clamp(0, 15);
                    bounds = [bounds[0].min(x), bounds[1].min(y), bounds[2].max(x), bounds[3].max(y)];
                }
                if bounds[2] - bounds[0] < 12 && bounds[3] - bounds[1] < 12 {
                    for y in bounds[1]..=bounds[3] { for x in bounds[0]..=bounds[2] {
                        let bit = (y * 16 + x) as usize; rp_mask[bit / 32] |= 1 << (bit % 32);
                    } }
                }
            }
            if draw_state.as_ref().is_none_or(|(previous, sc, _)| *previous != si || *sc != scissor) {
                draw_state = Some((si, scissor, DrawState::new(at, frame, test, zbuf, alpha, scissor)));
            }
            let state = &draw_state.as_ref().unwrap().2;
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
                let nd = early_z && zw && !shadow_count && !state.discards(inv);
                let key = Key { blend, shadow_count, ztst, zw, mask, date, samples, nd, cls: 0 };
                // A shadow volume replaces alpha with a value sampled from the
                // current target. Overlapping triangles must see earlier writes.
                let ordered_alpha = exact_shadow_feedback && mask == 8 && tex == -(1000 + fbp as i32);
                if inv == 1 {
                    // the fail pass draws the same vertices as instance 1 (state entry 2 i + 1), once per run of the state
                    match pend.as_mut() {
                        Some((_, d)) if !reads_blend_dst && d.key == key && d.tex == tex && d.first + d.n == first && d.tw == twc
                            && (!ordered_alpha || !boxes_overlap(&d.bb, &bb, 1.0)) => {
                            d.n += n;
                            (d.st_lo, d.st_hi) = (d.st_lo.min(si as u32), d.st_hi.max(si as u32));
                            d.bb = [d.bb[0].min(bb[0]), d.bb[1].min(bb[1]), d.bb[2].max(bb[2]), d.bb[3].max(bb[3])];
                            d.under &= under;
                            d.reorder_under &= movable;
                        }
                        _ => {
                            if let Some((_, d)) = pend.take() {
                                draws.push(d);
                            }
                            pend = Some((si, Draw { key, tex, sc, fix, first, n, inst: 1, bb, fbp, under, reorder_under: movable, shadow_rov: false, multi_tex: false, tie: 0, st_lo: si as u32, st_hi: si as u32, tw: twc }));
                        }
                    }
                    continue;
                }
                let draws_len_gt_bar = draws.len() > bar;
                match draws.last_mut() {
                    Some(d) if !reads_blend_dst && draws_len_gt_bar && d.inst == 0 && d.tie == 0 && d.fbp == fbp && d.key == key && d.tex == tex && d.sc == sc && d.fix == fix && d.first + d.n == first && d.tw == twc
                        && (!ordered_alpha || !boxes_overlap(&d.bb, &bb, 1.0)) => {
                        d.n += n;
                        (d.st_lo, d.st_hi) = (d.st_lo.min(si as u32), d.st_hi.max(si as u32));
                        d.bb = [d.bb[0].min(bb[0]), d.bb[1].min(bb[1]), d.bb[2].max(bb[2]), d.bb[3].max(bb[3])];
                        d.under &= under;
                        d.reorder_under &= movable;
                    }
                    _ => draws.push(Draw { key, tex, sc, fix, first, n, inst: 0, bb, fbp, under, reorder_under: movable, shadow_rov: false, multi_tex: false, tie: 0, st_lo: si as u32, st_hi: si as u32, tw: twc }),
                }
            }
        }
        if cap.prims.len() < prim_limit {
            tie_marks!(usize::MAX);
        }
        if tie_ns > 0 {
            dlcore::gsfull::ties::PASS_NS.fetch_add(tie_ns, std::sync::atomic::Ordering::Relaxed);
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
        if rp_mask_on && cap.seq % 120 == 0 {
            eprintln!("reproject mask: field {} hud_start {:?}, {} / 256 tiles", cap.seq, cap.hud_start, rp_mask.iter().map(|n| n.count_ones()).sum::<u32>());
        }
        PreparedFrame {
            target: t, scale, stats, states: sts, palettes: cluts, vertices: verts, rp_mask, draws,
            dimensions: tdim, depth_remaps: zfix, barriers, limit: lim, show,
            share_snapshots: run_under, exact_snapshots: exact_under, reorder_feedback: reorder_under, native, ties: tie_draws, tw_inv_z,
        }
    }

    pub fn sample_count(&self) -> u32 {
        self.samples
    }

    pub fn render(&mut self, cap: &Capture, t: Target, init: Option<&[u32]>, scale: u32, readback: bool) -> Option<Vec<[u8; 4]>> {
        let frame = Self::prepare(cap, t, scale, self.samples);
        self.render_prepared(cap, frame, init, readback)
    }

    pub fn render_prepared(&mut self, cap: &Capture, mut frame: PreparedFrame, init: Option<&[u32]>, readback: bool) -> Option<Vec<[u8; 4]>> {
        self.render_frame(cap, &mut frame, init, readback, None)
    }

    /// DL_TWEEN: render_prepared keeping the frame for render_tween.
    pub fn render_prepared_mut(&mut self, cap: &Capture, frame: &mut PreparedFrame, init: Option<&[u32]>, readback: bool) -> Option<Vec<[u8; 4]>> {
        self.render_frame(cap, frame, init, readback, None)
    }

    /// DL_TWEEN=1 (TWEEN-1): `frame` (drawn already by render_prepared_mut) drawn again with the world moved by `f_px` (GS
    /// window pixels x, y, raw Z, 1 -> the same seen from another camera), into a second set of targets: the next field
    /// finds the GS buffers as the ordinary fields left them. HUD, full-screen effects and 2D stay (tween_class); the
    /// hero and soft shadows of the last ordinary field are drawn again. `init`: the tween main target's starting picture.
    pub fn render_tween(&mut self, cap: &Capture, frame: &mut PreparedFrame, f_px: &[[f64; 4]; 4], init: Option<&[u32]>, readback: bool) -> Option<Vec<[u8; 4]>> {
        let (t, scale) = (frame.target, frame.scale);
        let (gw, gh) = (t.fbw * 64 * scale, t.h * scale);
        let main_ndc = tween_ndc(f_px, gw, gh, scale, frame.tw_inv_z);
        let margin = tween_margin(f_px, t.w, t.h);
        if let Some(rov) = &self.shadow_rov {
            self.q.write_buffer(&rov.tw[1], 0, bytemuck::cast_slice(&tween_uniform(&main_ndc, [1.0, 0.0, gw as f32, gh as f32])));
        }
        let run = TweenRun { main_ndc, margin };
        std::mem::swap(&mut self.targets, &mut self.tw_targets);
        let stats = std::mem::take(&mut self.stats);
        let (main_fbp, rp_mask) = (self.main_fbp, self.rp_mask);
        let r = self.render_frame(cap, frame, init, readback, Some(&run));
        self.tw_stats = std::mem::replace(&mut self.stats, stats);
        std::mem::swap(&mut self.targets, &mut self.tw_targets);
        (self.main_fbp, self.rp_mask) = (main_fbp, rp_mask);
        r
    }

    fn render_frame(&mut self, cap: &Capture, frame: &mut PreparedFrame, init: Option<&[u32]>, readback: bool, tween: Option<&TweenRun>) -> Option<Vec<[u8; 4]>> {
        let (t, scale, stats, rp_mask, lim) = (frame.target, frame.scale, std::mem::take(&mut frame.stats), frame.rp_mask, frame.limit);
        let (run_under, exact_under, reorder_under) = (frame.share_snapshots, frame.exact_snapshots, frame.reorder_feedback);
        let (sts, cluts, verts, draws, barriers) = (&mut frame.states, &mut frame.palettes, &frame.vertices, &mut frame.draws, &mut frame.barriers);
        let (tdim, zfix, show, native, tie_draws) = (&frame.dimensions, &frame.depth_remaps, frame.show.as_deref(), &frame.native, &frame.ties);
        let ts = |f: u32| if native.contains(&f) { 1 } else { scale };
        let (w, h) = (t.w * scale, t.h * scale);
        self.stats = stats;
        self.rp_mask = rp_mask;
        // Draws reference the capture's dense texture indices.
        let mut gtex = vec![None; cap.textures.len()];
        let mut hd = vec![0; cap.textures.len()];
        let mut has_hd = false;
        let t1 = std::time::Instant::now();
        self.frame += 1;
        if let Some(w) = &mut self.pipe_warm {
            let mut got = Vec::new();
            w.poll(|k, kind, p| got.push((k, kind, p)));
            for (k, kind, p) in got {
                self.take_pipe(k, kind, p);
            }
        }
        if let Some(loader) = &mut self.hd_async { loader.begin_frame(self.frame); }
        for d in draws.iter() {
            let index = d.tex as usize;
            if d.tex >= 0 && gtex[index].is_none() {
                let t = &cap.textures[index];
                if !self.hd_pending.contains(&t.key) {
                    if let Some(e) = self.texs.get_mut(&t.key) {
                        e.1 = self.frame;
                        hd[index] = e.2;
                        has_hd |= e.2 != 0;
                        gtex[index] = Some(e.0.as_ref().clone());
                        continue;
                    }
                }
                if !self.texs.contains_key(&t.key) || self.hd_pending.contains(&t.key) {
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
                        self.hd_pending.remove(&t.key);
                        gtex[index] = Some(bg.as_ref().clone());
                        self.texs.insert(t.key, (bg, self.frame, hd_flags));
                        hd[index] = hd_flags;
                        has_hd = true;
                        continue;
                    }
                    let replacement = matched.and_then(|(_, path, rect)| {
                        let max_dimension = self.dev.limits().max_texture_dimension_2d.min(4096);
                        if let Some(loader) = &mut self.hd_async {
                            match loader.load(t.key, path, source, max_dimension, rect) {
                                hd_textures::AsyncResult::Pending => { self.hd_pending.insert(t.key); None }
                                hd_textures::AsyncResult::Failed => { self.hd_pending.remove(&t.key); None }
                                hd_textures::AsyncResult::Ready(levels) => { self.hd_pending.remove(&t.key); Some(levels) }
                            }
                        } else {
                            self.hd_pngs.load(path, source, max_dimension, rect)
                        }
                    });
                    if replacement.is_some() || !self.texs.contains_key(&t.key) {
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
                    if let Some(m) = &mut self.merge {
                        m.add(&bg, view.clone());
                    }
                    if let Some((key, _, _)) = matched.filter(|_| replacement.is_some()) {
                        self.hd_texs.insert(key.to_owned(), Arc::downgrade(&bg));
                    }
                    self.texs.insert(t.key, (bg, 0, if replacement.is_some() { hd_flags } else { 0 }));
                    self.stats.tex_uploads += 1;
                    }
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
        // forget textures unused for DL_TEX_KEEP_FIELDS fields (1800 = 30 s; was 120): a pause menu kept open for more
        // than 2 s dropped the whole level's textures and their HD replacements, and closing it re-uploaded and
        // re-decoded them all (~1 s at 12 FPS). Over 4096 textures the old 120-field rule applies.
        static KEEP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let keep = *KEEP.get_or_init(|| std::env::var("DL_TEX_KEEP_FIELDS").ok().and_then(|v| v.parse().ok()).unwrap_or(1800).max(1));
        let keep = if self.texs.len() > 4096 { keep.min(120) } else { keep };
        let f = self.frame;
        self.texs.retain(|key, e| f - e.1 < keep && (!self.hd_pending.contains(key) || f - e.1 < 120));
        self.hd_pending.retain(|key| self.texs.contains_key(key));
        // DL_DRAW_MERGE: the array slot of every texture of the field (u32::MAX: none, that texture's draws keep group 1)
        // and the state -> slot table the array shader reads (slot 0: the dummy, as the old path binds without a texture)
        let mut tex_slot = Vec::new();
        if let Some(m) = &mut self.merge {
            m.prune();
            tex_slot = (0..cap.textures.len()).map(|i| {
                gtex[i].as_ref().and_then(|_| self.texs.get(&cap.textures[i].key)).and_then(|e| m.slot(&e.0)).unwrap_or(u32::MAX)
            }).collect();
            let table: Vec<u32> = (0..sts.len()).map(|j| {
                let si = j / 2;
                let tme = cap.states.get(si).is_some_and(|st| st[0] & 0x10 != 0);
                match cap.state_tex.get(si) {
                    Some(&ti) if tme && ti >= 0 => tex_slot.get(ti as usize).copied().filter(|&s| s != u32::MAX).unwrap_or(0),
                    _ => 0,
                }
            }).collect();
            m.write_slots(&self.dev, &self.q, &table);
            self.stats.slot_miss = m.misses;
            self.stats.slot_evict = m.evictions;
            self.stats.arr_bound = m.bound;
        }
        if f % 120 == 0 {
            self.hd_texs.retain(|_, texture| texture.strong_count() > 0);
        }
        self.stats.ms_tex = t1.elapsed().as_secs_f32() * 1e3;
        let t2 = std::time::Instant::now();
        static TRACE_RENDER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace_render = !readback && (draw_stats_on() || *TRACE_RENDER.get_or_init(|| {
            std::env::var_os("DL_TRACE_SLOW_PRESENT").is_some_and(|v| v != "0")
        }));
        let ms_encoder_finish = std::cell::Cell::new(0.0f32);
        let ms_submit = std::cell::Cell::new(0.0f32);
        let prof_on = draw_stats_on() && !readback;
        let split = prof_on && std::env::var_os("DL_DRAW_STATS").is_some_and(|v| v == "split");
        let mut prof = SegProf::new(prof_on, split);
        let fin_sub = || ms_encoder_finish.get() + ms_submit.get();
        let submit = |queue: &wgpu::Queue, encoder: wgpu::CommandEncoder, pending: Vec<EncoderResult>| {
            let finish = || {
                let commands = encoder.finish();
                let first: Vec<wgpu::CommandBuffer> = pending.into_iter().map(|done| done.recv().expect("GS command encoder worker stopped")).collect();
                first.into_iter().chain(std::iter::once(commands))
            };
            if trace_render {
                let start = std::time::Instant::now();
                let commands = finish();
                let finished = std::time::Instant::now();
                queue.submit(commands);
                ms_encoder_finish.set(ms_encoder_finish.get() + (finished - start).as_secs_f32() * 1e3);
                ms_submit.set(ms_submit.get() + finished.elapsed().as_secs_f32() * 1e3);
            } else {
                queue.submit(finish());
            }
        };
        let direct_snapshots = std::env::var_os("DL_HW_RESOLVE_SNAPSHOT").is_some_and(|v| v != "0");
        // targets: created (zeroed) when new or resized; the main one initialised from VRAM when `init` is given
        for (&fbp, &(fbw, rows)) in tdim {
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
            // DL_PASS_MERGE: also the target of the rectangle resolves (without DL_HW_RESOLVE_SNAPSHOT)
            let snap_rt = if std::env::var_os("DL_PASS_MERGE").is_some_and(|v| v == "1") { wgpu::TextureUsages::RENDER_ATTACHMENT } else { wgpu::TextureUsages::empty() };
            let snap = mk("hw snapshot", wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | snap_rt, 1);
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
        let sbuf = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hw states"), contents: bytemuck::cast_slice(&sts[..]), usage: wgpu::BufferUsages::STORAGE });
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
        let cbuf = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hw palettes"), contents: bytemuck::cast_slice(&cluts[..]), usage: wgpu::BufferUsages::STORAGE });
        let mk_bg0 = |view: &wgpu::Buffer, tw: &wgpu::Buffer| self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: view.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.aniso_samplers[0]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.aniso_samplers[1]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.aniso_samplers[2]) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.aniso_samplers[3]) },
                wgpu::BindGroupEntry { binding: 7, resource: tw.as_entire_binding() },
            ],
        });
        let bg0 = mk_bg0(ubuf, &self.tw_off);
        let bg0_native = mk_bg0(ubuf_native, &self.tw_off);
        // DL_TWEEN: the main target's group 0 with the moved uniform (hw.wgsl Tw): [moves, moves with its texture coordinates]
        let tw_bgs: HashMap<u32, [wgpu::BindGroup; 2]> = tween.map(|run| {
            let (gw, gh) = (t.fbw * 64 * scale, t.h * scale);
            let mk = |under: f32| {
                let u = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hw tween"), contents: bytemuck::cast_slice(&tween_uniform(&run.main_ndc, [1.0, under, gw as f32, gh as f32])), usage: wgpu::BufferUsages::UNIFORM });
                mk_bg0(ubuf, &u)
            };
            (t.fbp, [mk(0.0), mk(1.0)])
        }).into_iter().collect();
        let vbuf = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hw verts"),
            contents: if verts.is_empty() { &[0u8; 64] } else { bytemuck::cast_slice(&verts[..]) },
            usage: wgpu::BufferUsages::VERTEX,
        });
        if let Some(sync) = fs_class_mode() {
            let cls_t0 = std::time::Instant::now();
            if self.class_warm.is_none() && !sync {
                self.class_warm = ClassWarm::new();
            }
            // what the class thread compiled meanwhile
            let done: Vec<_> = self.class_warm.as_ref().map(|cw| cw.rx.try_iter().collect()).unwrap_or_default();
            for (k, kind, p) in done {
                if let Some(w) = &mut self.pipe_warm { w.met(k, kind); }
                self.take_pipe(k, kind, p);
            }
            if !tie_draws.is_empty() {
                self.ensure_tie_gpu();
            }
            let b = pipe_cache::Builder { dev: self.dev.clone(), layout: self.layout.clone(), module: self.module.clone(), anisotropy: self.anisotropy, cache: self.pipe_warm.as_ref().and_then(|w| w.cache().cloned()) };
            // the class of each draw from its states (final here: HD and target flags are set above)
            let rank: Vec<u8> = sts.iter().map(fs_class).collect();
            let mut last: Option<(Key, bool)> = None;
            for d in draws.iter_mut().filter(|d| !d.key.shadow_count) {
                let r = if d.tie != 0 {
                    rank.get(tie_draws[d.tie as usize - 1].params[0] as usize).copied().unwrap_or(4)
                } else {
                    // every state index in the draw's range (a superset of its states: never too small a class)
                    rank.get(d.st_lo as usize * 2..=d.st_hi as usize * 2).map_or(4, |r| r.iter().step_by(2).copied().max().unwrap_or(4))
                };
                if r >= 4 {
                    continue;
                }
                let k = Key { cls: r, ..d.key };
                // without "sync" a class whose pipelines are not compiled yet keeps the full shader this field (no stall)
                let ready = sync || match (&mut self.class_warm, d.tie) {
                    (None, _) => false,
                    (Some(_), 0) if last.is_some_and(|(lk, _)| lk == k) => last.unwrap().1,
                    (Some(cw), 0) if cw.ready.contains_key(&k) => true,
                    (Some(cw), 0) => {
                        let main = self.pipes.contains_key(&k);
                        if !main {
                            cw.ask(k, pipe_cache::PK_MAIN, || b.clone());
                        }
                        let arr = self.merge.as_ref().is_none_or(|m| {
                            let ok = m.pipes.contains_key(&k);
                            if !ok {
                                cw.ask(k, pipe_cache::PK_ARR, || m.builder(&b));
                            }
                            ok
                        });
                        last = Some((k, main && arr));
                        if main && arr {
                            cw.ready.insert(k, ());
                        }
                        main && arr
                    }
                    // ties (DRAW-6): both their pipelines (own group 3, and through the texture array with DL_DRAW_MERGE)
                    // compiled on the class thread like the others; the full shader until both are in
                    (Some(cw), _) => {
                        let tg = self.tie.as_ref().expect("made above for a field with ties");
                        let with = |b: pipe_cache::Builder, layout: &wgpu::PipelineLayout| pipe_cache::Builder { layout: layout.clone(), ..b };
                        let own = tg.pipes.contains_key(&k);
                        if !own {
                            cw.ask(k, pipe_cache::PK_TIE, || with(b.clone(), &tg.layout));
                        }
                        let arr = match (&self.merge, &tg.m) {
                            (Some(m), Some(tm)) => {
                                let ok = tm.pipes.contains_key(&k);
                                if !ok {
                                    cw.ask(k, pipe_cache::PK_TIE_M, || with(m.builder(&b), &tm.layout));
                                }
                                ok
                            }
                            _ => true,
                        };
                        own && arr
                    }
                };
                if ready {
                    d.key.cls = r;
                }
            }
            if std::env::var_os("DL_DRAW5_CLS").is_some() {
                let mut h = [0u32; 4];
                for d in draws.iter() {
                    h[d.key.cls as usize] += 1;
                }
                eprintln!("fs classes (draws): full {} notex {} tex {} hd {}, {:.3} ms", h[0], h[1], h[2], h[3], cls_t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let mut last_key = None;
        for draw in draws.iter() {
            if draw.tie == 0 && last_key != Some(draw.key) {
                self.ensure_pipeline(draw.key);
                last_key = Some(draw.key);
            }
        }
        let mut tie_first: Vec<u32> = Vec::new();
        if !tie_draws.is_empty() {
            let started = std::time::Instant::now();
            self.ensure_tie_gpu();
            let b = pipe_cache::Builder { dev: self.dev.clone(), layout: self.layout.clone(), module: self.module.clone(), anisotropy: self.anisotropy, cache: self.pipe_warm.as_ref().and_then(|w| w.cache().cloned()) };
            let tg = self.tie.as_mut().unwrap();
            for d in draws.iter().filter(|d| d.tie != 0) {
                if !tg.pipes.contains_key(&d.key) {
                    let t = std::time::Instant::now();
                    tg.ensure_pipeline(&b, d.key);
                    report_render_compile(pipe_cache::PK_TIE, d.key, t);
                    if let Some(w) = &mut self.pipe_warm { w.met(d.key, pipe_cache::PK_TIE); }
                }
            }
            let per_draw = self.merge.is_none() || draws.iter().any(|d| d.tie != 0 && !(d.tex >= -1 && (d.tex < 0 || tex_slot.get(d.tex as usize).is_some_and(|&s| s != u32::MAX))));
            tg.upload(&self.dev, &self.q, &cap.ties, &tie_draws, per_draw);
            if let Some(m) = &self.merge {
                tg.enable_merge(&self.dev, &self.bgl0, &m.bgl, &self.bgl1);
                let mb = m.builder(&b);
                for d in draws.iter().filter(|d| d.tie != 0) {
                    if !tg.m.as_ref().is_some_and(|tm| tm.pipes.contains_key(&d.key)) {
                        let t = std::time::Instant::now();
                        tg.ensure_pipeline_merged(&mb, d.key);
                        report_render_compile(pipe_cache::PK_TIE_M, d.key, t);
                        if let Some(w) = &mut self.pipe_warm { w.met(d.key, pipe_cache::PK_TIE_M); }
                    }
                }
                tie_first = tg.upload_merged(&self.dev, &self.q, &tie_draws);
            }
            dlcore::gsfull::ties::PASS_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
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
            // DL_DRAW_DATE_MASK=1 (DRAW-4, off by default): MSAA set-up once per pixel with a sample mask, not once per sample
            let per_pixel = std::env::var_os("DL_DRAW_DATE_MASK").is_some_and(|v| v == "1");
            let entries = if samples == 1 { ["fs_date0", "fs_date1"] } else if per_pixel { ["fs_date_mask0", "fs_date_mask1"] } else { ["fs_date_ms0", "fs_date_ms1"] };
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
        for (&f, &dfbw) in zfix {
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
        if self.shadow_rov.is_some() && !omit_fb_sampling && shadow_rov_scale_ok(scale) && lim.is_none() && show.is_none() {
            let g = &self.targets[&t.fbp];
            for d in draws.iter_mut() {
                d.shadow_rov = is_shadow_volume(d, &verts, cap, t, [g.w, g.h], scale);
            }
        }
        let mut i = 0usize;
        let mut resolved_snapshot: Option<usize> = None;
        if let Some(v) = show {
            let k: usize = v.parse().unwrap_or(0);
            if let Some(d) = draws.get(k) {
                let st = &cap.states[(draw_st(d, &verts, &tie_draws) / 2) as usize];
                eprintln!("draw {k}: key {:?} tex {} n {} inst {} fbp {:#x} st {:x?}", d.key, d.tex, d.n, d.inst, d.fbp, &st[..]);
            }
        }
        // A resolved depth copy remains valid until either attachment gets a depth write.
        let mut depth_copies = HashSet::new();
        let mut bi = 0usize;
        // shared snapshots for runs of `Draw::under` draws (DL_HW_SNAPEACH=1: one per draw, as before)
        let is_under = |d: &Draw| d.under && !d.shadow_rov && d.key.date == 0 && !d.key.reads_blend_dst() && src_of(d) == Some(d.fbp);
        if reorder_under {
            order_feedback_draws(&mut draws[..], &barriers[..], |d| d.reorder_under && is_under(d));
        }
        if draw_stats_on() {
            (self.stats.merge_same, self.stats.merge_any) = merge_potential(&draws[..], &barriers[..]);
        }
        // DL_DRAW_MERGE: a draw goes through the texture array when its texture has a slot (or it has none); target reads
        // (snapshots, other buffers) keep their own group 1
        let merge_on = self.merge.is_some();
        let arr_ok = |d: &Draw| merge_on && d.tex >= -1 && (d.tex < 0 || tex_slot.get(d.tex as usize).is_some_and(|&s| s != u32::MAX));
        if merge_on {
            self.stats.slot_miss_draws = draws.iter().filter(|d| d.tex >= 0 && tex_slot.get(d.tex as usize).is_some_and(|&s| s == u32::MAX)).count() as u32;
        }
        // Off by default: with DXC a joined draw sampled a neighbour's texture (Shaar fields 3800, 3900; FXC was right), and
        // joining removes under 100 draws a field. The array itself is safe: one texture per draw.
        if self.merge.is_some() && lim.is_none() && std::env::var_os("DL_DRAW_JOIN").is_some_and(|v| v == "1") {
            self.stats.merged = draw_merge::merge_draws(draws, &mut barriers[..], arr_ok);
        }
        if let Some(m) = &mut self.merge {
            let b = pipe_cache::Builder { dev: self.dev.clone(), layout: self.layout.clone(), module: self.module.clone(), anisotropy: self.anisotropy, cache: self.pipe_warm.as_ref().and_then(|w| w.cache().cloned()) };
            let mb = m.builder(&b);
            for d in draws.iter().filter(|d| d.tie == 0) {
                if !m.pipes.contains_key(&d.key) {
                    let started = std::time::Instant::now();
                    let p = build_pipeline_for(&mb, d.key, &m.layout, "vs", "fs", true);
                    report_render_compile(pipe_cache::PK_ARR, d.key, started);
                    if let Some(w) = &mut self.pipe_warm { w.met(d.key, pipe_cache::PK_ARR); }
                    m.pipes.insert(d.key, p);
                }
            }
        }
        let mut feedback_bounds = Vec::new();
        let worker = (draws.len() >= 2048 && !split).then(encoder_worker).flatten();
        // DL_DRAW_MERGE: the pass running across a part boundary is cut there, so the worker threads really encode their
        // parts of the field (wgpu records a pass's commands at finish; the scene pass held nearly all of them in one half)
        let parts = if worker.is_some() { encode_parts() } else { 1 };
        let splits: Vec<usize> = (1..parts).map(|k| draws.len() * k / parts).collect();
        let cut_passes = self.merge.is_some() && worker.is_some();
        let mut next_split = 0;
        let mut pending: Vec<EncoderResult> = Vec::new();
        let lim_t = { let g = &self.targets[&t.fbp]; (g.w / scale, g.h / scale) };
        // hero skin (hero_pass.rs): drawn right after the last depth-tested, depth-writing draw into the main target
        // (the end of the 3D scene), so later effects and the HUD land on top; a field without one (menus) has no hero
        let mut hero = if tween.is_some() { self.tw_hero.take() } else { self.hero.take() };
        let mut hero_used: Option<hero_pass::HeroFrame> = None;
        // RELIGHT-1 (relight.rs): the soft shadows' camera this field (None: off)
        let relight_frame = if tween.is_some() { self.tw_relight } else { self.relight.take() };
        let relight = relight_frame.filter(|_| relight::mode() != 0);
        // ...but a menu drawn over the world (shop, skins, pause with a 3D preview) ends the scene: the first large
        // untested overlay after the world cuts the search, so the hero stays under the menu like the game's own models
        // RA-LOAD-2: a menu preview (hero_pass HeroFrame::clip, hud_moby_draw's window) goes last, cut to its window, with
        // the XYOFFSET hero_skin computed as the game does
        let menu_hero = hero.as_ref().is_some_and(|h| h.clip.is_some());
        let hero_at = if menu_hero { (!draws.is_empty()).then_some(draws.len()) } else { hero.as_ref().and_then(|_| {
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
        }).map(|k| k + 1) };
        // the hero lands in the GS context of the scene it is drawn into: its XYOFFSET, as the game set it this field
        // (1824 at the station's arena, 1840 on planet 6; not a constant)
        if let (Some(h), Some(k), false) = (hero.as_mut(), hero_at, menu_hero) {
            let st = &cap.states[(draw_st(&draws[k - 1], &verts, &tie_draws) / 2) as usize];
            let xyo = reg(st, 0x18 + ((st[0] >> 9) & 1) as usize);
            // 12.4 fixed point (station 0x7000 / 0x7200, planet 6 0x7000 / 0x7300)
            (h.ofx, h.ofy) = ((xyo & 0xffff) as f32 / 16.0, ((xyo >> 32) & 0xffff) as f32 / 16.0);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 300 == 0 {
                eprintln!("hero pass: XYOFFSET {} {} (draw {} of {})", h.ofx, h.ofy, k - 1, draws.len());
            }
        }
        // RELIGHT-1: right after the last depth-writing world draw before the first draw into another buffer (the glow
        // pass, then effects and the HUD); no menu cut as above: a menu has no camera (play.rs), so no relight
        let relight_at = relight.as_ref().and_then(|_| {
            let (mut world, mut last) = (0usize, None);
            for (k, d) in draws.iter().enumerate() {
                if d.fbp != t.fbp {
                    if world >= 50 {
                        break;
                    }
                } else if d.key.zw && d.key.ztst != 1 {
                    world += 1;
                    last = Some(k);
                }
            }
            last
        }).map(|k| k + 1);
        if cap.gif_dump.is_some() && relight::mode() != 0 {
            eprintln!("relight: capture seq {} camera {} scene end {relight_at:?} of {} draws, target {:#x}", cap.seq, relight.is_some(), draws.len(), t.fbp);
        }
        let mut relight = relight.zip(relight_at).map(|(rl, k)| {
            let st = &cap.states[(draw_st(&draws[k - 1], &verts, &tie_draws) / 2) as usize];
            let xyo = reg(st, 0x18 + ((st[0] >> 9) & 1) as usize);
            (rl, ((xyo & 0xffff) as f32 / 16.0, ((xyo >> 32) & 0xffff) as f32 / 16.0))
        });
        // DL_PASS_MERGE (DRAW-2, off by default): a pass followed by another pass on the same MSAA target does not resolve the
        // whole target (8x MSAA at scale 3: ~0.11 ms a pass, most of the GPU time of fields with hundreds of "under" passes);
        // the next frame read resolves only the rectangle it copies (`fs_ms_resolve`). The last pass of a run, and the ones
        // before an upload, the hero, relight or the ROV shadows, resolve as before.
        let pass_merge = lim.is_none() && self.samples > 1 && std::env::var_os("DL_PASS_MERGE").is_some_and(|v| v == "1");
        // a frame read can resolve its rectangle: into resolve snapshot 0, or into the copy's snapshot when that can be drawn to
        let rect_ok = |g: &Tg| g.ms_date_bg.is_some() && (g.resolve_snapshots.is_some() || g.snap.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT));
        let mut unresolved = false;
        if pass_merge && self.ms_resolve.is_none() {
            let layout = self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw MSAA rect resolve"), bind_group_layouts: &[Some(&self.ms_date_layout)], immediate_size: 0 });
            self.ms_resolve = Some(self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hw MSAA rect resolve"),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &self.module, entry_point: Some("fs_ms_resolve"), compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            }));
        }
        // DL_DRAW_STATS: part boundaries (between passes); =split finishes and submits what the part recorded there
        macro_rules! seg_to {
            ($next:expr) => {
                if prof.on && prof.cur != $next {
                    if prof.split {
                        let e = std::mem::replace(&mut enc, self.dev.create_command_encoder(&Default::default()));
                        submit(&self.q, e, std::mem::take(&mut pending));
                    }
                    prof.switch($next, fin_sub());
                }
            };
        }
        while i < draws.len() || bi < barriers.len() {
            // an upload into the main target (a barrier at this draw): what was recorded so far runs first
            while bi < barriers.len() && barriers[bi].0 <= i {
                seg_to!(SEG_UPLOAD);
                let e = std::mem::replace(&mut enc, self.dev.create_command_encoder(&Default::default()));
                submit(&self.q, e, std::mem::take(&mut pending));
                write_upload(&self.q, &color, t, scale, lim_t, &cap.uploads[barriers[bi].1]);
                self.seed_ms_color(&mut enc, t.fbp);
                if let Some(g) = &mut self.gts {
                    g.between |= gpu_timing::UPLOAD;
                }
                bi += 1;
            }
            if i >= draws.len() {
                break;
            }
            if let Some(worker) = worker.filter(|_| splits.get(next_split).is_some_and(|&s| i >= s)) {
                next_split += 1;
                // Split only between render passes. Submit the buffers in
                // order, including before any intervening texture upload.
                let first = std::mem::replace(&mut enc, self.dev.create_command_encoder(&Default::default()));
                let (done, result) = std::sync::mpsc::channel();
                match worker.send((first, done)) {
                    Ok(()) => pending.push(result),
                    Err(std::sync::mpsc::SendError((first, _))) => enc = first,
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
                seg_to!(SEG_ROV);
                self.shadow_rov.as_mut().unwrap().render(&self.dev, &mut enc, g, &vbuf, &draws[i..end], scale, tween.map(|r| (r.margin * scale as f32).ceil() as u32));
                unresolved = false;
                self.stats.shadow_rov_runs += 1;
                if let Some(g) = &mut self.gts {
                    g.between |= gpu_timing::ROV;
                }
                self.stats.passes += 2;
                self.stats.ms_passes += 1;
                // The alpha writeback resolves current MSAA color into the normal target.
                resolved_snapshot = None;
                i = end;
                continue;
            }
            seg_to!(SEG_PREP);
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
                let m = 4.0 + tween.map_or(0.0, |r| r.margin);
                let gs = ts(fbp);
                let cx0 = ((bb[0] - m).max(0.0) as u32 * gs).min(g.w);
                let cy0 = ((bb[1] - m).max(0.0) as u32 * gs).min(g.h);
                let cx1 = (((bb[2] + m).max(0.0) as u32 + 1) * gs).min(g.w);
                let cy1 = (((bb[3] + m).max(0.0) as u32 + 1) * gs).min(g.h);
                let rect_resolve = unresolved && rect_ok(g);
                if resolved_snapshot.is_none() && cx1 > cx0 && cy1 > cy0 && (src_of(d) == Some(fbp) || d.key.reads_blend_dst()) && rect_resolve {
                    // DL_PASS_MERGE: the target's samples are newer than its resolved images; resolve the rectangle the
                    // copy would take into resolve snapshot 0 (or the copy's snapshot), which this pass then reads
                    let snap_view = g.resolve_snapshots.is_none().then(|| g.snap.create_view(&Default::default()));
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("hw MSAA rect resolve"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: snap_view.as_ref().unwrap_or_else(|| &g.resolve_snapshots.as_ref().unwrap()[0].0), resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                        depth_stencil_attachment: None,
                        timestamp_writes: self.gts.as_mut().and_then(|g| g.writes(gpu_timing::PART_RESOLVE, false)),
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rp.set_scissor_rect(cx0, cy0, cx1 - cx0, cy1 - cy0);
                    rp.set_pipeline(self.ms_resolve.as_ref().unwrap());
                    rp.set_bind_group(0, g.ms_date_bg.as_ref().unwrap(), &[]);
                    rp.draw(0..3, 0..1);
                    drop(rp);
                    resolved_snapshot = g.resolve_snapshots.is_some().then_some(0);
                    self.stats.part_resolves += 1;
                } else if resolved_snapshot.is_none() && cx1 > cx0 && cy1 > cy0 && (src_of(d) == Some(fbp) || d.key.reads_blend_dst()) {
                    enc.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo { texture: &g.color, mip_level: 0, origin: wgpu::Origin3d { x: cx0, y: cy0, z: 0 }, aspect: wgpu::TextureAspect::All },
                        wgpu::TexelCopyTextureInfo { texture: &g.snap, mip_level: 0, origin: wgpu::Origin3d { x: cx0, y: cy0, z: 0 }, aspect: wgpu::TextureAspect::All },
                        wgpu::Extent3d { width: cx1 - cx0, height: cy1 - cy0, depth_or_array_layers: 1 },
                    );
                    self.stats.fb_copies += 1;
                    if let Some(g) = &mut self.gts {
                        g.between |= gpu_timing::COPY;
                    }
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
                        timestamp_writes: self.gts.as_mut().and_then(|g| g.writes(gpu_timing::DATE, false)),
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
                    timestamp_writes: self.gts.as_mut().and_then(|g| g.writes(gpu_timing::ZCOPY, false)),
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
            while end < limit && draws[end].fbp == fbp && !needs_snapshot(&draws[end]) && Some(end) != hero_at && Some(end) != relight_at && !(cut_passes && splits.contains(&end) && end - i >= 256) {
                end += 1;
            }
            if draw_stats_on() {
                let r = match draws.get(end) {
                    None => 0,
                    Some(_) if end == limit => 1,
                    Some(n) if n.fbp != fbp => 2,
                    Some(_) if Some(end) == hero_at || Some(end) == relight_at => 3,
                    Some(n) if !needs_snapshot(n) => 4,
                    Some(n) if src_of(n) == Some(n.fbp) => if is_under(n) { 5 } else { 6 },
                    Some(n) if n.key.date != 0 => 7,
                    Some(_) => 8,
                };
                self.stats.cuts[r] += 1;
            }
            // Resolve to alternating snapshots within one target's sequence of passes.
            // Publish the final resolve to color before an upload, target change or presentation.
            let next_snapshot = (end < limit && draws[end].fbp == fbp && g.resolve_snapshots.is_some())
                .then(|| resolved_snapshot.map_or(0, |slot| 1 - slot));
            let lazy = pass_merge && end < limit && draws[end].fbp == fbp && rect_ok(g) && Some(end) != hero_at && Some(end) != relight_at
                && !draws[end].shadow_rov;
            let resolve = g.ms_color_view.as_ref().filter(|_| !lazy).map(|_| {
                next_snapshot.map_or(&g.color_view, |slot| &g.resolve_snapshots.as_ref().unwrap()[slot].0)
            });
            let snapshot_bg = resolved_snapshot.map_or(&g.snap_bg, |slot| &g.resolve_snapshots.as_ref().unwrap()[slot].1);
            resolved_snapshot = if lazy { None } else { next_snapshot };
            unresolved = lazy;
            self.stats.lazy_passes += lazy as u32;
            seg_to!(SEG_SCENE);
            let calls0 = self.stats.calls;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hw field"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: cview, resolve_target: resolve, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &g.depth_view,
                    depth_ops: Some(wgpu::Operations { load: if zclear.remove(&fbp) { wgpu::LoadOp::Clear(0.0) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store }),
                    stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                }),
                timestamp_writes: self.gts.as_mut().and_then(|g| g.writes(gpu_timing::FIELD, resolve.is_some())),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_stencil_reference(1);
            let base0 = if ts(fbp) == 1 && scale > 1 { &bg0_native } else { &bg0 };
            pass.set_bind_group(0, base0, &[]);
            let (tw_pass, mut bound_tw) = (tw_bgs.get(&fbp), 0u8);
            pass.set_bind_group(2, snapshot_bg, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            let mut wrote_depth = false;
            let (mut bound_key, mut bound_tex, mut bound_rect, mut bound_fix) = (None, None, None, None);
            let mut bound_tie_m = false;
            // DL_DRAW_MERGE: binding the array walks all its views in wgpu, so a short pass (the per-draw feedback passes
            // of field 3900: 275 passes) keeps the single-texture binds; ties and merged draws always take the array
            let pass_arr = end - i >= 8;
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
                if self.tw_world_only && tween.is_some() && d.tw == 0 {
                    continue;
                }
                // DL_DRAW_MERGE: through the texture array (and, for a tie, the merged group 3)
                let arr = arr_ok(d) && (pass_arr || d.tie != 0 || d.multi_tex) && (d.tie == 0 || self.tie.as_ref().and_then(|g| g.m.as_ref()).is_some_and(|m| m.bg.is_some() && m.pipes.contains_key(&d.key)));
                if d.tie != 0 && !arr && !self.tie.as_ref().is_some_and(|g| g.bg.is_some() && g.pipes.contains_key(&d.key) && g.drawable(&tie_draws[d.tie as usize - 1].batch)) {
                    continue;
                }
                if d.tie != 0 && arr && !self.tie.as_ref().is_some_and(|g| g.drawable(&tie_draws[d.tie as usize - 1].batch)) {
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
                    self.stats.set_sc += 1;
                }
                if let Some(b) = tw_pass.filter(|_| d.tw != bound_tw) {
                    pass.set_bind_group(0, if d.tw == 0 { base0 } else { &b[d.tw as usize - 1] }, &[]);
                    bound_tw = d.tw;
                }
                if bound_key != Some((d.key, d.tie != 0, arr)) {
                    match (d.tie != 0, arr) {
                        (true, false) => pass.set_pipeline(&self.tie.as_ref().unwrap().pipes[&d.key]),
                        (false, false) => pass.set_pipeline(&self.pipes[&d.key]),
                        (true, true) => pass.set_pipeline(&self.tie.as_ref().unwrap().m.as_ref().unwrap().pipes[&d.key]),
                        (false, true) => pass.set_pipeline(&self.merge.as_ref().unwrap().pipes[&d.key]),
                    }
                    bound_key = Some((d.key, d.tie != 0, arr));
                    self.stats.set_pipe += 1;
                }
                if arr {
                    if bound_tex != Some(draw_merge::ARRAY_BOUND) {
                        pass.set_bind_group(1, self.merge.as_ref().unwrap().bg.as_ref(), &[]);
                        bound_tex = Some(draw_merge::ARRAY_BOUND);
                        self.stats.set_tex += 1;
                        self.stats.set_arr += 1;
                    }
                } else if bound_tex != Some(d.tex) {
                    let tb = match src {
                        Some(s) if s == fbp => snapshot_bg,
                        Some(s) => self.targets.get(&s).map_or(&self.dummy_bg, |t| &t.color_bg),
                        None if d.tex >= 0 => gtex[d.tex as usize].as_ref().expect("prepared texture binding"),
                        None => &self.dummy_bg,
                    };
                    pass.set_bind_group(1, tb, &[]);
                    bound_tex = Some(d.tex);
                    self.stats.set_tex += 1;
                }
                if bound_fix != Some(d.fix) {
                    pass.set_blend_constant(wgpu::Color { r: d.fix, g: d.fix, b: d.fix, a: d.fix });
                    bound_fix = Some(d.fix);
                    self.stats.set_fix += 1;
                }
                if d.tie != 0 && arr {
                    let b = tie_draws[d.tie as usize - 1].batch;
                    if !bound_tie_m {
                        pass.set_bind_group(3, self.tie.as_ref().unwrap().m.as_ref().unwrap().bg.as_ref(), &[]);
                        bound_tie_m = true;
                        self.stats.set_g3 += 1;
                    }
                    let first = tie_first[d.tie as usize - 1];
                    pass.draw(b.tri_first * 3..(b.tri_first + b.tri_n) * 3, first..first + b.inst_n);
                    prof.s.tie_calls += 1;
                } else if d.tie != 0 {
                    let b = tie_draws[d.tie as usize - 1].batch;
                    pass.set_bind_group(3, self.tie.as_ref().unwrap().bg.as_ref(), &[(d.tie - 1) * tie_pass::PARAM_STRIDE as u32]);
                    bound_tie_m = false;
                    self.stats.set_g3 += 1;
                    pass.draw(b.tri_first * 3..(b.tri_first + b.tri_n) * 3, b.inst_first..b.inst_first + b.inst_n);
                    prof.s.tie_calls += 1;
                } else {
                    pass.draw(d.first..d.first + d.n, d.inst..d.inst + 1);
                }
                wrote_depth |= d.key.zw;
                self.stats.calls += 1;
            }
            drop(pass);
            if let Some(g) = &mut self.gts {
                g.set_draws(self.stats.calls - calls0);
            }
            if wrote_depth {
                if fbp == t.fbp {
                    depth_copies.clear();
                } else {
                    depth_copies.remove(&fbp);
                }
            }
            if hero_at.is_some_and(|k| i >= k) {
                if let Some(h) = hero.take() {
                    if let (Some(hp), Some(tg)) = (self.hero_pass.get(h.asset).and_then(Option::as_ref), self.targets.get(&t.fbp)) {
                        seg_to!(SEG_HERO);
                        hp.draw(&self.dev, &mut enc, tg, ts(t.fbp), &h, tween.map(|r| &r.main_ndc));
                        if let Some(g) = &mut self.gts {
                            g.between |= gpu_timing::EXTRA;
                        }
                        depth_copies.clear();
                        resolved_snapshot = None; // the hero pass resolved into color: later frame reads copy from there
                    }
                    hero_used = Some(h);
                }
            }
            // RELIGHT-1: soft shadows over the scene and the hero, under effects and the HUD
            if relight_at.is_some_and(|k| i >= k) {
                if let Some((rl, ofs)) = relight.take() {
                    seg_to!(SEG_RELIGHT);
                    let mut flush = |q: &wgpu::Queue, e: wgpu::CommandEncoder| submit(q, e, std::mem::take(&mut pending));
                    if self.relight_draw(&mut enc, &mut flush, t.fbp, ts(t.fbp), &rl, ofs, resolved_snapshot) {
                        resolved_snapshot = None;
                    }
                    if let Some(g) = &mut self.gts {
                        g.between |= gpu_timing::EXTRA;
                    }
                }
            }
        }
        seg_to!(SEG_END);
        if let Some(g) = &self.gts {
            g.resolve(&mut enc);
        }
        // DL_TWEEN: the hero and soft-shadow camera stay for the next tween draw of this field
        if tween_on() {
            self.tw_hero = hero_used.or(hero);
            self.tw_relight = relight_frame;
        }
        if !readback {
            submit(&self.q, enc, pending);
            self.stats.seg = prof.done(fin_sub());
            self.stats.ms_encoder_finish = ms_encoder_finish.get();
            self.stats.ms_submit = ms_submit.get();
            self.stats.ms_gpu = t2.elapsed().as_secs_f32() * 1e3;
            if let Some(g) = &mut self.gts {
                g.collect(&self.dev);
            }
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
        if let Some(g) = &mut self.gts {
            g.collect(&self.dev);
        }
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
    /// Uploads one replacement hero asset's textures (hero_pass.rs): per texture index the colour map and its mat map, with
    /// mip chains. False: the upload failed (the hero is then not drawn).
    pub fn set_hero_textures(&mut self, asset: usize, textures: &[(hero_pass::MipTex, Option<hero_pass::MipTex>)]) -> bool {
        let scopes = gpu_scopes(&self.dev);
        let pass = hero_pass::HeroPass::new(&self.dev, &self.q, self.samples, textures);
        if self.hero_pass.len() <= asset {
            self.hero_pass.resize_with(asset + 1, || None);
        }
        if let Some(e) = finish_gpu_scopes(scopes) {
            eprintln!("hw: optional hero initialization failed: {e}; keeping GS draws");
            self.hero_pass[asset] = None;
            false
        } else if !self.failed.load(std::sync::atomic::Ordering::Relaxed) {
            self.hero_pass[asset] = Some(pass);
            true
        } else {
            false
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
            drop(lock_surface(&self.surface).take());
            // SAFETY: this is the original handle, captured on the window's owner thread.
            // Windows HALs use its HWND directly; RenderThread joins before GameWin drops.
            // No window messages or owner-thread-only window operations are performed here.
            let surface = unsafe { self.instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(wgpu::rwh::RawDisplayHandle::Windows(wgpu::rwh::WindowsDisplayHandle::new())),
                raw_window_handle: wgpu::rwh::RawWindowHandle::Win32(handle),
            }) }.map_err(|e| format!("recreate surface: {e}"))?;
            *lock_surface(&self.surface) = Some((surface, None));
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
        let surf = self.surface.clone();
        let mut guard = lock_surface(&surf);
        let Some((surface, cfg)) = guard.as_mut() else { return Ok(()) };
        if cfg.as_ref().is_none_or(|(c, _)| c.width != w || c.height != h) {
            let caps = surface.get_capabilities(&self.adapter);
            let fmt = caps.formats.iter().copied().find(|f| !f.is_srgb()).or_else(|| caps.formats.first().copied()).ok_or("surface has no formats")?;
            let alpha_mode = *caps.alpha_modes.first().ok_or("surface has no alpha modes")?;
            // DL_PRESENT=fifo|mailbox|immediate: that mode when the surface has it
            let want = std::env::var("DL_PRESENT").ok().and_then(|v| match v.to_ascii_lowercase().as_str() {
                "fifo" => Some(wgpu::PresentMode::Fifo),
                "mailbox" => Some(wgpu::PresentMode::Mailbox),
                "immediate" => Some(wgpu::PresentMode::Immediate),
                _ => None,
            });
            let mode = want.filter(|m| caps.present_modes.contains(m)).unwrap_or_else(||
                [wgpu::PresentMode::Immediate, wgpu::PresentMode::Mailbox].into_iter().find(|m| caps.present_modes.contains(m)).unwrap_or(wgpu::PresentMode::Fifo));
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
            if LOGGED.swap(mode as u32, std::sync::atomic::Ordering::Relaxed) != mode as u32 {
                eprintln!("hw: present mode {mode:?} (surface has {:?}{}), window {w}x{h}, format {fmt:?}", caps.present_modes,
                    if want.is_some() && want != Some(mode) { "; DL_PRESENT not available" } else { "" });
            }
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

    /// The F7 menu's pipeline: the OSD picture (premultiplied RGBA 0..255) blended over the window.
    fn osd_blend_pipe(&self, fmt: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        const WGSL: &str = "@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct O { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> O {
    var o: O;
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}
@fragment fn fs(o: O) -> @location(0) vec4<f32> {
    return clamp(textureSample(src, smp, o.uv) / 255.0, vec4<f32>(0.0), vec4<f32>(1.0));
}";
        let module = self.dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("osd blend"), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
        let (bgl, _, _) = self.blit.as_ref().unwrap();
        let layout = self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("osd blend"), bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
        self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("osd blend"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    /// The target stretched over the window's swapchain, size `w` x `h`.
    pub fn present_window(&mut self, w: u32, h: u32) -> bool {
        if w == 0 || h == 0 {
            return false;
        }
        let movie_on = self.movie_active && self.movie.is_some();
        if lock_surface(&self.surface).is_none() || (!movie_on && !self.targets.contains_key(&self.main_fbp)) {
            return false;
        }
        if self.failed.load(std::sync::atomic::Ordering::Relaxed) { return false; }
        let resize = lock_surface(&self.surface).as_ref().is_some_and(|(_, cfg)| cfg.as_ref().is_none_or(|(c, _)| c.width != w || c.height != h));
        if resize {
            let scopes = gpu_scopes(&self.dev);
            let result = self.configure_window(w, h);
            let error = finish_gpu_scopes(scopes);
            if let Err(e) = result { self.fail(&e); return false; }
            if let Some(e) = error { self.fail(&e); return false; }
        }
        if movie_on {
            let fmt = lock_surface(&self.surface).as_ref().and_then(|(_, cfg)| cfg.as_ref().map(|(c, _)| c.format));
            if let Some(fmt) = fmt {
                if self.movie_pipe.as_ref().is_none_or(|m| m.0 != fmt) {
                    let pipe = self.movie_pipeline(fmt);
                    self.movie_pipe = Some((fmt, pipe));
                }
            }
        }
        let surf = self.surface.clone();
        let mut guard = lock_surface(&surf);
        let Some((surface, cfg)) = guard.as_mut() else { return false };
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
                drop(guard);
                if let Err(e) = self.recover_window(w, h) { self.fail(&e); }
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.fail("surface acquisition validation error");
                return false;
            }
        };
        let menu = self.osd_show && osd::CENTER.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(fmt) = cfg.as_ref().map(|c| c.0.format).filter(|_| menu) {
            if self.osd_blend.as_ref().is_none_or(|b| b.0 != fmt) {
                let pipe = self.osd_blend_pipe(fmt);
                self.osd_blend = Some((fmt, pipe));
            }
        }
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
            pass.set_pipeline(if movie_on { self.movie_pipe.as_ref().map_or(&cfg.as_ref().unwrap().1, |m| &m.1) } else { &cfg.as_ref().unwrap().1 });
            pass.set_bind_group(0, bg, &[]);
            if movie_on {
                // Fit the movie into the window at 16:9.
                let (fw, fh) = (w as f32, h as f32);
                let (vw, vh) = if fw / fh > 16.0 / 9.0 { (fh * 16.0 / 9.0, fh) } else { (fw, fw * 9.0 / 16.0) };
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
                    if let Some(b) = self.osd_blend.as_ref().filter(|_| menu) {
                        pass.set_pipeline(&b.1);
                    }
                    pass.set_bind_group(0, &t.1, &[]);
                    let (ox, oy) = osd::place(w, h, t.2, t.3);
                    pass.set_viewport(ox, oy, t.2 as f32, t.3 as f32, 0.0, 1.0);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        if let Some(rp) = self.repeat.clone() {
            // the presenter thread shows this picture again until the next one: the field's target is copied (the
            // game draws the next field into it meanwhile), a movie picture stays in its own texture
            let (bgl, _, sampler) = self.blit.as_ref().unwrap();
            let shown = if movie_on {
                let (fw, fh) = (w as f32, h as f32);
                let (vw, vh) = if fw / fh > 16.0 / 9.0 { (fh * 16.0 / 9.0, fh) } else { (fw, fw * 9.0 / 16.0) };
                Shown {
                    pipe: self.movie_pipe.as_ref().map_or_else(|| cfg.as_ref().unwrap().1.clone(), |m| m.1.clone()),
                    bg: self.movie.as_ref().unwrap().1.clone(), w, h, viewport: Some([(fw - vw) * 0.5, (fh - vh) * 0.5, vw, vh]), osd: None, rp: None,
                }
            } else {
                let g = &self.targets[&self.main_fbp];
                if self.retained.as_ref().is_none_or(|r| r.2 != g.w || r.3 != g.h) {
                    let tex = self.dev.create_texture(&wgpu::TextureDescriptor {
                        label: Some("hw retained"), size: wgpu::Extent3d { width: g.w, height: g.h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
                        dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
                    });
                    let view = tex.create_view(&Default::default());
                    let bg = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None, layout: bgl,
                        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) }],
                    });
                    self.retained = Some((tex, bg, g.w, g.h));
                    if let Some(rp) = self.rp.as_mut() {
                        rp.bg = None;
                    }
                }
                let r = self.retained.as_ref().unwrap();
                enc.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo { texture: &g.color, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::TexelCopyTextureInfo { texture: &r.0, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::Extent3d { width: g.w, height: g.h, depth_or_array_layers: 1 },
                );
                let osd = self.osd_tex.as_ref().filter(|t| self.osd_show && t.2 + 8 <= w && t.3 + 8 <= h).map(|t| (t.1.clone(), t.2, t.3, self.osd_blend.as_ref().filter(|_| menu).map_or_else(|| cfg.as_ref().unwrap().1.clone(), |b| b.1.clone())));
                let fmt = cfg.as_ref().unwrap().0.format;
                let cam = self.field_camera.take().filter(|_| g.w * 416 == g.h * 512);
                let rp_shown = match (self.rp.as_mut(), cam) {
                    (Some(rp), Some(vp)) => {
                        let (dev, module) = (&self.dev, &self.module);
                        if rp.depth.as_ref().is_none_or(|d| d.2 != g.w || d.3 != g.h) {
                            let tex = dev.create_texture(&wgpu::TextureDescriptor {
                                label: Some("hw rp depth"), size: wgpu::Extent3d { width: g.w, height: g.h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
                                dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::R32Float,
                                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
                            });
                            let view = tex.create_view(&Default::default());
                            rp.depth = Some((tex, view, g.w, g.h));
                            rp.bg = None;
                        }
                        let samples = g.depth.sample_count();
                        if rp.depth_pipe.as_ref().is_none_or(|p| p.0 != samples) {
                            let dbgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                                label: Some("hw rp depth"),
                                entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: samples > 1 }, count: None }],
                            });
                            let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw rp depth"), bind_group_layouts: &[Some(&dbgl)], immediate_size: 0 });
                            let pipe = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                                label: Some("hw rp depth"), layout: Some(&layout),
                                vertex: wgpu::VertexState { module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
                                fragment: Some(wgpu::FragmentState { module, entry_point: Some(if samples > 1 { "fs_rp_depth_ms" } else { "fs_rp_depth" }), compilation_options: Default::default(),
                                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::R32Float, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                                primitive: wgpu::PrimitiveState::default(), depth_stencil: None, multisample: wgpu::MultisampleState::default(), multiview_mask: None, cache: None,
                            });
                            rp.depth_pipe = Some((samples, dbgl, pipe));
                        }
                        if rp.pipe.as_ref().is_none_or(|p| p.0 != fmt) {
                            let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw reproject"), bind_group_layouts: &[Some(&rp.bgl)], immediate_size: 0 });
                            let gain = std::env::var("DL_DISPLAY_GAIN").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(1.0).clamp(0.5, 2.0);
                            let pipe = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                                label: Some("hw reproject"), layout: Some(&layout),
                                vertex: wgpu::VertexState { module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
                                fragment: Some(wgpu::FragmentState { module, entry_point: Some("fs_reproject"), compilation_options: wgpu::PipelineCompilationOptions { constants: &[("display_gain", gain)], ..Default::default() },
                                    targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                                primitive: wgpu::PrimitiveState::default(), depth_stencil: None, multisample: wgpu::MultisampleState::default(), multiview_mask: None, cache: None,
                            });
                            rp.pipe = Some((fmt, pipe));
                        }
                        let size = [g.w as f32, g.h as f32, g.w as f32 / 512.0, g.h as f32 / 416.0];
                        let now = std::time::Instant::now();
                        // the previous field's camera, when it was the one just before (no gap, no cut)
                        let prev = rp.last.filter(|(p, at)| {
                            let (mut dn, mut nn) = (0f32, 0f32);
                            for i in 0..4 {
                                for c in 0..4 {
                                    dn += (vp[i][c] - p[i][c]).powi(2);
                                    nn += vp[i][c].powi(2);
                                }
                            }
                            now.duration_since(*at) < std::time::Duration::from_millis(40) && dn < 0.04 * nn
                        }).map(|(p, _)| p);
                        rp.presents += 1;
                        if rp.presents % 600 == 0 {
                            eprintln!("reproject: {} fields with a camera, this one {}", rp.presents, if prev.is_some() { "moves on from the last" } else { "starts anew (gap or cut)" });
                        }
                        // DL_REPROJECT_SHOT: the last field, it moved to this field's camera, and this field (dl-rp-<n>-*.ppm)
                        if let Some(k) = rp.shots.iter().position(|&s| self.rp_field >= s as u64) {
                            rp.shots.remove(k);
                            if let (Some(p), Some(bg), Some(inv)) = (prev, rp.bg.as_ref(), rp.last.and_then(|(p, _)| mat_inv(&p))) {
                                let n = self.rp_field;
                                self.q.write_buffer(&rp.ubuf, 0, bytemuck::cast_slice(&rp_uniform(&inv, &vp, size, self.rp_mask)));
                                let _ = p;
                                let win = &cfg.as_ref().unwrap().1;
                                offscreen_ppm(dev, &self.q, fmt, win, &r.1, w, h, &format!("dl-rp-{n}-prev.ppm"));
                                offscreen_ppm(dev, &self.q, fmt, &rp.pipe.as_ref().unwrap().1, bg, w, h, &format!("dl-rp-{n}-warp.ppm"));
                                if let Some(wbg) = g.window_bg.as_ref() {
                                    offscreen_ppm(dev, &self.q, fmt, win, wbg, w, h, &format!("dl-rp-{n}-cur.ppm"));
                                }
                                eprintln!("reproject: shot {n} written");
                            }
                        }
                        // this field's depth for the repeats
                        {
                            let dview = g.depth.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
                            let (_, dbgl, dpipe) = rp.depth_pipe.as_ref().unwrap();
                            let dbg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: dbgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&dview) }] });
                            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("hw rp depth"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &rp.depth.as_ref().unwrap().1, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
                            });
                            pass.set_pipeline(dpipe);
                            pass.set_bind_group(0, &dbg, &[]);
                            pass.draw(0..3, 0..1);
                        }
                        if rp.bg.is_none() {
                            let cview = r.0.create_view(&Default::default());
                            rp.bg = Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("hw reproject"), layout: &rp.bgl,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&cview) },
                                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&rp.depth.as_ref().unwrap().1) },
                                    wgpu::BindGroupEntry { binding: 3, resource: rp.ubuf.as_entire_binding() },
                                ],
                            }));
                        }
                        rp.last = Some((vp, now));
                        mat_inv(&vp).map(|inv| (rp.pipe.as_ref().unwrap().1.clone(), rp.bg.clone().unwrap(), RpShown {
                            ubuf: rp.ubuf.clone(), inv, vp,
                            vel: prev.map_or([[0.0; 4]; 4], |p| std::array::from_fn(|i| std::array::from_fn(|c| vp[i][c] - p[i][c]))),
                            at: now, size, mask: self.rp_mask, hz: self.rp_hz,
                        }))
                    }
                    (Some(rp), None) => {
                        static NOCAM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        let n = NOCAM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n % 600 == 0 {
                            eprintln!("reproject: field without a camera ({} so far; target {}x{})", n + 1, g.w, g.h);
                        }
                        rp.last = None;
                        None
                    }
                    _ => None,
                };
                match rp_shown {
                    Some((pipe, bg, s)) => Shown { pipe, bg, w, h, viewport: None, osd, rp: Some(s) },
                    None => Shown { pipe: cfg.as_ref().unwrap().1.clone(), bg: r.1.clone(), w, h, viewport: None, osd, rp: None },
                }
            };
            self.q.submit([enc.finish()]);
            self.q.present(frame);
            if let Ok(mut s) = rp.shown.lock() {
                *s = Some(shown);
            }
            rp.fresh.store(true, std::sync::atomic::Ordering::Relaxed);
            return true;
        }
        self.q.submit([enc.finish()]);
        self.q.present(frame);
        true
    }

    /// DL_FPS: shared state for a presenter thread that shows the last presented picture again between fields
    /// (`Repeat::run`). From now on every present also leaves a copy for it.
    pub fn start_repeat(&mut self) -> Arc<Repeat> {
        let r = Arc::new(Repeat {
            dev: self.dev.clone(), q: self.q.clone(), surface: self.surface.clone(), failed: self.failed.clone(),
            shown: std::sync::Mutex::new(None), fresh: std::sync::atomic::AtomicBool::new(false), stop: std::sync::atomic::AtomicBool::new(false),
        });
        self.repeat = Some(r.clone());
        if std::env::var_os("DL_REPROJECT").is_some_and(|v| v == "1") {
            let tex = |binding, filterable| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
            let bgl = self.dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hw reproject"),
                entries: &[
                    tex(0, true),
                    wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                    tex(2, false),
                    wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                ],
            });
            let ubuf = self.dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hw reproject"), size: 112, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let shots = std::env::var("DL_REPROJECT_SHOT").unwrap_or_default().split(',').filter_map(|s| s.trim().parse().ok()).collect();
            eprintln!("reproject: on (repeats drawn for the camera moved on, from the field's depth)");
            self.rp = Some(Rp { bgl, ubuf, depth: None, depth_pipe: None, pipe: None, bg: None, last: None, presents: 0, shots });
        }
        r
    }

    /// The movie's window pipeline for `fmt` (DL_MOVIE_UPSCALE / DL_MOVIE_SHARP).
    fn movie_pipeline(&self, fmt: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        // DL_MOVIE_UPSCALE: off (bilinear, as before), lanczos (Lanczos2, ringing clamped), fsr (that + contrast-adaptive
        // sharpening, an FSR1 EASU+RCAS look in one pass; default); DL_MOVIE_SHARP 0..1 the sharpening (0.25)
        let mode = match std::env::var("DL_MOVIE_UPSCALE").as_deref() { Ok("off") | Ok("bilinear") => 0.0, Ok("lanczos") => 1.0, _ => 2.0 };
        let sharp = std::env::var("DL_MOVIE_SHARP").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(0.25).clamp(0.0, 1.0);
        let gain = std::env::var("DL_DISPLAY_GAIN").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(1.0).clamp(0.5, 2.0);
        let (bgl, _, _) = self.blit.as_ref().unwrap();
        let layout = self.dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw movie"), bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
        let pipe = self.dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hw movie blit"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs_blit"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState { module: &self.module, entry_point: Some("fs_movie"), compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("display_gain", gain), ("movie_mode", mode), ("movie_sharp", sharp)],
                ..Default::default()
            }, targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        eprintln!("hw: movie upscale {} for {fmt:?}", ["off (bilinear)", "lanczos", "fsr (lanczos + cas)"][mode as usize]);
        pipe
        }

    /// Debug (DL_MOVIE_OUT): the movie picture drawn by its window pipeline at `ow` x `oh`, as RGB bytes.
    fn movie_snapshot(&mut self, ow: u32, oh: u32) -> Option<Vec<u8>> {
        let bg = &self.movie.as_ref()?.1;
        let fmt = wgpu::TextureFormat::Bgra8Unorm;
        let pipe = self.movie_pipeline(fmt);
        let out = self.dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("movie out"), size: wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: fmt, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let oview = out.create_view(&Default::default());
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("movie out"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &oview, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
        let bpr = (ow * 4).div_ceil(256) * 256;
        let rb = self.dev.create_buffer(&wgpu::BufferDescriptor { label: Some("movie out readback"), size: (bpr * oh) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &out, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(oh) } },
            wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
        );
        self.q.submit([enc.finish()]);
        rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.dev.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = rb.slice(..).get_mapped_range().ok()?;
        let mut px = Vec::with_capacity((ow * oh * 3) as usize);
        for y in 0..oh {
            for x in 0..ow {
                let o = (y * bpr + x * 4) as usize;
                px.extend_from_slice(&[data[o + 2], data[o + 1], data[o]]);
            }
        }
        Some(px)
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
        // DL_MOVIE_OUT=dir:WxH:i,j: the i-th, j-th movie pictures as drawn at W x H (debug, dl-movie-out-<n>.ppm)
        if let Ok(spec) = std::env::var("DL_MOVIE_OUT") {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut it = spec.rsplitn(3, ':');
            let (list, size, dir) = (it.next().unwrap_or(""), it.next().unwrap_or("1920x1080"), it.next().unwrap_or("."));
            if list.split(',').any(|s| s.trim().parse() == Ok(n)) {
                let (ow, oh) = size.split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or((1920, 1080));
                if let Some(px) = self.movie_snapshot(ow, oh) {
                    let mut f = format!("P6\n{ow} {oh}\n255\n").into_bytes();
                    f.extend_from_slice(&px);
                    let _ = std::fs::write(format!("{dir}/dl-movie-out-{n}.ppm"), f);
                }
            }
        }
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
