//! GPU self-check, mode choice and the in-game black-world watchdog (TASK.md GPUCHECK, 22.12).
//!
//! Modes in order: dx12 (ROV + MSAA) -> dx12-norov -> dx12-nomsaa -> vulkan -> vulkan-nomsaa -> gl. At start-up each mode
//! draws a small built-in GS scene (no game data) on the GPU (Hw::render with read back) and in the software GS (gsfull);
//! the first mode whose picture matches is used and remembered in <game data dir>/gpu_mode.txt with the GPU, driver and
//! build (another GPU, driver or build: checked again from the first mode). While a level plays, a watchdog reads the
//! world (HUD cells masked) shrunk on the GPU to 32 x 18 every ~3 s for the level's first 60 s; four nearly black ones in a
//! row switch to the next mode and start the game again (same exe, arguments, folder and environment; DL_GPU_TRIED carries
//! the rejected modes so each mode runs at most once per launch). Reports: <game data dir>/report/<date-time>/.
//! Env: DL_GPU_CHECK=0 (all off), DL_GPU_WARP=1 (Windows' software adapter), DL_GPU_CHECK_FAIL=dx12,.. (these modes fail
//! the check), DL_GPU_CHECK_BLACK=dx12,.. (the watchdog sees black in these modes). WGPU_BACKEND / DL_MSAA / DL_SHADOW_ROV
//! set by the player: no mode switching, the check result is only logged.
use super::{Hw, Target};
use dlcore::gsfull::gs::{Capture, Gs};
use dlcore::gsfull::gs_mem::VRAM_SIZE;
use std::collections::{HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Dx12,
    Dx12NoRov,
    Dx12NoMsaa,
    Vulkan,
    VulkanNoMsaa,
    Gl,
}

pub const MODES: [Mode; 6] = [Mode::Dx12, Mode::Dx12NoRov, Mode::Dx12NoMsaa, Mode::Vulkan, Mode::VulkanNoMsaa, Mode::Gl];

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Dx12 => "dx12",
            Mode::Dx12NoRov => "dx12-norov",
            Mode::Dx12NoMsaa => "dx12-nomsaa",
            Mode::Vulkan => "vulkan",
            Mode::VulkanNoMsaa => "vulkan-nomsaa",
            Mode::Gl => "gl",
        }
    }

    pub fn parse(s: &str) -> Option<Mode> {
        MODES.into_iter().find(|m| m.name().eq_ignore_ascii_case(s.trim()))
    }

    pub fn backend(self) -> wgpu::Backends {
        match self {
            Mode::Dx12 | Mode::Dx12NoRov | Mode::Dx12NoMsaa => wgpu::Backends::DX12,
            Mode::Vulkan | Mode::VulkanNoMsaa => wgpu::Backends::VULKAN,
            Mode::Gl => wgpu::Backends::GL,
        }
    }

    /// MSAA as the adapter allows (DL_MSAA / the default); false: 1x.
    pub fn msaa(self) -> bool {
        matches!(self, Mode::Dx12 | Mode::Dx12NoRov | Mode::Vulkan)
    }

    pub fn rov(self) -> bool {
        self == Mode::Dx12
    }

    /// The old start-up fallback (no ROV, no MSAA) on this backend.
    pub(crate) fn simple(backend: wgpu::Backends) -> Mode {
        if backend == wgpu::Backends::DX12 {
            Mode::Dx12NoMsaa
        } else if backend == wgpu::Backends::VULKAN {
            Mode::VulkanNoMsaa
        } else {
            Mode::Gl
        }
    }

    fn index(self) -> usize {
        MODES.iter().position(|&m| m == self).unwrap_or(0)
    }
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_GPU_CHECK").map_or(true, |v| v.trim() != "0"))
}

/// The player chose the graphics settings: no mode switching.
pub fn explicit() -> bool {
    ["WGPU_BACKEND", "DL_MSAA", "DL_SHADOW_ROV"].iter().any(|k| std::env::var_os(k).is_some())
}

/// DL_GPU_WARP=1: Windows' software adapter (WARP) for tests without the player's GPU.
pub fn warp() -> bool {
    std::env::var_os("DL_GPU_WARP").is_some_and(|v| v == "1")
}

fn env_modes(key: &str) -> Vec<Mode> {
    std::env::var(key).unwrap_or_default().split(',').filter_map(Mode::parse).collect()
}

// ---------------------------------------------------------------- state shared with the report

#[derive(Default)]
struct State {
    current: Option<Mode>,
    explicit: bool,
    adapter: String,
    driver: String,
    gpu: Vec<String>,
    msaa: u32,
    rov: bool,
    window: (u32, u32),
    checks: Vec<Check>,
    errors: Vec<String>,
    black: Option<Vec<[u8; 3]>>,
    events: Vec<String>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// 0: no restart asked; i + 1: restart in MODES[i].
static RESTART: AtomicU8 = AtomicU8::new(0);

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(State::default))
}

fn event(line: String) {
    eprintln!("gpu-check: {line}");
    with_state(|s| s.events.push(line));
}

/// A GPU error or device loss (hw.rs' callbacks), for the report.
pub fn note_error(e: String) {
    with_state(|s| {
        if s.errors.len() < 50 {
            s.errors.push(e);
        }
    });
}

pub fn note_window_size(w: u32, h: u32) {
    if enabled() {
        with_state(|s| s.window = (w, h));
    }
}

pub fn current_mode() -> Option<Mode> {
    with_state(|s| s.current)
}

fn note_hw(hw: &Hw, mode: Mode, explicit: bool) {
    start_exe_hash();
    let i = hw.adapter.get_info();
    with_state(|s| {
        s.current = Some(mode);
        s.explicit = explicit;
        s.adapter = i.name.clone();
        s.driver = format!("{} {}", i.driver, i.driver_info).trim().to_string();
        s.gpu = vec![
            format!("{} (vendor {:04x}, device {:04x}, {:?})", i.name, i.vendor, i.device, i.device_type),
            format!("backend {:?}, driver {}", i.backend, s.driver),
        ];
        s.msaa = hw.samples;
        s.rov = hw.shadow_rov.is_some();
    });
}

fn identity(hw: &Hw) -> (String, String) {
    let i = hw.adapter.get_info();
    (i.name.clone(), format!("{} {}", i.driver, i.driver_info).trim().to_string())
}

// ---------------------------------------------------------------- the remembered mode

fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("DL_REPLAY_DATA_DIR").or_else(|| std::env::var_os("DL_DATA_DIR")) {
        return d.into();
    }
    if let Some(d) = std::env::var_os("APPDATA") {
        return Path::new(&d).join("Gladiator");
    }
    Path::new(&std::env::var_os("HOME").unwrap_or_default()).join(".gladiator")
}

/// The build: the exe's size and modification time (hashing the exe at every start would cost ~100 ms).
fn build_id() -> String {
    let meta = std::env::current_exe().and_then(std::fs::metadata);
    meta.map(|m| {
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        format!("{}-{t}", m.len())
    })
    .unwrap_or_default()
}

struct Saved {
    mode: Mode,
    adapter: String,
    driver: String,
    build: String,
}

fn load_saved() -> Option<Saved> {
    let text = std::fs::read_to_string(data_dir().join("gpu_mode.txt")).ok()?;
    let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix('=')).unwrap_or("").trim().to_string();
    Some(Saved { mode: Mode::parse(&get("mode"))?, adapter: get("adapter"), driver: get("driver"), build: get("build") })
}

fn save_mode(mode: Mode, adapter: &str, driver: &str) {
    let dir = data_dir();
    let _ = std::fs::create_dir_all(&dir);
    let text = format!("mode={}\nadapter={adapter}\ndriver={driver}\nbuild={}\n", mode.name(), build_id());
    if let Err(e) = std::fs::write(dir.join("gpu_mode.txt"), text) {
        eprintln!("gpu-check: gpu_mode.txt not written: {e}");
    }
}

/// Modes the watchdog rejected during this launch, plus `cur`.
fn tried_with(cur: Option<Mode>) -> Vec<Mode> {
    let mut t = env_modes("DL_GPU_TRIED");
    if let Some(c) = cur.filter(|c| !t.contains(c)) {
        t.push(c);
    }
    t
}

// ---------------------------------------------------------------- start-up

/// Tries the modes in order and keeps the first that passes the self-check (hw.rs `window_with_fallback`).
pub(crate) fn pick(target: &mut dyn FnMut() -> wgpu::SurfaceTargetUnsafe) -> Option<Hw> {
    let tried = env_modes("DL_GPU_TRIED");
    let forced = env_modes("DL_GPU_CHECK_FAIL");
    let order: Vec<Mode> = MODES.into_iter().filter(|m| !tried.contains(m)).collect();
    let order = if order.is_empty() { vec![Mode::Gl] } else { order };
    let saved = load_saved().filter(|s| s.build == build_id());
    let mut resume = saved.as_ref().and_then(|s| order.iter().position(|&m| m == s.mode));
    if let (Some(s), Some(_)) = (&saved, resume) {
        eprintln!("gpu-check: gpu_mode.txt: {} on {}", s.mode.name(), s.adapter);
    }
    let mut i = resume.unwrap_or(0);
    let mut first_device = None;
    let mut any_failed = false;
    while i < order.len() {
        let mode = order[i];
        i += 1;
        let t0 = Instant::now();
        let mut selected = None;
        let mut hw = match Hw::try_window(Some(target()), Some(mode.backend()), Some(mode), &mut selected) {
            Ok(hw) => hw,
            Err(e) => {
                eprintln!("gpu-check: {} FAILED start-up: {e}", mode.name());
                with_state(|s| s.checks.push(Check::failed(mode, format!("start-up: {e}"))));
                any_failed = true;
                continue;
            }
        };
        let device_ms = t0.elapsed().as_millis();
        if first_device.is_none() {
            first_device = Some(mode);
            if let (Some(s), Some(_)) = (&saved, resume) {
                let (adapter, driver) = identity(&hw);
                if adapter != s.adapter || driver != s.driver {
                    eprintln!("gpu-check: other GPU or driver than in gpu_mode.txt ({adapter}, {driver}): checking from the first mode");
                    resume = None;
                    i = 0;
                    first_device = None;
                    continue;
                }
            }
        }
        let mut check = self_check(&mut hw, mode);
        if forced.contains(&mode) && check.ok {
            check.ok = false;
            check.first_bad = Some("DL_GPU_CHECK_FAIL".into());
        }
        if check.ok {
            eprintln!("gpu-check: {} ok in {} ms (device {device_ms} ms)", mode.name(), check.ms);
            let (adapter, driver) = identity(&hw);
            if saved.as_ref().is_none_or(|s| s.mode != mode || s.adapter != adapter || s.driver != driver) {
                save_mode(mode, &adapter, &driver);
            }
            note_hw(&hw, mode, false);
            with_state(|s| s.checks.push(check));
            forget_check(&mut hw);
            if any_failed {
                write_report("self-check failed", false, false);
            }
            return Some(hw);
        }
        eprintln!("gpu-check: {} FAILED {}", mode.name(), check.first_bad.as_deref().unwrap_or("?"));
        with_state(|s| s.checks.push(check));
        any_failed = true;
        drop(hw);
    }
    // nothing passed: the first mode that started at all, unchecked (as before this check existed)
    let Some(mode) = first_device else {
        eprintln!("gpu-check: no mode started; software GS");
        write_report("self-check failed: no GPU mode started", false, false);
        return None;
    };
    event(format!("no mode passed the self-check; using {} unchecked", mode.name()));
    let hw = Hw::try_window(Some(target()), Some(mode.backend()), Some(mode), &mut None).ok();
    if let Some(h) = &hw {
        note_hw(h, mode, false);
    }
    write_report("self-check failed in every mode", false, false);
    hw
}

/// Explicit WGPU_BACKEND / DL_MSAA / DL_SHADOW_ROV: the renderer they gave is only checked and the result logged.
pub(crate) fn verify_explicit(hw: &mut Hw) {
    let i = hw.adapter.get_info();
    let mode = match (i.backend, hw.samples > 1, hw.shadow_rov.is_some()) {
        (wgpu::Backend::Dx12, _, true) => Mode::Dx12,
        (wgpu::Backend::Dx12, true, false) => Mode::Dx12NoRov,
        (wgpu::Backend::Dx12, false, false) => Mode::Dx12NoMsaa,
        (wgpu::Backend::Vulkan, true, _) => Mode::Vulkan,
        (wgpu::Backend::Vulkan, false, _) => Mode::VulkanNoMsaa,
        _ => Mode::Gl,
    };
    let check = self_check(hw, mode);
    let ok = check.ok;
    if ok {
        eprintln!("gpu-check: {} ok in {} ms (settings from WGPU_BACKEND/DL_MSAA/DL_SHADOW_ROV, kept)", mode.name(), check.ms);
    } else {
        eprintln!("gpu-check: {} FAILED {} (settings from WGPU_BACKEND/DL_MSAA/DL_SHADOW_ROV, kept)", mode.name(), check.first_bad.as_deref().unwrap_or("?"));
    }
    note_hw(hw, mode, true);
    with_state(|s| s.checks.push(check));
    forget_check(hw);
    if !ok {
        write_report("self-check failed (explicit settings)", false, false);
    }
}

/// The check's target must not reach the game's first frame.
fn forget_check(hw: &mut Hw) {
    hw.targets.clear();
    hw.main_fbp = 0;
    hw.retained = None;
}

// ---------------------------------------------------------------- the self-check scene

const FBP: u32 = 0x20;
const FBW: u32 = 4;
const W: u32 = 256;
const H: u32 = 160;
const ZBP: u64 = 0x40;
const TBP: u64 = 0xc80;
const CBP: u64 = 0xca0;
const OF: u32 = 1024;
const TOL: i32 = 12;

const BG: [u8; 4] = [20, 20, 20, 0x80];
const RED: [u8; 4] = [220, 30, 30, 0x80];
const GREEN: [u8; 4] = [30, 200, 30, 0x80];
const BLUE: [u8; 4] = [30, 30, 220, 0x80];
const YELLOW: [u8; 4] = [220, 220, 30, 0x80];
/// CLUT entries 1..=4 (quadrants of the 16 x 16 8-bit texture)
const TEX: [[u8; 4]; 4] = [[250, 120, 0, 0x80], [0, 160, 250, 0x80], [120, 250, 120, 0x80], [250, 250, 250, 0x80]];

const fn rgb(c: [u8; 4]) -> [u8; 3] {
    [c[0], c[1], c[2]]
}

/// (area, centre x, y in GS pixels, expected colour). Edges are never compared: each centre is >= 4 px inside its shape.
const REGIONS: [(&str, u32, u32, [u8; 3]); 19] = [
    ("clear", 120, 140, rgb(BG)),
    ("z far-then-near / far only", 16, 16, rgb(RED)),
    ("z far-then-near / overlap", 44, 32, rgb(GREEN)),
    ("z far-then-near / near only", 64, 48, rgb(GREEN)),
    ("z near-then-far / near only", 88, 16, rgb(BLUE)),
    ("z near-then-far / overlap", 116, 32, rgb(BLUE)),
    ("z near-then-far / far only", 136, 48, rgb(YELLOW)),
    ("clut+stq texel 1", 168, 24, rgb(TEX[0])),
    ("clut+stq texel 2", 200, 24, rgb(TEX[1])),
    ("clut+stq texel 3", 168, 56, rgb(TEX[2])),
    ("clut+stq texel 4", 200, 56, rgb(TEX[3])),
    ("target read as texture", 236, 16, rgb(RED)),
    ("alpha blend", 40, 92, [110, 60, 10]),
    ("date / pass", 96, 92, [255, 0, 255]),
    ("date / blocked", 128, 92, [0, 0, 90]),
    ("fbmask", 184, 100, [220, 200, 220]),
    ("shadow volume / inside", 238, 94, [100, 100, 100]),
    ("shadow volume / outside", 230, 118, [200, 200, 200]),
    ("hud sprite", 184, 140, [255, 255, 0]),
];

struct Gif(Vec<u128>);

impl Gif {
    /// One A+D GIF packet.
    fn ad(&mut self, regs: &[(u8, u64)]) {
        self.0.push(regs.len() as u128 | 1 << 15 | 1u128 << 60 | 0xeu128 << 64);
        self.0.extend(regs.iter().map(|&(a, v)| v as u128 | (a as u128) << 64));
    }

    fn image(&mut self, data: &[u128]) {
        self.0.push(data.len() as u128 | 1 << 15 | 2u128 << 58);
        self.0.extend_from_slice(data);
    }

    /// Host -> local transfer of a w x h rectangle at block `dbp`.
    fn upload(&mut self, dbp: u64, dbw: u64, psm: u64, w: u64, h: u64, bytes: &[u8]) {
        self.ad(&[(0x50, dbp << 32 | dbw << 48 | psm << 56), (0x51, 0), (0x52, w | h << 32), (0x53, 0)]);
        let qs: Vec<u128> = bytes.chunks(16).map(|c| {
            let mut b = [0u8; 16];
            b[..c.len()].copy_from_slice(c);
            u128::from_le_bytes(b)
        }).collect();
        self.image(&qs);
    }

    fn sprite(&mut self, flags: u64, c: [u8; 4], (x0, y0, x1, y1): (u32, u32, u32, u32)) {
        self.ad(&[(0x00, 6 | flags), rgbaq(c, 1.0), xyz(x0, y0, 0), xyz(x1, y1, 0)]);
    }

    /// Two triangles.
    fn quad(&mut self, c: [u8; 4], z: u32, (x0, y0, x1, y1): (u32, u32, u32, u32)) {
        self.ad(&[(0x00, 3), rgbaq(c, 1.0), xyz(x0, y0, z), xyz(x1, y0, z), xyz(x0, y1, z), xyz(x1, y0, z), xyz(x1, y1, z), xyz(x0, y1, z)]);
    }
}

fn xyz(x: u32, y: u32, z: u32) -> (u8, u64) {
    (0x05, ((OF + x) * 16) as u64 | (((OF + y) * 16) as u64) << 16 | (z as u64) << 32)
}

fn rgbaq(c: [u8; 4], q: f32) -> (u8, u64) {
    (0x01, u32::from_le_bytes(c) as u64 | (q.to_bits() as u64) << 32)
}

fn st(s: f32, t: f32) -> (u8, u64) {
    (0x02, s.to_bits() as u64 | (t.to_bits() as u64) << 32)
}

fn frame(mask: u64) -> u64 {
    FBP as u64 | (FBW as u64) << 16 | mask << 32
}

fn zbuf(masked: bool) -> u64 {
    ZBP | (masked as u64) << 32
}

const ZALWAYS: u64 = 1 << 16 | 1 << 17;
const ZGEQUAL: u64 = 1 << 16 | 2 << 17;
/// TEX0 for sampling the target itself (TW = TH = 256), TCC = 1.
const SELF_TEX: u64 = (FBP * 32) as u64 | (FBW as u64) << 14 | 8 << 26 | 8 << 30 | 1 << 34;

/// The paths the world is drawn with, then a HUD sprite: (world packets, HUD packets).
fn scene() -> (Vec<u128>, Vec<u128>) {
    let mut g = Gif(Vec::new());
    g.ad(&[
        (0x1a, 1), (0x4c, frame(0)), (0x4e, zbuf(false)), (0x18, (OF * 16) as u64 | ((OF * 16) as u64) << 32),
        (0x40, ((W - 1) as u64) << 16 | ((H - 1) as u64) << 48), (0x47, ZALWAYS), (0x42, 0), (0x46, 1), (0x45, 0),
        (0x49, 0), (0x4a, 0), (0x3b, 0x80 << 32), (0x08, 0), (0x14, 0),
    ]);
    // colour and depth cleared
    g.sprite(0, BG, (0, 0, W, H));
    // opaque triangles, depth tested and written: far then near, near then far
    g.ad(&[(0x47, ZGEQUAL)]);
    g.quad(RED, 100, (8, 8, 56, 40));
    g.quad(GREEN, 200, (32, 24, 72, 56));
    g.quad(BLUE, 200, (80, 8, 128, 40));
    g.quad(YELLOW, 100, (104, 24, 144, 56));
    g.ad(&[(0x47, ZALWAYS)]);
    // 8-bit texture with a 32-bit CLUT (CSM1: entries below 8 sit in row 0), perspective (STQ) coordinates with Q = 2
    let mut clut = vec![0u8; 16 * 16 * 4];
    for (i, c) in TEX.iter().enumerate() {
        clut[(i + 1) * 4..(i + 2) * 4].copy_from_slice(c);
    }
    g.upload(CBP, 1, 0, 16, 16, &clut);
    let texels: Vec<u8> = (0..16).flat_map(|y| (0..16).map(move |x| 1 + (x >= 8) as u8 + 2 * (y >= 8) as u8)).collect();
    g.upload(TBP, 2, 0x13, 16, 16, &texels);
    let q = 2.0;
    g.ad(&[(0x3f, 0), (0x06, TBP | 2 << 14 | 0x13 << 20 | 4 << 26 | 4 << 30 | 1 << 34 | 1 << 35 | CBP << 37 | 1 << 61)]);
    g.ad(&[
        (0x00, 3 | 0x10), rgbaq([128, 128, 128, 128], q),
        st(0.0, 0.0), xyz(152, 8, 0), st(q, 0.0), xyz(216, 8, 0), st(0.0, q), xyz(152, 72, 0),
        st(q, 0.0), xyz(216, 8, 0), st(q, q), xyz(216, 72, 0), st(0.0, q), xyz(152, 72, 0),
    ]);
    // the target read as a texture by a draw into itself (UV): red copied from (8, 8) to (224, 8)
    g.ad(&[
        (0x3f, 0), (0x06, SELF_TEX | 1 << 35), (0x00, 6 | 0x10 | 0x100), rgbaq([128, 128, 128, 128], 1.0),
        (0x03, 8 * 16 | (8 * 16) << 16), xyz(224, 8, 0), (0x03, 32 * 16 | (24 * 16) << 16), xyz(248, 24, 0),
    ]);
    // alpha blend (Cs - Cd) * As + Cd, As = 0x40: (20 + 180 / 2, 20 + 80 / 2, 20 - 20 / 2)
    g.ad(&[(0x42, 0x44)]);
    g.sprite(0x40, [200, 100, 0, 0x40], (8, 64, 72, 120));
    g.ad(&[(0x42, 0)]);
    // DATE (DATM 0): drawn only where the target's alpha bit 7 is 0
    g.sprite(0, [0, 0, 90, 0], (80, 64, 112, 120));
    g.sprite(0, [0, 0, 90, 0x80], (112, 64, 144, 120));
    g.ad(&[(0x47, ZALWAYS | 1 << 14)]);
    g.sprite(0, [255, 0, 255, 0x80], (80, 64, 144, 120));
    g.ad(&[(0x47, ZALWAYS)]);
    // FBMASK: green kept
    g.sprite(0, [40, 200, 40, 0x80], (152, 80, 216, 120));
    g.ad(&[(0x4c, frame(0xff00))]);
    g.sprite(0, [220, 30, 220, 0x80], (152, 80, 216, 120));
    g.ad(&[(0x4c, frame(0))]);
    // shadow volume exactly as the game draws it (hw.rs is_shadow_volume: the ROV path on DX12): alpha only, the target's
    // own alpha times the vertex alpha (0x80 * 0x40 / 128), alpha test never + FB_ONLY, depth GEQUAL not written; then
    // the colour darkened by the target alpha (Cd * Ad / 128): 200 -> 100 inside, 200 outside
    g.sprite(0, [200, 200, 200, 0x80], (220, 64, 256, 124));
    g.ad(&[(0x47, 0x51001), (0x4c, frame(0x00ff_ffff)), (0x4e, zbuf(true)), (0x14, 1), (0x42, 0x80_0000_0044), (0x3f, 0), (0x06, SELF_TEX)]);
    let mut strip = vec![(0x00, 4 | 0x10 | 0x40), rgbaq([128, 128, 128, 0x40], 1.0)];
    for (x, y) in [(226u32, 76u32), (250, 76), (226, 112), (250, 112)] {
        strip.push(st((x as f32 + 0.5) / 256.0, (y as f32 + 0.5) / 256.0));
        strip.push(xyz(x, y, 50));
    }
    g.ad(&strip);
    g.ad(&[(0x47, ZALWAYS), (0x4c, frame(0)), (0x4e, zbuf(false)), (0x14, 0), (0x42, 1 | 2 << 2 | 1 << 4 | 2 << 6)]);
    g.sprite(0x40, [0, 0, 0, 0x80], (220, 64, 256, 124));
    g.ad(&[(0x42, 0)]);
    let world = std::mem::take(&mut g.0);
    g.sprite(0, [255, 255, 0, 0x80], (152, 124, 216, 156));
    (world, g.0)
}

pub(crate) struct Check {
    mode: Mode,
    ok: bool,
    ms: u128,
    first_bad: Option<String>,
    lines: Vec<String>,
    /// 1x pictures (software, GPU), W x H
    soft: Vec<[u8; 4]>,
    gpu: Vec<[u8; 4]>,
}

impl Check {
    fn failed(mode: Mode, why: String) -> Check {
        Check { mode, ok: false, ms: 0, first_bad: Some(why), lines: Vec::new(), soft: Vec::new(), gpu: Vec::new() }
    }
}

fn hex(c: [u8; 3]) -> String {
    format!("{},{},{}", c[0], c[1], c[2])
}

fn diff(a: [u8; 3], b: [u8; 3]) -> i32 {
    (0..3).map(|i| (a[i] as i32 - b[i] as i32).abs()).max().unwrap_or(0)
}

/// The scene drawn by the software GS and by `hw` (scale 2: the ROV shadow path needs it), compared area by area.
fn self_check(hw: &mut Hw, mode: Mode) -> Check {
    let t0 = Instant::now();
    let (world, hud) = scene();
    let mut gs = Gs::new(vec![0; VRAM_SIZE], 0);
    gs.capture = Some(Capture::default());
    gs.gif_slice(&world);
    let hud_start = gs.capture.as_ref().map_or(0, |c| c.prims.len());
    gs.gif_slice(&hud);
    let soft: Vec<[u8; 4]> = gs.read_px(0, FBP * 32, FBW, W, H).into_iter().map(u32::to_le_bytes).collect();
    let mut cap = gs.capture.take().unwrap_or_default();
    drop(gs);
    cap.main_fbp = Some(FBP);
    cap.hud_start = Some(hud_start);
    let t = Target { fbp: FBP, fbw: FBW, w: W, h: H };
    let init = vec![0u32; (W * H) as usize];
    let failed = hw.failure_flag();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| hw.render(&cap, t, Some(&init), 2, true)));
    let mut check = Check { mode, ok: false, ms: 0, first_bad: None, lines: Vec::new(), soft, gpu: Vec::new() };
    let gpu = match r {
        Ok(Some(px)) if px.len() == (4 * W * H) as usize => px,
        Ok(_) => {
            check.first_bad = Some("no picture read back".into());
            return check;
        }
        Err(e) => {
            let m = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            check.first_bad = Some(format!("render panic: {m}"));
            return check;
        }
    };
    check.ms = t0.elapsed().as_millis();
    check.gpu = (0..H).flat_map(|y| (0..W).map(move |x| (x, y))).map(|(x, y)| gpu[(2 * y * 2 * W + 2 * x) as usize]).collect();
    if failed.load(Relaxed) {
        check.first_bad = Some("GPU error (validation, out of memory or device lost)".into());
        return check;
    }
    let soft = &check.soft;
    let mut lines = Vec::new();
    let mut first_bad = None;
    for &(name, cx, cy, want) in REGIONS.iter() {
        let s = rgb(soft[(cy * W + cx) as usize]);
        // the software GS is the reference; where it disagrees with the number, the number is used
        let soft_ok = diff(s, want) <= TOL;
        if !soft_ok {
            let line = format!("{name}: software reference {} differs from {}; the number is used", hex(s), hex(want));
            eprintln!("gpu-check: {line}");
            lines.push(line);
        }
        let reference = |x: u32, y: u32| if soft_ok { rgb(soft[(y * W + x) as usize]) } else { want };
        let mut worst = (-1, [0u8; 3], [0u8; 3]);
        for y in cy - 3..=cy + 3 {
            for x in cx - 3..=cx + 3 {
                for (sx, sy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let g = rgb(gpu[((2 * y + sy) * 2 * W + 2 * x + sx) as usize]);
                    let d = diff(g, reference(x, y));
                    if d > worst.0 {
                        worst = (d, g, reference(x, y));
                    }
                }
            }
        }
        let ok = worst.0 <= TOL;
        let (got, wanted) = if ok { (rgb(gpu[(2 * cy * 2 * W + 2 * cx) as usize]), reference(cx, cy)) } else { (worst.1, worst.2) };
        lines.push(format!("{name:<30} got {:<12} want {:<12} {}", hex(got), hex(wanted), if ok { "ok" } else { "FAILED" }));
        if !ok && first_bad.is_none() {
            first_bad = Some(format!("{name} got {} want {}", hex(got), hex(wanted)));
        }
    }
    check.ok = first_bad.is_none();
    check.first_bad = first_bad;
    check.lines = lines;
    check
}

// ---------------------------------------------------------------- watchdog

const CELLS: [u32; 2] = [32, 18];

pub(crate) struct Probe {
    buffer: wgpu::Buffer,
    ready: Arc<AtomicBool>,
    at: Instant,
}

impl Probe {
    /// The cells' brightest RGB once the GPU has them; None meanwhile (never waits).
    fn poll(&self, hw: &Hw) -> Option<Vec<[u8; 3]>> {
        let _ = hw.dev.poll(wgpu::PollType::Poll);
        if !self.ready.load(Relaxed) {
            return None;
        }
        let data = self.buffer.slice(..).get_mapped_range().ok()?;
        let words: &[u32] = bytemuck::cast_slice(&data);
        Some(words.iter().map(|w| [*w as u8, (w >> 8) as u8, (w >> 16) as u8]).collect())
    }
}

/// The target at `fbp` shrunk on the GPU to 32 x 18 cells (each the brightest of 4 x 4 samples), read back without waiting.
fn begin_probe(hw: &Hw, pipe: &mut Option<wgpu::ComputePipeline>, fbp: u32) -> Option<Probe> {
    let tg = hw.targets.get(&fbp)?;
    if pipe.is_none() {
        let module = hw.dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu-check probe"),
            source: wgpu::ShaderSource::Wgsl(r"
                @group(0) @binding(0) var color: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> cells: array<u32>;
                @group(0) @binding(2) var<uniform> size: vec4<u32>;
                @compute @workgroup_size(8, 8)
                fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
                    if (id.x >= size.x || id.y >= size.y) { return; }
                    let dim = textureDimensions(color);
                    var m = vec3<f32>(0.0);
                    for (var j = 0u; j < 4u; j++) {
                        for (var i = 0u; i < 4u; i++) {
                            let p = vec2<u32>(((id.x * 4u + i) * 2u + 1u) * dim.x / (size.x * 8u),
                                              ((id.y * 4u + j) * 2u + 1u) * dim.y / (size.y * 8u));
                            let c = textureLoad(color, vec2<i32>(p), 0).rgb;
                            m = max(m, select(c, vec3<f32>(0.0), c != c));
                        }
                    }
                    let q = vec3<u32>(clamp(m, vec3<f32>(0.0), vec3<f32>(255.0)));
                    cells[id.y * size.x + id.x] = q.x | (q.y << 8u) | (q.z << 16u);
                }
            ".into()),
        });
        *pipe = Some(hw.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu-check probe"), layout: None, module: &module, entry_point: Some("probe"),
            compilation_options: Default::default(), cache: None,
        }));
    }
    let pipeline = pipe.as_ref()?;
    let size = (CELLS[0] * CELLS[1] * 4) as u64;
    let cells = hw.dev.create_buffer(&wgpu::BufferDescriptor { label: Some("gpu-check cells"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let buffer = hw.dev.create_buffer(&wgpu::BufferDescriptor { label: Some("gpu-check cells read"), size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let dims = wgpu::util::DeviceExt::create_buffer_init(&hw.dev, &wgpu::util::BufferInitDescriptor {
        label: Some("gpu-check cells size"), contents: bytemuck::cast_slice(&[CELLS[0], CELLS[1], 0, 0]), usage: wgpu::BufferUsages::UNIFORM,
    });
    let group = hw.dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&tg.color_view) },
            wgpu::BindGroupEntry { binding: 1, resource: cells.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: dims.as_entire_binding() },
        ],
    });
    let mut enc = hw.dev.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(CELLS[0].div_ceil(8), CELLS[1].div_ceil(8), 1);
    }
    enc.copy_buffer_to_buffer(&cells, 0, &buffer, 0, size);
    hw.q.submit([enc.finish()]);
    let ready = Arc::new(AtomicBool::new(false));
    let flag = ready.clone();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        if r.is_ok() {
            flag.store(true, Relaxed);
        }
    });
    Some(Probe { buffer, ready, at: Instant::now() })
}

/// The cells not looked at (true): all but the middle of the picture, where the game keeps almost no HUD. (Masking the HUD's own
/// pieces does not work: the game lays its glow and filter layers over the whole screen in narrow strips.) None: a fade covers
/// the world. Frame copies, destination-alpha layers, points / lines and other targets are no fades.
fn hud_mask(cap: &Capture, t: Target, start: usize) -> Option<Vec<bool>> {
    for &(ty, vs, si) in cap.prims.iter().skip(start) {
        let Some(st) = cap.states.get(si as usize) else { continue };
        let c = ((st[0] >> 9) & 1) as usize;
        let (at, frame, tex0, alpha) = (st[0], super::reg(st, 0x4c + c), super::reg(st, 0x06 + c), super::reg(st, 0x42 + c));
        if (frame & 0x1ff) as u32 != t.fbp || (frame >> 24) & 0x3f > 1 || ty < 3
            || (at & 0x10 != 0 && tex0 & 0x3fff == u64::from(t.fbp * 32))
            || (at & 0x40 != 0 && (alpha >> 4) & 3 == 1)
        {
            continue;
        }
        let xyo = super::reg(st, 0x18 + c);
        let (ofx, ofy) = ((xyo & 0xffff) as f32, ((xyo >> 32) & 0xffff) as f32);
        let n = if ty == 6 { 2 } else { 3 };
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for v in &vs[..n] {
            let (x, y) = ((v.x as f32 - ofx) / 16.0, (v.y as f32 - ofy) / 16.0);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        let (x0, y0, x1, y1) = (x0.max(0.0), y0.max(0.0), x1.min(t.w as f32), y1.min(t.h as f32));
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        if (x1 - x0) * (y1 - y0) > 0.4 * (t.w * t.h) as f32 {
            // a nearly opaque black fill is a fade: this field says nothing. Any other big layer (glow, filter, one that
            // writes no color) lies over the world, and the world still shows.
            let [r, g, b, va] = vs[n - 1].rgba;
            let a = if (alpha >> 4) & 3 == 2 { (alpha >> 32) as u32 & 0xff } else { u32::from(va) };
            let fade = at & 0x10 == 0 && (frame >> 32) & 0xff_ffff != 0xff_ffff && r.max(g).max(b) < 32 && (at & 0x40 == 0 || a >= 0x60);
            if fade {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| eprintln!("gpu-check: watchdog: fade over the world: prim {ty} at {at:#x} frame {frame:#x} alpha {alpha:#x} rgba {r},{g},{b},{va}"));
                return None;
            }
        }
    }
    let middle = |c: u32, n: u32| c * 4 >= n && c * 4 < n * 3;
    Some((0..CELLS[0] * CELLS[1]).map(|i| !(middle(i % CELLS[0], CELLS[0]) && middle(i / CELLS[0], CELLS[1]))).collect())
}

/// The world's own textures are not all black (a dark place must not look like a broken GPU).
fn world_textured(cap: &Capture, hud_start: usize) -> bool {
    let mut seen = HashSet::new();
    for &(_, _, si) in &cap.prims[..hud_start.min(cap.prims.len())] {
        let ti = cap.state_tex.get(si as usize).copied().unwrap_or(-1);
        if ti < 0 || !seen.insert(ti) {
            continue;
        }
        if let Some((_, _, px)) = cap.textures.get(ti as usize).and_then(|t| t.levels.first()) {
            if px.chunks_exact(4).step_by(7).any(|p| p[0].max(p[1]).max(p[2]) >= 24) {
                return true;
            }
        }
        if seen.len() >= 64 {
            break;
        }
    }
    false
}

/// Black-world watchdog for the GPU render thread: `frame` after each drawn field. Only probes, no waits, no disk.
pub struct Watchdog {
    on: bool,
    forced_black: bool,
    level: u32,
    since: Option<Instant>,
    last: Option<Instant>,
    black: u32,
    /// Fields looked at, skipped for a fade / a HUD over most of the screen, without a target, with only black textures.
    looks: [u32; 4],
    done: bool,
    pending: Option<(Probe, Vec<bool>, bool)>,
    pipe: Option<wgpu::ComputePipeline>,
}

impl Default for Watchdog {
    fn default() -> Self {
        Self::new()
    }
}

impl Watchdog {
    pub fn new() -> Watchdog {
        let cur = if enabled() { current_mode() } else { None };
        Watchdog {
            on: cur.is_some(),
            forced_black: cur.is_some_and(|m| env_modes("DL_GPU_CHECK_BLACK").contains(&m)),
            level: u32::MAX,
            since: None,
            last: None,
            black: 0,
            looks: [0; 4],
            done: false,
            pending: None,
            pipe: None,
        }
    }

    pub fn frame(&mut self, hw: &mut Hw, cap: &Capture, t: Target, level: u32) {
        if !self.on {
            return;
        }
        if level != self.level {
            (self.level, self.since, self.last, self.black, self.done, self.pending) = (level, None, None, 0, false, None);
            self.looks = [0; 4];
        }
        if self.done {
            return;
        }
        if let Some((probe, _, _)) = &self.pending {
            if let Some(cells) = probe.poll(hw) {
                let (_, mask, textured) = self.pending.take().unwrap();
                self.judge(cells, &mask, textured);
                if !self.on {
                    return;
                }
            } else if probe.at.elapsed() > Duration::from_secs(10) {
                self.pending = None;
            }
        }
        // a level being played: a 3D pass with > 500 world prims, no full menu
        let Some(start) = cap.hud_start.filter(|&s| s > 500) else { return };
        if cap.ui.is_some_and(|m| m > 1) {
            return;
        }
        let now = Instant::now();
        let since = *self.since.get_or_insert(now);
        if now - since >= Duration::from_secs(60) && self.black == 0 && self.pending.is_none() {
            self.done = true;
            let [seen, covered, no_target, dark] = self.looks;
            eprintln!("gpu-check: watchdog: level {level} {}, off for this level (looked {seen}, covered {covered}, no target {no_target}, black textures {dark})",
                if seen > dark { "looks right" } else { "could not be judged" });
            return;
        }
        if self.pending.is_some() || self.last.is_some_and(|l| now - l < Duration::from_secs(3)) {
            return;
        }
        self.last = Some(now);
        let Some(mask) = hud_mask(cap, t, start) else {
            self.looks[1] += 1;
            return;
        };
        let textured = world_textured(cap, start);
        if let Some(p) = begin_probe(hw, &mut self.pipe, t.fbp) {
            self.pending = Some((p, mask, textured));
        } else {
            self.looks[2] += 1;
        }
    }

    fn judge(&mut self, cells: Vec<[u8; 3]>, mask: &[bool], textured: bool) {
        let seen: Vec<u8> = cells.iter().zip(mask).filter(|(_, &m)| !m).map(|(c, _)| c[0].max(c[1]).max(c[2])).collect();
        let max = seen.iter().copied().max().unwrap_or(255);
        // a crosshair or a short message may light a few cells over a black world
        let dark = seen.iter().filter(|&&c| c >= 6).count() * 10 < seen.len();
        self.looks[0] += 1;
        self.looks[3] += u32::from(!textured);
        if !textured || !(self.forced_black || dark) {
            if self.black > 0 {
                eprintln!("gpu-check: watchdog: world visible again (brightest {max})");
            }
            self.black = 0;
            return;
        }
        self.black += 1;
        eprintln!("gpu-check: watchdog: black world {}/4 in level {} (brightest {max}{})", self.black, self.level,
            if self.forced_black { ", DL_GPU_CHECK_BLACK" } else { "" });
        if self.black >= 4 {
            self.on = false;
            black_world(cells, self.level);
        }
    }
}

fn black_world(cells: Vec<[u8; 3]>, level: u32) {
    let (cur, explicit) = with_state(|s| {
        s.black = Some(cells);
        (s.current, s.explicit)
    });
    let Some(cur) = cur else { return };
    if explicit {
        event(format!("watchdog: black world in {} (level {level}); settings from WGPU_BACKEND/DL_MSAA/DL_SHADOW_ROV: mode kept", cur.name()));
        write_report("watchdog: black world (explicit settings)", false, false);
        return;
    }
    let tried = tried_with(Some(cur));
    match MODES[cur.index() + 1..].iter().find(|m| !tried.contains(m)) {
        Some(&next) => {
            event(format!("watchdog: black world in {} (level {level}); restarting in {}", cur.name(), next.name()));
            RESTART.store(next.index() as u8 + 1, Relaxed);
        }
        None => {
            event(format!("watchdog: black world in {} (level {level}); no modes left, staying", cur.name()));
            write_report("watchdog: black world, no modes left", false, true);
        }
    }
}

/// The watchdog asked for a restart (the game loop stops at the next vblank without a memory card write in progress).
pub fn restart_pending() -> bool {
    RESTART.load(Relaxed) != 0
}

/// After the game loop stopped for `restart_pending`: remembers the next mode, writes the report (logs copied before the new
/// process overwrites them) and starts the same exe with the same arguments, folder and environment. Ok: exit with 0.
pub fn restart_now() -> std::io::Result<()> {
    let next = MODES[(RESTART.load(Relaxed).max(1) - 1) as usize];
    let (cur, adapter, driver) = with_state(|s| (s.current, s.adapter.clone(), s.driver.clone()));
    save_mode(next, &adapter, &driver);
    write_report(&format!("watchdog: black world in {}, restarting in {}", cur.map_or("?", Mode::name), next.name()), true, false);
    let tried: Vec<&str> = tried_with(cur).into_iter().map(Mode::name).collect();
    eprintln!("gpu-check: starting the game again in {}", next.name());
    std::process::Command::new(std::env::current_exe()?)
        .args(std::env::args_os().skip(1))
        .env("DL_GPU_TRIED", tried.join(","))
        .spawn()
        .map(|_| ())
}

/// The short notice shown for ~3 s after a restart in another mode.
pub fn notice() -> Option<&'static str> {
    (enabled() && std::env::var("DL_GPU_TRIED").is_ok_and(|v| !v.trim().is_empty())).then_some("ADJUSTING GRAPHICS MODE")
}

// ---------------------------------------------------------------- in-memory log ring and speed counters

static RING: Mutex<VecDeque<(Instant, String)>> = Mutex::new(VecDeque::new());

fn push_line(line: String) {
    let now = Instant::now();
    let mut r = RING.lock().unwrap_or_else(|e| e.into_inner());
    r.push_back((now, line));
    while r.len() > 20000 || r.front().is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_secs(600)) {
        r.pop_front();
    }
}

/// The log file writer that also keeps its last ~10 minutes of lines in memory for the report.
pub struct Tee<W: Write> {
    inner: W,
    line: Vec<u8>,
}

impl<W: Write> Tee<W> {
    pub fn new(inner: W) -> Self {
        Tee { inner, line: Vec::new() }
    }
}

impl<W: Write> Write for Tee<W> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(b)?;
        if enabled() {
            self.line.extend_from_slice(&b[..n]);
            while let Some(i) = self.line.iter().position(|&c| c == b'\n') {
                let l: Vec<u8> = self.line.drain(..=i).collect();
                push_line(String::from_utf8_lossy(&l[..l.len() - 1]).trim_end().to_string());
            }
        }
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

struct LevelPerf {
    level: u32,
    frames: u64,
    secs: f64,
    /// frame times in 1 ms steps (the last one: 250 ms and more)
    hist: Vec<u32>,
    pauses: Vec<(u32, u64)>,
    pause_n: u32,
    windows: u32,
    logic: f64,
    prep: f64,
    gpu: f64,
}

static PERF: Mutex<Vec<LevelPerf>> = Mutex::new(Vec::new());

fn level_perf(v: &mut Vec<LevelPerf>, level: u32) -> &mut LevelPerf {
    let i = match v.iter().rposition(|l| l.level == level) {
        Some(i) => i,
        None => {
            v.push(LevelPerf { level, frames: 0, secs: 0.0, hist: vec![0; 251], pauses: Vec::new(), pause_n: 0, windows: 0, logic: 0.0, prep: 0.0, gpu: 0.0 });
            v.len() - 1
        }
    };
    &mut v[i]
}

/// One presented frame `gap` after the one before (render thread).
pub fn note_frame(level: u32, gap: Duration, field: u64) {
    if !enabled() {
        return;
    }
    let ms = gap.as_secs_f64() * 1e3;
    let mut v = PERF.lock().unwrap_or_else(|e| e.into_inner());
    let l = level_perf(&mut v, level);
    l.frames += 1;
    l.secs += gap.as_secs_f64();
    l.hist[(ms as usize).min(250)] += 1;
    if ms > 100.0 {
        l.pause_n += 1;
        if l.pauses.len() < 20 {
            l.pauses.push((ms as u32, field));
        }
    }
}

/// The log's 60-field window (game thread): ms per field of game logic, VU1 + GS preparation and GPU render + present.
pub fn note_window(level: u32, logic: f64, prep: f64, gpu: f64) {
    if !enabled() {
        return;
    }
    let mut v = PERF.lock().unwrap_or_else(|e| e.into_inner());
    let l = level_perf(&mut v, level);
    l.windows += 1;
    l.logic += logic;
    l.prep += prep;
    l.gpu += gpu;
}

// ---------------------------------------------------------------- report

#[cfg(windows)]
mod win {
    #[repr(C)]
    pub struct SystemTime {
        pub year: u16,
        pub month: u16,
        pub dow: u16,
        pub day: u16,
        pub hour: u16,
        pub minute: u16,
        pub second: u16,
        pub ms: u16,
    }
    #[repr(C)]
    pub struct MemStatus {
        pub len: u32,
        pub load: u32,
        pub total_phys: u64,
        pub avail_phys: u64,
        pub total_page: u64,
        pub avail_page: u64,
        pub total_virt: u64,
        pub avail_virt: u64,
        pub avail_ext: u64,
    }
    #[repr(C)]
    pub struct OsVersion {
        pub size: u32,
        pub major: u32,
        pub minor: u32,
        pub build: u32,
        pub platform: u32,
        pub csd: [u16; 128],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetLocalTime(t: *mut SystemTime);
        pub fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        pub fn GetCurrentThread() -> isize;
        pub fn SetThreadPriority(t: isize, p: i32) -> i32;
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        pub fn RtlGetVersion(v: *mut OsVersion) -> i32;
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        pub fn MessageBoxW(h: isize, text: *const u16, caption: *const u16, kind: u32) -> u32;
    }
}

/// (YYYYMMDD-HHMMSS, YYYY-MM-DD HH:MM:SS) local time.
fn local_time() -> (String, String) {
    #[cfg(windows)]
    {
        let mut t: win::SystemTime = unsafe { std::mem::zeroed() };
        unsafe { win::GetLocalTime(&mut t) };
        (format!("{:04}{:02}{:02}-{:02}{:02}{:02}", t.year, t.month, t.day, t.hour, t.minute, t.second),
         format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", t.year, t.month, t.day, t.hour, t.minute, t.second))
    }
    #[cfg(not(windows))]
    {
        let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        (format!("{s}"), format!("{s} s since 1970"))
    }
}

fn system_lines() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(windows)]
    unsafe {
        let mut v: win::OsVersion = std::mem::zeroed();
        v.size = std::mem::size_of::<win::OsVersion>() as u32;
        if win::RtlGetVersion(&mut v) == 0 {
            out.push(format!("windows: {}.{} build {}", v.major, v.minor, v.build));
        }
    }
    out.push(format!("cpu: {}, {} logical cores", std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "?".into()),
        std::thread::available_parallelism().map_or(0, |n| n.get())));
    #[cfg(windows)]
    unsafe {
        let mut m: win::MemStatus = std::mem::zeroed();
        m.len = std::mem::size_of::<win::MemStatus>() as u32;
        if win::GlobalMemoryStatusEx(&mut m) != 0 {
            out.push(format!("memory: {:.1} GB, {:.1} GB free", m.total_phys as f64 / (1u64 << 30) as f64, m.avail_phys as f64 / (1u64 << 30) as f64));
        }
    }
    out
}

/// The Windows user name in paths replaced by <user>.
fn anon(s: &str) -> String {
    let Some(user) = std::env::var("USERNAME").ok().filter(|u| !u.is_empty()) else { return s.to_string() };
    let mut out = s.to_string();
    for users in ["Users", "users", "USERS"] {
        for sep in ['\\', '/'] {
            out = out.replace(&format!("{sep}{users}{sep}{user}"), &format!("{sep}{users}{sep}<user>"));
        }
    }
    out
}

fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut e = png::Encoder::new(f, w, h);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    let mut wr = e.write_header().map_err(std::io::Error::other)?;
    wr.write_image_data(rgba).map_err(std::io::Error::other)
}

fn perf_lines() -> Vec<String> {
    let v = PERF.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for l in v.iter().filter(|l| l.frames > 0 || l.windows > 0) {
        let fps = if l.secs > 0.0 { l.frames as f64 / l.secs } else { 0.0 };
        // worst 1 %: the frame time 99 % of the frames stay under
        let mut left = l.frames.div_ceil(100);
        let mut p99 = 0;
        for (ms, &n) in l.hist.iter().enumerate().rev() {
            if left == 0 {
                break;
            }
            p99 = ms;
            left = left.saturating_sub(n as u64);
        }
        let n = l.windows.max(1) as f64;
        let (lo, pr, gp) = (l.logic / n, l.prep / n, l.gpu / n);
        let sum = (lo + pr + gp).max(1e-9);
        out.push(format!(
            "level {}: {} frames in {:.0} s, average {fps:.1} fps, worst 1% {p99} ms ({:.1} fps); per field logic {lo:.1} ms, preparation {pr:.1} ms, GPU {gp:.1} ms ({:.0}% / {:.0}% / {:.0}%)",
            if l.level == u32::MAX { "-".to_string() } else { l.level.to_string() }, l.frames, l.secs,
            if p99 > 0 { 1000.0 / p99 as f64 } else { 0.0 }, lo / sum * 100.0, pr / sum * 100.0, gp / sum * 100.0));
        if l.pause_n > 0 {
            let list: Vec<String> = l.pauses.iter().map(|(ms, f)| format!("{ms} ms at field {f}")).collect();
            out.push(format!("  pauses over 100 ms: {} ({}{})", l.pause_n, list.join(", "), if l.pause_n as usize > l.pauses.len() { ", ..." } else { "" }));
        }
    }
    out
}

static EXE_SHA: OnceLock<String> = OnceLock::new();

/// The exe's SHA-256 for the reports, read once on a background-priority thread (the exe is over 1 GB: never at exit).
fn start_exe_hash() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("gpu-report-sha".into()).spawn(|| {
            #[cfg(windows)]
            unsafe {
                win::SetThreadPriority(win::GetCurrentThread(), 0x0001_0000);
            }
            use sha2::Digest;
            use std::io::Read;
            let sha = std::env::current_exe().and_then(std::fs::File::open).and_then(|mut f| {
                let mut h = sha2::Sha256::new();
                let mut buf = vec![0u8; 1 << 20];
                loop {
                    let n = f.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    h.update(&buf[..n]);
                }
                Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>())
            });
            let _ = EXE_SHA.set(sha.unwrap_or_else(|e| format!("not read: {e}")));
        });
    });
}

fn report_text(reason: &str, when: &str) -> String {
    let mut t = vec![
        "Ratchet: Gladiator PC - graphics report (nothing is sent anywhere)".to_string(),
        format!("reason: {reason}"),
        format!("time: {when}"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        let sha = EXE_SHA.get().map_or("still being computed", String::as_str);
        let len = std::fs::metadata(&exe).map_or(0, |m| m.len());
        t.push(format!("exe: {} ({len} bytes, build {}), SHA-256 {sha}", exe.display(), build_id()));
    }
    t.extend(system_lines());
    let (state, checks) = {
        let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.get_or_insert_with(State::default);
        let mut lines = Vec::new();
        for gpu in &s.gpu {
            lines.push(format!("gpu: {gpu}"));
        }
        lines.push("video memory: not reported by wgpu".into());
        lines.push(format!("mode: {}{}; window {} x {}; MSAA {}x; ROV {}", s.current.map_or("software GS", Mode::name),
            if s.explicit { " (WGPU_BACKEND/DL_MSAA/DL_SHADOW_ROV)" } else { "" }, s.window.0, s.window.1, s.msaa.max(1), if s.rov { "on" } else { "off" }));
        if let Ok(v) = std::env::var("DL_GPU_TRIED") {
            lines.push(format!("modes rejected earlier in this launch: {v}"));
        }
        let mut checks = vec!["self-check (got / want per area, RGB):".to_string()];
        for c in &s.checks {
            checks.push(format!("  {}: {} in {} ms{}", c.mode.name(), if c.ok { "ok" } else { "FAILED" }, c.ms,
                c.first_bad.as_ref().map_or(String::new(), |b| format!(" ({b})"))));
            checks.extend(c.lines.iter().map(|l| format!("    {l}")));
        }
        if !s.events.is_empty() {
            checks.push("events:".into());
            checks.extend(s.events.iter().map(|e| format!("  {e}")));
        }
        checks.push(format!("GPU errors: {}", if s.errors.is_empty() { "none".to_string() } else { String::new() }));
        checks.extend(s.errors.iter().map(|e| format!("  {e}")));
        (lines, checks)
    };
    t.extend(state);
    t.extend(checks);
    t.push("speed by level:".into());
    t.extend(perf_lines().into_iter().map(|l| format!("  {l}")));
    anon(&(t.join("\r\n") + "\r\n"))
}

fn write_dir(dir: &Path, reason: &str, when: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("report.txt"), report_text(reason, when))?;
    let opaque = |px: &[[u8; 4]]| px.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect::<Vec<u8>>();
    {
        let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = g.as_ref() {
            for c in s.checks.iter().filter(|c| !c.gpu.is_empty()) {
                write_png(&dir.join(format!("check-{}-software.png", c.mode.name())), W, H, &opaque(&c.soft))?;
                write_png(&dir.join(format!("check-{}-gpu.png", c.mode.name())), W, H, &opaque(&c.gpu))?;
            }
            if let Some(cells) = &s.black {
                let k = 8;
                let mut px = Vec::with_capacity((CELLS[0] * CELLS[1] * k * k * 4) as usize);
                for y in 0..CELLS[1] * k {
                    for x in 0..CELLS[0] * k {
                        let c = cells[((y / k) * CELLS[0] + x / k) as usize];
                        px.extend([c[0], c[1], c[2], 255]);
                    }
                }
                write_png(&dir.join("black-world.png"), CELLS[0] * k, CELLS[1] * k, &px)?;
            }
        }
    }
    let ring: Vec<String> = RING.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(_, l)| l.clone()).collect();
    std::fs::write(dir.join("log-last-10-min.txt"), anon(&(ring.join("\r\n") + "\r\n")))?;
    let log = std::env::var_os("DL_PLAY_LOG").map_or_else(|| PathBuf::from("dl-play.log"), PathBuf::from);
    for src in [log, PathBuf::from("dl-play.err")] {
        if let Ok(d) = std::fs::read(&src) {
            let name = src.file_name().map_or_else(|| "log".into(), |n| n.to_string_lossy().into_owned());
            std::fs::write(dir.join(name), anon(&String::from_utf8_lossy(&d)))?;
        }
    }
    Ok(())
}

/// Exit reports: the last 3 are kept (only folders inside report/ whose report.txt says "reason: exit").
fn rotate(base: &Path) {
    let Ok(rd) = std::fs::read_dir(base) else { return };
    let mut exits: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| {
        std::fs::read_to_string(p.join("report.txt")).is_ok_and(|t| t.lines().nth(1).is_some_and(|l| l.trim() == "reason: exit"))
    }).collect();
    exits.sort();
    while exits.len() > 3 {
        let p = exits.remove(0);
        if p.parent() == Some(base) {
            let _ = std::fs::remove_dir_all(&p);
        }
    }
}

/// Writes <game data dir>/report/<date-time>/ on a low-priority thread (`wait`: until it is written). `notify`: then a
/// message box names the folder (the watchdog ran out of modes).
pub fn write_report(reason: &str, wait: bool, notify: bool) -> Option<PathBuf> {
    if !enabled() {
        return None;
    }
    let base = data_dir().join("report");
    let (stamp, when) = local_time();
    let mut dir = base.join(&stamp);
    let mut n = 2;
    while dir.exists() {
        dir = base.join(format!("{stamp}-{n}"));
        n += 1;
    }
    let (d, reason) = (dir.clone(), reason.to_string());
    let job = std::thread::Builder::new().name("gpu-report".into()).spawn(move || {
        #[cfg(windows)]
        unsafe {
            // THREAD_MODE_BACKGROUND_BEGIN: low CPU and disk priority
            win::SetThreadPriority(win::GetCurrentThread(), 0x0001_0000);
        }
        match write_dir(&d, &reason, &when) {
            Ok(()) => eprintln!("gpu-check: report in {}", anon(&d.display().to_string())),
            Err(e) => eprintln!("gpu-check: report not written: {e}"),
        }
        if reason == "exit" {
            rotate(&base);
        }
        #[cfg(windows)]
        if notify {
            let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
            let text = wide(&format!("The game could not find a graphics mode that shows the world on this GPU.\n\nA report was saved in:\n{}", d.display()));
            unsafe { win::MessageBoxW(0, text.as_ptr(), wide("Ratchet: Gladiator PC").as_ptr(), 0x30) };
            let _ = std::process::Command::new("explorer").arg(&d).spawn();
        }
        #[cfg(not(windows))]
        let _ = notify;
    });
    if wait {
        if let Ok(j) = job {
            let _ = j.join();
        }
    }
    Some(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_names_round_trip() {
        for m in MODES {
            assert_eq!(Mode::parse(m.name()), Some(m));
        }
        assert_eq!(Mode::simple(wgpu::Backends::VULKAN), Mode::VulkanNoMsaa);
    }

    /// The scene's software picture matches the expected numbers (the GPU is compared against it in the game).
    #[test]
    fn software_reference_matches_numbers() {
        let (world, hud) = scene();
        let mut gs = Gs::new(vec![0; VRAM_SIZE], 0);
        gs.gif_slice(&world);
        gs.gif_slice(&hud);
        let soft: Vec<[u8; 4]> = gs.read_px(0, FBP * 32, FBW, W, H).into_iter().map(u32::to_le_bytes).collect();
        let bad: Vec<String> = REGIONS.iter().filter_map(|&(name, x, y, want)| {
            let got = rgb(soft[(y * W + x) as usize]);
            (diff(got, want) > TOL).then(|| format!("{name}: {} want {}", hex(got), hex(want)))
        }).collect();
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn report_is_written() {
        let dir = std::env::temp_dir().join(format!("gpu-check-test-{}", std::process::id()));
        std::env::set_var("DL_DATA_DIR", &dir);
        note_frame(3, Duration::from_millis(16), 10);
        note_frame(3, Duration::from_millis(150), 11);
        note_window(3, 4.0, 6.0, 8.0);
        push_line("a log line".into());
        let out = write_report("exit", true, false).expect("report dir");
        let text = std::fs::read_to_string(out.join("report.txt")).expect("report.txt");
        assert!(text.contains("reason: exit") && text.contains("level 3: 2 frames") && text.contains("150 ms at field 11"), "{text}");
        assert!(std::fs::read_to_string(out.join("log-last-10-min.txt")).unwrap().contains("a log line"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The whole check on this machine's GPU (headless): DL_MSAA=16 for the ROV path.
    #[test]
    #[ignore]
    fn gpu_matches_software() {
        let mut hw = Hw::new().expect("GPU");
        let c = self_check(&mut hw, Mode::Dx12);
        for l in &c.lines {
            eprintln!("{l}");
        }
        eprintln!("samples {} rov {} (runs {}) in {} ms", hw.samples, hw.shadow_rov.is_some(), hw.stats.shadow_rov_runs, c.ms);
        assert!(c.ok, "{:?}", c.first_bad);
        let again = self_check(&mut hw, Mode::Dx12);
        eprintln!("again: {} in {} ms", again.ok, again.ms);
    }
}
