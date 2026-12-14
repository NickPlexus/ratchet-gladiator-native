//! Deadlocked player: the recompiled game in a window, drawn by rac-rs's software GS pipeline (`gsfull`, threaded),
//! with gamepad or keyboard + mouse mapped onto the DualShock 2 report the game reads (scePadRead).
//!
//!   dl-play [STATE_DIR]      (default: states/s01; run from the port folder, stubs.txt is read from there)
//!
//! Controls: WASD left stick, mouse right stick (camera), LMB R1 (fire), RMB Triangle (weapon select), Space Cross
//! (jump), E Square, wheel R3, Q Triangle, C Circle, Shift L1, Ctrl L2, F R2, R L3, arrows D-pad, Enter / Esc Start, Tab Select,
//! F11 release / capture the mouse; close the window to quit.
#![windows_subsystem = "windows"]
use dlcore::gsfull;
use dlhw as hw;
mod gamepad;
mod prof;
mod cutscene_hold;

use ee_oracle::cpu::Cpu;
use gsfull::crtc::Crtc;
use gsfull::pipe::FieldIn;
use minifb::{Key, MouseButton, Window, WindowOptions};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const W: usize = 512;
const H: usize = 448;
/// Display width: the game runs its own 16:9 mode (anamorphic 512 x 448), shown stretched to 16:9.
const DW: usize = 796;
/// Mouse pixels per frame for a full right-stick deflection (DL_MOUSE=multiplier scales the sensitivity).
const MOUSE_FULL: f32 = 10.0;
/// The game's stick dead zone (fraction of full deflection): any mouse motion starts just past it.
const MOUSE_DEADZONE: f32 = 0.18;

/// Debugging, read once (as in dl-shot), counted in vblanks:
/// DL_POKE=addr=val,... (hex bytes) written every field from DL_POKE_FROM=N (default 0) to DL_POKE_TO=N (default forever);
/// DL_RAMDUMP=a,b,... EE RAM at those fields -> dl-ramdump-<field>.ram in the working directory;
/// DL_RAMDUMP_LEVEL=L: EE RAM once, 600 fields after the level byte (0x21de98) first becomes L -> dl-ramdump-level<L>.ram.
fn debug_pokes_and_dumps(cpu: &mut Cpu) {
    use std::sync::atomic::{AtomicU64, Ordering};
    struct Dbg {
        poke: Vec<(usize, u8)>,
        from: u64,
        to: u64,
        dumps: Vec<u64>,
        level: Option<u8>,
    }
    static DBG: std::sync::OnceLock<Option<Dbg>> = std::sync::OnceLock::new();
    static FIELD: AtomicU64 = AtomicU64::new(0);
    static LEVEL_AT: AtomicU64 = AtomicU64::new(u64::MAX);
    let Some(d) = DBG.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
        let poke: Vec<(usize, u8)> = std::env::var("DL_POKE").ok().map_or_else(Vec::new, |v| {
            v.split(',').filter_map(|e| e.split_once('=')).filter_map(|(a, b)| Some((usize::from_str_radix(a, 16).ok()?, u8::from_str_radix(b, 16).ok()?))).collect()
        });
        let dumps: Vec<u64> = std::env::var("DL_RAMDUMP").ok().map_or_else(Vec::new, |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
        let level = num("DL_RAMDUMP_LEVEL").map(|l| l as u8);
        (!poke.is_empty() || !dumps.is_empty() || level.is_some()).then(|| Dbg { poke, from: num("DL_POKE_FROM").unwrap_or(0), to: num("DL_POKE_TO").unwrap_or(u64::MAX), dumps, level })
    }) else {
        return;
    };
    let n = FIELD.fetch_add(1, Ordering::Relaxed);
    if (d.from..d.to).contains(&n) {
        for &(a, b) in &d.poke {
            cpu.mem.ram[a] = b;
        }
    }
    if d.dumps.contains(&n) {
        let _ = std::fs::write(format!("dl-ramdump-{n}.ram"), &cpu.mem.ram);
    }
    if let Some(l) = d.level {
        if cpu.mem.ram[0x21de98] == l && LEVEL_AT.load(Ordering::Relaxed) == u64::MAX {
            LEVEL_AT.store(n, Ordering::Relaxed);
        }
        if LEVEL_AT.load(Ordering::Relaxed).checked_add(600) == Some(n) {
            let _ = std::fs::write(format!("dl-ramdump-level{l}.ram"), &cpu.mem.ram);
            eprintln!("DL_RAMDUMP_LEVEL: level {l} RAM written at field {n}");
        }
    }
}

fn mouse_axis(d: f32) -> f32 {
    static SENS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let s = *SENS.get_or_init(|| std::env::var("DL_MOUSE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0));
    let v = d * s / MOUSE_FULL;
    if v.abs() < 1e-3 {
        0.0
    } else {
        v.signum() * (MOUSE_DEADZONE + (1.0 - MOUSE_DEADZONE) * v.abs().min(1.0))
    }
}
/// Instruction count at the last vblank (hang detector).
static LAST_VB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// DL_PCSAMPLE=a,b: while on (fields a..b), the game loop records the guest PC every 16 dispatches (a compiled function
/// is one dispatch, an interpreted instruction one each: the samples land where the game runs uncompiled code).
static PC_SAMPLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// DL_SND_LLE=1: plays the 48 kHz stereo frames the game's own 989snd produces (`ee_oracle::snd_lle::SAMPLES`) on the
/// default output device (linear resampling to the device rate; silence while the queue is empty).
/// DL_AUDIO_GAIN scales this process's output from 0.0 (silent) to 1.0 (default).
/// Audio frames (48 kHz) the player keeps queued: ~67 ms, enough to ride over one slow field.
const TARGET_QUEUE: f64 = 3200.0;
/// Times the audio queue ran dry (each is a short gap in the sound); reported in dl-play.log.
/// Guest fields (vblanks) so far, the level byte now, and whether the on-screen counters are shown (F10, DL_OSD=0 starts hidden).
static GUEST_FIELDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CUR_LEVEL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
static OSD_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// On-screen counters: FPS (presented frames per second) and game speed (guest fields per second against the
/// guest's field rate, 100 % = full speed), each now (last half second) and averaged since the level changed.
struct Osd {
    win_t: Instant,
    win_frames: u64,
    win_fields: u64,
    avg_t: f64,
    avg_frames: u64,
    avg_fields: u64,
    level: u32,
}

impl Osd {
    fn new() -> Osd {
        Osd { win_t: Instant::now(), win_frames: 0, win_fields: GUEST_FIELDS.load(std::sync::atomic::Ordering::Relaxed), avg_t: 0.0, avg_frames: 0, avg_fields: 0, level: u32::MAX }
    }

    /// After every presented game frame; gives the new picture every half second.
    fn frame(&mut self, scale: u32) -> Option<(u32, u32, Vec<u16>)> {
        use std::sync::atomic::Ordering::Relaxed;
        self.win_frames += 1;
        let dt = self.win_t.elapsed().as_secs_f64();
        if dt < 0.5 {
            return None;
        }
        let fields_now = GUEST_FIELDS.load(Relaxed);
        let fields = fields_now.saturating_sub(self.win_fields);
        if dt > 1.5 {
            // the counters were not drawn for a while (a movie, the window hidden): start a new window, keep the averages
            (self.win_t, self.win_frames, self.win_fields) = (Instant::now(), 0, fields_now);
            return None;
        }
        let level = CUR_LEVEL.load(Relaxed);
        if level != self.level {
            (self.level, self.avg_t, self.avg_frames, self.avg_fields) = (level, 0.0, 0, 0);
        }
        // a slow window (loading, a stall of the game thread) still counts: it is what the player saw
        self.avg_t += dt;
        self.avg_frames += self.win_frames;
        self.avg_fields += fields;
        let hz = ee_oracle::ver::field_hz();
        let (fps, speed) = (self.win_frames as f64 / dt, fields as f64 / dt / hz * 100.0);
        let (afps, aspeed) = (self.avg_frames as f64 / self.avg_t, self.avg_fields as f64 / self.avg_t / hz * 100.0);
        (self.win_t, self.win_frames, self.win_fields) = (Instant::now(), 0, fields_now);
        let white = [235.0, 235.0, 235.0];
        let tint = |v: f64| if v >= 99.0 { [120.0, 235.0, 120.0] } else if v >= 90.0 { [245.0, 215.0, 80.0] } else { [245.0, 90.0, 80.0] };
        let lines = [
            (format!("FPS   {fps:5.1}  AVG {afps:5.1}"), white),
            (format!("SPEED {:4.0}%  AVG {:4.0}%", speed.min(999.0), aspeed.min(999.0)), tint(speed)),
        ];
        Some(hw::osd::render(&lines, scale))
    }
}

static AUDIO_UNDERRUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn start_audio() -> Option<cpal::Stream> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    let device = cpal::default_host().default_output_device()?;
    let config = device.default_output_config().ok()?;
    if config.sample_format() != cpal::SampleFormat::F32 {
        eprintln!("audio: unsupported output format {:?}", config.sample_format());
        return None;
    }
    let config: cpal::StreamConfig = config.into();
    let (rate, channels) = (config.sample_rate as f64, config.channels as usize);
    let step = 48_000.0 / rate;
    let gain = std::env::var("DL_AUDIO_GAIN").ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let (mut phase, mut a, mut b, mut started) = (0.0f64, (0.0f32, 0.0f32), (0.0f32, 0.0f32), false);
    let mut fill = TARGET_QUEUE;
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [f32], _| {
                let mut q = ee_oracle::snd_lle::SAMPLES.lock().unwrap();
                // (Re)start only with a cushion: after a hitch the queue refills before playing resumes, instead of
                // crackling on every late field.
                if !started && (q.len() as f64) < TARGET_QUEUE {
                    data.fill(0.0);
                    return;
                }
                started = true;
                // Drift control: the game makes 48 kHz audio on the host's video pacing, the device plays on its own
                // clock. Up to 0.5 % faster or slower playback keeps the queue near TARGET_QUEUE without audible pitch change.
                fill += (q.len() as f64 - fill) * 0.05;
                let rate_step = step * (1.0 + ((fill - TARGET_QUEUE) / TARGET_QUEUE * 0.005).clamp(-0.005, 0.005));
                for frame in data.chunks_mut(channels) {
                    while phase >= 1.0 {
                        phase -= 1.0;
                        a = b;
                        b = match q.pop_front() {
                            Some((l, r)) => (l as f32 / 32768.0, r as f32 / 32768.0),
                            None => {
                                // ran dry: fade out the last sample instead of a hard step (click) and rebuffer
                                if started {
                                    started = false;
                                    AUDIO_UNDERRUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                                (b.0 * 0.995, b.1 * 0.995)
                            }
                        };
                    }
                    let t = phase as f32;
                    let l = (a.0 + (b.0 - a.0) * t) * gain;
                    let r = (a.1 + (b.1 - a.1) * t) * gain;
                    phase += rate_step;
                    match frame.len() {
                        1 => frame[0] = (l + r) * 0.5,
                        _ => {
                            frame[0] = l;
                            frame[1] = r;
                            for x in &mut frame[2..] {
                                *x = 0.0;
                            }
                        }
                    }
                }
            },
            |e| eprintln!("audio: {e}"),
            None,
        )
        .ok()?;
    stream.play().ok()?;
    eprintln!("audio: device {rate} Hz, {channels} channels, gain {gain}");
    Some(stream)
}

mod hero_skin;
mod movie;

/// DL_HERO_SKIN: hero poses snapshotted on the game thread, keyed by the field's EE-ready instant (FieldTiming::ee_ready), for the GPU thread.
static HERO_POSES: std::sync::Mutex<std::collections::VecDeque<(Instant, hero_skin::Pose)>> = std::sync::Mutex::new(std::collections::VecDeque::new());

fn prepare_hero(subs: &[hero_skin::Sub], cap: &gsfull::gs::Capture) -> Option<hw::hero_pass::HeroFrame> {
    let ready = cap.field_timing?.ee_ready;
    let pose = {
        let poses = HERO_POSES.lock().ok()?;
        poses.iter().find(|(at, _)| *at == ready)?.1.clone()
    };
    let subs = subs.iter().map(|sub| {
        let vertices = hero_skin::project(sub, &pose).into_iter()
            .map(|v| [v.x, v.y, v.z, v.w, v.uv[0], v.uv[1], v.shade])
            .collect();
        (sub.tex, vertices, sub.idx.clone())
    }).collect();
    Some(hw::hero_pass::HeroFrame { subs, ofx: 1792.0, ofy: 1824.0 })
}

fn main() -> std::process::ExitCode {
    if let Some(dir) = std::env::var_os("DL_HD_KEYS") {
        return match gsfull::hd_keys(std::path::Path::new(&dir)) { Ok(()) => std::process::ExitCode::SUCCESS, Err(e) => { eprintln!("DL_HD_KEYS: {e}"); std::process::ExitCode::FAILURE } };
    }
    // Per-monitor DPI awareness before any window exists: with display scaling (125 %, 150 %, 4K) the window then gets
    // real pixels (no blurry bitmap stretch by Windows) and the fullscreen rectangle is the monitor's true size.
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::UI::HiDpi::{SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap()
}

/// The n-th display (0-based) in Windows' enumeration order, if there is one.
#[cfg(windows)]
fn monitor_nth(n: usize) -> Option<windows_sys::Win32::Graphics::Gdi::HMONITOR> {
    use windows_sys::Win32::Foundation::{BOOL, LPARAM, RECT};
    use windows_sys::Win32::Graphics::Gdi::{EnumDisplayMonitors, HDC, HMONITOR};
    unsafe extern "system" fn push(m: HMONITOR, _: HDC, _: *mut RECT, l: LPARAM) -> BOOL {
        (*(l as *mut Vec<HMONITOR>)).push(m);
        1
    }
    let mut v: Vec<HMONITOR> = Vec::new();
    unsafe { EnumDisplayMonitors(std::ptr::null_mut(), std::ptr::null(), Some(push), &mut v as *mut _ as LPARAM) };
    v.get(n).copied()
}

fn movie_skip(hwnd: usize, live_input: bool, armed: &mut bool) -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, VK_ESCAPE, VK_F4, VK_MENU, VK_RETURN, VK_SPACE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetForegroundWindow, PeekMessageW, TranslateMessage, PM_REMOVE, WM_CLOSE,
    };
    unsafe {
        let hwnd = hwnd as windows_sys::Win32::Foundation::HWND;
        let mut msg = std::mem::zeroed();
        while PeekMessageW(&mut msg, hwnd, 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if msg.message == WM_CLOSE {
                return true;
            }
        }
        let focused = GetForegroundWindow() == hwnd;
        if focused && GetAsyncKeyState(VK_MENU as i32) < 0 && GetAsyncKeyState(VK_F4 as i32) < 0 {
            return true;
        }
        if !focused || !live_input {
            *armed = false;
            return false;
        }
        let down = [VK_RETURN, VK_SPACE, VK_ESCAPE].iter().any(|&key| GetAsyncKeyState(key as i32) < 0)
            || gamepad::poll(true).is_some_and(|pad| pad.buttons & (gamepad::START | 0x40) != 0);
        // A button held when the movie opens must be released before it can skip.
        std::mem::replace(armed, !down) && down
    }
}

struct Input {
    buttons: u16,
    sticks: [u8; 4],
    quit: bool,
}

fn axis(neg: bool, pos: bool) -> u8 {
    match (neg, pos) {
        (true, false) => 0x00,
        (false, true) => 0xff,
        _ => 0x80,
    }
}

fn stick(v: f32) -> u8 {
    (128.0 + v.clamp(-1.0, 1.0) * 127.0) as u8
}

/// Relative mouse motion: the cursor is clipped to the window's client area and put back at its centre every read
/// (real client geometry from Win32, so window size / position / DPI do not matter).
#[cfg(windows)]
fn cursor_delta(win: &mut Window, captured: bool) -> (f32, f32) {
    use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect, GetCursorPos, SetCursorPos};
    static ANCHOR: std::sync::Mutex<Option<(i32, i32)>> = std::sync::Mutex::new(None);
    if !captured || !win.is_active() {
        *ANCHOR.lock().unwrap() = None;
        unsafe { ClipCursor(std::ptr::null()) };
        return (0.0, 0.0);
    }
    let hwnd = win.get_window_handle() as HWND;
    let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    let mut tl = POINT { x: 0, y: 0 };
    unsafe {
        GetClientRect(hwnd, &mut r);
        ClientToScreen(hwnd, &mut tl);
    }
    let (w, h) = (r.right - r.left, r.bottom - r.top);
    if w <= 0 || h <= 0 {
        return (0.0, 0.0);
    }
    let clip = RECT { left: tl.x, top: tl.y, right: tl.x + w, bottom: tl.y + h };
    let (cx, cy) = (tl.x + w / 2, tl.y + h / 2);
    // The anchor is where the cursor really landed after the last SetCursorPos (with display scaling it can be a pixel
    // off the requested centre, which would otherwise read as a constant drift every frame).
    let mut a = ANCHOR.lock().unwrap();
    let mut p = POINT { x: 0, y: 0 };
    unsafe {
        ClipCursor(&clip);
        GetCursorPos(&mut p);
    }
    let d = match *a {
        Some((ax, ay)) => (p.x - ax, p.y - ay),
        None => (0, 0),
    };
    let mut q = POINT { x: 0, y: 0 };
    unsafe {
        SetCursorPos(cx, cy);
        GetCursorPos(&mut q);
    }
    *a = Some((q.x, q.y));
    let dz = |v: i32| if v.abs() <= 1 { 0.0 } else { v as f32 };
    (dz(d.0), dz(d.1))
}

fn read_input(win: &mut Window, captured: bool, wheel_frames: &mut u32, smooth: &mut (f32, f32)) -> Input {
    let (rx, ry) = cursor_delta(win, captured);
    // light smoothing: the game samples the pad once per frame, the mouse moves in bursts
    smooth.0 = smooth.0 * 0.5 + rx * 0.5;
    smooth.1 = smooth.1 * 0.5 + ry * 0.5;
    let (dx, dy) = *smooth;
    let win: &Window = win;
    let k = |key| win.is_key_down(key);
    let mut b = 0u16;
    let mut set = |on: bool, bit: u16| {
        if on {
            b |= bit
        }
    };
    set(win.get_mouse_down(MouseButton::Left), 0x8); // R1 fire
    set(win.get_mouse_down(MouseButton::Right) || k(Key::Q), 0x10); // Triangle weapon select
    set(k(Key::Space), 0x40); // Cross jump
    set(k(Key::E), 0x80); // Square
    set(k(Key::C), 0x20); // Circle
    set(k(Key::LeftShift), 0x4); // L1
    set(k(Key::LeftCtrl), 0x1); // L2
    set(k(Key::F), 0x2); // R2
    set(k(Key::R), 0x200); // L3
    set(k(Key::Enter) || k(Key::Escape), 0x800); // Start (pause)
    set(k(Key::Tab), 0x100); // Select
    set(k(Key::Up), 0x1000);
    set(k(Key::Right), 0x2000);
    set(k(Key::Down), 0x4000);
    set(k(Key::Left), 0x8000);
    if win.get_scroll_wheel().is_some_and(|(_, y)| y != 0.0) {
        *wheel_frames = 6; // hold R3 for a few frames so the game sees the press
    }
    if *wheel_frames > 0 {
        *wheel_frames -= 1;
        b |= 0x400; // R3
    }
    let sticks = [
        stick(mouse_axis(dx)),
        stick(mouse_axis(dy)),
        axis(k(Key::A), k(Key::D)),
        axis(k(Key::W), k(Key::S)),
    ];
    Input { buttons: b, sticks, quit: false }
}

fn pad_report(buttons: u16, sticks: [u8; 4]) -> [u8; 18] {
    let nb = !buttons;
    let mut r = [0u8; 18];
    r[0] = (nb >> 8) as u8;
    r[1] = nb as u8;
    r[2..6].copy_from_slice(&sticks);
    let order = [0x2000u16, 0x8000, 0x1000, 0x4000, 0x10, 0x20, 0x40, 0x80, 4, 8, 1, 2];
    for (i, m) in order.iter().enumerate() {
        r[6 + i] = if buttons & m != 0 { 0xff } else { 0 };
    }
    r
}

/// The window is created and used on the game thread only (the vblank callback runs there): `Send` is never exercised.
struct GameWin(Window);
unsafe impl Send for GameWin {}
impl GameWin {
    fn w(&mut self) -> &mut Window {
        &mut self.0
    }
}

struct RenderThread {
    full: std::sync::Arc<gsfull::pipe::GsFull>,
    handle: Option<std::thread::JoinHandle<()>>,
    stopping: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for RenderThread {
    fn drop(&mut self) {
        self.stopping.store(true, Relaxed);
        self.full.stop_render();
        if let Some(handle) = self.handle.take() { let _ = handle.join(); }
    }
}

// Armed for every exit, including a panic outside the per-field render call.
struct RenderExit {
    full: std::sync::Arc<gsfull::pipe::GsFull>,
    failed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    stopping: std::sync::Arc<std::sync::atomic::AtomicBool>,
    last_presented: u64,
}

impl Drop for RenderExit {
    fn drop(&mut self) {
        if !self.stopping.load(Relaxed) {
            self.failed.store(true, Relaxed);
            eprintln!("gpu: fatal render exit; last successfully presented game field {}; requesting software restart (exit 76)", self.last_presented);
        }
        self.full.stop_render();
    }
}

fn capture_target(cap: &gsfull::gs::Capture) -> hw::Target {
    let fbp = cap.main_fbp.unwrap_or(gsfull::MAIN_FBP);
    hw::Target { fbp, fbw: gsfull::MAIN_FBW, w: gsfull::MAIN_W, h: gsfull::main_height(fbp) }
}

fn game_thread_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0;
    // GetCurrentThread returns a pseudo-handle for this thread.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    cycles
}

fn run() -> std::process::ExitCode {
    static MAX_PRESENT_GAP_NS: AtomicU64 = AtomicU64::new(0);
    static LONG_PRESENT_GAPS: AtomicU64 = AtomicU64::new(0);
    let state = std::env::args().nth(1).unwrap_or_else(|| "states/s01".into());
    // The disc image: voice / music streams and the pause menu read from it (the RU-patched US disc the states were saved on).
    if std::env::var("ORACLE_ISO").is_err() {
        std::env::set_var("ORACLE_ISO", "../ISO_new/gladiator/Ratchet - Gladiator (Europe, Australia) (En,Fr,De,Es,It).iso");
    }
    ee_game::register();
    // STATE = a disc image (.iso): cold boot from the disc (oracle cold.rs; the rules in cold_gl_frontend.txt and the 989snd answer for
    // command 76 are the ones `run_cold_gl.sh` uses), else a savestate folder
    let cold = state.to_ascii_lowercase().ends_with(".iso");
    if cold {
        std::env::set_var("ORACLE_ISO", &state);
        if std::env::var("COLD_HOOKS").is_err() && std::path::Path::new("cold_gl_frontend.txt").exists() {
            std::env::set_var("COLD_HOOKS", "cold_gl_frontend.txt");
        }
        if std::env::var("DL_SND_ZERO").is_err() {
            std::env::set_var("DL_SND_ZERO", "76");
        }
    }
    let mut cpu: Cpu = if cold {
        let (mut c, k) = ee_oracle::cold::boot(&state, "stubs.txt", std::env::var("COLD_HOOKS").ok().as_deref()).expect("cold boot");
        // Existing input recordings can select the audio backend they were captured with.
        if ee_oracle::ver::disc() == ee_oracle::ver::Disc::Gladiator
            && std::env::var_os("DL_SND_LLE").is_none()
            && std::env::var_os("DL_PADLOG").is_none()
        {
            std::env::set_var("DL_SND_LLE", "1");
        }
        c.cold = Some(Box::new(k));
        ee_oracle::cold::install(&mut c, true);
        c.mc.blank_default = true;
        // Normal play keeps the memory card between runs (APPDATA/Gladiator/saves); replays and DL_NO_SAVES=1 start from a blank card.
        // DL_REPLAY_DATA_DIR=dir: a replay runs on a copy of the memory card in dir/saves (never on the player's own saves)
        // Normal play gets the host clock (save dates, sceCdReadClock); replays keep the fixed zero clock (deterministic)
        // DL_REPLAY_REAL_CLOCK=1: a replay with the host clock too (the save list shows real dates and sorts as in the
        // recorded session, so the recorded menu choices load the same save; not deterministic)
        if std::env::var_os("DL_PADLOG").is_none() || std::env::var_os("DL_REPLAY_REAL_CLOCK").is_some_and(|v| v == "1") {
            ee_oracle::clock::set_real(true);
        }
        if let Some(dir) = std::env::var_os("DL_REPLAY_DATA_DIR") {
            std::env::set_var("DL_DATA_DIR", dir);
        }
        if (std::env::var_os("DL_PADLOG").is_none() || std::env::var_os("DL_REPLAY_DATA_DIR").is_some()) && !std::env::var_os("DL_NO_SAVES").is_some_and(|v| v != "0") {
            ee_oracle::mc::enable_persistence();
            eprintln!("saves: memory card files in {}", ee_oracle::mc::data_dir().join("saves").display());
        }
        c
    } else {
        let mut c = ee_oracle::load(&state);
        ee_oracle::load_stubs(&mut c, "stubs.txt");
        c
    };
    if cold {
        // the compiled functions count as soon as the code they were made from is in RAM (rebuilds: FlushCache, level byte in the vblank callback)
        cpu.rec = Some(Box::new(ee_oracle::rec::Table::build(&cpu.mem, 0)));
    } else {
        let level = cpu.mem.ram[0x21de98] as u32;
        cpu.rec = Some(Box::new(ee_oracle::rec::Table::build(&cpu.mem, level)));
        let sp = cpu.g(29) as u32;
        cpu.vsync = Some((sp, sp | 8));
        cpu.vsync_armed = true;
    }
    cpu.pad = Some(pad_report(0, [0x80; 4]));

    let (jtx, jrx) = std::sync::mpsc::channel();
    let early_vif = std::env::var_os("DL_EARLY_VIF").is_some_and(|v| v == "1")
        && !std::env::var_os("RAC_GSFULL_DROP").is_some_and(|v| v != "0")
        && std::env::var_os("RAC_GSFULL_QDUMP").is_none();
    let field_fence = early_vif.then(|| jtx.clone());
    cpu.mem.gsq = Some(jtx);
    let mut jrx = Some(jrx);
    let early_jobs = if early_vif { jrx.take() } else { None };

    let fullscreen = std::env::var("DL_BORDERLESS").as_deref() == Ok("1");
    let mut gw = GameWin(Window::new(
        "Ratchet: Gladiator",
        DW,
        H,
        WindowOptions { none: fullscreen, borderless: fullscreen, title: !fullscreen, resize: !fullscreen, scale: minifb::Scale::FitScreen, scale_mode: minifb::ScaleMode::AspectRatioStretch, ..WindowOptions::default() },
    )
    .expect("window"));
    if fullscreen {
        use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromWindow, MONITORINFO, MONITOR_DEFAULTTONEAREST};
        use windows_sys::Win32::UI::WindowsAndMessaging::{SetWindowPos, SWP_NOZORDER, SWP_SHOWWINDOW};
        unsafe {
            let hwnd = gw.0.get_window_handle() as _;
            let mut info: MONITORINFO = std::mem::zeroed();
            info.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
            // DL_MONITOR=N (1 = first): the display to fill; default = the one the window opened on
            let mon = std::env::var("DL_MONITOR").ok().and_then(|v| v.parse::<usize>().ok()).and_then(|n| monitor_nth(n.checked_sub(1)?))
                .unwrap_or_else(|| MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST));
            if GetMonitorInfoW(mon, &mut info) != 0 {
                let r = info.rcMonitor;
                SetWindowPos(hwnd, std::ptr::null_mut(), r.left, r.top, r.right-r.left, r.bottom-r.top, SWP_NOZORDER | SWP_SHOWWINDOW);
            }
        }
    }
    gw.0.set_cursor_visibility(false);
    let hwnd = gw.0.get_window_handle() as isize;
    let renderer = if std::env::var("DL_GPU").is_ok_and(|v| v == "0") {
        None
    } else {
        let hwnd = std::num::NonZeroIsize::new(hwnd).expect("Win32 window handle");
        hw::Hw::window_with_fallback(|| wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(raw_window_handle::RawDisplayHandle::Windows(raw_window_handle::WindowsDisplayHandle::new())),
            raw_window_handle: raw_window_handle::RawWindowHandle::Win32(raw_window_handle::Win32WindowHandle::new(hwnd)),
        })
    };
    let gpu_failed = renderer.as_ref().map(hw::Hw::failure_flag);
    let (ftx, full) = gsfull::pipe::start(if cold { "" } else { &state }, early_jobs, renderer.is_some()).expect("gsfull start");
    if let Some(h) = &renderer {
        let owner = full.clone();
        h.wake_on_failure(move || owner.stop_render());
    }
    let _audio = start_audio();
    let mut buf = vec![0u32; W * H];
    let mut wbuf = vec![0u32; DW * H];
    // Target resolution is independent of the window's output resolution.
    let render_scale = std::env::var("DL_RENDER_SCALE").ok().and_then(|v| v.parse::<u32>().ok())
        .filter(|v| (1..=3).contains(v)).unwrap_or(if hw::adapter_is_integrated() { 1 } else { 2 });
    let (gw_w, gw_h) = (1920usize, 1080usize);
    // GPU renderer on its own thread: takes the newest captured field, draws it, publishes the 1920 x 1080 picture
    let gpu_out: std::sync::Arc<std::sync::Mutex<(Vec<u32>, u64, f64)>> = std::sync::Arc::new(std::sync::Mutex::new((Vec::new(), 0, 0.0)));
    let use_gpu = full.gpu;
    // GS -> memory downloads are a barrier for the EE (see oracle_gl/src/dl_sync.rs); DL_ASYNC_DOWNLOADS=1 keeps the old race
    if !std::env::var_os("DL_ASYNC_DOWNLOADS").is_some_and(|v| v != "0") {
        let barrier = full.clone();
        let _ = ee_oracle::dl_sync::HOOK.set(Box::new(move |n, m, ram| barrier.wait_downloads(n, m, ram)));
    }
    // The host plays PSS movies on the GPU path. DL_NO_MOVIES=1 skips them.
    if use_gpu && !std::env::var_os("DL_NO_MOVIES").is_some_and(|v| v != "0") {
        let movie_full = full.clone();
        let movie_gpu_failed = gpu_failed.clone();
        let hwnd = gw.0.get_window_handle() as usize;
        let override_track = std::env::var("DL_MOVIE_TRACK").ok()
            .and_then(|v| v.parse::<usize>().ok())
            .and_then(|index| [0, 2, 3, 4, 5].get(index).copied());
        let live_input = std::env::var_os("DL_PADLOG").is_none();
        let _ = ee_oracle::MOVIE_HOOK.set(Box::new(move |iso, lba, length, track| {
            let track = override_track.unwrap_or(track);
            eprintln!("movie: LBA {lba:#x}, {length} bytes, audio stream {track}");
            ee_oracle::snd_lle::SAMPLES.lock().unwrap().clear();
            let wav = std::sync::Mutex::new(Vec::<(i16, i16)>::new());
            let dump = std::env::var_os("DL_MOVIE_WAV");
            let mut skip_armed = false;
            let (pictures, skipped) = movie::play(
                iso,
                lba,
                length,
                track,
                &|p| movie_full.push_movie(p.w, p.h, p.rgba),
                &|s| {
                    if let Ok(mut q) = ee_oracle::snd_lle::SAMPLES.lock() {
                        q.extend(s.iter().copied());
                    }
                    if dump.is_some() {
                        wav.lock().unwrap().extend_from_slice(s);
                    }
                },
                &mut || movie_gpu_failed.as_ref().is_some_and(|failed| failed.load(Relaxed)) || movie_skip(hwnd, live_input, &mut skip_armed),
            );
            if skipped {
                ee_oracle::snd_lle::SAMPLES.lock().unwrap().clear();
            }
            eprintln!("movie: LBA {lba:#x} presented {pictures} pictures, skipped={skipped}");
            if let Some(path) = dump {
                let w = wav.lock().unwrap();
                let n = (w.len() * 4) as u32;
                let mut f = Vec::with_capacity(44 + n as usize);
                f.extend_from_slice(b"RIFF");
                f.extend_from_slice(&(36 + n).to_le_bytes());
                f.extend_from_slice(b"WAVEfmt ");
                f.extend_from_slice(&16u32.to_le_bytes());
                f.extend_from_slice(&1u16.to_le_bytes());
                f.extend_from_slice(&2u16.to_le_bytes());
                f.extend_from_slice(&48000u32.to_le_bytes());
                f.extend_from_slice(&(48000u32 * 4).to_le_bytes());
                f.extend_from_slice(&4u16.to_le_bytes());
                f.extend_from_slice(&16u16.to_le_bytes());
                f.extend_from_slice(b"data");
                f.extend_from_slice(&n.to_le_bytes());
                for (l, r) in w.iter() {
                    f.extend_from_slice(&l.to_le_bytes());
                    f.extend_from_slice(&r.to_le_bytes());
                }
                let _ = std::fs::write(path, f);
            }
        }));
    }
    // Drops before Cpu (which owns GameWin in its vblank callback): surface dies before HWND.
    let mut render_thread = RenderThread { full: full.clone(), handle: None, stopping: Default::default() };
    if use_gpu {
        let (full, out) = (full.clone(), gpu_out.clone());
        // RenderThread joins before GameWin is dropped; Hw must satisfy Send (checked by spawn).
        let mut h = renderer.expect("selected GPU renderer");
        let stopping = render_thread.stopping.clone();
        render_thread.handle = Some(std::thread::Builder::new()
            .name("gpu-render".into())
            .spawn(move || {
                let mut render_end = RenderExit { full: full.clone(), failed: h.failure_flag(), stopping, last_presented: 0 };
                eprintln!("gpu: ready");
                let hero_subs = std::env::var("DL_HERO_SKIN").ok().and_then(|d| match hero_skin::Asset::load(std::path::Path::new(&d)) {
                    Ok(a) => {
                        let tx: Vec<_> = a.textures.into_iter().map(|t| (t.w, t.h, t.rgba)).collect();
                        h.set_hero_textures(&tx);
                        eprintln!("hero skin: {} submeshes from {d}", a.subs.len());
                        Some(std::sync::Arc::<[hero_skin::Sub]>::from(a.subs))
                    }
                    Err(e) => {
                        eprintln!("hero skin: {e}");
                        None
                    }
                });
                let trace_slow_present = std::env::var_os("DL_TRACE_SLOW_PRESENT").is_some_and(|v| v != "0");
                let split_prepare = std::env::var_os("DL_GPU_PREPARE").is_some_and(|v| v != "0");
                let prepared = split_prepare.then(|| {
                    let (tx, rx) = std::sync::mpsc::sync_channel(0);
                    let capture = full.clone();
                    let samples = h.sample_count();
                    let hero_subs = hero_subs.clone();
                    std::thread::Builder::new()
                        .name("gpu-prepare".into())
                        .spawn(move || {
                            loop {
                                // Movie pictures pass through here too: the render thread only reads this channel, and
                                // waiting for game captures alone left movies black (sound only) in this mode.
                                let cap = match capture.wait_capture_or_movie() {
                                    Ok(Some(cap)) => cap,
                                    Ok(None) => break,
                                    Err(movie) => {
                                        if tx.send(Err(movie)).is_err() {
                                            break;
                                        }
                                        continue;
                                    }
                                };
                                let started = trace_slow_present.then(Instant::now);
                                let tg = capture_target(&cap);
                                let frame = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                                    hw::Hw::prepare(&cap, tg, render_scale, samples))).ok();
                                let hero = hero_subs.as_deref().and_then(|subs| prepare_hero(subs, &cap));
                                let prepared_at = started.map(|started| (started, Instant::now()));
                                if tx.send(Ok((cap, frame, hero, prepared_at))).is_err() {
                                    break;
                                }
                            }
                        })
                        .expect("gpu thread preparation");
                    rx
                });
                let mut init: Option<Vec<u32>> = None;
                let mut first = true;
                let low_dump_on = std::env::var_os("DL_DUMP_LOWDRAW").is_some_and(|v| v == "1");
                let (mut low_prev_prims, mut low_dumps) = (0usize, 0u32);
                let mut last_present = None;
                let mut cutscene_hold = cutscene_hold::Hold::default();
                let hold_enabled = !std::env::var_os("DL_CUTSCENE_HOLD").is_some_and(|v| v == "0");
                let mut osd = Osd::new();
                let async_downloads = std::env::var_os("DL_GS_READBACK_ASYNC").is_some_and(|v| v != "0");
                let download_device = h.download_device();
                let download_worker = if async_downloads {
                    let (tx, rx) = std::sync::mpsc::sync_channel::<hw::FrameDownloads>(2);
                    let owner = full.clone();
                    let device = download_device.clone();
                    std::thread::Builder::new().name("gpu-readback".into()).spawn(move || {
                        for batch in rx {
                            let mut downloads = batch.finish(&device);
                            owner.push_downloads(&mut downloads, 0);
                        }
                    }).ok().map(|_| tx)
                } else {
                    None
                };
                let mut trace = trace_slow_present.then(|| std::fs::File::create("dl-present-trace.tsv").ok())
                    .flatten()
                    .map(std::io::BufWriter::new);
                loop {
                    if h.failure_flag().load(Relaxed) { break; }
                    let waiting = trace.as_ref().map(|_| Instant::now());
                    let next = if let Some(rx) = &prepared {
                        let Ok(packet) = rx.recv() else { break };
                        packet
                    } else {
                        match full.wait_capture_or_movie() {
                            Ok(Some(cap)) => Ok((cap, None, None, None)),
                            Ok(None) => break,
                            Err(movie) => Err(movie),
                        }
                    };
                    let (cap, frame, hero, prepared_at) = match next {
                        Ok(packet) => packet,
                        Err((mw, mh, rgba)) => {
                            cutscene_hold.reset();
                            {
                                // a movie picture: shown instead of the game's target until the next field arrives
                                let mut rc = windows_sys::Win32::Foundation::RECT { left: 0, top: 0, right: 0, bottom: 0 };
                                unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect(hwnd as _, &mut rc) };
                                h.present_movie((rc.right - rc.left) as u32, (rc.bottom - rc.top) as u32, mw, mh, &rgba);
                                continue;
                            }
                        }
                    };
                    h.movie_active = false;
                    full.gpu_taken.fetch_max(cap.seq, std::sync::atomic::Ordering::SeqCst);
                    if init.is_none() {
                        init = full.take_init();
                    }
                    let t = Instant::now();
                    let tg = capture_target(&cap);
                    let batch = h.begin_downloads(&cap, tg);
                    let submitted_readback = trace.as_ref().filter(|_| batch.is_some()).map(|_| Instant::now());
                    if let Some(batch) = batch {
                        let inline = match &download_worker {
                            Some(tx) => tx.send(batch).err().map(|e| e.0),
                            None => Some(batch),
                        };
                        if let Some(batch) = inline {
                            let mut dl = batch.finish(&download_device);
                            full.push_downloads(&mut dl, cap.seq);
                        }
                    }
                    full.mark_done(cap.seq);
                    let downloaded = trace.as_ref().map(|_| Instant::now());
                    let field_timing = cap.field_timing;
                    let capture_frame = cap.gif_dump.is_some();
                    // Keep the swapchain's last full image briefly, while still executing
                    // every GS draw and readback against the real, changing render targets.
                    let hold_present = hold_enabled && !first && cutscene_hold.update(
                        cap.seq, &cutscene_hold::inspect(&cap), Instant::now());
                    let suppress_present = (cap.suppress_present && !first) || hold_present;
                    h.hero = if prepared.is_some() {
                        hero
                    } else {
                        hero_subs.as_deref().and_then(|subs| prepare_hero(subs, &cap))
                    };
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let init = init.as_deref().filter(|px| px.len() == (tg.w * tg.h) as usize);
                        let init = if first { init } else { None };
                        if let Some(frame) = frame {
                            h.render_prepared(&cap, frame, init, capture_frame)
                        } else {
                            h.render(&cap, tg, init, render_scale, capture_frame)
                        }
                    }));
                    if let Ok(Some(rgba)) = &r {
                        // DL_DUMP_LOWDRAW=1: only the fields with far fewer prims than the one before (the grey/black cutscene
                        // frames), the field before them too; at most 40 dumps
                        let prims = cap.prims.len();
                        let low = prims < 400 && low_prev_prims > 800;
                        if !low_dump_on || (low && low_dumps < 40) {
                            if low_dump_on {
                                low_dumps += 1;
                                eprintln!("gpu: low-draw field {} ({prims} prims after {low_prev_prims})", cap.gif_dump.as_ref().map_or(0, |d| d.field));
                            }
                            if let Err(e) = hw::write_window_capture(&cap, tg, render_scale, rgba) {
                                eprintln!("gpu: could not write window capture: {e}");
                            }
                        }
                        low_prev_prims = prims;
                    }
                    let seq = cap.seq;
                    full.recycle_capture(cap);
                    if let Err(e) = r {
                        let m = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                        eprintln!("gpu: fatal render panic: {m}");
                        if let Ok(mut d) = hw::DIAG.lock() {
                            *d = format!("RENDER PANIC: {m}");
                        }
                        break;
                    }
                    first = false;
                    let mut rc = windows_sys::Win32::Foundation::RECT { left: 0, top: 0, right: 0, bottom: 0 };
                    unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect(hwnd as _, &mut rc) };
                    let tp = Instant::now();
                    let (cw, ch) = ((rc.right - rc.left) as u32, (rc.bottom - rc.top) as u32);
                    h.osd_show = OSD_ON.load(Relaxed);
                    if h.osd_show {
                        if let Some(pic) = osd.frame((ch / 360).clamp(1, 4)) {
                            h.osd = Some(pic);
                        }
                    }
                    if suppress_present {
                        continue;
                    }
                    if !h.present_window(cw, ch) {
                        cutscene_hold.reset();
                        continue;
                    }
                    render_end.last_presented = seq;
                    let presented = Instant::now();
                    if let Some(previous) = last_present.replace(presented) {
                        let gap = presented.duration_since(previous).as_nanos() as u64;
                        MAX_PRESENT_GAP_NS.fetch_max(gap, Relaxed);
                        if gap > 20_000_000 {
                            LONG_PRESENT_GAPS.fetch_add(1, Relaxed);
                            if let (Some(trace), Some(waiting), Some(downloaded)) = (&mut trace, waiting, downloaded) {
                                use std::io::Write;
                                let ms = |elapsed: Duration| elapsed.as_secs_f64() * 1e3;
                                let (before_prepare, during_prepare) = prepared_at.map_or((0.0, 0.0), |(started, finished)| {
                                    (ms(started.saturating_duration_since(waiting)),
                                     ms(finished.saturating_duration_since(waiting.max(started))))
                                });
                                let stats = &h.stats;
                                let record_ms = (stats.ms_gpu - stats.ms_render_setup
                                    - stats.ms_encoder_finish - stats.ms_submit).max(0.0);
                                let _ = write!(
                                    trace, "{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}",
                                    LAST_VB.load(Relaxed), gap as f64 / 1e6, ms(waiting - previous),
                                    ms(t - waiting), ms(downloaded - t), ms(tp - downloaded), ms(presented - tp),
                                    submitted_readback.map_or(0.0, |submitted| ms(submitted - t)),
                                    before_prepare, during_prepare,
                                    stats.ms_tex, stats.ms_render_setup, record_ms, stats.ms_encoder_finish, stats.ms_submit,
                                );
                                if let Some(f) = field_timing {
                                    let offset = |end: Instant, start: Instant| {
                                        ms(end.saturating_duration_since(start)) - ms(start.saturating_duration_since(end))
                                    };
                                    let ee_offset = offset(f.ee_start, previous);
                                    let _ = write!(trace, "\t{}\t{ee_offset:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}",
                                        f.field, ms(f.ee_ready - f.ee_start), offset(f.vif_start, f.ee_ready),
                                        ms(f.vif_done - f.vif_start), offset(f.gs_start, f.vif_done),
                                        ms(f.capture_ready - f.gs_start),
                                        ms(prepared_at.map_or(t, |(start, _)| start) - f.capture_ready));
                                    let _ = write!(trace, "\t{:.2}\t{}\t{:.3}\t{}",
                                        f.gs_work_ns as f64 / 1e6, f.gs_cycles,
                                        f.gs_publish_wait_ns as f64 / 1e6, f.vif_cycles);
                                }
                                let _ = writeln!(trace);
                                // Keep the long stalls that occur just before a bounded replay is stopped.
                                if gap >= 35_000_000 {
                                    let _ = trace.flush();
                                }
                            }
                        }
                    }
                    let pn = presented.duration_since(tp).as_nanos() as u64;
                    hw::PRESENT_NS.fetch_add(pn, std::sync::atomic::Ordering::Relaxed);
                    hw::PRESENT_MAX_NS.fetch_max(pn, std::sync::atomic::Ordering::Relaxed);
                    if let Ok(mut d) = hw::DIAG.lock() {
                        *d = h.diag();
                    }
                    let px: Vec<u32> = Vec::new();
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    if let Ok(mut o) = out.lock() {
                        o.0 = px;
                        o.1 += 1;
                        o.2 += ms;
                    }
                }
            })
            .expect("gpu thread"));
    }
    let mut gbuf = vec![0u32; gw_w * gw_h];
    let mut hw_frames = 0u64;
    let mut hw_ms = 0f64;
    let mut start_was = false;
    let (mut captured, mut f11_was, mut wheel, mut smooth) = (true, false, 0u32, (0f32, 0f32));
    let mut f10_was = false;
    if std::env::var("DL_OSD").is_ok_and(|v| v == "0") {
        OSD_ON.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // The mouse is released while the game is (probably) paused: Start toggles that guess; a click into the window takes
    // the mouse back (that click is not passed to the game).
    let (mut paused_guess, mut lmb_was, mut swallow_lmb) = (false, false, false);
    let mut next = Instant::now();
    let log_path = std::env::var_os("DL_PLAY_LOG").unwrap_or_else(|| "dl-play.log".into());
    let mut log = std::fs::File::create(&log_path).expect("log");
    let pad_replay = std::env::var_os("DL_PADLOG").map(|path| {
        let data = std::fs::read(path).expect("pad replay");
        assert!(!data.is_empty() && data.len() % 18 == 0, "invalid pad replay length");
        data
    });
    let mut padlog = pad_replay.is_none().then(|| std::io::BufWriter::new(std::fs::File::create("dl-play.pad").expect("pad log")));
    let (mut field, t_start, mut t_last) = (0u64, Instant::now(), 0f64);
    // per-window timing (the log line every 60 fields): game code between vblanks, blocked on the send into the
    // VU1 stage, the pacing sleep; and the VU1 / GS stages' work over the same window (deltas of their counters)
    let (mut cb_end, mut w_ee, mut w_send, mut w_sleep) = (Instant::now(), 0f64, 0f64, 0f64);
    let mut w_prev = [0u64; 4];
    // DL_SAMPLE_FROM=a DL_SAMPLE_TO=b: sampling profile of the game thread over fields a..b, written to stderr (dl-play.err)
    let s_from: Option<u64> = std::env::var("DL_SAMPLE_FROM").ok().and_then(|v| v.parse().ok());
    let s_to: u64 = std::env::var("DL_SAMPLE_TO").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX);
    let vu1_win: Option<(u64, u64)> = std::env::var("DL_SAMPLE_VU1").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))));
    let mut vu1_sampler: Option<prof::Sampler> = None;
    let pc_win: Option<(u64, u64)> = std::env::var("DL_PCSAMPLE").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))));
    #[cfg(feature = "ee-trace")]
    let ee_window = std::env::var("DL_EE_TRACE").ok().map(|value| {
        let (from, to) = value.split_once(',').expect("DL_EE_TRACE=from,to");
        let from = from.parse::<u64>().expect("DL_EE_TRACE start field");
        let to = to.parse::<u64>().expect("DL_EE_TRACE end field");
        assert!(from < to, "DL_EE_TRACE requires from < to");
        if from == 0 {
            ee_oracle::ee_trace::start();
        }
        (from, to)
    });
    let mut sampler: Option<prof::Sampler> = None;
    let mut vu0_profile_start = None;
    // Follow the guest's SetGsCrt mode. DL_HZ remains a diagnostic override of host pacing.
    let hz_override = std::env::var("DL_HZ").ok().and_then(|v| v.parse::<f64>().ok())
        .filter(|hz| (1.0..=1000.0).contains(hz));
    let mut hz = hz_override.unwrap_or_else(ee_oracle::ver::field_hz);
    let mut frame_time = Duration::from_secs_f64(1.0 / hz);
    let trace_fields = use_gpu && std::env::var_os("DL_TRACE_SLOW_PRESENT").is_some_and(|v| v != "0");
    let hero_skin_on = use_gpu && std::env::var_os("DL_HERO_SKIN").is_some();
    let mut ee_cycles = if trace_fields { game_thread_cycles() } else { 0 };
    let mut ee_icount = cpu.icount;
    struct Quit;

    let run_gpu_failed = gpu_failed.clone();
    cpu.vblank_cb = Some(Box::new(move |cpu: &mut Cpu| {
        if gpu_failed.as_ref().is_some_and(|failed| failed.load(Relaxed)) {
            std::panic::resume_unwind(Box::new(Quit));
        }
        w_ee += cb_end.elapsed().as_secs_f64();
        debug_pokes_and_dumps(cpu);
        GUEST_FIELDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let level_now = cpu.mem.ram[0x21de98] as u32;
        if CUR_LEVEL.swap(level_now, std::sync::atomic::Ordering::Relaxed) != level_now {
            eprintln!("level: {level_now} from field {}", GUEST_FIELDS.load(std::sync::atomic::Ordering::Relaxed));
        }
        let mut table_ms = 0.0;
        if cold {
            let lvl = cpu.mem.ram[0x21de98] as u32;
            if cpu.rec.as_ref().is_some_and(|t| t.level != lvl) {
                let t = trace_fields.then(Instant::now);
                cpu.rec = Some(Box::new(ee_oracle::rec::Table::build(&cpu.mem, lvl)));
                table_ms = t.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            }
        }
        // GS -> memory downloads (the pause menu grabs the frame) come back from the GS / GPU thread a few fields later
        if ee_oracle::dl_sync::enabled() {
            ee_oracle::dl_sync::vblank(&mut cpu.mem.ram);
        } else if let Ok(mut d) = full.downloads.lock() {
            for (madr, b) in d.drain(..) {
                let a = (madr & 0x01ff_fff0) as usize;
                cpu.mem.ram[a..a + b.len()].copy_from_slice(&b);
            }
        }
        let win = gw.w();
        let jobs: Vec<_> = jrx.as_ref().map_or_else(Vec::new, |rx| rx.try_iter().collect());
        let ts = Instant::now();
        let ee_slow = trace_fields && ts - cb_end >= Duration::from_millis(40);
        let cycles = if ee_slow { game_thread_cycles().saturating_sub(ee_cycles) } else { 0 };
        if let Some(fence) = &field_fence {
            if !gsfull::pipe::end_ee_field(fence) {
                std::panic::resume_unwind(Box::new(Quit));
            }
        }
        if hero_skin_on {
            if let Some(pose) = hero_skin::snapshot(&cpu.mem.ram) {
                if let Ok(mut q) = HERO_POSES.lock() {
                    q.push_back((ts, pose));
                    while q.len() > 8 {
                        q.pop_front();
                    }
                }
            }
        }
        let _ = ftx.send(FieldIn {
            suppress_present: ee_oracle::presentation::pal_vox_loader_wait(cpu),
            jobs, crtc: Crtc::from_regs(&cpu.mem.gs), main_fbp: gsfull::video_main_fbp(),
            ee_timing: (trace_fields || hero_skin_on).then_some((cb_end, ts)),
        });
        w_send += ts.elapsed().as_secs_f64();
        if ee_slow {
            use std::io::Write;
            let _ = writeln!(log, "ee spike field {}: {:.2} ms, {} cycles, {} guest instructions, rec table {:.2} ms",
                field + 1, (ts - cb_end).as_secs_f64() * 1e3, cycles, cpu.icount.saturating_sub(ee_icount), table_ms);
        }
        if use_gpu {
            if let Ok(mut o) = gpu_out.lock() {
                if !o.0.is_empty() {
                    gbuf = std::mem::take(&mut o.0);
                }
                hw_frames = o.1;
                hw_ms = o.2;
            }
        } else if let Some(f) = full.take() {
            let (fw, fh) = (f.w as usize, f.h as usize);
            if fw > 0 && fh > 0 {
                for y in 0..H {
                    let sy = y * fh / H;
                    for x in 0..W {
                        let sx = x * fw / W;
                        let p = &f.rgba[(sy * fw + sx) * 4..(sy * fw + sx) * 4 + 4];
                        buf[y * W + x] = (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32;
                    }
                }
            }
        }
        // Alt+F4: the borderless window has no system menu, so Windows does not turn it into a close by itself
        let alt_f4 = {
            // minifb does not pass system keys through: read Alt and F4 from Windows while our window is in front
            use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F4, VK_MENU};
            use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
            let ours = unsafe {
                let mut pid = 0u32;
                GetWindowThreadProcessId(GetForegroundWindow(), &mut pid);
                pid == std::process::id()
            };
            ours && unsafe { GetAsyncKeyState(VK_MENU as i32) < 0 && GetAsyncKeyState(VK_F4 as i32) < 0 }
        };
        if !win.is_open() || alt_f4 || gpu_failed.as_ref().is_some_and(|failed| failed.load(Relaxed)) {
            unsafe { windows_sys::Win32::UI::WindowsAndMessaging::ClipCursor(std::ptr::null()) };
            std::panic::resume_unwind(Box::new(Quit));
        }
        let pad = if pad_replay.is_none() { gamepad::poll(win.is_active()) } else { None };
        let start = win.is_key_down(Key::Escape) || win.is_key_down(Key::Enter)
            || pad.as_ref().is_some_and(|pad| pad.buttons & gamepad::START != 0);
        if start && !start_was && win.is_active() && pad_replay.is_none() {
            // the press that pauses releases the mouse, the press that resumes takes it back
            paused_guess = !paused_guess;
            captured = !paused_guess;
            smooth = (0.0, 0.0);
            win.set_cursor_visibility(!captured);
        }
        start_was = start;
        let lmb = win.get_mouse_down(MouseButton::Left);
        if lmb && !lmb_was && !captured && win.is_active() && pad_replay.is_none() && win.get_mouse_pos(minifb::MouseMode::Discard).is_some() {
            captured = true;
            swallow_lmb = true;
            smooth = (0.0, 0.0);
            win.set_cursor_visibility(false);
        }
        lmb_was = lmb;
        let f10 = win.is_key_down(Key::F10);
        if f10 && !f10_was {
            OSD_ON.fetch_xor(true, std::sync::atomic::Ordering::Relaxed);
        }
        f10_was = f10;
        let f11 = win.is_key_down(Key::F11);
        if f11 && !f11_was {
            captured = !captured;
            win.set_cursor_visibility(!captured);
        }
        f11_was = f11;
        let mut inp = read_input(win, captured, &mut wheel, &mut smooth);
        if swallow_lmb {
            if lmb {
                inp.buttons &= !0x8; // the click that took the mouse back does not fire
            } else {
                swallow_lmb = false;
            }
        }
        if let Some(pad) = pad {
            inp.buttons |= pad.buttons;
            // A deflected physical stick takes precedence over its mouse or keyboard counterpart.
            for offset in [0, 2] {
                let pair = &pad.sticks[offset..offset + 2];
                if pair != [0x80; 2] {
                    inp.sticks[offset..offset + 2].copy_from_slice(pair);
                }
            }
        }
        if inp.quit {
            std::panic::resume_unwind(Box::new(Quit));
        }
        let recorded = pad_replay.as_ref().and_then(|data| {
            let start = field as usize * 18;
            data.get(start..start + 18).and_then(|rep| rep.try_into().ok())
        });
        let rep = recorded.unwrap_or_else(|| pad_report(inp.buttons, inp.sticks));
        cpu.pad = Some(rep);
        // input record (replayable headless: dl-shot DL_PADLOG=dl-play.pad) + a status line every 60 fields
        {
            use std::io::Write;
            if let Some(padlog) = padlog.as_mut() {
                let _ = padlog.write_all(&rep);
            }
            field += 1;
            #[cfg(feature = "ee-trace")]
            if let Some((from, to)) = ee_window {
                if field == from {
                    ee_oracle::ee_trace::start();
                } else if field == to {
                    ee_oracle::ee_trace::report();
                }
            }
            if let Some((a, b)) = pc_win {
                let on = field >= a && field < b;
                if PC_SAMPLE.swap(on, std::sync::atomic::Ordering::Relaxed) != on {
                    eprintln!("pcsample {} at field {field}", if on { "on" } else { "off" });
                }
            }
            // DL_SAMPLE_VU1=a,b: samples the "gsfull-vu1" thread (VIF1 + VU1) over fields a..b and prints the profile.
            if let Some((a, b)) = vu1_win {
                if field == a {
                    vu1_sampler = prof::Sampler::start_named("gsfull-vu1");
                } else if field == b {
                    if let Some(s) = vu1_sampler.take() {
                        s.report(40);
                    }
                }
            }
            if s_from == Some(field) {
                let a = &cpu.vu0_aot;
                if a.prof {
                    vu0_profile_start = Some((a.ticks, a.calls, a.n_noop, a.n_fallback));
                }
                sampler = Some(prof::Sampler::start());
            }
            if field == s_to {
                if let Some((ticks, calls, noop, fallback)) = vu0_profile_start.take() {
                    let a = &cpu.vu0_aot;
                    let delta_ticks = std::array::from_fn::<_, 3, _>(|i| a.ticks[i].wrapping_sub(ticks[i]));
                    let delta_calls = std::array::from_fn::<_, 3, _>(|i| a.calls[i].wrapping_sub(calls[i]));
                    eprintln!("VU0 profile fields {s_from:?}..{s_to}: calls {delta_calls:?}, TSC {delta_ticks:?}, park noops {}, unknown-entry fallback {}",
                        a.n_noop - noop, a.n_fallback - fallback);
                }
                if let Some(s) = sampler.take() {
                    eprintln!("profile of fields {:?}..{s_to}:", s_from);
                    s.report(40);
                }
            }
            // DL_ICOUNT_LOG=1: one line per field (icount, pc, sp, ra, a checksum of the first 64 KB of RAM above 0x1c0000) to find where two runs part
            if std::env::var_os("DL_ICOUNT_LOG").is_some() {
                use std::io::Write;
                static F: std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>> = std::sync::Mutex::new(None);
                let mut g = F.lock().unwrap();
                let w = g.get_or_insert_with(|| std::io::BufWriter::new(std::fs::File::create("dl-icount.txt").unwrap()));
                let ck = cpu.mem.ram[0x1c0000..0x1d0000].iter().fold(0u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
                let last: Vec<String> = (1..=6).map(|k| format!("{:x}", cpu.ring[cpu.ri.wrapping_sub(k) & 63])).collect();
                let _ = writeln!(w, "{} {} {:08x} {:08x} {:08x} {:016x} ring {}", field, cpu.icount, cpu.pc, cpu.g(29) as u32, cpu.g(31) as u32, ck, last.join(","));
                let _ = writeln!(w, "  irq dstat {:08x} dmask {:08x} intc {:08x} imask {:08x} status {:08x} cause {:08x} dirty {} lines {:?} flag {:08x} due {} limit {} tick {} dma_due {} pend {} vif1 chcr {:08x} madr {:08x} qwc {:x} tadr {:08x} asr {:08x} {:08x} vifstat {:08x} tagq {:08x}", cpu.mem.hw32(0x1000_e010), cpu.mem.hw32(0x1000_e010) >> 16, cpu.mem.hw32(0x1000_f000), cpu.mem.hw32(0x1000_f010), cpu.cp0[12], cpu.cp0[13], cpu.mem.irq_dirty, cpu.mem.irq_lines(), u32::from_le_bytes(cpu.mem.ram[0x2200dc..0x2200e0].try_into().unwrap()), cpu.mem.due, cpu.mem.limit, cpu.mem.tick, cpu.mem.dma_due, cpu.mem.vif1_pend.is_some(), cpu.mem.hw32(0x1000_9000), cpu.mem.hw32(0x1000_9010), cpu.mem.hw32(0x1000_9020), cpu.mem.hw32(0x1000_9030), cpu.mem.hw32(0x1000_9040), cpu.mem.hw32(0x1000_9050), cpu.mem.hw32(0x1000_3c00), u32::from_le_bytes(cpu.mem.ram[(cpu.mem.hw32(0x1000_9030) & 0x01ff_fff0) as usize..][..4].try_into().unwrap()));
                if field % 60 == 0 { let _ = w.flush(); }
            }
            LAST_VB.store(cpu.icount, std::sync::atomic::Ordering::Relaxed);
            if field % 60 == 0 {
                let el = t_start.elapsed().as_secs_f64();
                let window_s = (el - t_last).max(1e-3);
                {
                    use std::sync::atomic::Ordering::Relaxed as R;
                    static PREV: std::sync::Mutex<(u64, u64, u64)> = std::sync::Mutex::new((0, 0, 0));
                    let (ri, ist, rns) = (ee_oracle::REC_INSNS.load(R), ee_oracle::INTERP_STEPS.load(R), ee_oracle::REC_NS.load(R));
                    let mut p = PREV.lock().unwrap();
                    let _ = writeln!(log, "snd-ee: {:.2} ms/field in the sound calls, audio underruns {}", ee_oracle::snd_lle::EE_NS.swap(0, R) as f64 / 60e6, AUDIO_UNDERRUNS.load(R));
                    let _ = writeln!(log, "ee-split: compiled {:.2}M insns {:.1} ms/field | interpreter {:.2}M steps per field", (ri - p.0) as f64 / 60e6, (rns - p.2) as f64 / 60e6, (ist - p.1) as f64 / 60e6);
                    *p = (ri, ist, rns);
                }
                let _ = writeln!(log, "field {field} t {el:.1}s fps {:.1} pc {:08x} insns {}M | gpu frames {hw_frames} render+present {:.1} ms avg | stage ms: ee {:.1} vu1 {:.1} gs {:.1}", 60.0 / (el - t_last).max(1e-3), cpu.pc, cpu.icount / 1_000_000, hw_ms / hw_frames.max(1) as f64, full.ee.mean_ms(), full.vu.mean_ms(), full.ras.mean_ms());
                if use_gpu {
                    let d = hw::DIAG.lock().map(|d| d.clone()).unwrap_or_default();
                    let pa = hw::PRESENT_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / hw_frames.max(1) as f64;
                    let pm = hw::PRESENT_MAX_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                    let gap = MAX_PRESENT_GAP_NS.swap(0, Relaxed) as f64 / 1e6;
                    let long = LONG_PRESENT_GAPS.swap(0, Relaxed);
                    let _ = writeln!(log, "  diag: {d} | output {:.1} FPS | present avg {pa:.1} max {pm:.1} ms | gap max {gap:.1} ms, {long} over 20 ms", hw_frames as f64 / window_s);
                }
                {
                    use std::sync::atomic::Ordering::Relaxed;
                    let now = [full.vu.busy_ns.load(Relaxed), full.vu.fields.load(Relaxed), full.ras.busy_ns.load(Relaxed), full.ras.fields.load(Relaxed)];
                    let per = |b: usize| (now[b] - w_prev[b]) as f64 / 1e6 / ((now[b + 1] - w_prev[b + 1]).max(1)) as f64;
                    let _ = writeln!(
                        log,
                        "  window ms/field: game {:.1} blocked-send {:.1} pacing-sleep {:.1} | vu1 {:.1} gs {:.1}",
                        w_ee * 1e3 / 60.0,
                        w_send * 1e3 / 60.0,
                        w_sleep * 1e3 / 60.0,
                        per(0),
                        per(2)
                    );
                    w_prev = now;
                    (w_ee, w_send, w_sleep) = (0.0, 0.0, 0.0);
                }
                if let Ok(mut o) = gpu_out.lock() {
                    o.1 = 0;
                    o.2 = 0.0;
                }
                let _ = log.flush();
                t_last = el;
            }
        }
        if use_gpu {
            // the GPU thread presents into the window itself; minifb only pumps the window's events
            let _ = gbuf.len();
            win.update();
        } else {
        for y in 0..H {
            let (src, dst) = (&buf[y * W..][..W], &mut wbuf[y * DW..][..DW]);
            for (x, d) in dst.iter_mut().enumerate() {
                // linear between the two nearest source columns
                let fx = (x as f32 + 0.5) * W as f32 / DW as f32 - 0.5;
                let x0 = (fx.max(0.0) as usize).min(W - 1);
                let x1 = (x0 + 1).min(W - 1);
                let t = ((fx - x0 as f32).clamp(0.0, 1.0) * 256.0) as u32;
                let (a, b) = (src[x0], src[x1]);
                let mix = |sh: u32| ((((a >> sh) & 0xff) * (256 - t) + ((b >> sh) & 0xff) * t) >> 8) << sh;
                *d = mix(0) | mix(8) | mix(16);
            }
        }
        let _ = win.update_with_buffer(&wbuf, DW, H);
        }
        let now = Instant::now();
        let guest_hz = hz_override.unwrap_or_else(ee_oracle::ver::field_hz);
        if hz != guest_hz {
            hz = guest_hz;
            frame_time = Duration::from_secs_f64(1.0 / hz);
            next = now;
            use std::io::Write;
            let _ = writeln!(log, "video pacing: {hz:.3} fields/s at field {field}");
        }
        next += frame_time;
        if next > now {
            std::thread::sleep(next - now);
            w_sleep += now.elapsed().as_secs_f64();
        } else if now - next > Duration::from_millis(100) {
            next = now; // running behind: do not try to catch up
        }
        if trace_fields {
            ee_cycles = game_thread_cycles();
            ee_icount = cpu.icount;
        }
        cb_end = Instant::now();
        cpu.vblank();
    }));
    let mut hlog = std::fs::OpenOptions::new().append(true).open(&log_path).expect("log");
    let mut hang_reported = 0u64;
    // DL_PCSAMPLE sampler: the game's main loop is compiled and never returns here, so a thread reads the guest PC
    // and RA (racy reads of the running game thread, debugging only) about every millisecond while the window is on.
    // The PC moves with the interpreter (compiled code sets it at calls and exits): the samples show uncompiled code.
    if pc_win.is_some() {
        let (pcp, rp) = (&cpu.pc as *const u32 as usize, cpu.r.as_ptr() as usize);
        std::thread::spawn(move || {
            let mut hist = std::collections::HashMap::<(u32, u32), u32>::new();
            loop {
                if PC_SAMPLE.load(std::sync::atomic::Ordering::Relaxed) {
                    let pc = unsafe { (pcp as *const u32).read_volatile() };
                    let ra = unsafe { ((rp + 16 * 31) as *const u32).read_volatile() };
                    *hist.entry((pc, ra)).or_default() += 1;
                } else if !hist.is_empty() {
                    use std::io::Write;
                    let total: u32 = hist.values().sum();
                    let mut by_pc = std::collections::HashMap::<u32, (u32, u32, u32)>::new();
                    for (&(pc, ra), &n) in &hist {
                        let e = by_pc.entry(pc).or_insert((0, ra, 0));
                        e.0 += n;
                        if n > e.2 {
                            (e.1, e.2) = (ra, n);
                        }
                    }
                    let mut v: Vec<_> = by_pc.into_iter().collect();
                    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
                    if let Ok(mut f) = std::fs::File::create("dl-pcsample.txt") {
                        let _ = writeln!(f, "PCSAMPLE {total} samples (~1 ms); pc samples, most frequent ra");
                        for (pc, (n, ra, _)) in v.iter().take(150) {
                            let _ = writeln!(f, "  {pc:08x} {n} ra {ra:08x}");
                        }
                    }
                    hist.clear();
                }
                std::thread::sleep(Duration::from_micros(500));
            }
        });
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
        if run_gpu_failed.as_ref().is_some_and(|failed| failed.load(Relaxed)) { break; }
        cpu.run_rec(4096);
        if let Some(s) = &cpu.stop {
            use std::io::Write;
            let _ = writeln!(hlog, "STOP: {s} at pc {:08x}", cpu.pc);
            break;
        }
        // hang detector: no vblank for 600M instructions -> log where the code spins (once per stall)
        let last = LAST_VB.load(std::sync::atomic::Ordering::Relaxed);
        if cpu.icount.saturating_sub(last) > 600_000_000 && hang_reported != last {
            use std::io::Write;
            hang_reported = last;
            let mut hist = std::collections::HashMap::<u32, u32>::new();
            for _ in 0..2000 {
                cpu.run_rec(64);
                *hist.entry(cpu.pc).or_default() += 1;
            }
            let mut v: Vec<_> = hist.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            let _ = writeln!(hlog, "HANG: no vblank for {}M insns; ra {:08x} sp {:08x}; top pcs: {:?}", (cpu.icount - last) / 1_000_000, cpu.g(31) as u32, cpu.g(29) as u32,
                v.iter().take(12).map(|(a, n)| format!("{a:08x}:{n}")).collect::<Vec<_>>());
            let _ = hlog.flush();
        }
    }));
    let _ = r;
    // Join and destroy the surface before Cpu drops its callback-owned Win32 window.
    drop(render_thread);
    if run_gpu_failed.as_ref().is_some_and(|failed| failed.load(Relaxed)) {
        use std::io::Write;
        let _ = writeln!(hlog, "GPU FATAL: clean software restart requested (exit 76); see stderr for cause and last presented field");
        let _ = hlog.flush();
        std::process::ExitCode::from(76)
    } else {
        std::process::ExitCode::SUCCESS
    }
}
