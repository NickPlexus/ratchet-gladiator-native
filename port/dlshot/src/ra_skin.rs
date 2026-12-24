//! SKIN-RA-1 / SKINS-MENU: the Rift Apart Marauder for player 1 (docs/TASK_SKINS_MENU.md). Local assets only, never
//! published: `port/assets_local/hero_skin/{marauder4, marauder4_cap, armor_empty.bin}`, looked for next to the exe and up
//! its folders (and the working folder); none = no menu item and everything as before. `DL_HERO_SKIN=<asset dir>` forces one
//! asset for both helmet states (debug).
//!
//! - It is an item of the game's Extra - Skins list (skins.rs, oracle skin_menu.rs): its armour class is the empty one
//!   (`armor_empty.bin`), loaded into player 1's slot only, so the game draws no armour for player 1 while it is worn and
//!   player 2 keeps the game's own.
//! - The model is drawn exactly while player 1's armour buffer holds it (`skin_menu::loaded_p1`) and the game draws the
//!   hero this field. Helmet on (0x21DEC5 = 0) = `marauder5`, off = `marauder5_cap` (head with fur, cap, blink, smirk, ears).
//! - Assets load lazily on their own thread the first time a field needs them; their textures upload on the render thread.
//! - Face timers run on presentation time; nothing is written to EE memory for them.

use crate::hero_skin::{self, Addrs, Look, Pose, Sub};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const ASSETS: [&str; 2] = ["marauder5", "marauder5_cap"];
/// Byte: the helmet is off (the game's own option).
const HELMET_OFF: usize = 0x21dec5;
/// Moby byte: drawn in the last frame (0 while the game hides the hero: 0x0010443b mode bits in the fly-over, 3a in play).
const MOBY_DRAWN: usize = 0x31;

struct Roots {
    assets: [PathBuf; 2],
    empty: PathBuf,
}

static ROOTS: OnceLock<Option<Roots>> = OnceLock::new();
static AVAILABLE: AtomicBool = AtomicBool::new(false);
/// Its index in the skin list (skins.rs).
static INDEX: AtomicUsize = AtomicUsize::new(usize::MAX);

fn roots() -> Option<&'static Roots> {
    ROOTS
        .get_or_init(|| {
            if let Ok(d) = std::env::var("DL_HERO_SKIN") {
                let d = PathBuf::from(d);
                let empty = d.parent().map(|p| p.join("armor_empty.bin")).unwrap_or_default();
                return Some(Roots { assets: [d.clone(), d], empty });
            }
            let mut bases: Vec<PathBuf> = Vec::new();
            for start in [std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)), std::env::current_dir().ok()].into_iter().flatten() {
                bases.extend(start.ancestors().take(5).map(Path::to_path_buf));
            }
            bases.iter().flat_map(|b| [b.join("assets_local/hero_skin"), b.join("port/assets_local/hero_skin")]).find_map(|r| {
                let ok = ASSETS.iter().all(|a| r.join(a).join("mesh.bin").is_file()) && r.join("armor_empty.bin").is_file();
                ok.then(|| Roots { assets: ASSETS.map(|a| r.join(a)), empty: r.join("armor_empty.bin") })
            })
        })
        .as_ref()
}

/// At start (skins.rs): the empty armour class when the assets are there.
pub fn empty_class() -> Option<PathBuf> {
    let Some(r) = roots() else {
        eprintln!("ra skin: no assets (port/assets_local/hero_skin with marauder4, marauder4_cap, armor_empty.bin): off");
        return None;
    };
    eprintln!("ra skin: assets {}", r.assets[0].parent().unwrap_or(Path::new("")).display());
    Some(r.empty.clone())
}

/// skins.rs registered it as list item `i`.
pub fn set_index(i: usize) {
    INDEX.store(i, Relaxed);
    AVAILABLE.store(true, Relaxed);
}

pub fn available() -> bool {
    AVAILABLE.load(Relaxed)
}

/// Player 1's armour buffer holds it.
pub fn active() -> bool {
    available() && ee_oracle::skin_menu::loaded_p1() == Some(INDEX.load(Relaxed))
}

/// Game thread, every vblank: the hero to draw (asset index, pose), None when the game's own armour is shown.
pub fn field(ram: &mut [u8], at: Option<Addrs>) -> Option<(usize, Pose)> {
    // DL_SKIN_MOBY_LOG=1 (debug, SKINS-MENU step 3): the hero moby's header words every 5 fields
    if std::env::var_os("DL_SKIN_MOBY_LOG").is_some() {
        let f = crate::GUEST_FIELDS.load(Relaxed);
        if let (true, Some(a)) = (f % 5 == 0, at.as_ref()) {
            let m = u32::from_le_bytes(ram[a.moby_ptr()..a.moby_ptr() + 4].try_into().unwrap()) as usize & 0x01ff_ffff;
            if (0x100000..ram.len() - 0x100).contains(&m) {
                let w: Vec<String> = (0x20..0x60).step_by(4).map(|o| format!("{:08x}", u32::from_le_bytes(ram[m + o..m + o + 4].try_into().unwrap()))).collect();
                eprintln!("skin moby f{f} {m:x} menu {:x}: {}", u32::from_le_bytes(ram[a.menu_flag()..a.menu_flag() + 4].try_into().unwrap()), w.join(" "));
            }
        }
    }
    if !active() {
        return None;
    }
    let at = at?;
    // the game draws the hero this field (its moby's "drawn" byte: 0 in the arrival fly-over and other shots without him)
    let moby = u32::from_le_bytes(ram[at.moby_ptr()..at.moby_ptr() + 4].try_into().ok()?) as usize & 0x01ff_ffff;
    if !(0x100000..ram.len() - 0x100).contains(&moby) || ram[moby + MOBY_DRAWN] == 0 {
        return None;
    }
    let Some(mut pose) = hero_skin::snapshot(ram, &at) else {
        static NOTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if NOTED.fetch_add(1, Relaxed) % 600 == 0 {
            let rd = |a: usize| u32::from_le_bytes(ram[a..a + 4].try_into().unwrap());
            eprintln!("ra skin: worn, no pose: menu {:x} moby {moby:x} cache {:x} scale {}; {}", rd(at.menu_flag()), rd(moby + 0x58), f32::from_bits(rd(moby + 0x70)), hero_skin::snapshot_why(ram, &at));
        }
        return None;
    };
    static FIRST: AtomicBool = AtomicBool::new(false);
    if !FIRST.swap(true, Relaxed) {
        eprintln!("ra skin: first pose");
    }
    pose.light = crate::level_light::level_light(ram).map(|l| (l[0].dir.map(|v| -v), l[0].colour));
    Some(((ram[HELMET_OFF] != 0) as usize, pose))
}

static GEO: Mutex<[Option<Arc<[Sub]>>; 2]> = Mutex::new([None, None]);
static WANTED: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];

/// The asset's geometry once its textures are on the GPU (None: asks the render thread to load it).
fn geo(asset: usize) -> Option<Arc<[Sub]>> {
    let g = GEO.lock().ok()?.get(asset)?.clone();
    if g.is_none() {
        WANTED[asset.min(1)].store(true, Relaxed);
    }
    g
}

/// Render thread: loads wanted assets (one at a time, on a thread) and uploads their textures.
#[derive(Default)]
pub struct Gpu {
    loading: Option<(usize, std::sync::mpsc::Receiver<Result<hero_skin::Asset, String>>, Instant)>,
    failed: [bool; 2],
}

impl Gpu {
    pub fn tick(&mut self, h: &mut crate::hw::Hw) {
        if let Some((i, rx, t0)) = &self.loading {
            let i = *i;
            match rx.try_recv() {
                Ok(Ok(a)) => {
                    let tex: Vec<_> = a.textures.into_iter().zip(a.mats).map(|(t, m)| ((t.w, t.h, t.levels), m.map(|m| (m.w, m.h, m.levels)))).collect();
                    let up = Instant::now();
                    if h.set_hero_textures(i, &tex) {
                        if let Ok(mut g) = GEO.lock() {
                            g[i] = Some(Arc::from(a.subs));
                        }
                        eprintln!("ra skin: {} ready (load {:.0} ms, upload {:.0} ms)", ASSETS[i], (up - *t0).as_secs_f64() * 1e3, up.elapsed().as_secs_f64() * 1e3);
                    } else {
                        self.failed[i] = true;
                    }
                    self.loading = None;
                }
                Ok(Err(e)) => {
                    eprintln!("ra skin: {}: {e}", ASSETS[i]);
                    self.failed[i] = true;
                    self.loading = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.failed[i] = true;
                    self.loading = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            return;
        }
        let Some(r) = roots() else { return };
        let have = |i: usize| GEO.lock().is_ok_and(|g| g[i].is_some());
        if let Some(i) = (0..2).find(|&i| WANTED[i].load(Relaxed) && !have(i) && !self.failed[i]) {
            let dir = r.assets[i].clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let spawned = std::thread::Builder::new().name("hero-skin-load".into()).spawn(move || {
                let _ = tx.send(hero_skin::Asset::load(&dir));
            });
            match spawned {
                Ok(_) => self.loading = Some((i, rx, Instant::now())),
                Err(_) => self.failed[i] = true,
            }
        }
    }
}

/// Blink, smirk and ear timers (presentation time).
struct Face {
    rng: u64,
    last: Option<(Instant, [f32; 3])>,
    next_blink: Instant,
    blink_at: Option<Instant>,
    double: bool,
    still: f32,
    smile: f32,
    next_ear: Instant,
    ear: Option<(Instant, usize, f32)>,
}

impl Face {
    fn rnd(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }

    fn look(&mut self, now: Instant, pos: [f32; 3]) -> Look {
        let dt = self.last.map_or(0.0, |(t, _)| (now - t).as_secs_f32().clamp(0.0, 0.25));
        let moved = self.last.map_or(0.0, |(_, p)| ((pos[0] - p[0]).powi(2) + (pos[1] - p[1]).powi(2) + (pos[2] - p[2]).powi(2)).sqrt());
        self.last = Some((now, pos));
        // blink: 2..5 s apart, sometimes twice; closes in 80 ms, opens in 120 ms
        if self.blink_at.is_none() && now >= self.next_blink {
            self.blink_at = Some(now);
        }
        let mut blink = 0.0;
        if let Some(t0) = self.blink_at {
            let ms = (now - t0).as_secs_f32() * 1e3;
            blink = if ms < 80.0 { ms / 80.0 } else if ms < 200.0 { 1.0 - (ms - 80.0) / 120.0 } else { 0.0 };
            if ms >= 200.0 {
                self.blink_at = None;
                if !self.double && self.rnd() < 0.2 {
                    self.double = true;
                    self.next_blink = now + std::time::Duration::from_millis(90);
                } else {
                    self.double = false;
                    self.next_blink = now + std::time::Duration::from_secs_f32(2.0 + 3.0 * self.rnd());
                }
            }
        }
        // the smirk only while standing still (0.6 s), 0.3 s in and out
        let speed = if dt > 0.0 { moved / dt } else { 0.0 };
        self.still = if speed < 0.3 { self.still + dt } else { 0.0 };
        let target = if self.still > 0.6 { 1.0 } else { 0.0 };
        let step = dt / 0.3;
        self.smile = if self.smile < target { (self.smile + step).min(target) } else { (self.smile - step).max(target) };
        // now and then one ear twitches (+-10 degrees, 0.4 s)
        let mut ears = [0.0; 2];
        if self.ear.is_none() && now >= self.next_ear {
            let side = (self.rnd() < 0.5) as usize;
            let deg = if self.rnd() < 0.5 { 10.0 } else { -10.0 };
            self.ear = Some((now, side, deg));
            self.next_ear = now + std::time::Duration::from_secs_f32(4.0 + 5.0 * self.rnd());
        }
        if let Some((t0, side, deg)) = self.ear {
            let x = (now - t0).as_secs_f32() / 0.4;
            if x >= 1.0 {
                self.ear = None;
            } else {
                ears[side] = deg * (std::f32::consts::PI * x).sin();
            }
        }
        let blink = blink.clamp(0.0, 1.0);
        Look { blink, smile: self.smile * (1.0 - 0.5 * blink), ears }
    }
}

/// The field's hero frame (gpu-prepare or render thread).
pub fn frame(asset: usize, pose: &Pose) -> Option<crate::hw::hero_pass::HeroFrame> {
    let subs = geo(asset)?;
    static FACE: Mutex<Option<Face>> = Mutex::new(None);
    let now = Instant::now();
    let look = {
        let mut f = FACE.lock().ok()?;
        let f = f.get_or_insert_with(|| Face {
            rng: 0x9e37_79b9_7f4a_7c15 ^ std::process::id() as u64,
            last: None,
            next_blink: now + std::time::Duration::from_secs(2),
            blink_at: None,
            double: false,
            still: 0.0,
            smile: 0.0,
            next_ear: now + std::time::Duration::from_secs(5),
            ear: None,
        });
        f.look(now, pose.pos)
    };
    let look = if asset == 1 { look } else { Look::default() };
    Some(hero_skin::frame(&subs, pose, &look, asset))
}
