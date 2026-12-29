//! SKIN-RA-1 / SKINS-MENU / RA-LOAD-1: the Rift Apart Marauder for player 1 (docs/TASK_SKINS_MENU.md). Local assets only,
//! never published: the external `Скины` package's `ra` entry (HSKN in `Helmet/port` and `Cap/port`), or the old local
//! folders next to the exe and up its folders. `DL_HERO_SKIN=<asset dir>` forces one asset for both helmet states only
//! in legacy mode.
//!
//! - It is an item of the game's Extra - Skins list (skins.rs, oracle skin_menu.rs) whose game class (`skins/ra/core.bin`)
//!   has collapsed geometry: loaded into player 1's slot only, the game draws nothing visible for player 1 and player 2
//!   keeps the game's own.
//! - RA-LOAD-2: the menus' preview window (skin screen, equipment: the game's hud_moby_draw) gets the detailed model too.
//!   While the loaded overlay's hud_moby_draw is known (hero_skin::hud_moby_state), the game class goes in under the skin
//!   screen's cursor as well and the pose comes from the HUD slot moby of the hero's class, its camera and its window
//!   (hero_skin::hud_snapshot). Otherwise (or DL_RA_MENU_MODEL=0) the game draws the full preview class itself
//!   (`preview_{helmet,cap}.bin`) and this draws nothing.
//! - The chest glow pulses on game fields (hero_skin GLOW_*): the body's own glow colour (+0x60) stands still in play.
//! - The detailed model is drawn while player 1's armour buffer holds the game class (`skin_menu::loaded_p1`, as of the
//!   field before: the game's picture runs one field behind its state, RA-FIT) and the game draws the hero this field.
//!   Helmet on (0x21DEC5 = 0) = `marauder5`, off = `marauder5_cap` (head with fur, cap, blink, smirk, ears).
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
}

static ROOTS: OnceLock<Option<Roots>> = OnceLock::new();
static AVAILABLE: AtomicBool = AtomicBool::new(false);
/// Its index in the skin list (skins.rs).
static INDEX: AtomicUsize = AtomicUsize::new(usize::MAX);

fn roots() -> Option<&'static Roots> {
    ROOTS
        .get_or_init(|| {
            if crate::skins::package_mode() {
                let d = crate::skins::package_entry_for_ra()?;
                let helmet = d.join("Helmet").join("port");
                let cap = d.join("Cap").join("port");
                let ok = [helmet.as_path(), cap.as_path()].iter().all(|p| p.join("mesh.bin").is_file());
                return ok.then_some(Roots { assets: [helmet, cap] });
            }
            if let Ok(d) = std::env::var("DL_HERO_SKIN") {
                let d = PathBuf::from(d);
                return Some(Roots { assets: [d.clone(), d] });
            }
            let mut bases: Vec<PathBuf> = Vec::new();
            for start in [std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)), std::env::current_dir().ok()].into_iter().flatten() {
                bases.extend(start.ancestors().take(5).map(Path::to_path_buf));
            }
            bases.iter().flat_map(|b| [b.join("assets_local/hero_skin"), b.join("port/assets_local/hero_skin")]).find_map(|r| {
                let ok = ASSETS.iter().all(|a| r.join(a).join("mesh.bin").is_file());
                ok.then(|| Roots { assets: ASSETS.map(|a| r.join(a)) })
            })
        })
        .as_ref()
}

/// At start (skins.rs): the HSKN assets are there (no menu item without them).
pub fn has_assets() -> bool {
    let Some(r) = roots() else {
        eprintln!("ra skin: no assets (port/assets_local/hero_skin with marauder5, marauder5_cap): off");
        return false;
    };
    eprintln!("ra skin: assets {}", r.assets[0].parent().unwrap_or(Path::new("")).display());
    true
}

/// skins.rs registered it as list item `i`.
pub fn set_index(i: usize) {
    INDEX.store(i, Relaxed);
    AVAILABLE.store(true, Relaxed);
    ee_oracle::skin_menu::set_port_preview(menu_model);
    for wanted in &WANTED {
        wanted.store(true, Relaxed);
    }
}

/// skin_menu.rs, at the skin screen's loads: the preview under the cursor is drawn here (the game class goes in, as in play)
/// while the loaded overlay's hud_moby_draw is known; otherwise the preview classes. DL_RA_MENU_MODEL=0: always those.
fn menu_model(ram: &[u8]) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_RA_MENU_MODEL").map_or(true, |v| v != "0")) && hero_skin::hud_moby_state(ram).is_some()
}

pub fn available() -> bool {
    AVAILABLE.load(Relaxed)
}

/// Player 1's armour buffer held its game class in the field before this one (called once per field after the EE ran it;
/// the game's picture shows the state of the field before, so a load that swaps the class in field N swaps the picture in
/// field N + 1: without the delay that one field had the old class and the model, or neither).
pub fn active() -> bool {
    worn()
}

/// Player 1 wears this skin (as of the field before, see active).
fn worn() -> bool {
    let now = available() && ee_oracle::skin_menu::loaded_p1() == Some(INDEX.load(Relaxed));
    static LAG: Mutex<Lag> = Mutex::new(Lag { field: u64::MAX, last: false, before: false });
    LAG.lock().map_or(now, |mut l| l.step(crate::GUEST_FIELDS.load(Relaxed), now))
}

/// The value one field late: `last` is the latest seen in `field`, `before` the one of the field before.
struct Lag {
    field: u64,
    last: bool,
    before: bool,
}

impl Lag {
    fn step(&mut self, field: u64, now: bool) -> bool {
        if field != self.field {
            self.before = if self.field == u64::MAX { now } else { self.last };
            self.field = field;
        }
        self.last = now;
        self.before
    }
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
    // RA-SCENE-2: the scenes too only with this skin worn (any other skin: the game's own Ratchet there)
    if !worn() {
        return None;
    }
    let at = at?;
    let rd = |a: usize| u32::from_le_bytes(ram[a..a + 4].try_into().unwrap());
    if rd(at.menu_flag()) != 0 {
        let state = hero_skin::hud_moby_state(ram)?;
        let mut pose = hero_skin::hud_snapshot(ram, &at, state)?;
        pose.field = crate::GUEST_FIELDS.load(Relaxed);
        return Some(((ram[HELMET_OFF] != 0) as usize, pose));
    }
    if let Some(scene) = scene_field(ram, &at) {
        return Some(scene);
    }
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
    pose.field = crate::GUEST_FIELDS.load(Relaxed);
    pose.ra = ra_mix(ram, &at, &pose);
    // the body's colour (+0x60) stands at 0x80787878 in play (measured 27.12, station; hero +0x23E4 empty): only traced,
    // the glow keeps the GLOW_AMP / GLOW_PERIOD pulse
    trace_glow(ram, moby, at.hero);
    Some(((ram[HELMET_OFF] != 0) as usize, pose))
}

/// RA-CUTSCENE (docs/TASK_RA_CUTSCENE_2026-12-27.md; RA-SCENE-2: always while this skin is worn, DL_RA_CUTSCENE=0 off): the scenes on the game's engine
/// draw Ratchet as class 8554 (the cutscene Marauder: the hero's 107 joints). While one is drawn (+0x31) the RA model, face
/// shown (marauder5_cap), takes its pose with the scene's camera, and the class's own model is hidden by its +0x34 bit 0
/// (as hero_hide_weapons hides held objects); hidden it counts as present while its joints still move. Its address moves
/// between dumps: looked for in the moby area (+0xBC class, +0x57 joints). DL_RA_CUTSCENE_LOG=1: one line per field.
const SCENE_CLASS: u16 = 8554;

/// The cutscene helmet (class 9383, 24 joints at the head): on while most of its joints have their size, taken off by
/// shrinking them to nothing (new game's station scene: on at field 4400, folding at 4450, all 0 at 5000).
const SCENE_HELMET: u16 = 9383;
/// Vox's broadcast screen in the scenes.
const SCENE_TV: u16 = 8519;

fn scene_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_RA_CUTSCENE").map_or(true, |v| v.trim() != "0"))
}

/// The addresses `scene_field` looks for the scene's mobys at, ascending: the slots of the level's moby table (end word at
/// next + 0x1b0, start at next + 0x1b4, 0x100 a moby; the scene's Ratchet sat in a slot there in every station dump), so
/// the game thread no longer sweeps 16 MiB every 15 fields. A table that does not look like one (or one below 16 MiB, where
/// the sweep never looked) and DL_RA_SCENE_SCAN=full: the old sweep, every 0x10 bytes of the upper 16 MiB.
fn scene_slots(ram: &[u8], at: &Addrs) -> std::iter::StepBy<std::ops::Range<usize>> {
    static FULL: OnceLock<bool> = OnceLock::new();
    let full = *FULL.get_or_init(|| std::env::var("DL_RA_SCENE_SCAN").is_ok_and(|v| v.trim() == "full"));
    let rd = |a: usize| ram.get(a..a + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()) as usize & 0x01ff_ffff);
    let (end, start) = (rd(at.next + 0x1b0), rd(at.next + 0x1b4));
    if !full && start >= 0x1000000 && start < end && end <= ram.len() - 0x100 && (end - start) % 0x100 == 0 && end - start <= 0x100 * 4096 {
        return (start..end).step_by(0x100);
    }
    (0x1000000..ram.len() - 0x100).step_by(0x10)
}

fn scene_field(ram: &mut [u8], at: &Addrs) -> Option<(usize, Pose)> {
    if !scene_on() {
        return None;
    }
    struct Scene {
        moby: usize,
        hidden: bool,
        joints: u64,
        miss: u32,
        helmet: usize,
        helmet_hidden: bool,
        still: u32,
        tv: usize,
        /// its own scale while we keep it shrunk
        scale: f32,
        /// fields since the helmet came off (RA-SCENE-2: the head still squeezed in the first ones)
        off: u32,
    }
    static STATE: Mutex<Scene> = Mutex::new(Scene { moby: 0, hidden: false, joints: 0, miss: 0, helmet: 0, helmet_hidden: false, still: 0, tv: 0, scale: 0.0, off: u32::MAX });
    // the class's own model is hidden by shrinking it (+0x70): with its +0x34 bit 0 set instead the game stops updating
    // the stored world -> clip matrix the scene is drawn with (it stood still for the whole scene, the RA model off screen)
    const TINY: f32 = 1e-6;
    let rdf = |ram: &[u8], a: usize| f32::from_le_bytes(ram[a..a + 4].try_into().unwrap());
    let wrf = |ram: &mut [u8], a: usize, v: f32| ram[a..a + 4].copy_from_slice(&v.to_le_bytes());
    let mut st = STATE.lock().ok()?;
    let rd16 = |ram: &[u8], a: usize| u16::from_le_bytes([ram[a], ram[a + 1]]);
    // alive (+0x20 below 0xfd: a freed slot keeps its class and a stale "drawn" byte, seen next to the hero on the station)
    let is = |ram: &[u8], m: usize| (0x100000..ram.len() - 0x100).contains(&m) && rd16(ram, m + 0xbc) == SCENE_CLASS && ram[m + 0x57] == 107 && ram[m + 0x20] < 0xfd;
    // usable: alive and drawn, or hidden by us (a scene's actor can wait undrawn elsewhere: the new game's station has one at
    // (24, 35, 0) before the scene's own is made)
    let usable = is(ram, st.moby) && (st.hidden || ram[st.moby + 0x31] != 0);
    if !usable {
        if !is(ram, st.moby) {
            st.moby = 0;
            st.hidden = false;
        }
        st.miss += 1;
        if st.miss % 15 != 1 {
            return None;
        }
        // every 15 fields while there is none: a drawn one
        let all: Vec<usize> = scene_slots(ram, at).filter(|&m| is(ram, m)).collect();
        let Some(drawn) = all.iter().copied().find(|&m| ram[m + 0x31] != 0) else { return None };
        st.moby = drawn;
        st.hidden = false;
        // (once per scene found: the old sweep, the helmet was never seen in a dump)
        let helmets: Vec<usize> = (0x1000000..ram.len() - 0x100).step_by(0x10)
            .filter(|&m| rd16(ram, m + 0xbc) == SCENE_HELMET && ram[m + 0x57] == 24 && ram[m + 0x20] < 0xfd).collect();
        st.helmet = helmets.first().copied().unwrap_or(0);
        // near the scene's Ratchet in the moby list (0x40 apart there); elsewhere two bytes can match by chance
        let scale_ok = |m: usize| {
            let s = f32::from_le_bytes(ram[m + 0x70..m + 0x74].try_into().unwrap());
            s.is_finite() && s > 0.001 && s < 50.0
        };
        st.tv = (drawn.saturating_sub(0x80000)..(drawn + 0x80000).min(ram.len() - 0x100)).step_by(0x40)
            .find(|&m| rd16(ram, m + 0xbc) == SCENE_TV && ram[m + 0x20] < 0xfd && scale_ok(m)).unwrap_or(0);
        st.helmet_hidden = false;
        st.off = u32::MAX;
        eprintln!("ra cutscene: class {SCENE_CLASS} moby(s) {:x?}, helmet(s) {:x?}", all, helmets);
    }
    st.miss = 0;
    let m = st.moby;
    let cache = u32::from_le_bytes(ram[m + 0x58..m + 0x5c].try_into().unwrap()) as usize & 0x01ff_ffff;
    let joints = if (0x100000..ram.len() - 107 * 64).contains(&cache) {
        ram[cache..cache + 107 * 64].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    } else {
        0
    };
    let moved = joints != st.joints;
    st.joints = joints;
    st.still = if moved { 0 } else { st.still.saturating_add(1) };
    let drawn = ram[m + 0x31] != 0;
    // shrunk it may not count as drawn; the scene's joints do not change every field: present while they moved lately
    let present = drawn || (st.hidden && st.still < 30);
    if std::env::var_os("DL_RA_CUTSCENE_LOG").is_some() {
        eprintln!("ra cutscene f{} moby {m:x} drawn {drawn} state {:#x} flags {:#06x} scale {} moved {moved} hidden {} -> {present}", crate::GUEST_FIELDS.load(Relaxed),
            ram[m + 0x20], rd16(ram, m + 0x34), f32::from_le_bytes(ram[m + 0x70..m + 0x74].try_into().unwrap()), st.hidden);
    }
    // the helmet: on while more than half of its joints have a size (it stays the game's while folding away)
    let hm = st.helmet;
    let helmet_ok = hm != 0 && rd16(ram, hm + 0xbc) == SCENE_HELMET && ram[hm + 0x57] == 24 && ram[hm + 0x20] < 0xfd;
    let helmet_on = helmet_ok && {
        let c = u32::from_le_bytes(ram[hm + 0x58..hm + 0x5c].try_into().unwrap()) as usize & 0x01ff_ffff;
        (0x100000..ram.len() - 24 * 64).contains(&c) && (0..24).filter(|j| {
            let f = |k: usize| f32::from_le_bytes(ram[c + 64 * j + 4 * k..c + 64 * j + 4 * k + 4].try_into().unwrap());
            let det = f(0) * (f(5) * f(10) - f(6) * f(9)) - f(1) * (f(4) * f(10) - f(6) * f(8)) + f(2) * (f(4) * f(9) - f(5) * f(8));
            det.abs() > 1e-3
        }).count() > 12
    };
    if std::env::var_os("DL_RA_CUTSCENE_LOG").is_some() {
        eprintln!("ra cutscene helmet {hm:x} ok {helmet_ok} on {helmet_on} hidden {}", st.helmet_hidden);
    }
    let unhide_helmet = |ram: &mut [u8], st: &mut Scene| {
        if st.helmet_hidden && helmet_ok && ram[hm + 0x34] & 1 != 0 {
            ram[hm + 0x34] &= !1;
        }
        st.helmet_hidden = false;
    };
    if !present {
        if st.hidden && rdf(ram, m + 0x70) == TINY {
            // the scene is over (or the class stopped moving): give it its own size back
            wrf(ram, m + 0x70, st.scale);
        }
        st.hidden = false;
        unhide_helmet(ram, &mut *st);
        return None;
    }
    let own = rdf(ram, m + 0x70);
    if own != TINY && own.is_finite() && own > 0.0 {
        // first field, or the scene set its size again
        st.scale = own;
    }
    if !(st.scale.is_finite() && st.scale > 0.0) {
        return None;
    }
    let mut pose = hero_skin::scene_snapshot(ram, at, m, !st.hidden && drawn)?;
    pose.scale = st.scale / hero_skin::SCENE_UNITS;
    st.off = if helmet_on { 0 } else { st.off.saturating_add(1) };
    pose.scene_head = if helmet_on { 1 } else if st.off < 10 { 2 } else { 0 };
    wrf(ram, m + 0x70, TINY);
    st.hidden = true;
    // the RA helmet replaces the game's while it is on (hidden the same way); taken off: the face asset
    if helmet_on && !st.helmet_hidden && ram[hm + 0x34] & 1 == 0 {
        ram[hm + 0x34] |= 1;
        st.helmet_hidden = true;
    } else if !helmet_on {
        unhide_helmet(ram, &mut *st);
    }
    // Vox's screen (class 8519) over a close-up of Ratchet (stored camera near him, w < 80): the game shows no Ratchet
    // there (new game, fields 4500..4950); from behind (w about 150, 5600..6000) he stays
    let tv = st.tv;
    let tv_on = tv != 0 && rd16(ram, tv + 0xbc) == SCENE_TV && ram[tv + 0x20] < 0xfd && ram[tv + 0x31] != 0;
    let w = pose.pos[0] * pose.vp[0][3] + pose.pos[1] * pose.vp[1][3] + pose.pos[2] * pose.vp[2][3] + pose.vp[3][3];
    if std::env::var_os("DL_RA_CUTSCENE_LOG").is_some() {
        eprintln!("ra cutscene tv {tv:x} on {tv_on} w {w:.1} asset {}", (!helmet_on) as usize);
    }
    if tv_on && w < 80.0 {
        return None;
    }
    pose.light = crate::level_light::level_light(ram).map(|l| (l[0].dir.map(|v| -v), l[0].colour));
    pose.field = crate::GUEST_FIELDS.load(Relaxed);
    Some(((!helmet_on) as usize, pose))
}

/// Hero struct fields (Tools/rac4-decomp hero_update_walk_anim.c, hero_get_weapon_anim.c, hero_hide_weapons.c): state,
/// weapon mode (2: a weapon in the hands) and item, slot 0's weapon moby (its +0x34 bit 0: hidden).
const HERO_STATE: usize = 0x25cc;
const HERO_WEAPON_MODE: usize = 0x2314;
const HERO_ITEM: usize = 0x2318;
const HERO_WEAPON_MOBY: usize = 0x22f0;

/// RA-ANIM: this field's RA walk / run blend (hero_skin::ra_anim). Only player 1 wears this skin (player 1's slot only), so
/// one track; the hands count as empty only when no weapon is shown (else legs only: the game draws the weapon in the hand).
/// The quick blend out when the hero leaves the ground states (stand, crouch, walk, run, stop: 0 1 2 3 0x64 0x65 0x72).
fn ra_mix(ram: &[u8], at: &Addrs, pose: &Pose) -> Option<hero_skin::ra_anim::Mix> {
    use hero_skin::ra_anim::{enabled, Game, Track};
    if !enabled() || at.hero + 0x2f00 > ram.len() {
        return None;
    }
    let rd = |a: usize| u32::from_le_bytes(ram[a..a + 4].try_into().unwrap());
    let state = rd(at.hero + HERO_STATE);
    let (mode, item) = (rd(at.hero + HERO_WEAPON_MODE), rd(at.hero + HERO_ITEM) as i32);
    let wm = rd(at.hero + HERO_WEAPON_MOBY) as usize & 0x01ff_ffff;
    let shown = (0x100000..ram.len() - 0x40).contains(&wm) && ram[wm + 0x34] & 1 == 0;
    let empty = mode != 2 || item <= 0 || !shown;
    let quick = !matches!(state, 0 | 1 | 2 | 3 | 0x64 | 0x65 | 0x72);
    static TRACK: Mutex<Option<Track>> = Mutex::new(None);
    let mix = TRACK.lock().ok()?.get_or_insert_with(Track::default).step(pose.field, Game { anim: pose.anim, phase: pose.phase, empty, quick });
    if std::env::var_os("DL_RA_ANIM_LOG").is_some() {
        eprintln!("ra anim f{} anim {:#x} phase {:.3} state {state:#x} mode {mode} item {item} shown {shown} -> {mix:?}", pose.field, pose.anim, pose.phase);
    }
    mix
}

/// `DL_RA_GLOW_TRACE=<file>`: the game's glow colours (hero_update_health_light: +0x60 r g b 0x80, on while +0x34 bit
/// 0x10 is set) of the body and of the hero's attached moby (hero +0x23E4), one line per field (field, +0x34, +0x60).
fn trace_glow(ram: &[u8], body: usize, hero: usize) {
    let rd = |a: usize| ram.get(a..a + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
    let att = rd(hero + 0x23e4) as usize & 0x01ff_ffff;
    let ok = |m: usize| (0x100000..ram.len() - 0x100).contains(&m);
    if let Ok(path) = std::env::var("DL_RA_GLOW_TRACE") {
        use std::io::Write;
        let w = |m: usize| if ok(m) { format!("{:04x} {:08x}", rd(m + 0x34) & 0xffff, rd(m + 0x60)) } else { "- -".into() };
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{} {} {}", crate::GUEST_FIELDS.load(Relaxed), w(body), w(att));
        }
    }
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
        // blink (RA-EYES 7): 2..6 s apart, sometimes twice; closes in 50 ms, opens in 80 ms
        if self.blink_at.is_none() && now >= self.next_blink {
            self.blink_at = Some(now);
        }
        let mut blink = 0.0;
        if let Some(t0) = self.blink_at {
            let ms = (now - t0).as_secs_f32() * 1e3;
            blink = if ms < 50.0 { ms / 50.0 } else if ms < 130.0 { 1.0 - (ms - 50.0) / 80.0 } else { 0.0 };
            if ms >= 130.0 {
                self.blink_at = None;
                if !self.double && self.rnd() < 0.2 {
                    self.double = true;
                    self.next_blink = now + std::time::Duration::from_millis(90);
                } else {
                    self.double = false;
                    self.next_blink = now + std::time::Duration::from_secs_f32(2.0 + 4.0 * self.rnd());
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
        Look { blink, smile: self.smile * (1.0 - 0.5 * blink), ears, ..Look::default() }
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

#[cfg(test)]
mod tests {
    use super::Lag;

    #[test]
    fn active_one_field_late() {
        let mut l = Lag { field: u64::MAX, last: false, before: false };
        assert!(!l.step(1, false));
        // the game class goes in during field 2: the model from field 3 (the picture of field 2 still has the preview)
        assert!(!l.step(2, true));
        assert!(!l.step(2, true));
        assert!(l.step(3, true));
        // the preview goes in during field 5: the model still in field 5 (its picture has the empty game class), not in 6
        assert!(l.step(4, true));
        assert!(l.step(5, false));
        assert!(!l.step(6, false));
    }
}
