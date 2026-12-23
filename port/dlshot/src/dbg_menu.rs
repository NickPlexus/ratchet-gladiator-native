//! F7 debug menu (TASK.md, F7-MENU). One table of items (as in the 2005 beta's dev menu: name, kind, address), one
//! generic code path for all of them. Opt-in while the steps of the task are being proven: DL_DBG_MENU=1.
//!
//! - F7 opens / closes; up/down pick an item, left/right change it, cross or Start (Enter) applies, circle closes.
//!   Keyboard and gamepad both work (the menu reads the merged button word). While open the game gets a neutral pad.
//! - Step B without the menu: DL_DBG_SET=planet=3,bolts=100000 applied once at field DL_DBG_FROM (default 600), each
//!   write logged with the value before and after.
//! - Anything applied (menu or DL_DBG_SET) freezes the player's card files until the process ends (`CardGuard`): the
//!   game still saves to its in-memory card, but what it writes to disk is put back within a second. (Done here, not in
//!   oracle_gl's mc.rs: an edit there rebuilds every gen_gl crate and changes the snapshot hash.)
//!
//! Only proven addresses are listed (step A: a PAL function reads and writes it, checked in PAL main.elf). Waiting for
//! proof, so not listed: freeze, HUD off, planet jump from inside a level (swarm reports f7_hud_freeze2, f7_level2).

use ee_oracle::cpu::Cpu;
use std::sync::{Mutex, OnceLock};

const NEXT_LEVEL: usize = 0x2213e0;
const FRONT_END_EXIT: usize = 0x21ee3c;
/// A 0x304-byte block per planet, 12-byte challenge records with the status at +8, planet status at +0x300.
const CHALLENGES: usize = 0x1f8878;

/// Hero of player p = HERO + p * HERO_SIZE (PAL 0x511cc0). Health f32 at +0x2e20, max at +0x2f24 (IncHitPoints
/// 0x513988). DecHitPoints 0x513880 does nothing when byte +0x266d is 0 or short +0x420 is not 0.
const HERO: usize = 0x339500;
const HERO_SIZE: usize = 0x31f0;
const HP: usize = 0x2e20;
const HP_MAX: usize = 0x2f24;
const HERO_ON: usize = 0x266d;
/// Short read by DecHitPoints and three other hero functions (0x519718, 0x51aab0, 0x51e294); not 0 = skip the hit.
/// No direct store in main.elf (a timer written through a pointer, likely the blink after a hit).
const HIT_TIMER: usize = 0x420;
/// Pointer to the gadget block: slot g (0..32, = gadget id) is 0x44 bytes, ammo i16 at +0xa32, mod bytes at +0xa44 + 4k
/// (k 0..10). SetGadgetAmmo 0x549330, GetGadgetAmmo 0x549368.
const GADGETS: usize = 0x26e4;
/// GetGadgetMaxAmmo 0x549398: desc = 0x3df190 + g * 0xb0 (0x54a290), base = desc+0x42 (desc+0x44 when the word at
/// 0x21ee54 is 1), max = base + (mods equal to 2) * u32 at 0x3ddb18 + g * 4. desc+0x42 < 1 = infinite ammo (0x549580).
const GADGET_DESC: usize = 0x3df190;
const GADGET_ALT: usize = 0x21ee54;
const GADGET_MOD_STEP: usize = 0x3ddb18;

const UP: u16 = 0x1000;
const RIGHT: u16 = 0x2000;
const DOWN: u16 = 0x4000;
const LEFT: u16 = 0x8000;
const CROSS: u16 = 0x40;
const CIRCLE: u16 = 0x20;
const START: u16 = 0x800;

#[derive(Clone, Copy)]
enum Kind {
    /// Campaign planet 1..=15: left/right pick, apply warps (warp_poke.py's bytes, written for 3 fields).
    /// Proven from the main menu (14.12); from inside a level not yet (step B).
    Planet,
    /// A little-endian u32: left/right step it by `step`, apply adds `big`; clamped to 0..=max.
    Value { addr: usize, step: u32, big: u32, max: u32 },
    /// 0 off, 1 = health put back to max every field, 2 = also the hit timer (HIT_TIMER) held at 2 every field.
    /// Mode 2 is the candidate from DecHitPoints, its side effects are not checked yet (step B).
    Invuln,
    /// Apply = health to max once (both heroes that are on).
    Heal,
    /// Left/right = hold every gadget's ammo at its max on/off; apply = fill once.
    Ammo,
}

struct Item {
    name: &'static str,
    /// Its key in DL_DBG_SET.
    key: &'static str,
    kind: Kind,
}

const ITEMS: &[Item] = &[
    Item { name: "PLANET", key: "planet", kind: Kind::Planet },
    // PAL 0x171bc0: main.elf 0x4ae744..0x4ae754 and 0x4901c4..0x4901c8; 100000 seen at the vendor (Doc 23.12).
    // max = the width the menu shows; the game's own cap is not checked.
    Item { name: "BOLTS", key: "bolts", kind: Kind::Value { addr: 0x171bc0, step: 10_000, big: 100_000, max: 9_999_999 } },
    Item { name: "INVULN", key: "invuln", kind: Kind::Invuln },
    Item { name: "HEALTH", key: "heal", kind: Kind::Heal },
    Item { name: "AMMO", key: "ammo", kind: Kind::Ammo },
];

#[derive(Clone, Copy)]
enum Op {
    Dec,
    Inc,
    Apply,
    Set(u32),
}

struct State {
    open: bool,
    f7_was: bool,
    prev: u16,
    frame: u64,
    held_since: u64,
    sel: usize,
    planet: u8,
    invuln: u8,
    ammo_hold: bool,
    /// Values read from RAM at the last field (shown in the menu).
    vals: Vec<u32>,
    pending: Vec<(usize, Op)>,
    /// (level, fields left) of a warp in progress.
    warp: Option<(u8, u32)>,
    field: u64,
    env_done: bool,
    saves_off: bool,
    guard: Option<CardGuard>,
    lines: Option<Vec<(String, [f32; 3])>>,
}

impl State {
    fn new() -> State {
        State {
            open: false,
            f7_was: false,
            prev: 0,
            frame: 0,
            held_since: 0,
            sel: 0,
            planet: 1,
            invuln: 0,
            ammo_hold: false,
            vals: vec![0; ITEMS.len()],
            pending: Vec::new(),
            warp: None,
            field: 0,
            env_done: false,
            saves_off: false,
            guard: None,
            lines: None,
        }
    }

    fn render(&self) -> Vec<(String, [f32; 3])> {
        let white = [235.0, 235.0, 235.0];
        let yellow = [255.0, 220.0, 120.0];
        let mut out = vec![("DEBUG MENU  F7".to_string(), [120.0, 235.0, 120.0])];
        for (i, it) in ITEMS.iter().enumerate() {
            let value = match it.kind {
                Kind::Planet => format!("< {:2} >", self.planet),
                Kind::Value { .. } | Kind::Heal => format!("{:7}", self.vals[i]),
                Kind::Invuln => format!("{:>7}", ["OFF", "HP", "HIT"][self.invuln as usize]),
                Kind::Ammo => format!("{:>7}", if self.ammo_hold { "HOLD" } else { "OFF" }),
            };
            let mark = if i == self.sel { '>' } else { ' ' };
            out.push((format!("{mark} {:8}{value}", it.name), if i == self.sel { yellow } else { white }));
        }
        if self.saves_off {
            out.push(("SAVES OFF UNTIL RESTART".to_string(), [245.0, 90.0, 80.0]));
        }
        out
    }

    fn touch(&mut self) {
        if !self.saves_off {
            self.saves_off = true;
            self.guard = Some(CardGuard::take());
            eprintln!("dbg-menu: memory card files frozen until restart");
        }
    }

    /// Runs one operation on the game's RAM (at a field, from `field`).
    fn run(&mut self, ram: &mut [u8], i: usize, op: Op) {
        let it = &ITEMS[i];
        match (it.kind, op) {
            (Kind::Planet, Op::Dec) => self.planet = if self.planet <= 1 { 15 } else { self.planet - 1 },
            (Kind::Planet, Op::Inc) => self.planet = if self.planet >= 15 { 1 } else { self.planet + 1 },
            (Kind::Planet, Op::Apply) => self.start_warp(self.planet, ram[0x21de98]),
            (Kind::Planet, Op::Set(v)) => {
                if (1..=15).contains(&v) {
                    self.planet = v as u8;
                    self.start_warp(v as u8, ram[0x21de98]);
                } else {
                    eprintln!("dbg-menu: planet {v} not in 1..15, ignored");
                }
            }
            (Kind::Value { addr, step, big, max }, op) => {
                let old = u32::from_le_bytes(ram[addr..addr + 4].try_into().unwrap());
                let new = match op {
                    Op::Dec => old.saturating_sub(step),
                    Op::Inc => old.saturating_add(step),
                    Op::Apply => old.saturating_add(big),
                    Op::Set(v) => v,
                }
                .min(max);
                ram[addr..addr + 4].copy_from_slice(&new.to_le_bytes());
                eprintln!("dbg-menu: {} 0x{addr:x} {old} -> {new} at field {}", it.key, self.field);
                self.touch();
            }
            (Kind::Invuln, op) => {
                let m = match op {
                    Op::Dec => (self.invuln + 2) % 3,
                    Op::Inc | Op::Apply => (self.invuln + 1) % 3,
                    Op::Set(v) if v <= 2 => v as u8,
                    Op::Set(v) => {
                        eprintln!("dbg-menu: invuln {v} not in 0..2, ignored");
                        return;
                    }
                };
                self.invuln = m;
                eprintln!("dbg-menu: invuln mode {m} at field {}", self.field);
                if m != 0 {
                    self.touch();
                }
            }
            (Kind::Heal, Op::Dec | Op::Inc) => {}
            (Kind::Heal, Op::Apply | Op::Set(_)) => {
                for h in heroes(ram) {
                    let old = f32_at(ram, h + HP);
                    heal(ram, h);
                    eprintln!("dbg-menu: heal hero 0x{h:x} {old} -> {} at field {}", f32_at(ram, h + HP), self.field);
                }
                self.touch();
            }
            (Kind::Ammo, Op::Dec | Op::Inc) => {
                self.ammo_hold = !self.ammo_hold;
                eprintln!("dbg-menu: ammo hold {} at field {}", self.ammo_hold, self.field);
                if self.ammo_hold {
                    self.touch();
                }
            }
            (Kind::Ammo, op) => {
                if let Op::Set(v) = op {
                    self.ammo_hold = v != 0;
                }
                for h in heroes(ram) {
                    let n = fill_ammo(ram, h);
                    eprintln!("dbg-menu: ammo hero 0x{h:x} {n} slots filled at field {}", self.field);
                }
                self.touch();
            }
        }
    }

    /// The modes that act every field.
    fn hold(&self, ram: &mut [u8]) {
        for h in heroes(ram) {
            if self.invuln >= 1 {
                heal(ram, h);
            }
            if self.invuln == 2 {
                ram[h + HIT_TIMER..h + HIT_TIMER + 2].copy_from_slice(&2u16.to_le_bytes());
            }
            if self.ammo_hold {
                fill_ammo(ram, h);
            }
        }
    }

    fn start_warp(&mut self, level: u8, from: u8) {
        eprintln!("dbg-menu: planet warp to {level} from level {from} at field {}", self.field);
        self.warp = Some((level, 3));
        self.touch();
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_DBG_MENU").is_ok_and(|v| v == "1"))
}

/// DL_DBG_SET=key=value,... (decimal values) -> (item, value).
fn env_sets() -> &'static [(usize, u32)] {
    static SETS: OnceLock<Vec<(usize, u32)>> = OnceLock::new();
    SETS.get_or_init(|| {
        let Ok(v) = std::env::var("DL_DBG_SET") else { return Vec::new() };
        v.split(',')
            .filter_map(|e| e.split_once('='))
            .filter_map(|(k, val)| {
                let i = ITEMS.iter().position(|it| it.key == k.trim());
                let n = val.trim().parse::<u32>().ok();
                if i.is_none() || n.is_none() {
                    eprintln!("dbg-menu: DL_DBG_SET entry {k}={val} not understood");
                }
                Some((i?, n?))
            })
            .collect()
    })
}

fn env_from() -> u64 {
    static FROM: OnceLock<u64> = OnceLock::new();
    *FROM.get_or_init(|| std::env::var("DL_DBG_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(600))
}

fn u32_at(ram: &[u8], a: usize) -> u32 {
    u32::from_le_bytes(ram[a..a + 4].try_into().unwrap())
}

fn i16_at(ram: &[u8], a: usize) -> i16 {
    i16::from_le_bytes(ram[a..a + 2].try_into().unwrap())
}

fn f32_at(ram: &[u8], a: usize) -> f32 {
    f32::from_bits(u32_at(ram, a))
}

/// A guest pointer as a RAM offset, when it is not null and `len` bytes from it fit.
fn ptr(ram: &[u8], p: u32, len: usize) -> Option<usize> {
    let a = (p & 0x1ff_ffff) as usize;
    (p != 0 && a + len <= ram.len()).then_some(a)
}

/// Heroes in play: the on byte DecHitPoints checks, and a sane max health (outside a level the block is stale).
fn heroes(ram: &[u8]) -> Vec<usize> {
    (0..2)
        .map(|p| HERO + p * HERO_SIZE)
        .filter(|&h| {
            let max = f32_at(ram, h + HP_MAX);
            ram[h + HERO_ON] != 0 && max.is_finite() && max > 0.0 && max <= 10_000.0
        })
        .collect()
}

/// IncHitPoints with the rest of the bar: health = max, +0x2ed8 = 300 (as the game sets it) and the copy at
/// *(*(hero+0x2f28)+4)+0x44. Only when health is below max, so a held mode writes nothing while unhurt.
fn heal(ram: &mut [u8], h: usize) {
    let max = f32_at(ram, h + HP_MAX);
    if f32_at(ram, h + HP) >= max {
        return;
    }
    ram[h + HP..h + HP + 4].copy_from_slice(&max.to_bits().to_le_bytes());
    ram[h + 0x2ed8..h + 0x2ed8 + 4].copy_from_slice(&300u32.to_le_bytes());
    if let Some(a) = ptr(ram, u32_at(ram, h + 0x2f28), 8) {
        if let Some(b) = ptr(ram, u32_at(ram, a + 4), 0x48) {
            ram[b + 0x44..b + 0x48].copy_from_slice(&max.to_bits().to_le_bytes());
        }
    }
}

/// Every gadget slot with finite ammo put to GetGadgetMaxAmmo's value. Ownership is not checked (not found yet), so
/// a gadget not bought yet gets full ammo too. Returns the number of slots changed.
fn fill_ammo(ram: &mut [u8], h: usize) -> usize {
    let Some(obj) = ptr(ram, u32_at(ram, h + GADGETS), 0xa44 + 32 * 0x44) else { return 0 };
    let alt = u32_at(ram, GADGET_ALT) == 1;
    let mut n = 0;
    for g in 0..32 {
        let desc = GADGET_DESC + g * 0xb0;
        if i16_at(ram, desc + 0x42) < 1 {
            continue;
        }
        let base = i16_at(ram, desc + if alt { 0x44 } else { 0x42 }) as i32;
        let mods = (0..10).filter(|k| ram[obj + 0xa44 + g * 0x44 + 4 * k] == 2).count() as i32;
        let max = mods.wrapping_mul(u32_at(ram, GADGET_MOD_STEP + g * 4) as i32).wrapping_add(base) as i16;
        let a = obj + g * 0x44 + 0xa32;
        if max > 0 && i16_at(ram, a) < max {
            ram[a..a + 2].copy_from_slice(&max.to_le_bytes());
            n += 1;
        }
    }
    n
}

fn lock() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// warp_poke.py without `unlock`: the planet and its first challenge made available (only when the save has not
/// opened the planet yet, so a real save's progress is not lowered), then the level request.
fn warp_bytes(ram: &mut [u8], level: u8) {
    const COUNTS: [u8; 16] = [0, 0, 7, 0, 7, 11, 7, 6, 6, 0, 5, 4, 0, 7, 4, 4];
    let l = level as usize;
    if (2..=20).contains(&l) {
        let base = CHALLENGES + (l - 1) * 0x304;
        if ram[base + 0x300] == 0 {
            ram[base + 8] = 3;
            ram[base + 9] = 0;
            ram[base + 0x300] = 3;
            let defined = COUNTS.get(l).copied().filter(|&c| c != 0).unwrap_or(1) as usize;
            let hidden = match l {
                4 => 4,
                5 => 7,
                13 => 4,
                _ => usize::MAX,
            };
            for i in 1..defined {
                if i != hidden {
                    ram[base + i * 12 + 8] = 1;
                }
            }
        }
    }
    ram[NEXT_LEVEL..NEXT_LEVEL + 4].copy_from_slice(&u32::from(level).to_le_bytes());
    ram[FRONT_END_EXIT..FRONT_END_EXIT + 4].copy_from_slice(&1u32.to_le_bytes());
}

/// Every host frame, before the pad report is built: F7 and the menu's keys. Returns true while the menu is open; the
/// caller then gives the game a neutral pad (buttons and sticks are cleared here for P1).
pub fn input(f7: bool, buttons: &mut u16, sticks: &mut [u8; 4]) -> bool {
    if !enabled() {
        return false;
    }
    let mut g = lock();
    let s = g.get_or_insert_with(State::new);
    s.frame += 1;
    if f7 && !s.f7_was {
        s.open = !s.open;
        s.prev = *buttons; // a key already down does not act on the first frame
        s.held_since = s.frame;
        eprintln!("dbg-menu: {}", if s.open { "open" } else { "closed" });
    }
    s.f7_was = f7;
    if !s.open {
        s.lines = None;
        return false;
    }
    let b = *buttons;
    let rising = b & !s.prev;
    if b != s.prev {
        s.held_since = s.frame;
    }
    s.prev = b;
    // a held arrow repeats after 20 frames, every 4
    let held = s.frame - s.held_since;
    let repeat = held >= 20 && held % 4 == 0;
    let press = |m: u16| rising & m != 0 || (repeat && b & m != 0);
    let n = ITEMS.len();
    if press(UP) {
        s.sel = (s.sel + n - 1) % n;
    }
    if press(DOWN) {
        s.sel = (s.sel + 1) % n;
    }
    let sel = s.sel;
    if press(LEFT) {
        s.pending.push((sel, Op::Dec));
    }
    if press(RIGHT) {
        s.pending.push((sel, Op::Inc));
    }
    if rising & (CROSS | START) != 0 {
        s.pending.push((sel, Op::Apply));
    }
    if rising & CIRCLE != 0 {
        s.open = false;
        eprintln!("dbg-menu: closed");
    }
    s.lines = s.open.then(|| s.render());
    *buttons = 0;
    *sticks = [0x80; 4];
    true
}

/// Every guest field (vblank callback): runs what the menu or DL_DBG_SET asked for and reads the shown values.
pub fn field(cpu: &mut Cpu) {
    if !enabled() && env_sets().is_empty() {
        return;
    }
    let mut g = lock();
    let s = g.get_or_insert_with(State::new);
    let ram = &mut cpu.mem.ram[..];
    s.field += 1;
    if !s.env_done && s.field >= env_from() && !env_sets().is_empty() {
        s.env_done = true;
        eprintln!("dbg-menu: DL_DBG_SET at field {} (level {})", s.field, ram[0x21de98]);
        for &(i, v) in env_sets() {
            s.pending.push((i, Op::Set(v)));
        }
    }
    let pending = std::mem::take(&mut s.pending);
    for (i, op) in pending {
        s.run(ram, i, op);
    }
    s.hold(ram);
    if let Some((level, left)) = s.warp {
        warp_bytes(ram, level);
        s.warp = (left > 1).then(|| (level, left - 1));
    }
    if s.field % 60 == 0 {
        if let Some(g) = s.guard.as_mut() {
            g.check();
        }
    }
    let p1 = heroes(ram).first().copied().filter(|&h| h == HERO);
    for (i, it) in ITEMS.iter().enumerate() {
        match it.kind {
            Kind::Value { addr, .. } => s.vals[i] = u32_at(ram, addr),
            Kind::Heal => s.vals[i] = p1.map_or(0, |h| f32_at(ram, h + HP).max(0.0) as u32),
            _ => {}
        }
    }
}

/// The player's card files (`<game data dir>/saves/memcardN.dlmc` and the `.bak` copy mc.rs keeps) as they were
/// before the first debug change. Checked once a second on the game thread (the thread that writes them, so no race):
/// a file whose size or time moved is written back, one that did not exist is removed.
struct CardGuard {
    files: Vec<(std::path::PathBuf, Option<Vec<u8>>, Option<(u64, std::time::SystemTime)>)>,
}

impl CardGuard {
    fn meta(p: &std::path::Path) -> Option<(u64, std::time::SystemTime)> {
        let m = std::fs::metadata(p).ok()?;
        Some((m.len(), m.modified().ok()?))
    }

    fn take() -> CardGuard {
        let dir = ee_oracle::mc::data_dir().join("saves");
        let mut files = Vec::new();
        for n in 1..=2 {
            for ext in ["dlmc", "bak"] {
                let p = dir.join(format!("memcard{n}.{ext}"));
                let bytes = std::fs::read(&p).ok();
                let meta = CardGuard::meta(&p);
                files.push((p, bytes, meta));
            }
        }
        CardGuard { files }
    }

    fn check(&mut self) {
        for (p, bytes, meta) in &mut self.files {
            let now = CardGuard::meta(p);
            if now == *meta {
                continue;
            }
            let r = match bytes {
                Some(b) => std::fs::write(&*p, b),
                None => std::fs::remove_file(&*p),
            };
            eprintln!("dbg-menu: {} changed by the game, put back ({r:?})", p.display());
            *meta = CardGuard::meta(p);
        }
    }
}

/// The menu's text while it is open (drawn with the on-screen counters' font).
pub fn overlay() -> Option<Vec<(String, [f32; 3])>> {
    lock().as_ref()?.lines.clone()
}
