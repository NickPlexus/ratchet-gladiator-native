//! SKINS-MENU: the port's skins as new items of the game's own Extra - Skins list (docs/TASK_SKINS_MENU.md).
//!
//! dl-play registers the skins (`register`: names, the armour class bytes for slot 0 of the disc) before the game runs;
//! hooks at function entries (cold.rs `stub`, the same way as pc_menu_host) do the rest, per level from
//! docs/skin_menu_levels.tsv (port/tools/skin_menu_levels.py; every row checked by its jal words at run time):
//! - `Vendor_GetAvailableItems` called by the skin screen's UpdateItemList: our items go after the game's (ids from 64,
//!   a copy of the game's first item with our id, name, description, price 0).
//! - `msg_string`: our name and description ids (MSG_BASE..) give our text (English or the translation's Russian).
//! - `SkinAlreadyPurchased` for our ids: yes.
//! - `Vendor_PurchaseItem` with our id: nothing is bought or written to the save; player 1's choice becomes ours
//!   (dl-play keeps it in settings.ini). A game skin chosen on the skin screen by player 1 clears ours.
//! - `LoadArmor` for player 1 with our id, or with any id outside the skin screen's preview while ours is chosen
//!   (level load, leaving the menu, equipment): slot 0 is loaded with the disc patched to our class (`model`, `tex`),
//!   `loaded_p1` = our index. Player 2 always gets the game's armour (our ids become 0).
//! - A skin with `preview` (the Marauder: its game class has no geometry, ra_skin.rs draws it): while dl-play's check
//!   (`set_port_preview`: ra_skin.rs knows this overlay's hud_moby_draw) says yes, it loads its game class under the
//!   cursor too and dl-play draws the preview. Otherwise it shows the full class `preview[helmet off]` under the cursor;
//!   `loaded_p1` is then None (ra_skin draws nothing). Leaving the menu or any other load puts the game class back.
//! - `SwitchArmor` (player 1): compares with what the buffer really holds (`LOGICAL_P1`: the game's word says 0 while
//!   ours is in it); called by the skin screen's UpdateCurrentItem it marks a preview load (a game skin under the cursor
//!   shows that skin). A preview in the buffer is never "already worn": outside the preview it is reloaded.
//! No hook calls the game's LoadArmor itself: its disc read waits for the IOP, which a nested call never lets run.
//! Nothing of ours is written to the save: it keeps the last game skin.

use crate::cpu::Cpu;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::Relaxed};
use std::sync::OnceLock;

const TSV: &str = include_str!("../../../docs/skin_menu_levels.tsv");
/// Our armour ids (the game's are 0..=21; the list holds at most 64 items).
pub const FIRST_ID: u32 = 64;
/// What player 1's buffer holds while a preview class is in it: PREVIEW_ID + 2 i + helmet off (above our ids).
const PREVIEW_ID: u32 = 0x100;
/// Byte: the helmet is off (the game's own option, as ra_skin.rs).
const HELMET_OFF: u32 = 0x21dec5;
/// Our message ids: name = MSG_BASE + 2 i, description = MSG_BASE + 2 i + 1 (the game's ids stay below 0x4000).
const MSG_BASE: u32 = 0x7e00;
/// Text buffers for our strings in the kernel area the HLE leaves unused (pc_menu_host 0x10000..0x12100, ru_font 0x20000..).
/// 0x140 per string: a Russian description takes up to two bytes a letter (skin_texts.tsv: 123 letters). 25 skins x 2
/// strings end at 0x1de80; nothing of the HLE or the game uses 0x1a000..0x20000 (oracle_gl constants; on_hook's first
/// call checks the words are zero), STR_END bounds it.
const STR_BASE: u32 = 0x1_a000;
const STR_LEN: u32 = 0x140;
const STR_END: u32 = 0x2_0000;
/// Settings byte: the game's language (6 = Russian of the translation), as pc_menu_host.
const LANG_BYTE: u32 = 0x171e75;
const ITEM_SIZE: u32 = 0x24;

pub struct Skin {
    /// settings.ini value
    pub key: String,
    /// [English, French, German, Spanish, Italian, Russian] (`lang_index`)
    pub name: [String; 6],
    pub desc: [String; 6],
    /// armour class for slot 0 (the model sectors, padded to the slot), and its textures (None: the slot's own)
    pub model: Vec<u8>,
    pub tex: Option<Vec<u8>>,
    /// classes for the skin screen's preview, [helmet, cap] (model, textures), padded like `model` (None: `model`)
    pub preview: Option<[(Vec<u8>, Vec<u8>); 2]>,
    /// the body's glow colour (moby + 0x60) held white while player 1 wears it (`white_glow`): the lamps keep their colour
    pub white_glow: bool,
}

/// Index into `Skin::name` / `desc` for the language byte: 0 US / 1 UK English, 2 French, 3 German, 4 Spanish, 5 Italian
/// (cold.rs picks the movie audio and subtitles by the same 2..=5; HANDOFF_TRANSLATION_EU.md), 6 Russian of the
/// translation; anything else English.
fn lang_index(b: u8) -> usize {
    match b {
        2..=6 => b as usize - 1,
        _ => 0,
    }
}

/// `text` in the game's bytes, cut to `max` bytes between letters (a 0x80 xx pair is never split).
fn str_bytes(text: &str, lang: crate::pc_menu::Lang, max: usize) -> Vec<u8> {
    let mut b = Vec::new();
    let mut buf = [0u8; 4];
    for ch in text.chars() {
        let one = crate::pc_menu::game_bytes(ch.encode_utf8(&mut buf), lang);
        if b.len() + one.len() > max {
            break;
        }
        b.extend_from_slice(&one);
    }
    b
}

/// hero_update_health_light per overlay (port/tools/pal_name.py hero_update_health_light: levels 0 1 2 4 5 6 7 8 10 11
/// 13 14 15 41). It writes the pulsing orange to +0x60 of the moby at hero + 0x23e4 every frame; a white-glow skin of
/// player 1 gets 0x80808080 there after it.
const HEALTH_LIGHT: [u32; 14] =
    [0x6b0a90, 0x66eec8, 0x61e878, 0x61e588, 0x644f58, 0x616a88, 0x609850, 0x6217a0, 0x62c098, 0x618ec0, 0x632788, 0x62c3d8, 0x63cba8, 0x5d5d08];
/// hud_moby_draw (the menus' previews) per overlay and main.elf, as hero_skin.rs HUD_MOBY_DRAW.
const HUD_MOBY_DRAW: [u32; 15] =
    [0x5e1b00, 0x58d2b0, 0x53f3b0, 0x53f5f0, 0x563cf0, 0x536f70, 0x528558, 0x5405f0, 0x54b370, 0x538050, 0x551ab0, 0x54a770, 0x55c290, 0x4fcc78, 0x46e140];
const WHITE: u32 = 0x8080_8080;
const F7: &str = include_str!("../../../docs/f7_level_table.tsv");

/// `hero` is player 1's hero struct of the loaded level (docs/f7_level_table.tsv, the row picked by its fn_dec_hp code).
fn player1_hero(c: &mut Cpu, hero: u32) -> bool {
    F7.lines().skip(1).any(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        let hex = |s: &str| u32::from_str_radix(s.trim(), 16).ok();
        let (Some(h), Some(dec)) = (f.get(1).and_then(|s| hex(s)), f.get(8).and_then(|s| hex(s))) else { return false };
        let sig: Vec<u32> = f.get(9).map_or(Vec::new(), |s| s.split_whitespace().filter_map(hex).collect());
        h == hero && sig.len() == 4 && sig.iter().enumerate().all(|(i, &w)| c.mem.rd32(dec + 4 * i as u32) == w)
    })
}

/// The code at `pc` is hero_update_health_light: `lw rt, 0x23e4(a0)` near its start.
fn is_health_light(c: &mut Cpu, pc: u32) -> bool {
    (0..24).any(|i| {
        let w = c.mem.fetch(pc + 4 * i);
        w >> 26 == 0x23 && (w >> 21) & 31 == 4 && w & 0xffff == 0x23e4
    })
}

fn moby_ok(c: &Cpu, m: u32) -> bool {
    (0x10_0000..c.mem.ram.len() as u32 - 0x100).contains(&m)
}

/// The preview mobys' glow colours we replaced: (moby, the game's value).
static PREVIEW_GLOW: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());

/// hud_moby_draw's state (8 moby slots, ...), from its `lui v0, hi / addiu s3, v0, lo` (hero_skin.rs hud_moby_state):
/// while a white-glow skin of ours is in player 1's buffer its armour previews (107 joints) are drawn with a white glow,
/// otherwise the game's colour is put back.
fn preview_glow(c: &mut Cpu, r: &Reg, pc: u32) {
    let w: [u32; 8] = std::array::from_fn(|i| c.mem.rd32(pc + 4 * i as u32));
    let (Some(hi), Some(lo)) = (w.iter().find(|&&x| x >> 16 == 0x3c02), w.iter().find(|&&x| x >> 16 == 0x2453)) else { return };
    let state = ((hi & 0xffff) << 16).wrapping_add(*lo as u16 as i16 as i32 as u32);
    if !moby_ok(c, state) {
        return;
    }
    let have = LOGICAL_P1.load(Relaxed);
    let white = have >= FIRST_ID && r.skins.get((have - FIRST_ID) as usize).is_some_and(|s| s.white_glow);
    let Ok(mut saved) = PREVIEW_GLOW.lock() else { return };
    for k in 0..8 {
        let m = c.mem.rd32(state + 4 * k) & 0x01ff_ffff;
        if !moby_ok(c, m) || c.mem.rd8(m + 0x57) != 107 {
            continue;
        }
        let cur = c.mem.rd32(m + 0x60);
        if white {
            if cur != WHITE {
                saved.retain(|s| s.0 != m);
                saved.push((m, cur));
                c.mem.wr32(m + 0x60, WHITE);
            }
        } else if let Some(i) = saved.iter().position(|s| s.0 == m) {
            if cur == WHITE {
                c.mem.wr32(m + 0x60, saved[i].1);
            }
            saved.remove(i);
        }
    }
}

/// What one LoadArmor of player 1 puts in the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    /// our skin and its preview variant (None: the game class), or None: the game's armour
    skin: Option<(u32, Option<u32>)>,
    logical: u32,
    loaded: i32,
}

/// The preview variant for skin `i` (Some only under the cursor, for a skin with a preview).
fn preview_variant(i: u32, hover: bool, has_preview: bool, cap: bool) -> Option<u32> {
    (hover && has_preview).then_some(cap as u32).map(|v| PREVIEW_ID + 2 * i + v)
}

/// LoadArmor(a0) of player 1: what to load (`n` skins, `has_preview(i)`, `cap`: helmet off).
fn plan_load(a0: u32, hover: bool, selected: Option<u32>, n: u32, has_preview: impl Fn(u32) -> bool, cap: bool) -> Plan {
    let want = if a0 >= FIRST_ID {
        Some(a0 - FIRST_ID).filter(|&i| i < n)
    } else if !hover {
        selected
    } else {
        None
    };
    match want {
        None => Plan { skin: None, logical: if a0 >= FIRST_ID { 0 } else { a0 }, loaded: -1 },
        Some(i) => match preview_variant(i, hover, has_preview(i), cap) {
            Some(p) => Plan { skin: Some((i, Some(p & 1))), logical: p, loaded: -1 },
            None => Plan { skin: Some((i, None)), logical: FIRST_ID + i, loaded: i as i32 },
        },
    }
}

/// SwitchArmor(a0) of player 1: true when the buffer (`have`) already holds what this call wants (no load).
fn switch_keeps(a0: u32, have: u32, hover: bool, selected: Option<u32>, n: u32, has_preview: impl Fn(u32) -> bool, cap: bool) -> bool {
    let ours = Some(a0.wrapping_sub(FIRST_ID)).filter(|&i| a0 >= FIRST_ID && i < n);
    let same = match ours.and_then(|i| preview_variant(i, hover, has_preview(i), cap)) {
        Some(p) => have == p,
        None => a0 == have,
    };
    same || (!hover && selected.is_some_and(|i| have == FIRST_ID + i))
}

struct Reg {
    model_at: u64,
    tex_at: u64,
    skins: Vec<Skin>,
}

static REG: OnceLock<Reg> = OnceLock::new();
/// Player 1's choice (-1: a game skin).
static SELECTED: AtomicI32 = AtomicI32::new(-1);
/// The choice changed in the menu (dl-play saves it).
static CHANGED: AtomicBool = AtomicBool::new(false);
/// Our skin in player 1's armour buffer now (-1: the game's).
static LOADED_P1: AtomicI32 = AtomicI32::new(-1);
static BUSY: AtomicBool = AtomicBool::new(false);
/// The next LoadArmor comes from the skin screen's preview (SwitchArmor called by UpdateCurrentItem).
static HOVER: AtomicBool = AtomicBool::new(false);
/// What player 1's armour buffer holds: a game id, or ours (FIRST_ID + i); u32::MAX unknown.
static LOGICAL_P1: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
static LOGGED: AtomicBool = AtomicBool::new(false);
/// dl-play draws the skin screen's preview of skins with `preview` itself when this check of EE RAM says so (ra_skin.rs:
/// the loaded overlay's hud_moby_draw is known): under the cursor they then load their game class as everywhere else.
/// No check, or false: the preview classes (the fallback).
static PORT_PREVIEW: OnceLock<fn(&[u8]) -> bool> = OnceLock::new();

pub fn set_port_preview(check: fn(&[u8]) -> bool) {
    let _ = PORT_PREVIEW.set(check);
}

/// The skin screen shows `s.preview` under the cursor.
fn shows_preview(s: &Skin, ram: &[u8]) -> bool {
    s.preview.is_some() && !PORT_PREVIEW.get().is_some_and(|f| f(ram))
}

/// Once, before `cold::install`: the disc's slot 0 (model and texture byte offsets) and our skins.
pub fn register(model_at: u64, tex_at: u64, skins: Vec<Skin>, selected: Option<usize>) {
    let n = skins.len();
    if REG.set(Reg { model_at, tex_at, skins }).is_ok() {
        SELECTED.store(selected.filter(|&i| i < n).map_or(-1, |i| i as i32), Relaxed);
        crate::disc_patch::watch(model_at, 1);
    }
}

fn reg() -> Option<&'static Reg> {
    REG.get()
}

pub fn skins() -> &'static [Skin] {
    reg().map_or(&[], |r| &r.skins[..])
}

/// Player 1's chosen skin (index into `skins`).
pub fn selected() -> Option<usize> {
    usize::try_from(SELECTED.load(Relaxed)).ok()
}

/// The choice changed in the game's menu since the last call: Some(new choice).
pub fn take_changed() -> Option<Option<usize>> {
    CHANGED.swap(false, Relaxed).then(selected)
}

/// Our skin in player 1's armour buffer (the model the game draws for player 1 now).
pub fn loaded_p1() -> Option<usize> {
    usize::try_from(LOADED_P1.load(Relaxed)).ok()
}

/// Skins registered, and DL_SKIN_MENU=1 or DL_USER_SETTINGS=1 (Play.bat / Latest.bat); DL_SKIN_MENU=0 always off.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    reg().is_some_and(|r| !r.skins.is_empty())
        && *ON.get_or_init(|| match std::env::var("DL_SKIN_MENU").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => std::env::var("DL_USER_SETTINGS").ok().as_deref() == Some("1"),
        })
}

#[derive(Clone, Debug, Default)]
struct Addrs {
    update_item_list: u32,
    update_current_item: u32,
    confirm_purchase: u32,
    get_available_items: u32,
    msg_string: u32,
    switch_armor: u32,
    already_purchased: u32,
    purchase_item: u32,
    load_armor: u32,
    armor_cur: u32,
}

fn levels() -> &'static [Addrs] {
    static L: OnceLock<Vec<Addrs>> = OnceLock::new();
    L.get_or_init(|| {
        let mut lines = TSV.lines();
        let Some(head) = lines.next() else { return Vec::new() };
        let cols: Vec<&str> = head.split('\t').collect();
        let mut out: Vec<Addrs> = Vec::new();
        for l in lines {
            let f: Vec<&str> = l.split('\t').collect();
            let get = |name: &str| -> Option<u32> {
                let i = cols.iter().position(|c| *c == name)?;
                u32::from_str_radix(f.get(i)?.trim(), 16).ok()
            };
            let row = (|| {
                Some(Addrs {
                    update_item_list: get("UpdateItemList")?,
                    update_current_item: get("UpdateCurrentItem")?,
                    confirm_purchase: get("ConfirmPurchaseCB")?,
                    get_available_items: get("GetAvailableItems")?,
                    msg_string: get("msg_string")?,
                    switch_armor: get("SwitchArmor")?,
                    already_purchased: get("SkinAlreadyPurchased")?,
                    purchase_item: get("PurchaseItem")?,
                    load_armor: get("LoadArmor")?,
                    armor_cur: get("armor_cur")?,
                })
            })();
            if let Some(a) = row {
                if !out.iter().any(|o| o.update_item_list == a.update_item_list && o.load_armor == a.load_armor) {
                    out.push(a);
                }
            }
        }
        out
    })
}

fn entries(a: &Addrs) -> [u32; 6] {
    [a.get_available_items, a.msg_string, a.already_purchased, a.purchase_item, a.switch_armor, a.load_armor]
}

/// The pcs to hook: every level's six entries, without repeats.
pub fn hook_pcs() -> Vec<u32> {
    let mut v: Vec<u32> = levels().iter().flat_map(entries).chain(HEALTH_LIGHT).chain(HUD_MOBY_DRAW).collect();
    v.sort_unstable();
    v.dedup();
    v
}

pub fn is_hook(pc: u32) -> bool {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    S.get_or_init(hook_pcs).binary_search(&pc).is_ok()
}

fn jal_to(c: &mut Cpu, at: u32, target: u32) -> bool {
    let w = c.mem.fetch(at);
    w >> 26 == 3 && ((w & 0x03ff_ffff) << 2) | (at & 0xf000_0000) == target
}

/// The level row with an entry at `pc` whose code in RAM is that level's (another overlay at the same address fails).
fn addrs_at(c: &mut Cpu, pc: u32) -> Option<&'static Addrs> {
    levels().iter().find(|a| {
        entries(a).contains(&pc)
            && jal_to(c, a.update_item_list + 0x50, a.get_available_items)
            && jal_to(c, a.update_current_item + 0x74, a.msg_string)
            && jal_to(c, a.confirm_purchase + 0x68, a.purchase_item)
            && jal_to(c, a.switch_armor + 0x1c, a.load_armor)
    })
}

/// Returns from the hooked function with `v0` (the function does not run).
fn ret(c: &mut Cpu, v0: u32) -> bool {
    let ra = c.g(31) as u32;
    c.s(2, v0 as i32 as i64 as u64);
    c.pc = ra;
    c.npc = ra.wrapping_add(4);
    true
}

/// Runs the hooked function itself (its own entry, the hook passes while BUSY). False: it did not come back yet.
fn run(c: &mut Cpu, pc: u32) -> bool {
    let ra = c.g(31) as u32;
    BUSY.store(true, Relaxed);
    let back = crate::hs::call(c, pc, ra);
    BUSY.store(false, Relaxed);
    back
}

/// Entry from `cold::stub` (false: the game's own code runs).
pub fn on_hook(c: &mut Cpu, pc: u32) -> bool {
    if BUSY.load(Relaxed) {
        return false;
    }
    let Some(r) = reg() else { return false };
    if HUD_MOBY_DRAW.contains(&pc) && c.mem.rd32(pc) == 0x27bd_ff60 {
        preview_glow(c, r, pc);
        return false;
    }
    if HEALTH_LIGHT.contains(&pc) && is_health_light(c, pc) {
        let hero = c.g(4) as u32;
        if !loaded_p1().is_some_and(|i| r.skins[i].white_glow) || !player1_hero(c, hero) {
            return false;
        }
        if !run(c, pc) {
            return true;
        }
        let m = c.mem.rd32(hero + 0x23e4) & 0x01ff_ffff;
        if moby_ok(c, m) {
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Relaxed) {
                let body = c.mem.rd32(hero + 0x2ef0) & 0x01ff_ffff;
                eprintln!("skin menu: white glow on moby {m:x} (hero moby {body:x}), was {:08x}, +0x34 {:04x}", c.mem.rd32(m + 0x60), c.mem.rd16(m + 0x34));
            }
            c.mem.wr32(m + 0x60, WHITE);
        }
        return true;
    }
    let Some(a) = addrs_at(c, pc) else { return false };
    if !LOGGED.swap(true, Relaxed) {
        let z = (0..(2 * r.skins.len() as u32 * STR_LEN) / 4).filter(|i| c.mem.rd32(STR_BASE + i * 4) != 0).count();
        eprintln!("skin menu: {} skins, hooks live (update_item_list {:x}){}", r.skins.len(), a.update_item_list,
            if z != 0 { format!(", WARNING {z} non-zero words at {STR_BASE:x}") } else { String::new() });
    }
    let n = r.skins.len() as u32;
    let a0 = c.g(4) as u32;
    if pc == a.msg_string {
        if !(MSG_BASE..MSG_BASE + 2 * n).contains(&a0) {
            return false;
        }
        let k = a0 - MSG_BASE;
        let s = &r.skins[(k / 2) as usize];
        let li = lang_index(c.mem.rd8(LANG_BYTE));
        let text = if k & 1 == 0 { &s.name } else { &s.desc }[li].as_str();
        let lang = if li == 5 { crate::pc_menu::Lang::Ru } else { crate::pc_menu::Lang::En };
        let at = STR_BASE + k * STR_LEN;
        if at + STR_LEN > STR_END {
            return false;
        }
        let mut b = str_bytes(text, lang, STR_LEN as usize - 1);
        b.push(0);
        for (i, &x) in b.iter().enumerate() {
            c.mem.wr8(at + i as u32, x);
        }
        return ret(c, at);
    }
    if pc == a.already_purchased {
        return (FIRST_ID..FIRST_ID + n).contains(&a0) && ret(c, 1);
    }
    if pc == a.get_available_items {
        // only the skin screen's list (its jal at UpdateItemList + 0x50 returns to + 0x58)
        if c.g(31) as u32 != a.update_item_list + 0x58 {
            return false;
        }
        let (items, max) = (a0, c.g(5) as u32);
        if !run(c, pc) {
            return true;
        }
        let mut count = c.g(2) as u32;
        if count == 0 || count > max {
            return true;
        }
        let mut tpl = [0u32; (ITEM_SIZE / 4) as usize];
        for (i, w) in tpl.iter_mut().enumerate() {
            *w = c.mem.rd32(items + 4 * i as u32);
        }
        for i in 0..n {
            if count >= max {
                break;
            }
            let at = items + count * ITEM_SIZE;
            for (j, &w) in tpl.iter().enumerate() {
                c.mem.wr32(at + 4 * j as u32, w);
            }
            c.mem.wr32(at + 4, FIRST_ID + i);
            c.mem.wr32(at + 8, 0);
            c.mem.wr32(at + 0xc, MSG_BASE + 2 * i + 1);
            c.mem.wr32(at + 0x14, MSG_BASE + 2 * i);
            c.mem.wr32(at + 0x20, 0);
            count += 1;
        }
        c.s(2, count as u64);
        return true;
    }
    if pc == a.purchase_item {
        let id = c.mem.rd32(a0 + 4);
        let player = c.g(6) as u32;
        if (FIRST_ID..FIRST_ID + n).contains(&id) {
            if player == 0 {
                SELECTED.store((id - FIRST_ID) as i32, Relaxed);
                CHANGED.store(true, Relaxed);
                eprintln!("skin menu: player 1 chose {}", r.skins[(id - FIRST_ID) as usize].key);
            }
            return ret(c, 1);
        }
        if player == 0 && c.g(31) as u32 == a.confirm_purchase + 0x70 && SELECTED.swap(-1, Relaxed) >= 0 {
            CHANGED.store(true, Relaxed);
            eprintln!("skin menu: player 1 chose the game's skin {id}");
        }
        return false;
    }
    if pc == a.switch_armor {
        // player 1 only (SwitchArmor2 is player 2's). The game compares with its current-armour word, which holds 0 while
        // ours is loaded: compare with what is really in the buffer instead.
        let ra = c.g(31) as u32;
        let hover = ra == a.update_current_item + 0x174 || ra == a.update_current_item + 0x194;
        HOVER.store(hover, Relaxed);
        let have = LOGICAL_P1.load(Relaxed);
        let cap = c.mem.rd8(HELMET_OFF) != 0;
        let sel = selected().map(|i| i as u32);
        let port = |i: u32| shows_preview(&r.skins[i as usize], &c.mem.ram);
        if switch_keeps(a0, have, hover, sel, n, port, cap) {
            HOVER.store(false, Relaxed);
            return ret(c, 0);
        }
        c.mem.wr32(a.armor_cur, u32::MAX);
        return false;
    }
    if pc == a.load_armor {
        clear_leftover();
        let player = c.g(5) as u32;
        let ra = c.g(31) as u32;
        let hover = HOVER.swap(false, Relaxed) && ra == a.switch_armor + 0x24;
        if player != 0 {
            if a0 >= FIRST_ID {
                c.s(4, 0);
            }
            return false;
        }
        let cap = c.mem.rd8(HELMET_OFF) != 0;
        let p = plan_load(a0, hover, selected().map(|i| i as u32), n, |i| shows_preview(&r.skins[i as usize], &c.mem.ram), cap);
        eprintln!("skin menu: LoadArmor({a0}) ra {ra:x}{} -> {}{}", if hover { " preview" } else { "" },
            p.skin.map_or("the game's", |(i, _)| r.skins[i as usize].key.as_str()), match p.skin { Some((_, Some(0))) => " (helmet preview)", Some((_, Some(_))) => " (cap preview)", _ => "" });
        LOGICAL_P1.store(p.logical, Relaxed);
        LOADED_P1.store(p.loaded, Relaxed);
        let Some((i, variant)) = p.skin else {
            if a0 >= FIRST_ID {
                c.s(4, 0);
            }
            return false;
        };
        // the game's LoadArmor reads slot 0 now, from the patched sectors (they go at the next LoadArmor)
        let s = &r.skins[i as usize];
        match (variant, &s.preview) {
            (Some(v), Some(pv)) => {
                crate::disc_patch::add(r.model_at, &pv[v as usize].0);
                crate::disc_patch::add(r.tex_at, &pv[v as usize].1);
            }
            _ => {
                crate::disc_patch::add(r.model_at, &s.model);
                if let Some(t) = &s.tex {
                    crate::disc_patch::add(r.tex_at, t);
                }
            }
        }
        c.s(4, 0);
        return false;
    }
    false
}

/// At every LoadArmor: a patch an unfinished load of ours left behind goes.
fn clear_leftover() {
    if let Some(r) = reg() {
        crate::disc_patch::remove(r.model_at);
        crate::disc_patch::remove(r.tex_at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: u32 = 3;
    /// skin 0 has a preview (the Marauder), the others do not
    fn pv(i: u32) -> bool {
        i == 0
    }

    /// The skin screen and the hooks as one state: what LOGICAL_P1 / LOADED_P1 become.
    struct Menu {
        have: u32,
        loaded: i32,
        selected: Option<u32>,
        loads: u32,
    }

    impl Menu {
        /// SwitchArmor(a0); when it loads, LoadArmor(a0) from it.
        fn switch(&mut self, a0: u32, hover: bool, cap: bool) {
            if switch_keeps(a0, self.have, hover, self.selected, N, pv, cap) {
                return;
            }
            let p = plan_load(a0, hover, self.selected, N, pv, cap);
            self.have = p.logical;
            self.loaded = p.loaded;
            self.loads += 1;
        }
    }

    #[test]
    fn marauder_preview_select_leave() {
        let ra = FIRST_ID;
        // worn in the game: the game class, ra_skin draws it
        let mut m = Menu { have: u32::MAX, loaded: -1, selected: Some(0), loads: 0 };
        m.switch(3, false, false);
        assert_eq!((m.have, m.loaded, m.loads), (ra, 0, 1));
        // under the cursor with the helmet: the helmet preview, nothing for ra_skin
        m.switch(ra, true, false);
        assert_eq!((m.have, m.loaded, m.loads), (PREVIEW_ID, -1, 2));
        // the next frames: no disc read
        m.switch(ra, true, false);
        m.switch(ra, true, false);
        assert_eq!(m.loads, 2);
        // the helmet goes off in the menu: the cap preview, once
        m.switch(ra, true, true);
        m.switch(ra, true, true);
        assert_eq!((m.have, m.loaded, m.loads), (PREVIEW_ID + 1, -1, 3));
        // chosen, still under the cursor: stays
        m.selected = Some(0);
        m.switch(ra, true, true);
        assert_eq!(m.loads, 3);
        // leaving the menu (the save's game skin, not a preview): the game class again
        m.switch(5, false, true);
        assert_eq!((m.have, m.loaded, m.loads), (ra, 0, 4));
        m.switch(5, false, true);
        assert_eq!(m.loads, 4);
        // back under the cursor: the preview again
        m.switch(ra, true, true);
        assert_eq!((m.have, m.loaded, m.loads), (PREVIEW_ID + 1, -1, 5));
    }

    #[test]
    fn hover_then_game_skin_and_others_unchanged() {
        let mut m = Menu { have: 0, loaded: -1, selected: None, loads: 0 };
        m.switch(FIRST_ID, true, false);
        assert_eq!((m.have, m.loaded), (PREVIEW_ID, -1));
        // a game skin under the cursor
        m.switch(7, true, false);
        assert_eq!((m.have, m.loaded), (7, -1));
        // a skin without a preview: its class at once, as before
        m.switch(FIRST_ID + 1, true, false);
        assert_eq!((m.have, m.loaded), (FIRST_ID + 1, 1));
        m.switch(FIRST_ID + 1, true, false);
        assert_eq!(m.loads, 3);
        // nothing chosen, menu left with the preview of the Marauder in: the game's skin
        m.switch(FIRST_ID, true, true);
        m.switch(7, false, true);
        assert_eq!((m.have, m.loaded), (7, -1));
        // preview ids stay apart from the game's and ours
        assert!(PREVIEW_ID > FIRST_ID + 64 && PREVIEW_ID + 1 < u32::MAX);
    }

    /// Every letter of skin_texts.tsv has a glyph in its language; the longest text fits; a cut never splits 0x80 xx.
    #[test]
    fn texts_encode_and_fit() {
        use crate::pc_menu::{game_bytes, Lang};
        let langs = ["en", "fr", "de", "es", "it", "ru"];
        let mut longest = 0;
        for l in include_str!("../../../docs/skin_texts.tsv").lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            let li = langs.iter().position(|x| *x == f[1]).unwrap();
            let lang = if li == 5 { Lang::Ru } else { Lang::En };
            for ch in f[2].chars().chain(f[3].chars()).filter(|&c| c != '?') {
                assert_ne!(game_bytes(&ch.to_string(), lang), b"?", "{} {ch}", f[1]);
            }
            longest = longest.max(game_bytes(f[3], lang).len());
        }
        assert!(longest < STR_LEN as usize, "{longest}");
        assert_eq!(str_bytes("aЖ", Lang::Ru, 2), b"a");
        assert_eq!(lang_index(6), 5);
        assert_eq!(lang_index(2), 1);
        assert_eq!(lang_index(0), 0);
        assert_eq!(lang_index(7), 0);
    }

    #[test]
    fn level_load_wears_the_game_class() {
        // LoadArmor(saved game skin) outside the menu with the Marauder chosen
        let p = plan_load(4, false, Some(0), N, pv, true);
        assert_eq!(p, Plan { skin: Some((0, None)), logical: FIRST_ID, loaded: 0 });
        // an id of ours that is not registered: the game's 0
        let p = plan_load(FIRST_ID + N, false, None, N, pv, false);
        assert_eq!(p, Plan { skin: None, logical: 0, loaded: -1 });
    }
}
