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
//!   (level load, leaving the menu, equipment): slot 0 is loaded with the disc patched to our class, and the current
//!   armour word gets our id (so `SwitchArmor` reloads when the list moves to a game skin). Player 2 always gets the
//!   game's armour (our ids become 0).
//! - `SwitchArmor` (player 1): compares with what the buffer really holds (the game's word says 0 while ours is in it);
//!   called by the skin screen's UpdateCurrentItem it marks a preview load (a game skin under the cursor shows that skin).
//! No hook calls the game's LoadArmor itself: its disc read waits for the IOP, which a nested call never lets run.
//! Nothing of ours is written to the save: it keeps the last game skin.

use crate::cpu::Cpu;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::Relaxed};
use std::sync::OnceLock;

const TSV: &str = include_str!("../../../docs/skin_menu_levels.tsv");
/// Our armour ids (the game's are 0..=21; the list holds at most 64 items).
pub const FIRST_ID: u32 = 64;
/// Our message ids: name = MSG_BASE + 2 i, description = MSG_BASE + 2 i + 1 (the game's ids stay below 0x4000).
const MSG_BASE: u32 = 0x7e00;
/// Text buffers for our strings in the kernel area the HLE leaves unused (pc_menu_host 0x10000..0x12100, ru_font 0x20000..).
const STR_BASE: u32 = 0x1_a000;
const STR_LEN: u32 = 0x80;
/// Settings byte: the game's language (6 = Russian of the translation), as pc_menu_host.
const LANG_BYTE: u32 = 0x171e75;
const ITEM_SIZE: u32 = 0x24;

pub struct Skin {
    /// settings.ini value
    pub key: String,
    /// [English, Russian]
    pub name: [String; 2],
    pub desc: [String; 2],
    /// armour class for slot 0 (the model sectors, padded to the slot), and its textures (None: the slot's own)
    pub model: Vec<u8>,
    pub tex: Option<Vec<u8>>,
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
    let mut v: Vec<u32> = levels().iter().flat_map(entries).collect();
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
        let ru = c.mem.rd8(LANG_BYTE) == 6;
        let text = if k & 1 == 0 { &s.name } else { &s.desc }[ru as usize].as_str();
        let lang = if ru { crate::pc_menu::Lang::Ru } else { crate::pc_menu::Lang::En };
        let mut b = crate::pc_menu::game_bytes(text, lang);
        b.truncate(STR_LEN as usize - 1);
        b.push(0);
        let at = STR_BASE + k * STR_LEN;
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
        let keep = selected().is_some_and(|i| have == FIRST_ID + i as u32) && !hover;
        if a0 == have || keep {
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
        let want = if a0 >= FIRST_ID {
            Some(a0 - FIRST_ID).filter(|&i| i < n)
        } else if !hover {
            selected().map(|i| i as u32)
        } else {
            None
        };
        eprintln!("skin menu: LoadArmor({a0}) ra {ra:x}{} -> {}", if hover { " preview" } else { "" }, want.map_or("the game's", |i| r.skins[i as usize].key.as_str()));
        let Some(i) = want else {
            LOADED_P1.store(-1, Relaxed);
            LOGICAL_P1.store(if a0 >= FIRST_ID { 0 } else { a0 }, Relaxed);
            if a0 >= FIRST_ID {
                c.s(4, 0);
            }
            return false;
        };
        // the game's LoadArmor reads slot 0 now, from the patched sectors (they go at the next LoadArmor)
        let s = &r.skins[i as usize];
        crate::disc_patch::add(r.model_at, &s.model);
        if let Some(t) = &s.tex {
            crate::disc_patch::add(r.tex_at, t);
        }
        c.s(4, 0);
        LOGICAL_P1.store(FIRST_ID + i, Relaxed);
        LOADED_P1.store(i as i32, Relaxed);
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
