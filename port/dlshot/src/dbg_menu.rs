//! F7 debug menu (TASK.md, F7-MENU / F7-MENU-2). One table of items (as in the 2005 beta's dev menu: name, kind,
//! address), one generic code path for all of them. DL_DBG_MENU=1 turns it on (Latest.bat and Play.bat set it).
//!
//! - F7 opens / closes; up/down pick an item, left/right change it, cross or Start (Enter) applies, circle closes.
//!   Keyboard and gamepad both work (the menu reads the merged button word). While open the game gets a neutral pad.
//! - Without the menu: DL_DBG_SET=planet=6,bolts=100000,invuln=1,heal=1,ammo=1,restart=1 applied once at field
//!   DL_DBG_FROM (default 600), or in groups at given fields: DL_DBG_SET=700:planet=2;2500:invuln=1. Each write is
//!   logged. DL_DBG_OPEN=field[,row] opens the menu at that field (replays: F7 is not read), DL_DBG_TRACE=1 logs
//!   health and ammo every 60 fields.
//! - Anything applied freezes the player's card files until the process ends (`CardGuard`).
//!
//! Addresses: PAL main.elf ones hold only in the main menu, every level ELF brings its own code and data (Doc 23.12,
//! docs/f7_level_table.tsv, checked against RAM on levels 1, 6, 10). The row is picked by the level byte AND a code
//! signature at the row's DecHitPoints, so a level still loading (or the front end, whose level byte is 1 too) never
//! gets the wrong row. Offsets inside the hero and the gadget slots are the same everywhere. Bolts 0x171bc0 are global.
//! F7-MENU-3 (Doc's facts from the ELFs, not run in the game yet): all weapons, weapon level, mods, difficulty, hero
//! xp, the game's own cheats (bytes), and on the port's side hide HUD (hw.rs HIDE_HUD) and game speed (play.rs pacing).
//! Nothing is written to RAM unless the level row is recognised. Enemy freeze: no address, not in the menu.
//! F7-MENU-4 (Doc's facts, not run yet): max health 10..999 held, weapon level up to 99 (challenge mode), skins, two
//! cut weapon modes that still have code in the levels, and the cheats fixed (labels were swapped in F7-MENU-3).

use dlhw::osd;
use ee_oracle::cpu::Cpu;
use std::sync::{Arc, Mutex, OnceLock};

const LEVEL_BYTE: usize = 0x21de98;
/// The game's language (6 = the Russian translation; ru_font.rs).
const LANG_BYTE: usize = 0x171e75;
const BOLTS: usize = 0x171bc0;
/// A 0x304-byte block per planet, 12-byte challenge records with the status at +8, planet status at +0x300. Written
/// only from the main menu (warp_poke.py, proven there).
const CHALLENGES: usize = 0x1f8878;

/// Hero of player p = row.hero + p * HERO_SIZE. Health f32 at +0x2e20, max at +0x2f24 (IncHitPoints PAL 0x513988).
/// DecHitPoints does nothing when byte +0x266d is 0 or short +0x420 is not 0.
const HERO_SIZE: usize = 0x31f0;
const HP: usize = 0x2e20;
const HP_MAX: usize = 0x2f24;
const HERO_ON: usize = 0x266d;
/// Short read by DecHitPoints and three other hero functions; not 0 = skip the hit (the blink timer after a hit).
const HIT_TIMER: usize = 0x420;
/// Pointer to the gadget block: slot g (0..32, = gadget id) is 0x44 bytes, ammo i16 at +0xa32, mod bytes at +0xa44 + 4k.
const GADGETS: usize = 0x26e4;
/// Weapon slot g of the gadget block: obj + SLOT + g * SLOT_SIZE: i16 level (-1 = none, 0..9 = levels 1..10, above 9 =
/// challenge mode), i16 ammo, u32 weapon xp. Weapons are g = 2..=10 and 15; other slots are left alone.
const SLOT: usize = 0xa30;
const SLOT_SIZE: usize = 0x44;
const WEAPONS: [usize; 10] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 15];
/// u32 row index of the difficulty table (0x24-byte rows, 5 of them); global. NOT 0x171c00 (bot upgrades).
const DIFFICULTY: usize = 0x21dfec;
/// HeroSave.xp (gameglobals.h); not checked in the game.
const HERO_XP: usize = 0x171bc8;
/// i16 HeroSave.HeroMaxHp; the level-up function (level 2: 0x644094..0x644194) recomputes it, so the menu holds it.
const HERO_MAX_HP: usize = 0x171bd0;
/// i16 ArmorLevel of player 1 = the skin; the model loads on level entry (Transition_Pre 0x4f4f54).
const ARMOR: usize = 0x171bd2;
/// u32 purchasedSkins, bit = skin number (MenuSkinScreen_SkinAlreadyPurchased 0x4db940).
const SKINS_BOUGHT: usize = 0x171bd8;
/// u8, not 0 = challenge mode (weapon levels above 10); only read, never written.
const CHALLENGE_MODE: usize = 0x171be6;
/// Skins 0..=16 (English, our Russian). 15 Jack is shown by the game only to player 2 in co-op; 16 Ninja is the
/// "Ninja mode" cheat model, not in the game's skin list (the riskiest).
const SKINS: [(&str, &str); 17] = [
    ("Marauder", "Мародёр"),
    ("Avenger", "Мститель"),
    ("Crusader", "Крестоносец"),
    ("Vindicator", "Заступник"),
    ("Liberator", "Освободитель"),
    ("Alpha Clank", "Альфа-Кланк"),
    ("Squidzor", "Сквидзор"),
    ("Landshark", "Лэндшарк"),
    ("Muscle", "Мускул"),
    ("W0RM", "Ч3РВЬ"),
    ("Starshield", "Звёздный Щит"),
    ("King Claude", "Король Клод"),
    ("Vernon", "Вернон"),
    ("Nova Kid", "Малыш Нова"),
    ("Venus", "Венера"),
    ("Jack", "Джек"),
    ("Ninja", "Ниндзя"),
];
/// Names as in the game (strings 0x31c4..0x31c8; Russian: our translation).
const DIFFICULTIES: [(&str, &str); 5] = [("Couch Potato", "Лежебока"), ("Contestant", "Участник"), ("Gladiator", "Гладиатор"), ("Hero", "Герой"), ("Exterminator", "Ликвидатор")];
/// Game speed steps (%); play.rs paces fields at hz * speed.
const SPEEDS: [u32; 6] = [25, 50, 75, 100, 150, 200];
const SPEED_100: usize = 3;
/// The game speed in %, read by play.rs every field.
static SPEED_PCT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(100);

const UP: u16 = 0x1000;
const RIGHT: u16 = 0x2000;
const DOWN: u16 = 0x4000;
const LEFT: u16 = 0x8000;
const CROSS: u16 = 0x40;
const CIRCLE: u16 = 0x20;
const START: u16 = 0x800;

/// One level's addresses (docs/f7_level_table.tsv). GetGadgetMaxAmmo: max = i16 desc+0x42 (desc+0x44 when the word
/// at `alt` is 1) + (mods equal to 2) * u32 at `mods` + g * 4, desc = `desc` + g * 0xb0.
struct Lv {
    level: u8,
    hero: usize,
    next: usize,
    exit: usize,
    desc: usize,
    alt: usize,
    mods: usize,
    dec_hp: usize,
}

/// First four words of DecHitPoints__4Herof in every ELF: daddu a1,a0,zero; lbu v0,0x266d(a1); beqz v0; nop.
const SIG: [u32; 4] = [0x0080_282d, 0x90a2_266d, 0x1040_003d, 0];

/// The front end (main.elf).
const MENU: Lv = Lv { level: 255, hero: 0x339500, next: 0x2213e0, exit: 0x21ee3c, desc: 0x3df190, alt: 0x21ee54, mods: 0x3ddb18, dec_hp: 0x513880 };

const LEVELS: &[Lv] = &[
    Lv { level: 0, hero: 0x346be0, next: 0x2223c0, exit: 0x21e71c, desc: 0x4d0a60, alt: 0x21e734, mods: 0x4cf3e8, dec_hp: 0x6b0108 },
    Lv { level: 1, hero: 0x368f60, next: 0x222c80, exit: 0x21e88c, desc: 0x3bf620, alt: 0x21e8a4, mods: 0x3bdfa8, dec_hp: 0x66e540 },
    Lv { level: 2, hero: 0x365ae0, next: 0x222700, exit: 0x21e75c, desc: 0x3b81e0, alt: 0x21e774, mods: 0x3b6b68, dec_hp: 0x61def0 },
    Lv { level: 4, hero: 0x365a60, next: 0x222680, exit: 0x21e6fc, desc: 0x3b7660, alt: 0x21e714, mods: 0x3b5fe8, dec_hp: 0x61dc00 },
    Lv { level: 5, hero: 0x365ea0, next: 0x222a80, exit: 0x21e6fc, desc: 0x3b9760, alt: 0x21e714, mods: 0x3b80e8, dec_hp: 0x6445d0 },
    Lv { level: 6, hero: 0x365920, next: 0x222500, exit: 0x21e6fc, desc: 0x3b7020, alt: 0x21e714, mods: 0x3b59a8, dec_hp: 0x616100 },
    Lv { level: 7, hero: 0x3658a0, next: 0x222500, exit: 0x21e6fc, desc: 0x3b7560, alt: 0x21e714, mods: 0x3b5ee8, dec_hp: 0x608ec8 },
    Lv { level: 8, hero: 0x365920, next: 0x222580, exit: 0x21e6fc, desc: 0x3b7360, alt: 0x21e714, mods: 0x3b5ce8, dec_hp: 0x620e18 },
    Lv { level: 10, hero: 0x365c20, next: 0x222800, exit: 0x21e6fc, desc: 0x3b87a0, alt: 0x21e714, mods: 0x3b7128, dec_hp: 0x62b710 },
    Lv { level: 11, hero: 0x3659a0, next: 0x222600, exit: 0x21e6fc, desc: 0x3b6860, alt: 0x21e714, mods: 0x3b51e8, dec_hp: 0x618538 },
    Lv { level: 13, hero: 0x365c20, next: 0x222800, exit: 0x21e6fc, desc: 0x3b84a0, alt: 0x21e714, mods: 0x3b6e28, dec_hp: 0x631e00 },
    Lv { level: 14, hero: 0x365ae0, next: 0x222700, exit: 0x21e6fc, desc: 0x3b8be0, alt: 0x21e714, mods: 0x3b7568, dec_hp: 0x62ba50 },
    Lv { level: 15, hero: 0x365aa0, next: 0x222600, exit: 0x21e73c, desc: 0x3bcea0, alt: 0x21e754, mods: 0x3bb828, dec_hp: 0x63c220 },
    Lv { level: 21, hero: 0x368f60, next: 0x222c80, exit: 0x21e88c, desc: 0x3bf620, alt: 0x21e8a4, mods: 0x3bdfa8, dec_hp: 0x66e540 },
    Lv { level: 22, hero: 0x365ae0, next: 0x222700, exit: 0x21e75c, desc: 0x3b81e0, alt: 0x21e774, mods: 0x3b6b68, dec_hp: 0x61def0 },
    Lv { level: 24, hero: 0x365a60, next: 0x222680, exit: 0x21e6fc, desc: 0x3b7660, alt: 0x21e714, mods: 0x3b5fe8, dec_hp: 0x61dc00 },
    Lv { level: 25, hero: 0x365ea0, next: 0x222a80, exit: 0x21e6fc, desc: 0x3b9760, alt: 0x21e714, mods: 0x3b80e8, dec_hp: 0x6445d0 },
    Lv { level: 26, hero: 0x365920, next: 0x222500, exit: 0x21e6fc, desc: 0x3b7020, alt: 0x21e714, mods: 0x3b59a8, dec_hp: 0x616100 },
    Lv { level: 27, hero: 0x3658a0, next: 0x222500, exit: 0x21e6fc, desc: 0x3b7560, alt: 0x21e714, mods: 0x3b5ee8, dec_hp: 0x608ec8 },
    Lv { level: 28, hero: 0x365920, next: 0x222580, exit: 0x21e6fc, desc: 0x3b7360, alt: 0x21e714, mods: 0x3b5ce8, dec_hp: 0x620e18 },
    Lv { level: 30, hero: 0x365c20, next: 0x222800, exit: 0x21e6fc, desc: 0x3b87a0, alt: 0x21e714, mods: 0x3b7128, dec_hp: 0x62b710 },
    Lv { level: 31, hero: 0x3659a0, next: 0x222600, exit: 0x21e6fc, desc: 0x3b6860, alt: 0x21e714, mods: 0x3b51e8, dec_hp: 0x618538 },
    Lv { level: 33, hero: 0x365c20, next: 0x222800, exit: 0x21e6fc, desc: 0x3b84a0, alt: 0x21e714, mods: 0x3b6e28, dec_hp: 0x631e00 },
    Lv { level: 34, hero: 0x365ae0, next: 0x222700, exit: 0x21e6fc, desc: 0x3b8be0, alt: 0x21e714, mods: 0x3b7568, dec_hp: 0x62ba50 },
    Lv { level: 35, hero: 0x365aa0, next: 0x222600, exit: 0x21e73c, desc: 0x3bcea0, alt: 0x21e754, mods: 0x3bb828, dec_hp: 0x63c220 },
    Lv { level: 41, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 42, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 44, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 45, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 46, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 47, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 48, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 50, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 51, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 53, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 54, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 61, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 62, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 64, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 65, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 66, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 67, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 68, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 70, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 71, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 73, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
    Lv { level: 74, hero: 0x347aa0, next: 0x222700, exit: 0x21e6fc, desc: 0x399b20, alt: 0x21e714, mods: 0x3984a8, dec_hp: 0x5d5380 },
];

/// SKIN-RA-1: the hero addresses of the level in RAM now (None in the front end or while a level loads).
pub fn hero_addrs(ram: &[u8]) -> Option<crate::hero_skin::Addrs> {
    level(ram).filter(|lv| lv.level != 255).map(|lv| crate::hero_skin::Addrs { hero: lv.hero, next: lv.next })
}

/// The row for what is in RAM now, or None while a level loads.
fn level(ram: &[u8]) -> Option<&'static Lv> {
    let b = ram[LEVEL_BYTE];
    let sig = |lv: &Lv| (0..4).all(|k| u32_at(ram, lv.dec_hp + 4 * k) == SIG[k]);
    LEVELS.iter().find(|lv| lv.level == b && sig(lv)).or_else(|| sig(&MENU).then_some(&MENU))
}

/// Campaign planets (level number, English, Russian) as the game names them (strings 0x2337..0x2345); levels 3, 9
/// and 12 were cut.
const PLANETS: &[(u8, &str, &str)] = &[
    (1, "DreadZone Station", "Станция «Зоны страха»"),
    (2, "Catacrom Four", "Катакром-4"),
    (4, "Sarathos", "Саратос"),
    (5, "Kronos", "Кронос"),
    (6, "Shaar", "Шаар"),
    (7, "The Valix Belt", "Пояс Валикса"),
    (8, "Orxon", "Орксон"),
    (10, "Torval", "Торвал"),
    (11, "Stygia", "Стигия"),
    (13, "Maraxus", "Мараксус"),
    (14, "Ghost Station", "Призрачная станция"),
    (15, "DreadZone Interior", "Станция «Зоны страха»: внутри"),
];

#[derive(Clone, Copy)]
enum Kind {
    /// Left/right pick a planet, apply jumps (next level + exit flag of the current row, 3 fields).
    Planet,
    /// Apply = jump to the level we are on.
    Restart,
    /// A little-endian u32: left/right step it by `step`, apply adds `big`; clamped to 0..=max.
    Value { addr: usize, step: u32, big: u32, max: u32 },
    /// On/off: health put back to max every field (and, DL_DBG_INVULN_MODE=2, the hit timer held at 2).
    Invuln,
    /// Apply = health to max once (both heroes that are on).
    Heal,
    /// Left/right = hold every gadget's ammo at its max on/off; apply = fill once.
    Ammo,
    /// Apply = every weapon not owned yet given at level 1 with full ammo; owned ones untouched.
    Weapons,
    /// Left/right pick 1..10, apply = every owned weapon (levels 1..10, not challenge mode) to it, with its xp.
    WeaponLevel,
    /// Apply = all omega mods unlocked and every alpha mod count at least 20 (NumPoolMod / the alpha counters).
    Mods,
    /// Left/right = the difficulty row (0..4), written at once.
    Difficulty,
    /// On/off: the HUD not drawn over the 3D world (port side, hw.rs).
    Hud,
    /// RELIGHT-1 soft shadows: off / low (8 points) / high (16 points), dlhw relight.rs.
    Relight,
    /// Left/right = game speed step; apply = back to 100 %.
    Speed,
    /// One byte 0..states (the game's own cheats: byte 0x21deb8 + cheat index, their functions only set it).
    Flag { addr: usize, states: u8 },
    /// Left/right = max health N (10..999, held arrow 100), apply = on/off. While on, HeroMaxHp and every hero's max
    /// are held at N; off = the remembered values back.
    MaxHp,
    /// Apply = every skin marked bought.
    Skins,
    /// Left/right pick a skin, apply writes ArmorLevel (seen from the next level load).
    Skin,
    /// activeWeaponMod byte (slot + 0x10) of weapon g, cycled through `modes` (value, English, Russian); owned only.
    WeaponMode { g: usize, modes: &'static [(u8, &'static str, &'static str)] },
}

struct Item {
    en: &'static str,
    ru: &'static str,
    /// Its key in DL_DBG_SET.
    key: &'static str,
    kind: Kind,
}

const ITEMS: &[Item] = &[
    Item { en: "Planet", ru: "Планета", key: "planet", kind: Kind::Planet },
    Item { en: "Restart level", ru: "Перезапуск уровня", key: "restart", kind: Kind::Restart },
    // PAL 0x171bc0: main.elf 0x4ae744..0x4ae754 and 0x4901c4..0x4901c8; 100000 seen at the vendor (Doc 23.12).
    Item { en: "Bolts", ru: "Болты", key: "bolts", kind: Kind::Value { addr: BOLTS, step: 10_000, big: 100_000, max: 9_999_999 } },
    Item { en: "Invincibility", ru: "Бессмертие", key: "invuln", kind: Kind::Invuln },
    Item { en: "Full health", ru: "Полное здоровье", key: "heal", kind: Kind::Heal },
    Item { en: "Max health", ru: "Максимум здоровья", key: "hp", kind: Kind::MaxHp },
    Item { en: "Infinite ammo", ru: "Бесконечные патроны", key: "ammo", kind: Kind::Ammo },
    Item { en: "All weapons", ru: "Всё оружие", key: "weapons", kind: Kind::Weapons },
    Item { en: "Weapon level", ru: "Уровень оружия", key: "wlevel", kind: Kind::WeaponLevel },
    Item { en: "All mods", ru: "Все моды", key: "mods", kind: Kind::Mods },
    // cut modes with live code: magma cannon (level 2: 0x429828), Arbiter guided rocket (0x42ede0, 0x42fcc0; acts while
    // hero+0x1ae0 != 0, probably first person). B6 detonate (4), Vipers beam (5), piercing rifle (6): names only.
    Item { en: "Magma cannon mode", ru: "Режим магма-пушки", key: "magma", kind: Kind::WeaponMode { g: 3, modes: &[(0, "Normal", "Обычный"), (2, "Wide", "Широкий"), (3, "Long", "Длинный")] } },
    Item { en: "Arbiter guided rocket", ru: "Арбитр: управляемая ракета", key: "arbiter", kind: Kind::WeaponMode { g: 4, modes: &[(0, "Off", "Выкл"), (1, "On", "Вкл")] } },
    Item { en: "Unlock all skins", ru: "Открыть все скины", key: "skins", kind: Kind::Skins },
    Item { en: "Skin", ru: "Скин", key: "skin", kind: Kind::Skin },
    Item { en: "Difficulty", ru: "Сложность", key: "difficulty", kind: Kind::Difficulty },
    Item { en: "Hero XP", ru: "Опыт героя", key: "xp", kind: Kind::Value { addr: HERO_XP, step: 1_000, big: 10_000, max: 9_999_999 } },
    Item { en: "Hide HUD", ru: "Скрыть HUD", key: "hud", kind: Kind::Hud },
    Item { en: "Game speed", ru: "Скорость игры", key: "speed", kind: Kind::Speed },
    Item { en: "Lighting", ru: "Освещение", key: "relight", kind: Kind::Relight },
    // the cheat table of main.elf (0x3d9630..): index -> name -> byte 0x21deb8 + index. HUD colour (2, 3) and weather
    // (9) are left out: their functions do more than set the byte.
    Item { en: "Exterminator robot heads", ru: "Головы роботов-ликвидаторов", key: "heads", kind: Kind::Flag { addr: 0x21deb8, states: 4 } },
    Item { en: "Mirror world", ru: "Зеркальный мир", key: "mirror", kind: Kind::Flag { addr: 0x21deb9, states: 2 } },
    Item { en: "Super morph and freeze wrench", ru: "Суперключ трансформации и заморозки", key: "wrench", kind: Kind::Flag { addr: 0x21debd, states: 2 } },
    Item { en: "Vehicle morph mod", ru: "Мод трансформации на технике", key: "vehmorph", kind: Kind::Flag { addr: 0x21debe, states: 2 } },
    Item { en: "Super bloom", ru: "Суперсвечение", key: "bloom", kind: Kind::Flag { addr: 0x21debf, states: 2 } },
    Item { en: "Gangsta guns", ru: "Гангстерские пушки", key: "gangsta", kind: Kind::Flag { addr: 0x21dec2, states: 2 } },
    Item { en: "Kill Quark!", ru: "Убей Кварка!", key: "quark", kind: Kind::Flag { addr: 0x21dec3, states: 2 } },
    Item { en: "Ninja mode", ru: "Режим ниндзя", key: "ninja", kind: Kind::Flag { addr: 0x21dec4, states: 2 } },
    Item { en: "Helmet off", ru: "Снять шлем", key: "helmet", kind: Kind::Flag { addr: 0x21dec5, states: 2 } },
];

/// Rows shown at once (the list scrolls past that).
const VISIBLE: usize = 8;

#[derive(Clone, Copy)]
enum Op {
    Dec,
    Inc,
    Apply,
    Set(u32),
}

/// A level change in progress: written for `writes` fields while the start level is still up, done once the
/// start level went away (signature gone or exit flag cleared) and some level is up again.
struct Warp {
    to: u8,
    writes: u8,
    from: usize,
    gone: bool,
    age: u32,
}

struct State {
    open: bool,
    f7_was: bool,
    prev: u16,
    frame: u64,
    held_since: u64,
    sel: usize,
    top: usize,
    /// Index into PLANETS.
    planet: usize,
    invuln: bool,
    ammo_hold: bool,
    /// Weapon level to apply, 1..=99.
    wlevel: u8,
    /// Levels 11..99 outside challenge mode: (internal level, weapon bit mask per player) held every field.
    wl_hold: Option<(i16, [u32; 2])>,
    hp_on: bool,
    /// Max health N, 10..=999.
    hp_n: u32,
    /// The N the heroes were last healed up to.
    hp_healed: Option<u32>,
    /// HeroMaxHp and (hero, max) as they were when max health was turned on.
    hp_saved: Option<(i16, Vec<(usize, f32)>)>,
    /// The level-up table did not match (reported once per turning on).
    hp_warned: bool,
    /// Index into SKINS.
    skin: u8,
    /// Index into SPEEDS.
    speed: usize,
    hud_off: bool,
    /// Values read from RAM at the last field (shown in the menu).
    vals: Vec<u32>,
    hp: Option<(f32, f32)>,
    pending: Vec<(usize, Op)>,
    warp: Option<Warp>,
    field: u64,
    saves_off: bool,
    guard: Option<CardGuard>,
    ru: bool,
    font: Option<(bool, Arc<osd::GameFont>)>,
    /// The last line of news (English, Russian), shown in the status line.
    news: Option<(String, String)>,
    shown: Option<osd::MenuView>,
    gen: u64,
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
            top: 0,
            planet: 0,
            invuln: false,
            ammo_hold: false,
            wlevel: 10,
            wl_hold: None,
            hp_on: false,
            hp_n: 999,
            hp_healed: None,
            hp_saved: None,
            hp_warned: false,
            skin: 0,
            speed: SPEED_100,
            hud_off: false,
            vals: vec![0; ITEMS.len()],
            hp: None,
            pending: Vec::new(),
            warp: None,
            field: 0,
            saves_off: false,
            guard: None,
            ru: false,
            font: None,
            news: None,
            shown: None,
            gen: 0,
        }
    }

    fn view(&self) -> osd::MenuView {
        self.view_lang(self.ru)
    }

    fn view_lang(&self, ru: bool) -> osd::MenuView {
        let t = |en: &str, r: &str| if ru { r.to_string() } else { en.to_string() };
        let onoff = |b: bool| t(if b { "On" } else { "Off" }, if b { "Вкл" } else { "Выкл" });
        let rows = ITEMS
            .iter()
            .enumerate()
            .map(|(i, it)| {
                let value = match it.kind {
                    Kind::Planet => {
                        let p = PLANETS[self.planet];
                        format!("< {} >", if ru { p.2 } else { p.1 })
                    }
                    Kind::Restart => String::new(),
                    Kind::Value { .. } => self.vals[i].to_string(),
                    Kind::Invuln => onoff(self.invuln),
                    Kind::Heal => self.hp.map_or_else(|| "-".to_string(), |(h, m)| format!("{}/{}", h.max(0.0) as u32, m as u32)),
                    Kind::Ammo => onoff(self.ammo_hold),
                    Kind::Weapons | Kind::Mods => String::new(),
                    Kind::WeaponLevel => format!("< {} >{}", self.wlevel, if self.wl_hold.is_some() { " *" } else { "" }),
                    Kind::Difficulty => DIFFICULTIES.get(self.vals[i] as usize).map_or_else(|| self.vals[i].to_string(), |d| format!("< {} >", if ru { d.1 } else { d.0 })),
                    Kind::Hud => onoff(self.hud_off),
                    Kind::Relight => {
                        let m = dlhw::relight::mode() as usize;
                        format!("< {} >", if ru { ["Выкл", "Низко", "Высоко"][m] } else { ["Off", "Low", "High"][m] })
                    }
                    Kind::Speed => format!("< {}% >", SPEEDS[self.speed]),
                    Kind::Flag { states: 2, .. } => onoff(self.vals[i] != 0),
                    Kind::Flag { .. } => format!("< {} >", self.vals[i]),
                    Kind::MaxHp => format!("< {} > {}", self.hp_n, onoff(self.hp_on)),
                    Kind::Skins => String::new(),
                    Kind::Skin => {
                        let s = SKINS[usize::from(self.skin)];
                        format!("< {} >", if ru { s.1 } else { s.0 })
                    }
                    Kind::WeaponMode { modes, .. } => match modes.iter().find(|m| u32::from(m.0) == self.vals[i]) {
                        _ if self.vals[i] == u32::MAX => "-".to_string(),
                        Some(m) => format!("< {} >", if ru { m.2 } else { m.1 }),
                        None => self.vals[i].to_string(),
                    },
                };
                (t(it.en, it.ru), value)
            })
            .collect();
        let status = self.news.as_ref().map(|n| t(&n.0, &n.1)).or_else(|| self.saves_off.then(|| t("Saving is off until restart", "Сохранение выключено до перезапуска")));
        osd::MenuView {
            title: t("Debug menu", "Меню отладки"),
            rows,
            sel: self.sel,
            top: self.top,
            visible: VISIBLE,
            status,
            footer: t("DEBUG", "ОТЛАДКА"),
            select: t("SELECT", "ВЫБРАТЬ"),
            back: t("BACK", "НАЗАД"),
        }
    }

    /// The fallback text when the game's font is not readable (5x7 font: Latin capitals only).
    fn lines(&self) -> Vec<(String, [f32; 3])> {
        let white = [235.0, 235.0, 235.0];
        let yellow = [255.0, 220.0, 120.0];
        let mut out = vec![(osd::MENU_MARK.to_string(), white), ("DEBUG MENU  F7".to_string(), [120.0, 235.0, 120.0])];
        for (i, (l, val)) in self.view_lang(false).rows.into_iter().enumerate() {
            let mark = if i == self.sel { '>' } else { ' ' };
            out.push((format!("{mark} {} {}", l.to_uppercase(), val.to_uppercase()), if i == self.sel { yellow } else { white }));
        }
        out
    }

    /// Publishes the view for osd.rs when it changed.
    fn publish(&mut self) {
        let mut slot = osd::MENU.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, font)) = self.font.as_ref().filter(|_| self.open) else {
            *slot = None;
            self.shown = None;
            return;
        };
        let v = self.view();
        if self.shown.as_ref() != Some(&v) || slot.is_none() {
            self.gen += 1;
            *slot = Some((self.gen, v.clone(), font.clone()));
            self.shown = Some(v);
        }
    }

    fn touch(&mut self) {
        if !self.saves_off {
            self.saves_off = true;
            self.guard = Some(CardGuard::take());
            eprintln!("dbg-menu: memory card files frozen until restart");
        }
    }

    fn say(&mut self, en: String, ru: String) {
        eprintln!("dbg-menu: {en} at field {}", self.field);
        self.news = Some((en, ru));
    }

    /// Runs one operation on the game's RAM (at a field, from `field`).
    fn run(&mut self, ram: &mut [u8], i: usize, op: Op) {
        let it = &ITEMS[i];
        let n = PLANETS.len();
        match (it.kind, op) {
            (Kind::Planet, Op::Dec) => self.planet = (self.planet + n - 1) % n,
            (Kind::Planet, Op::Inc) => self.planet = (self.planet + 1) % n,
            (Kind::Planet, Op::Apply) => self.start_warp(ram, PLANETS[self.planet].0),
            (Kind::Planet, Op::Set(v)) => match PLANETS.iter().position(|p| u32::from(p.0) == v) {
                Some(p) => {
                    self.planet = p;
                    self.start_warp(ram, v as u8);
                }
                None => eprintln!("dbg-menu: planet {v} is not a campaign level, ignored"),
            },
            (Kind::Restart, Op::Dec | Op::Inc) => {}
            (Kind::Restart, Op::Apply | Op::Set(_)) => match level(ram) {
                Some(lv) if lv.level != MENU.level => self.start_warp(ram, ram[LEVEL_BYTE]),
                _ => self.say("restart: not in a level".into(), "Перезапуск: не на уровне".into()),
            },
            (Kind::Value { addr, step, big, max }, op) => {
                if level(ram).is_none() {
                    self.say(format!("{}: the level is still loading", it.key), format!("{}: уровень ещё загружается", it.ru));
                    return;
                }
                let old = u32_at(ram, addr);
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
                self.invuln = match op {
                    Op::Set(v) => v != 0,
                    _ => !self.invuln,
                };
                eprintln!("dbg-menu: invuln {} (mode {}) at field {}", self.invuln, invuln_mode(), self.field);
                if self.invuln {
                    self.touch();
                }
            }
            (Kind::Heal, Op::Dec | Op::Inc) => {}
            (Kind::Heal, Op::Apply | Op::Set(_)) => {
                let Some(lv) = level(ram) else { return };
                for h in heroes(ram, lv) {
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
                let Some(lv) = level(ram) else { return };
                for h in heroes(ram, lv) {
                    let n = fill_ammo(ram, lv, h);
                    eprintln!("dbg-menu: ammo hero 0x{h:x} {n} slots filled at field {}", self.field);
                }
                self.touch();
            }
            (Kind::Weapons | Kind::Mods | Kind::Skins, Op::Dec | Op::Inc) => {}
            (Kind::Weapons, Op::Apply | Op::Set(_)) => {
                let Some(lv) = level(ram) else { return };
                for h in heroes(ram, lv) {
                    let Some(obj) = gadget_box(ram, h) else { continue };
                    let n = give_weapons(ram, lv, obj);
                    eprintln!("dbg-menu: weapons hero 0x{h:x} box 0x{obj:x}: {n} given at field {}", self.field);
                }
                self.touch();
            }
            (Kind::Mods, Op::Apply | Op::Set(_)) => {
                let Some(lv) = level(ram) else { return };
                for h in heroes(ram, lv) {
                    let Some(obj) = gadget_box(ram, h) else { continue };
                    let omega = u32_at(ram, obj + 0x2a) as u16;
                    max_mods(ram, obj);
                    eprintln!("dbg-menu: mods hero 0x{h:x} box 0x{obj:x}: omega {omega:#x} -> {:#x}, alpha {:?} at field {}", u32_at(ram, obj + 0x2a) as u16, &ram[obj + 0x21..=obj + 0x28], self.field);
                }
                self.touch();
            }
            (Kind::WeaponLevel, Op::Dec) => self.wlevel = (self.wlevel - 1).max(1),
            (Kind::WeaponLevel, Op::Inc) => self.wlevel = (self.wlevel + 1).min(99),
            (Kind::WeaponLevel, op) => {
                match op {
                    Op::Set(0) => {
                        self.wl_hold = None;
                        eprintln!("dbg-menu: wlevel hold off at field {}", self.field);
                        return;
                    }
                    Op::Set(v) if !(1..=99).contains(&v) => {
                        eprintln!("dbg-menu: wlevel {v} is not 1..99, ignored");
                        return;
                    }
                    Op::Set(v) => self.wlevel = v as u8,
                    _ => {}
                }
                // apply again on the level being held = stop holding
                if matches!(op, Op::Apply) && self.wl_hold.is_some_and(|w| w.0 == i16::from(self.wlevel) - 1) {
                    self.wl_hold = None;
                    self.say(format!("weapon level {}: hold off", self.wlevel), format!("Уровень оружия {}: удержание выкл", self.wlevel));
                    return;
                }
                let Some(lv) = level(ram) else { return };
                self.wl_hold = None;
                if self.wlevel <= 10 {
                    for h in heroes(ram, lv) {
                        let Some(obj) = gadget_box(ram, h) else { continue };
                        let n = set_weapon_level(ram, lv, obj, self.wlevel);
                        eprintln!("dbg-menu: wlevel {} hero 0x{h:x} box 0x{obj:x}: {n} weapons at field {}", self.wlevel, self.field);
                    }
                } else {
                    let n = i16::from(self.wlevel) - 1;
                    let challenge = ram[CHALLENGE_MODE] != 0;
                    let mut masks = [0u32; 2];
                    for h in heroes(ram, lv) {
                        let Some(obj) = gadget_box(ram, h) else { continue };
                        let (cnt, mask) = set_weapon_level_high(ram, lv, obj, n, challenge);
                        masks[(h - lv.hero) / HERO_SIZE] = mask;
                        eprintln!("dbg-menu: wlevel {} (challenge byte {}) hero 0x{h:x} box 0x{obj:x}: {cnt} weapons, mask {mask:#x} at field {}", self.wlevel, ram[CHALLENGE_MODE], self.field);
                    }
                    // outside challenge mode the game cuts the level back to 10 when xp comes in: hold it
                    if !challenge && masks != [0, 0] {
                        self.wl_hold = Some((n, masks));
                        self.say(format!("weapon level {}: held (no challenge mode)", self.wlevel), format!("Уровень оружия {}: удерживается (не режим испытаний)", self.wlevel));
                    }
                }
                self.touch();
            }
            (Kind::MaxHp, op) => {
                match op {
                    Op::Dec => self.hp_n = self.hp_n.saturating_sub(10).max(10),
                    Op::Inc => self.hp_n = (self.hp_n + 10).min(999),
                    Op::Apply => return self.set_hp_on(ram, !self.hp_on),
                    Op::Set(0) => return self.set_hp_on(ram, false),
                    Op::Set(v) if (10..=999).contains(&v) => {
                        self.hp_n = v;
                        return self.set_hp_on(ram, true);
                    }
                    Op::Set(v) => return eprintln!("dbg-menu: hp {v} is not 0 or 10..999, ignored"),
                }
                eprintln!("dbg-menu: hp max {} ({}) at field {}", self.hp_n, if self.hp_on { "on" } else { "off" }, self.field);
            }
            (Kind::Skins, Op::Apply | Op::Set(_)) => {
                if level(ram).is_none() {
                    return;
                }
                let old = u32_at(ram, SKINS_BOUGHT);
                ram[SKINS_BOUGHT..SKINS_BOUGHT + 4].copy_from_slice(&(old | 0xfffe).to_le_bytes());
                eprintln!("dbg-menu: skins 0x{SKINS_BOUGHT:x} {old:#x} -> {:#x} at field {}", old | 0xfffe, self.field);
                self.touch();
            }
            (Kind::Skin, Op::Dec) => self.skin = ((usize::from(self.skin) + SKINS.len() - 1) % SKINS.len()) as u8,
            (Kind::Skin, Op::Inc) => self.skin = ((usize::from(self.skin) + 1) % SKINS.len()) as u8,
            (Kind::Skin, op) => {
                if let Op::Set(v) = op {
                    if v as usize >= SKINS.len() {
                        eprintln!("dbg-menu: skin {v} is not 0..16, ignored");
                        return;
                    }
                    self.skin = v as u8;
                }
                if level(ram).is_none() {
                    return self.say("skin: the level is still loading".into(), "Скин: уровень ещё загружается".into());
                }
                let old = i16_at(ram, ARMOR);
                ram[ARMOR..ARMOR + 2].copy_from_slice(&i16::from(self.skin).to_le_bytes());
                eprintln!("dbg-menu: skin 0x{ARMOR:x} {old} -> {} at field {}", self.skin, self.field);
                let s = SKINS[usize::from(self.skin)];
                self.say(format!("skin {}: from the next level load", s.0), format!("Скин {}: со следующей загрузки уровня", s.1));
                self.touch();
            }
            (Kind::WeaponMode { g, modes }, op) => {
                let Some(lv) = level(ram) else { return };
                let hs = heroes(ram, lv);
                let slot = |ram: &[u8], h: usize| gadget_box(ram, h).map(|obj| obj + SLOT + g * SLOT_SIZE).filter(|&s| i16_at(ram, s) >= 0);
                let cur = hs.iter().find_map(|&h| slot(ram, h)).map_or(0, |s| ram[s + 0x10]);
                let k = modes.iter().position(|m| m.0 == cur).unwrap_or(0);
                let len = modes.len();
                let new = match op {
                    Op::Dec => modes[(k + len - 1) % len].0,
                    Op::Inc | Op::Apply => modes[(k + 1) % len].0,
                    Op::Set(v) => match u8::try_from(v).ok().filter(|v| modes.iter().any(|m| m.0 == *v)) {
                        Some(v) => v,
                        None => return eprintln!("dbg-menu: {} {v} is not one of the modes, ignored", it.key),
                    },
                };
                let mut cnt = 0;
                for &h in &hs {
                    if let Some(s) = slot(ram, h) {
                        ram[s + 0x10] = new;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    return self.say(format!("{}: weapon not owned", it.en), format!("{}: нет оружия", it.ru));
                }
                eprintln!("dbg-menu: {} weapon {g} mode {cur} -> {new} ({cnt} heroes) at field {}", it.key, self.field);
                self.touch();
            }
            (Kind::Difficulty, op) => {
                if level(ram).is_none() {
                    return;
                }
                let n = DIFFICULTIES.len() as u32;
                let old = u32_at(ram, DIFFICULTY);
                let new = match op {
                    Op::Dec => (old.min(n - 1) + n - 1) % n,
                    Op::Inc => (old.min(n - 1) + 1) % n,
                    Op::Apply => return,
                    Op::Set(v) if v < n => v,
                    Op::Set(v) => {
                        eprintln!("dbg-menu: difficulty {v} is not 0..4, ignored");
                        return;
                    }
                };
                ram[DIFFICULTY..DIFFICULTY + 4].copy_from_slice(&new.to_le_bytes());
                eprintln!("dbg-menu: difficulty 0x{DIFFICULTY:x} {old} -> {new} at field {}", self.field);
                self.touch();
            }
            (Kind::Hud, op) => {
                self.hud_off = match op {
                    Op::Set(v) => v != 0,
                    _ => !self.hud_off,
                };
                dlhw::HIDE_HUD.store(self.hud_off, std::sync::atomic::Ordering::Relaxed);
                eprintln!("dbg-menu: hide hud {} at field {}", self.hud_off, self.field);
            }
            (Kind::Relight, op) => {
                let m = dlhw::relight::mode();
                let new = match op {
                    Op::Dec => m.saturating_sub(1),
                    Op::Inc => (m + 1).min(2),
                    Op::Apply => (m + 1) % 3,
                    Op::Set(v) => v.min(2),
                };
                dlhw::relight::set_mode(new);
                eprintln!("dbg-menu: lighting {new} at field {}", self.field);
            }
            (Kind::Speed, op) => {
                self.speed = match op {
                    Op::Dec => self.speed.saturating_sub(1),
                    Op::Inc => (self.speed + 1).min(SPEEDS.len() - 1),
                    Op::Apply => SPEED_100,
                    Op::Set(v) => match SPEEDS.iter().position(|&s| s == v) {
                        Some(k) => k,
                        None => {
                            eprintln!("dbg-menu: speed {v} is not one of {SPEEDS:?}, ignored");
                            return;
                        }
                    },
                };
                SPEED_PCT.store(SPEEDS[self.speed], std::sync::atomic::Ordering::Relaxed);
                eprintln!("dbg-menu: game speed {}% at field {}", SPEEDS[self.speed], self.field);
            }
            (Kind::Flag { addr, states }, op) => {
                if level(ram).is_none() {
                    return;
                }
                let old = ram[addr];
                let cur = old.min(states - 1);
                ram[addr] = match op {
                    Op::Set(v) if states == 2 => u8::from(v != 0),
                    Op::Set(v) if v < u32::from(states) => v as u8,
                    Op::Set(v) => return eprintln!("dbg-menu: {} {v} is not 0..{}, ignored", it.key, states - 1),
                    Op::Dec => (cur + states - 1) % states,
                    Op::Inc | Op::Apply => (cur + 1) % states,
                };
                eprintln!("dbg-menu: {} 0x{addr:x} {old} -> {} at field {}", it.key, ram[addr], self.field);
                self.touch();
            }
        }
    }

    /// Max health on/off: on remembers HeroMaxHp and each hero's max, off writes them back (health not above max).
    fn set_hp_on(&mut self, ram: &mut [u8], on: bool) {
        let Some(lv) = level(ram) else {
            return self.say("max health: the level is still loading".into(), "Максимум здоровья: уровень ещё загружается".into());
        };
        if on && !self.hp_on {
            self.hp_saved = Some((i16_at(ram, HERO_MAX_HP), heroes(ram, lv).into_iter().map(|h| (h, f32_at(ram, h + HP_MAX))).collect()));
            self.hp_healed = None;
            self.hp_warned = false;
            self.touch();
        } else if !on && self.hp_on {
            if let Some(saved) = self.hp_saved.take() {
                restore_max_hp(ram, lv, &saved);
            }
            let _ = put_hp_table(ram, lv, None);
        }
        self.hp_on = on;
        eprintln!("dbg-menu: hp max {} {} (saved {:?}) at field {}", self.hp_n, if on { "on" } else { "off" }, self.hp_saved.as_ref().map(|s| s.0), self.field);
    }

    /// The modes that act every field.
    fn hold(&mut self, ram: &mut [u8]) {
        let Some(lv) = level(ram) else { return };
        // before invincibility, so its heal fills up to the new max
        if self.hp_on {
            let n = self.hp_n;
            if hold_max_hp(ram, lv, n, self.hp_healed != Some(n)) {
                self.hp_healed = Some(n);
            }
            if let Err(e) = put_hp_table(ram, lv, Some(n)) {
                if !self.hp_warned {
                    eprintln!("dbg-menu: hp {e}, table not written at field {}", self.field);
                    self.hp_warned = true;
                }
            }
        }
        if let Some((n, masks)) = self.wl_hold {
            hold_weapon_level(ram, lv, n, masks);
        }
        for h in heroes(ram, lv) {
            if self.invuln {
                heal(ram, h);
                if invuln_mode() == 2 {
                    ram[h + HIT_TIMER..h + HIT_TIMER + 2].copy_from_slice(&2u16.to_le_bytes());
                }
            }
            if self.ammo_hold {
                fill_ammo(ram, lv, h);
            }
        }
    }

    fn start_warp(&mut self, ram: &[u8], to: u8) {
        let name = |ru: bool| PLANETS.iter().find(|p| p.0 == to).map_or_else(|| to.to_string(), |p| (if ru { p.2 } else { p.1 }).to_string());
        if self.warp.is_some() {
            self.say("a jump is already on its way".into(), "Прыжок уже идёт".into());
            return;
        }
        let Some(lv) = level(ram) else {
            self.say("jump: the level is still loading".into(), "Прыжок: уровень ещё загружается".into());
            return;
        };
        eprintln!("dbg-menu: jump to level {to} from level {} (row {}) at field {}", ram[LEVEL_BYTE], lv.level, self.field);
        self.say(format!("jump: {}", name(false)), format!("Прыжок: {}", name(true)));
        self.warp = Some(Warp { to, writes: 3, from: lv.dec_hp, gone: false, age: 0 });
        self.touch();
    }

    /// One field of a jump in progress.
    fn step_warp(&mut self, ram: &mut [u8]) {
        let Some(w) = self.warp.as_mut() else { return };
        w.age += 1;
        let lv = level(ram);
        match lv {
            Some(lv) if w.writes > 0 && lv.dec_hp == w.from => {
                // from a planet too: an unopened one otherwise ends in an empty challenge list (2 -> 15, 23.12)
                unlock_planet(ram, w.to);
                ram[lv.next..lv.next + 4].copy_from_slice(&u32::from(w.to).to_le_bytes());
                ram[lv.exit..lv.exit + 4].copy_from_slice(&1u32.to_le_bytes());
                w.writes -= 1;
                return;
            }
            Some(lv) if w.writes == 0 && lv.dec_hp == w.from && u32_at(ram, lv.exit) == 0 => w.gone = true,
            Some(lv) if lv.dec_hp != w.from => w.gone = true,
            None => w.gone = true,
            _ => {}
        }
        let done = w.writes == 0 && w.gone && lv.is_some();
        if done || w.age > 3600 {
            eprintln!("dbg-menu: jump to {} {} after {} fields (level byte {})", w.to, if done { "done" } else { "timed out" }, w.age, ram[LEVEL_BYTE]);
            self.warp = None;
            self.news = None;
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_DBG_MENU").is_ok_and(|v| v == "1"))
}

/// Invincibility: 1 = health held at max, 2 = also the hit timer (DL_DBG_INVULN_MODE, default 2).
fn invuln_mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| std::env::var("DL_DBG_INVULN_MODE").ok().and_then(|v| v.parse().ok()).filter(|&m| m == 1 || m == 2).unwrap_or(2))
}

/// DL_DBG_SET=[field:]key=value,...;... (decimal values) -> (field, item, value); no field = DL_DBG_FROM.
fn env_sets() -> &'static [(u64, usize, u32)] {
    static SETS: OnceLock<Vec<(u64, usize, u32)>> = OnceLock::new();
    SETS.get_or_init(|| {
        let Ok(v) = std::env::var("DL_DBG_SET") else { return Vec::new() };
        let mut out = Vec::new();
        for group in v.split(';') {
            let (at, list) = match group.split_once(':') {
                Some((f, rest)) => (f.trim().parse().unwrap_or(env_from()), rest),
                None => (env_from(), group),
            };
            for (k, val) in list.split(',').filter_map(|e| e.split_once('=')) {
                let i = ITEMS.iter().position(|it| it.key == k.trim());
                match (i, val.trim().parse::<u32>()) {
                    (Some(i), Ok(n)) => out.push((at, i, n)),
                    _ => eprintln!("dbg-menu: DL_DBG_SET entry {k}={val} not understood"),
                }
            }
        }
        out
    })
}

/// DL_DBG_OPEN=field[,row].
fn env_open() -> Option<(u64, usize)> {
    static OPEN: OnceLock<Option<(u64, usize)>> = OnceLock::new();
    *OPEN.get_or_init(|| {
        let v = std::env::var("DL_DBG_OPEN").ok()?;
        let mut it = v.split(',').map(|x| x.trim().parse::<u64>().ok());
        Some((it.next()??, it.next().flatten().unwrap_or(0) as usize))
    })
}

fn env_from() -> u64 {
    static FROM: OnceLock<u64> = OnceLock::new();
    *FROM.get_or_init(|| std::env::var("DL_DBG_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(600))
}

/// DL_DBG_TRACE=1: every 60 fields one line with the row, health and the first ammo slots of player 1 (step B proof).
fn trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_DBG_TRACE").is_ok_and(|v| v == "1"))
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

/// Heroes in play on this row: the on byte DecHitPoints checks and a sane max health.
fn heroes(ram: &[u8], lv: &Lv) -> Vec<usize> {
    (0..2)
        .map(|p| lv.hero + p * HERO_SIZE)
        .filter(|&h| {
            let max = f32_at(ram, h + HP_MAX);
            ram[h + HERO_ON] != 0 && max.is_finite() && max > 0.0 && max <= 10_000.0
        })
        .collect()
}

/// The health copy at *(*(hero+0x2f28)+4)+0x44.
fn hp_copy(ram: &[u8], h: usize) -> Option<usize> {
    let a = ptr(ram, u32_at(ram, h + 0x2f28), 8)?;
    ptr(ram, u32_at(ram, a + 4), 0x48).map(|b| b + 0x44)
}

/// IncHitPoints with the rest of the bar: health = max, +0x2ed8 = 300 (as the game sets it) and the copy (hp_copy).
/// Only when health is below max, so a held mode writes nothing while unhurt.
fn heal(ram: &mut [u8], h: usize) {
    let max = f32_at(ram, h + HP_MAX);
    if f32_at(ram, h + HP) >= max {
        return;
    }
    ram[h + HP..h + HP + 4].copy_from_slice(&max.to_bits().to_le_bytes());
    ram[h + 0x2ed8..h + 0x2ed8 + 4].copy_from_slice(&300u32.to_le_bytes());
    if let Some(b) = hp_copy(ram, h) {
        ram[b..b + 4].copy_from_slice(&max.to_bits().to_le_bytes());
    }
}

/// One field of max health N: HeroMaxHp and every hero's max = N; `heal_now` also fills health up to N. Returns true
/// when it healed some hero.
fn hold_max_hp(ram: &mut [u8], lv: &Lv, n: u32, heal_now: bool) -> bool {
    let n = n.clamp(10, 999);
    ram[HERO_MAX_HP..HERO_MAX_HP + 2].copy_from_slice(&(n as i16).to_le_bytes());
    let hs = heroes(ram, lv);
    for &h in &hs {
        ram[h + HP_MAX..h + HP_MAX + 4].copy_from_slice(&(n as f32).to_bits().to_le_bytes());
        // a lower max takes health down with it (999 -> 500 showed 993/500)
        if f32_at(ram, h + HP) > n as f32 {
            ram[h + HP..h + HP + 4].copy_from_slice(&(n as f32).to_bits().to_le_bytes());
            if let Some(b) = hp_copy(ram, h) {
                ram[b..b + 4].copy_from_slice(&(n as f32).to_bits().to_le_bytes());
            }
        }
        if heal_now {
            heal(ram, h);
        }
    }
    heal_now && !hs.is_empty()
}

/// Level-up table T of a level: i16 pairs (xp step, max health step), 4 bytes each; read every frame by the max
/// health function (level 2: 0x643dc8, called from 0x6440ec), which writes 0x171bd0 and hero+0x2f24 (the HUD reads
/// 0x171bd0, so holding those alone showed 999/10). Found by the signature 0,0,200,1,200,1,200,1 once in each of 47
/// ELFs (Doc 23.12); the front end has none.
fn hp_table(level: u8) -> Option<usize> {
    Some(match level {
        0 => 0x4c4958,
        1 | 21 => 0x3b6498,
        2 | 22 => 0x3af068,
        4 | 24 => 0x3ae4d8,
        5 | 25 => 0x3b0618,
        6 | 26 => 0x3ade98,
        7 | 27 => 0x3ae3d8,
        8 | 28 => 0x3ae1d8,
        10 | 30 => 0x3af658,
        11 | 31 => 0x3ad718,
        13 | 33 => 0x3af318,
        14 | 34 => 0x3afa98,
        15 | 35 => 0x3b3d78,
        41 | 42 | 44..=48 | 50 | 51 | 53 | 54 | 61 | 62 | 64..=68 | 70 | 71 | 73 | 74 => 0x390ec8,
        _ => return None,
    })
}

/// The game's max health from table t and xp, with T[0]'s health step taken as 0: max = 9; per entry i (up to 90,
/// 0x3de in challenge mode) xp sum and max grow (i < 40 from T, then +3000 + 40 (i - 40) / +5000 + 100 (i - 90) xp and
/// +1 health); the first sum above xp ends it, the end of the loop adds 1.
fn natural_max_hp(ram: &[u8], t: usize, xp: i32, challenge: bool) -> i32 {
    let (mut sum, mut max) = (0i32, 9i32);
    for i in 0..if challenge { 0x3de } else { 90 } {
        let k = i as i32;
        if i < 40 {
            sum = sum.wrapping_add(i32::from(i16_at(ram, t + 4 * i)));
            if i > 0 {
                max += i32::from(i16_at(ram, t + 4 * i + 2));
            }
        } else if i < 90 {
            sum = sum.wrapping_add(3000 + 40 * (k - 40));
            max += 1;
        } else {
            sum = sum.wrapping_add(5000 + 100 * (k - 90));
            max += 1;
        }
        if xp < sum {
            return max;
        }
    }
    max + 1
}

/// T[0]'s health step = N - natural, so the game itself computes N (None: 0, the game's own value). Err when T[1..=3]
/// is not (200, 1) each: nothing is written. Levels without a table (front end): nothing to do.
fn put_hp_table(ram: &mut [u8], lv: &Lv, n: Option<u32>) -> Result<(), String> {
    let Some(t) = hp_table(lv.level) else { return Ok(()) };
    write_hp_table(ram, t, n).map_err(|_| format!("level {} table 0x{t:x}: T[1..=3] is not (200, 1)", lv.level))
}

fn write_hp_table(ram: &mut [u8], t: usize, n: Option<u32>) -> Result<(), ()> {
    if !(1..=3).all(|i| i16_at(ram, t + 4 * i) == 200 && i16_at(ram, t + 4 * i + 2) == 1) {
        return Err(());
    }
    let v = n.map_or(0, |n| {
        let xp = u32_at(ram, HERO_XP) as i32;
        (n.clamp(10, 999) as i32 - natural_max_hp(ram, t, xp, ram[CHALLENGE_MODE] != 0)).clamp(-32768, 32767)
    });
    ram[t + 2..t + 4].copy_from_slice(&(v as i16).to_le_bytes());
    Ok(())
}

/// Max health off: HeroMaxHp and each hero's max back (a hero not remembered, e.g. after a level change, gets
/// HeroMaxHp), health and its copy cut to the max.
fn restore_max_hp(ram: &mut [u8], lv: &Lv, saved: &(i16, Vec<(usize, f32)>)) {
    let (g, hs) = saved;
    ram[HERO_MAX_HP..HERO_MAX_HP + 2].copy_from_slice(&g.to_le_bytes());
    for h in heroes(ram, lv) {
        let Some(max) = hs.iter().find(|s| s.0 == h).map(|s| s.1).or_else(|| (*g > 0).then(|| f32::from(*g))) else { continue };
        ram[h + HP_MAX..h + HP_MAX + 4].copy_from_slice(&max.to_bits().to_le_bytes());
        if f32_at(ram, h + HP) > max {
            ram[h + HP..h + HP + 4].copy_from_slice(&max.to_bits().to_le_bytes());
            if let Some(b) = hp_copy(ram, h).filter(|&b| f32_at(ram, b) > max) {
                ram[b..b + 4].copy_from_slice(&max.to_bits().to_le_bytes());
            }
        }
    }
}

/// GetGadgetMaxAmmo of slot g, or None for infinite ammo (desc+0x42 < 1).
fn max_ammo(ram: &[u8], lv: &Lv, obj: usize, g: usize) -> Option<i16> {
    let desc = lv.desc + g * 0xb0;
    if i16_at(ram, desc + 0x42) < 1 {
        return None;
    }
    let base = i16_at(ram, desc + if u32_at(ram, lv.alt) == 1 { 0x44 } else { 0x42 }) as i32;
    let mods = (0..10).filter(|k| ram[obj + 0xa44 + g * 0x44 + 4 * k] == 2).count() as i32;
    Some(mods.wrapping_mul(u32_at(ram, lv.mods + g * 4) as i32).wrapping_add(base) as i16)
}

/// Every gadget slot with finite ammo put to its max. Ownership is not checked (not found yet), so a gadget not bought
/// yet gets full ammo too. Returns the number of slots changed.
fn fill_ammo(ram: &mut [u8], lv: &Lv, h: usize) -> usize {
    let Some(obj) = ptr(ram, u32_at(ram, h + GADGETS), 0xa44 + 32 * 0x44) else { return 0 };
    let mut n = 0;
    for g in 0..32 {
        let Some(max) = max_ammo(ram, lv, obj, g) else { continue };
        let a = obj + g * 0x44 + 0xa32;
        if max > 0 && i16_at(ram, a) < max {
            ram[a..a + 2].copy_from_slice(&max.to_le_bytes());
            n += 1;
        }
    }
    n
}

fn gadget_box(ram: &[u8], h: usize) -> Option<usize> {
    ptr(ram, u32_at(ram, h + GADGETS), 0xa44 + 32 * 0x44)
}

/// The weapon xp of internal level n (0..9) of weapon g, as SetGadgetLevel (main.elf 0x5491f8) takes it: n = 0 -> 0,
/// else idx = u32[desc - 0x1308 + g * 40 + (n - 1) * 4], xp = u32[desc - 0xea8 + idx * 32 + 4] (the same offsets from
/// the row's gadget table on 47 of 47 levels, Doc 23.12). None: outside RAM.
fn weapon_xp(ram: &[u8], lv: &Lv, g: usize, n: i16) -> Option<u32> {
    if n <= 0 {
        return Some(0);
    }
    let t = lv.desc.checked_sub(0x1308)? + g * 40 + (n as usize - 1) * 4;
    let idx = u32_at(ram.get(..t + 4)?, t) as usize;
    let a = lv.desc.checked_sub(0xea8)?.checked_add(idx.checked_mul(32)?)? + 4;
    ram.get(a..a + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// Every weapon slot without the weapon (level < 0) to level 1, xp 0, full ammo. Returns the number given.
fn give_weapons(ram: &mut [u8], lv: &Lv, obj: usize) -> usize {
    let mut n = 0;
    for g in WEAPONS {
        let s = obj + SLOT + g * SLOT_SIZE;
        if i16_at(ram, s) >= 0 {
            continue;
        }
        ram[s..s + 2].copy_from_slice(&0i16.to_le_bytes());
        ram[s + 4..s + 8].copy_from_slice(&0u32.to_le_bytes());
        if let Some(max) = max_ammo(ram, lv, obj, g).filter(|&m| m > 0) {
            ram[s + 2..s + 4].copy_from_slice(&max.to_le_bytes());
        }
        n += 1;
    }
    n
}

/// Every owned weapon (levels 1..10; challenge mode above is not lowered) to level `to` (1..=10) with its xp and ammo
/// up to max. Returns the number changed.
fn set_weapon_level(ram: &mut [u8], lv: &Lv, obj: usize, to: u8) -> usize {
    let k = i16::from(to.clamp(1, 10)) - 1;
    let mut n = 0;
    for g in WEAPONS {
        let s = obj + SLOT + g * SLOT_SIZE;
        if !(0..=9).contains(&i16_at(ram, s)) {
            continue;
        }
        let Some(xp) = weapon_xp(ram, lv, g, k) else { continue };
        ram[s..s + 2].copy_from_slice(&k.to_le_bytes());
        ram[s + 4..s + 8].copy_from_slice(&xp.to_le_bytes());
        if let Some(max) = max_ammo(ram, lv, obj, g).filter(|&m| m > i16_at(ram, s + 2)) {
            ram[s + 2..s + 4].copy_from_slice(&max.to_le_bytes());
        }
        n += 1;
    }
    n
}

/// LevelUpXP(g, L) (main.elf 0x549610): the xp table entry of index min(L, 8) (as weapon_xp, level min(L, 8) + 1),
/// plus for L >= 9: C * (L - 8) + F * ((L - 8) * (L - 7) / 2), F = f32[desc - 0xfe8 + g * 16], C = u32 there + 8
/// (matched on 47 of 47 levels, Doc 23.12). The F term is taken in f32 as the game's float code would.
fn level_up_xp(ram: &[u8], lv: &Lv, g: usize, l: usize) -> Option<u32> {
    let base = weapon_xp(ram, lv, g, l.min(8) as i16 + 1)?;
    if l < 9 {
        return Some(base);
    }
    let t = lv.desc.checked_sub(0xfe8)? + g * 16;
    let row = ram.get(t..t + 12)?;
    let f = f32::from_le_bytes(row[0..4].try_into().unwrap());
    let c = u32::from_le_bytes(row[8..12].try_into().unwrap());
    let k = (l - 8) as u64;
    let tri = k * (k + 1) / 2;
    let extra = u64::from(c) * k + (f * tri as f32).max(0.0) as u64;
    Some((u64::from(base) + extra).min(u64::from(u32::MAX)) as u32)
}

/// Every owned weapon (any level, so also a challenge level the game set) to internal level n (10..=98). In challenge
/// mode xp = LevelUpXP(g, n - 1), otherwise xp 0 (the caller then holds it). Ammo up to max. Returns the number changed
/// and their bit mask (bit g).
fn set_weapon_level_high(ram: &mut [u8], lv: &Lv, obj: usize, n: i16, challenge: bool) -> (usize, u32) {
    let n = n.clamp(10, 98);
    let (mut cnt, mut mask) = (0, 0u32);
    for g in WEAPONS {
        let s = obj + SLOT + g * SLOT_SIZE;
        if i16_at(ram, s) < 0 {
            continue;
        }
        let xp = if challenge {
            let Some(xp) = level_up_xp(ram, lv, g, n as usize - 1) else { continue };
            xp
        } else {
            0
        };
        ram[s..s + 2].copy_from_slice(&n.to_le_bytes());
        ram[s + 4..s + 8].copy_from_slice(&xp.to_le_bytes());
        if let Some(max) = max_ammo(ram, lv, obj, g).filter(|&m| m > i16_at(ram, s + 2)) {
            ram[s + 2..s + 4].copy_from_slice(&max.to_le_bytes());
        }
        cnt += 1;
        mask |= 1 << g;
    }
    (cnt, mask)
}

/// One field of a held weapon level (outside challenge mode): level n, xp 0 in the chosen slots of each player.
fn hold_weapon_level(ram: &mut [u8], lv: &Lv, n: i16, masks: [u32; 2]) {
    for h in heroes(ram, lv) {
        let mask = masks[(h - lv.hero) / HERO_SIZE];
        let Some(obj) = gadget_box(ram, h) else { continue };
        for g in WEAPONS.into_iter().filter(|g| mask & (1 << g) != 0) {
            let s = obj + SLOT + g * SLOT_SIZE;
            if i16_at(ram, s) >= 0 && (i16_at(ram, s) != n || u32_at(ram, s + 4) != 0) {
                ram[s..s + 2].copy_from_slice(&n.to_le_bytes());
                ram[s + 4..s + 8].copy_from_slice(&0u32.to_le_bytes());
            }
        }
    }
}

/// Omega mods: u16 obj+0x2a |= 0xff (NumPoolMod 0x54b140); alpha mods: the 8 counters obj+0x21..=0x28 at least 20
/// (0x54b120). Nothing is put into the weapons' mod slots (the player does that in the game's menu).
fn max_mods(ram: &mut [u8], obj: usize) {
    let omega = u16::from_le_bytes([ram[obj + 0x2a], ram[obj + 0x2b]]) | 0xff;
    ram[obj + 0x2a..obj + 0x2c].copy_from_slice(&omega.to_le_bytes());
    for b in &mut ram[obj + 0x21..=obj + 0x28] {
        *b = (*b).max(20);
    }
}

/// The game speed from the menu (1.0 = 100 %); play.rs paces fields at hz * this.
pub fn speed() -> f64 {
    f64::from(SPEED_PCT.load(std::sync::atomic::Ordering::Relaxed)) / 100.0
}

fn lock() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// warp_poke.py without `unlock`: the planet and its first challenge made available, only when the
/// save has not opened the planet yet, so a real save's progress is not lowered.
fn unlock_planet(ram: &mut [u8], level: u8) {
    const COUNTS: [u8; 16] = [0, 0, 7, 0, 7, 11, 7, 6, 6, 0, 5, 4, 0, 7, 4, 4];
    let l = level as usize;
    if !(2..=20).contains(&l) {
        return;
    }
    let base = CHALLENGES + (l - 1) * 0x304;
    // bit 1 = available; planet 15 is 1 (exists, closed) from the first loaded level on
    if ram[base + 0x300] & 2 != 0 {
        return;
    }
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
        s.publish();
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
    s.top = s.top.min(s.sel).max((s.sel + 1).saturating_sub(VISIBLE));
    let sel = s.sel;
    // max health: a held arrow steps by 100 (only the menu's number, the hold writes it)
    let fast = |m: u16| rising & m == 0 && repeat && b & m != 0 && matches!(ITEMS[sel].kind, Kind::MaxHp);
    if fast(LEFT) || fast(RIGHT) {
        s.hp_n = if fast(LEFT) { s.hp_n.saturating_sub(100).max(10) } else { (s.hp_n + 100).min(999) };
        eprintln!("dbg-menu: hp max {} (fast step)", s.hp_n);
    } else {
        if press(LEFT) {
            s.pending.push((sel, Op::Dec));
        }
        if press(RIGHT) {
            s.pending.push((sel, Op::Inc));
        }
    }
    if rising & (CROSS | START) != 0 {
        s.pending.push((sel, Op::Apply));
    }
    if rising & CIRCLE != 0 {
        s.open = false;
        eprintln!("dbg-menu: closed");
    }
    s.publish();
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
    for &(at, i, v) in env_sets() {
        if at == s.field {
            eprintln!("dbg-menu: DL_DBG_SET {}={v} at field {} (level {}, row {:?})", ITEMS[i].key, s.field, ram[LEVEL_BYTE], level(ram).map(|l| l.level));
            s.pending.push((i, Op::Set(v)));
        }
    }
    if let Some((at, row)) = env_open().filter(|o| o.0 == s.field) {
        s.open = true;
        s.sel = row.min(ITEMS.len() - 1);
        s.top = s.top.min(s.sel).max((s.sel + 1).saturating_sub(VISIBLE));
        eprintln!("dbg-menu: DL_DBG_OPEN at field {at}");
    }
    let pending = std::mem::take(&mut s.pending);
    for (i, op) in pending {
        s.run(ram, i, op);
    }
    s.hold(ram);
    s.step_warp(ram);
    if s.field % 60 == 0 {
        if let Some(g) = s.guard.as_mut() {
            g.check();
        }
    }
    let lv = level(ram);
    for (i, it) in ITEMS.iter().enumerate() {
        match it.kind {
            Kind::Value { addr, .. } => s.vals[i] = u32_at(ram, addr),
            Kind::Difficulty => s.vals[i] = u32_at(ram, DIFFICULTY),
            Kind::Flag { addr, .. } => s.vals[i] = u32::from(ram[addr]),
            Kind::WeaponMode { g, .. } => {
                s.vals[i] = lv
                    .and_then(|lv| {
                        let obj = gadget_box(ram, *heroes(ram, lv).first()?)?;
                        let sl = obj + SLOT + g * SLOT_SIZE;
                        (i16_at(ram, sl) >= 0).then(|| u32::from(ram[sl + 0x10]))
                    })
                    .unwrap_or(u32::MAX)
            }
            _ => {}
        }
    }
    s.hp = lv.and_then(|lv| heroes(ram, lv).first().map(|&h| (f32_at(ram, h + HP), f32_at(ram, h + HP_MAX))));
    if trace_on() && s.field % 60 == 0 {
        let slots = lv.and_then(|lv| {
            let h = *heroes(ram, lv).first()?;
            let obj = ptr(ram, u32_at(ram, h + GADGETS), 0xa44 + 32 * 0x44)?;
            Some((0..32).filter_map(|g| Some((g, i16_at(ram, obj + g * 0x44 + 0xa32), max_ammo(ram, lv, obj, g)?))).filter(|t| t.1 > 0).take(6).collect::<Vec<_>>())
        });
        eprintln!("dbg-trace: field {} level {} row {:?} hp {:?} timer {:?} ammo {:?}", s.field, ram[LEVEL_BYTE], lv.map(|l| l.level), s.hp, lv.and_then(|lv| heroes(ram, lv).first().map(|&h| i16_at(ram, h + HIT_TIMER))), slots);
    }
    if s.open {
        let ru = ram[LANG_BYTE] == 6;
        if s.font.as_ref().is_none_or(|f| f.0 != ru) && s.field % 30 == 0 {
            s.font = osd::game_font(ram, ru).map(|f| (ru, Arc::new(f)));
            eprintln!("dbg-menu: game font {} ({})", if s.font.is_some() { "read" } else { "not readable" }, if ru { "ru" } else { "en" });
        }
        if s.font.is_some() || !ru {
            s.ru = ru;
        }
        s.publish();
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

/// The menu while it is open: the marker line that makes osd.rs draw the game-look picture, then the plain text it
/// falls back to when the game's font could not be read.
pub fn overlay() -> Option<Vec<(String, [f32; 3])>> {
    let g = lock();
    let s = g.as_ref()?;
    s.open.then(|| s.lines())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LV: Lv = Lv { level: 99, hero: 0x50_0000, next: 0, exit: 0, desc: 0x40_0000, alt: 0x30_0000, mods: 0x31_0000, dec_hp: 0 };
    const OBJ: usize = 0x60_0000;

    fn ram() -> Vec<u8> {
        let mut r = vec![0u8; 0x200_0000];
        // every gadget: base max ammo 40 (alt word 0, no mod bonus)
        for g in 0..32 {
            let d = LV.desc + g * 0xb0 + 0x42;
            r[d..d + 2].copy_from_slice(&40i16.to_le_bytes());
            let s = OBJ + SLOT + g * SLOT_SIZE;
            r[s..s + 2].copy_from_slice(&(-1i16).to_le_bytes());
        }
        r
    }

    fn slot(r: &[u8], g: usize) -> (i16, i16, u32) {
        let s = OBJ + SLOT + g * SLOT_SIZE;
        (i16_at(r, s), i16_at(r, s + 2), u32_at(r, s + 4))
    }

    fn put(r: &mut [u8], g: usize, level: i16, ammo: i16, xp: u32) {
        let s = OBJ + SLOT + g * SLOT_SIZE;
        r[s..s + 2].copy_from_slice(&level.to_le_bytes());
        r[s + 2..s + 4].copy_from_slice(&ammo.to_le_bytes());
        r[s + 4..s + 8].copy_from_slice(&xp.to_le_bytes());
    }

    /// idx table at desc - 0x1308 + g * 40 + (n - 1) * 4, xp at desc - 0xea8 + idx * 32 + 4.
    fn put_xp(r: &mut [u8], g: usize, n: usize, idx: u32, xp: u32) {
        let t = LV.desc - 0x1308 + g * 40 + (n - 1) * 4;
        r[t..t + 4].copy_from_slice(&idx.to_le_bytes());
        let a = LV.desc - 0xea8 + idx as usize * 32 + 4;
        r[a..a + 4].copy_from_slice(&xp.to_le_bytes());
    }

    #[test]
    fn weapon_xp_formula() {
        let mut r = ram();
        put_xp(&mut r, 5, 3, 7, 12_345);
        put_xp(&mut r, 15, 9, 40, 999_999);
        assert_eq!(weapon_xp(&r, &LV, 5, 0), Some(0));
        assert_eq!(weapon_xp(&r, &LV, 5, 3), Some(12_345));
        assert_eq!(weapon_xp(&r, &LV, 15, 9), Some(999_999));
    }

    #[test]
    fn all_weapons_keeps_owned_ones() {
        let mut r = ram();
        put(&mut r, 3, 4, 10, 999);
        put(&mut r, 8, 12, 5, 77); // challenge mode
        assert_eq!(give_weapons(&mut r, &LV, OBJ), 8);
        assert_eq!(slot(&r, 3), (4, 10, 999));
        assert_eq!(slot(&r, 8), (12, 5, 77));
        for g in [2, 4, 5, 6, 7, 9, 10, 15] {
            assert_eq!(slot(&r, g), (0, 40, 0), "slot {g}");
        }
        // not weapons: untouched
        for g in [0, 1, 11, 12, 13, 14, 16, 31] {
            assert_eq!(slot(&r, g).0, -1, "slot {g}");
        }
        assert_eq!(give_weapons(&mut r, &LV, OBJ), 0);
    }

    #[test]
    fn weapon_level_only_owned_and_not_lowered_from_challenge() {
        let mut r = ram();
        put(&mut r, 3, 4, 10, 999);
        put(&mut r, 8, 12, 5, 77);
        put_xp(&mut r, 3, 9, 11, 50_000);
        assert_eq!(set_weapon_level(&mut r, &LV, OBJ, 10), 1);
        assert_eq!(slot(&r, 3), (9, 40, 50_000));
        assert_eq!(slot(&r, 8), (12, 5, 77));
        assert_eq!(slot(&r, 2).0, -1);
        assert_eq!(set_weapon_level(&mut r, &LV, OBJ, 1), 1);
        assert_eq!(slot(&r, 3), (0, 40, 0));
    }

    #[test]
    fn mods_never_lowered() {
        let mut r = ram();
        r[OBJ + 0x2a] = 0x12;
        r[OBJ + 0x2b] = 0x01;
        r[OBJ + 0x21] = 30;
        max_mods(&mut r, OBJ);
        assert_eq!(u16::from_le_bytes([r[OBJ + 0x2a], r[OBJ + 0x2b]]), 0x1ff);
        assert_eq!(r[OBJ + 0x21], 30);
        assert!(r[OBJ + 0x22..=OBJ + 0x28].iter().all(|&b| b == 20));
        assert_eq!(r[OBJ + 0x29], 0);
    }

    #[test]
    fn level_up_xp_above_10() {
        let mut r = ram();
        // index 8 (level 9 in weapon_xp terms) of weapon 5: xp 100_000; F = 1.5, C = 2000
        put_xp(&mut r, 5, 9, 33, 100_000);
        put_xp(&mut r, 5, 4, 12, 4_000);
        let t = LV.desc - 0xfe8 + 5 * 16;
        r[t..t + 4].copy_from_slice(&1.5f32.to_bits().to_le_bytes());
        r[t + 8..t + 12].copy_from_slice(&2000u32.to_le_bytes());
        assert_eq!(level_up_xp(&r, &LV, 5, 3), Some(4_000));
        assert_eq!(level_up_xp(&r, &LV, 5, 8), Some(100_000));
        assert_eq!(level_up_xp(&r, &LV, 5, 9), Some(100_000 + 2000 + 1));
        // L = 12: k = 4, C * 4 + F * (4 * 5 / 2) = 8000 + 15
        assert_eq!(level_up_xp(&r, &LV, 5, 12), Some(100_000 + 8000 + 15));
        // L = 97 (level 99): k = 89, tri = 4005
        assert_eq!(level_up_xp(&r, &LV, 5, 97), Some(100_000 + 2000 * 89 + 6007));
    }

    #[test]
    fn weapon_level_high_challenge_and_hold() {
        let mut r = ram();
        put(&mut r, 3, 4, 10, 999);
        put(&mut r, 8, 12, 5, 77);
        put_xp(&mut r, 3, 9, 1, 500);
        put_xp(&mut r, 8, 9, 2, 600);
        // challenge: xp from LevelUpXP (F = C = 0 here, so the index 8 entry)
        assert_eq!(set_weapon_level_high(&mut r, &LV, OBJ, 42, true), (2, 1 << 3 | 1 << 8));
        assert_eq!(slot(&r, 3), (42, 40, 500));
        assert_eq!(slot(&r, 8), (42, 40, 600));
        assert_eq!(slot(&r, 2).0, -1);
        // no challenge: xp 0, then held
        assert_eq!(set_weapon_level_high(&mut r, &LV, OBJ, 98, false), (2, 1 << 3 | 1 << 8));
        assert_eq!(slot(&r, 3), (98, 40, 0));
        put(&mut r, 3, 9, 40, 1234); // the game cut it back
        let h = LV.hero;
        r[h + HERO_ON] = 1;
        r[h + HP_MAX..h + HP_MAX + 4].copy_from_slice(&100f32.to_bits().to_le_bytes());
        r[h + GADGETS..h + GADGETS + 4].copy_from_slice(&(OBJ as u32).to_le_bytes());
        hold_weapon_level(&mut r, &LV, 98, [1 << 3, 0]);
        assert_eq!(slot(&r, 3), (98, 40, 0));
        assert_eq!(slot(&r, 8), (98, 40, 0));
    }

    #[test]
    fn max_hp_hold_and_restore() {
        let mut r = ram();
        let h = LV.hero;
        r[h + HERO_ON] = 1;
        let put_f = |r: &mut [u8], a: usize, v: f32| r[a..a + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        put_f(&mut r, h + HP_MAX, 150.0);
        put_f(&mut r, h + HP, 80.0);
        r[HERO_MAX_HP..HERO_MAX_HP + 2].copy_from_slice(&150i16.to_le_bytes());
        let saved = (150i16, vec![(h, 150.0f32)]);
        assert!(hold_max_hp(&mut r, &LV, 999, true));
        assert_eq!((f32_at(&r, h + HP_MAX), f32_at(&r, h + HP), i16_at(&r, HERO_MAX_HP)), (999.0, 999.0, 999));
        // the game recomputes the max: held again, no heal
        put_f(&mut r, h + HP_MAX, 160.0);
        put_f(&mut r, h + HP, 500.0);
        assert!(!hold_max_hp(&mut r, &LV, 999, false));
        assert_eq!((f32_at(&r, h + HP_MAX), f32_at(&r, h + HP)), (999.0, 500.0));
        restore_max_hp(&mut r, &LV, &saved);
        assert_eq!((f32_at(&r, h + HP_MAX), f32_at(&r, h + HP), i16_at(&r, HERO_MAX_HP)), (150.0, 150.0, 150));
    }

    #[test]
    fn max_hp_table() {
        let mut r = ram();
        let t = 0x70_0000;
        for i in 1..40 {
            r[t + 4 * i..t + 4 * i + 2].copy_from_slice(&200i16.to_le_bytes());
            r[t + 4 * i + 2..t + 4 * i + 4].copy_from_slice(&1i16.to_le_bytes());
        }
        let xp = |r: &mut [u8], v: i32| r[HERO_XP..HERO_XP + 4].copy_from_slice(&v.to_le_bytes());
        // what the game computes: natural + T[0]'s health step
        let game = |r: &[u8]| natural_max_hp(r, t, u32_at(r, HERO_XP) as i32, false) + i32::from(i16_at(r, t + 2));
        assert_eq!(natural_max_hp(&r, t, 0, false), 10);
        assert_eq!(natural_max_hp(&r, t, 200, false), 11);
        for x in [0, 200, 5000, 1_000_000] {
            xp(&mut r, x);
            for n in [10, 500, 999] {
                assert_eq!(write_hp_table(&mut r, t, Some(n)), Ok(()));
                assert_eq!(game(&r), n as i32, "xp {x} n {n}");
            }
            assert_eq!(write_hp_table(&mut r, t, None), Ok(()));
            assert_eq!(i16_at(&r, t + 2), 0);
        }
        // not the table: untouched
        r[t + 8..t + 10].copy_from_slice(&150i16.to_le_bytes());
        r[t + 2..t + 4].copy_from_slice(&7i16.to_le_bytes());
        assert_eq!(write_hp_table(&mut r, t, Some(999)), Err(()));
        assert_eq!(i16_at(&r, t + 2), 7);
    }

    #[test]
    fn cheat_addresses() {
        let flags: Vec<(&str, usize, u8)> = ITEMS
            .iter()
            .filter_map(|it| match it.kind {
                Kind::Flag { addr, states } => Some((it.ru, addr, states)),
                _ => None,
            })
            .collect();
        let want = [
            ("Головы роботов-ликвидаторов", 0x21deb8, 4),
            ("Зеркальный мир", 0x21deb9, 2),
            ("Суперключ трансформации и заморозки", 0x21debd, 2),
            ("Мод трансформации на технике", 0x21debe, 2),
            ("Суперсвечение", 0x21debf, 2),
            ("Гангстерские пушки", 0x21dec2, 2),
            ("Убей Кварка!", 0x21dec3, 2),
            ("Режим ниндзя", 0x21dec4, 2),
            ("Снять шлем", 0x21dec5, 2),
        ];
        assert_eq!(flags, want);
        // HUD colour (0x21deba, 0x21debb), weather (0x21dec1) and colour blind (0x21dec0, F7-MENU-5) stay out
        assert!(flags.iter().all(|f| ![0x21deba, 0x21debb, 0x21dec0, 0x21dec1].contains(&f.1)));
        assert!(ITEMS.iter().all(|it| it.ru != "Большие головы" && it.ru != "Чёрно-белое"));
    }

    #[test]
    fn every_item_key_is_unique() {
        for (i, a) in ITEMS.iter().enumerate() {
            assert!(ITEMS[i + 1..].iter().all(|b| b.key != a.key), "{}", a.key);
        }
    }
}
