//! SKINS-MENU: the port's skins for the game's own Extra - Skins list (docs/TASK_SKINS_MENU.md; the hooks are oracle
//! skin_menu.rs). Local files only, never published: the Rift Apart Marauder (ra_skin.rs) and armour classes built for slot
//! 0 of the disc, `<Name>/core.bin` + `tex128.bin` (or `tex.bin`) in `assets_local/skins` or `BETA/compare/out/armor`,
//! looked for next to the exe and up its folders (and the working folder). A skin whose files are missing is not listed.

use std::path::{Path, PathBuf};

/// PAL disc: the armour class table, {model sector, sectors, texture sector, sectors} per slot, sectors from ARMOR_BASE
/// (BETA/compare/iso_skin.py).
const ARMOR_TABLE: u64 = 0x1f51b0;
const ARMOR_BASE: u64 = 0x9d9e9;

/// settings.ini key, folder, [English, Russian] name, kind (0 campaign, 1 multiplayer). "ra" is ra_skin.rs's.
const LIST: &[(&str, &str, [&str; 2], u8)] = &[
    ("dallas", "Dallas", ["Dallas", "Даллас"], 0),
    ("juanita", "Juanita", ["Juanita", "Хуанита"], 0),
    ("vox", "Vox", ["Gleeman Vox", "Глиман Вокс"], 0),
    ("al", "Al", ["Al", "Эл"], 0),
    ("reactor", "Reactor", ["Reactor", "Реактор"], 0),
    ("eviscerator", "Eviscerator", ["The Eviscerator", "Потрошитель"], 0),
    ("battlebot", "BattleBot", ["Battle Bot", "Боевой робот"], 1),
    ("dreadbot", "DreadBot", ["DreadBot", "Дредбот"], 1),
    ("shellshock", "Shellshock", ["Shellshock", "Бронепсих"], 1),
    ("ace", "Ace", ["Ace Hardlight", "Эйс Хардлайт"], 1),
    ("reaper", "Reaper", ["The Reaper", "Жнец"], 1),
    ("thriller", "Thriller", ["Thriller", "Ходячий мертвец"], 1),
    ("sunshine", "MrSunshine", ["Mr. Sunshine", "Мистер Солнышко"], 1),
    ("eugene", "Eugene", ["Eugene", "Юджин"], 1),
    ("renegade", "Renegade", ["Renegade", "Ренегат"], 1),
];
const DESC: [[&str; 2]; 3] = [
    ["From the campaign", "Из кампании"],
    ["From multiplayer", "Из мультиплеера"],
    ["Ratchet & Clank: Rift Apart", "Ratchet & Clank: Rift Apart"],
];

fn bases() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    for start in [std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)), std::env::current_dir().ok()].into_iter().flatten() {
        v.extend(start.ancestors().take(5).map(Path::to_path_buf));
    }
    v
}

fn find_dir(name: &str) -> Option<PathBuf> {
    bases()
        .iter()
        .flat_map(|b| [b.join("assets_local/skins"), b.join("port/assets_local/skins"), b.join("BETA/compare/out/armor")])
        .map(|r| r.join(name))
        .find(|d| d.join("core.bin").is_file())
}

/// Slot 0 of the disc: (model offset, model bytes, texture offset, texture bytes), checked by the class header.
fn slot0() -> Result<(u64, usize, u64, usize), String> {
    use std::io::{Read, Seek, SeekFrom};
    let iso = std::env::var("ORACLE_ISO").map_err(|_| "no ORACLE_ISO".to_string())?;
    let mut f = std::fs::File::open(&iso).map_err(|e| format!("{iso}: {e}"))?;
    let mut t = [0u8; 16];
    f.seek(SeekFrom::Start(ARMOR_TABLE)).and_then(|_| f.read_exact(&mut t)).map_err(|e| format!("armour table: {e}"))?;
    let w = |k: usize| i32::from_le_bytes(t[4 * k..4 * k + 4].try_into().unwrap());
    let (m, ms, tx, ts) = (w(0), w(1), w(2), w(3));
    if m <= 0 || ms <= 0 || tx <= 0 || ts <= 0 {
        return Err(format!("armour table slot 0 ({m}, {ms}, {tx}, {ts}) (not the PAL disc?)"));
    }
    let at = (ARMOR_BASE + m as u64) * 2048;
    let mut h = [0u8; 12];
    f.seek(SeekFrom::Start(at)).and_then(|_| f.read_exact(&mut h)).map_err(|e| format!("armour slot 0: {e}"))?;
    if !is_class(&h) {
        return Err("armour slot 0 is not an armour class (not the PAL disc?)".into());
    }
    Ok((at, ms as usize * 2048, (ARMOR_BASE + tx as u64) * 2048, ts as usize * 2048))
}

fn is_class(b: &[u8]) -> bool {
    b.len() >= 12 && b[..4] == [0xb0, 0x0a, 0, 0] && b[8] == 0x6b
}

/// `bytes` padded with zeros to `len` (as iso_skin.py writes a slot), None when they do not fit.
fn padded(mut bytes: Vec<u8>, len: usize) -> Option<Vec<u8>> {
    (bytes.len() <= len).then(|| {
        bytes.resize(len, 0);
        bytes
    })
}

/// At start, before the disc is read and before `cold::install`: finds the skins and registers them with the oracle.
/// `chosen`: player 1's skin from settings.ini (`skin=`), or DL_SKIN without settings.
pub fn start(chosen: &str) {
    let (model_at, model_len, tex_at, tex_len) = match slot0() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skins: {e}: no skins");
            return;
        }
    };
    let mut out: Vec<ee_oracle::skin_menu::Skin> = Vec::new();
    let s = |k: &str, n: [&str; 2], d: [&str; 2], model, tex| ee_oracle::skin_menu::Skin {
        key: k.into(),
        name: n.map(String::from),
        desc: d.map(String::from),
        model,
        tex,
    };
    if let Some(empty) = crate::ra_skin::empty_class() {
        match std::fs::read(&empty).ok().filter(|b| is_class(b)).and_then(|b| padded(b, model_len)) {
            Some(m) => {
                crate::ra_skin::set_index(out.len());
                out.push(s("ra", ["Marauder (Rift Apart)", "Мародёр (Rift Apart)"], DESC[2], m, None));
            }
            None => eprintln!("ra skin: {}: not an armour class or too big: off", empty.display()),
        }
    }
    for &(key, dir, name, kind) in LIST {
        let Some(d) = find_dir(dir) else { continue };
        let core = std::fs::read(d.join("core.bin")).ok();
        let tex = std::fs::read(d.join("tex128.bin")).or_else(|_| std::fs::read(d.join("tex.bin"))).ok();
        match (core.and_then(|b| padded(b, model_len)), tex.and_then(|b| padded(b, tex_len))) {
            (Some(m), Some(t)) => out.push(s(key, name, DESC[kind as usize], m, Some(t))),
            _ => eprintln!("skins: {}: bigger than slot 0 ({model_len} / {tex_len} bytes) or unreadable: skipped", d.display()),
        }
    }
    let sel = out.iter().position(|x| !chosen.is_empty() && x.key == chosen);
    eprintln!(
        "skins: {} in the menu ({}), player 1 wears {}",
        out.len(),
        out.iter().map(|x| x.key.as_str()).collect::<Vec<_>>().join(" "),
        sel.map_or("the game's skin", |i| out[i].key.as_str())
    );
    ee_oracle::skin_menu::register(model_at, tex_at, out, sel);
}
