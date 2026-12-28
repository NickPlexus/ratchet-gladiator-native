//! SKINS-MENU: the port's skins for the game's own Extra - Skins list (docs/TASK_SKINS_MENU.md; the hooks are oracle
//! skin_menu.rs). Local files only, never published: armour classes built for slot 0 of the disc, `<Name>/core.bin` +
//! `tex128.bin` (or `tex.bin`) in `assets_local/skins` or `BETA/compare/out/armor`, looked for next to the exe and up its
//! folders (and the working folder). A skin whose files are missing or do not fit slot 0 is not listed.
//! The Rift Apart Marauder (`skins/ra`, RA-LOAD-1): `core.bin` + `tex.bin` is its game class (one VIF packet of collapsed
//! geometry; ra_skin.rs draws the detailed model over it), `preview_{helmet,cap}.bin` + `tex_{helmet,cap}.bin` the full
//! classes the skin screen shows under the cursor when dl-play cannot draw its preview (ra_skin.rs); it also needs
//! ra_skin.rs's assets.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

/// PAL disc: the armour class table, {model sector, sectors, texture sector, sectors} per slot, sectors from ARMOR_BASE
/// (BETA/compare/iso_skin.py).
const ARMOR_TABLE: u64 = 0x1f51b0;
const ARMOR_BASE: u64 = 0x9d9e9;

/// settings.ini key, folder, white glow (moby + 0x60 held at 0x80808080: lamps keep their own colour; native armour of
/// the series, the Marauders, Ninja, the Japanese skins, Renegade and Gladiator keep the game's glow). Order = skin_texts.tsv
/// (the menu's); "ra" is ra_skin.rs's and goes first.
const LIST: &[(&str, &str, bool)] = &[
    ("marauderred", "MarauderRed", false),
    ("marauderblue", "MarauderBlue", false),
    ("gladiator", "AvengerBeta", false),
    ("ninja", "Ninja", false),
    ("dallas", "Dallas", true),
    ("juanita", "Juanita", true),
    ("vox", "Vox", true),
    ("al", "Al", true),
    ("reactor", "Reactor", true),
    ("eviscerator", "Eviscerator", true),
    ("battlebot", "BattleBot", true),
    ("dreadbot", "DreadBot", true),
    ("shellshock", "Shellshock", true),
    ("ace", "Ace", true),
    ("reaper", "Reaper", true),
    ("thriller", "Thriller", true),
    ("sunshine", "MrSunshine", true),
    ("eugene", "Eugene", true),
    ("renegade", "Renegade", false),
    ("jpdino", "JpDino", false),
    ("jphologram", "JpHologram", false),
    ("jpsanta", "JpSanta", false),
    ("jpmonkey", "JpMonkey", false),
    ("jprobot", "JpRobot", false),
];

/// Names and descriptions (docs/skin_texts.tsv from port/tools/mpskin/skin_texts.py; edit there and copy here):
/// key, lang, name, description.
const TEXTS: &str = include_str!("skin_texts.tsv");
/// skin_menu.rs's language order.
const LANGS: [&str; 6] = ["en", "fr", "de", "es", "it", "ru"];

/// (names, descriptions) of `key` in LANGS order; None when a language is missing.
fn texts(key: &str) -> Option<([String; 6], [String; 6])> {
    let mut name: [Option<String>; 6] = Default::default();
    let mut desc: [Option<String>; 6] = Default::default();
    for l in TEXTS.lines().skip(1) {
        let f: Vec<&str> = l.trim_end_matches('\r').split('\t').collect();
        if f.len() == 4 && f[0] == key {
            if let Some(i) = LANGS.iter().position(|x| *x == f[1]) {
                name[i] = Some(f[2].to_string());
                desc[i] = Some(f[3].to_string());
            }
        }
    }
    let all = |a: [Option<String>; 6]| -> Option<[String; 6]> {
        let v: Vec<String> = a.into_iter().collect::<Option<Vec<_>>>()?;
        v.try_into().ok()
    };
    Some((all(name)?, all(desc)?))
}

fn bases() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    for start in [std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)), std::env::current_dir().ok()].into_iter().flatten() {
        v.extend(start.ancestors().take(5).map(Path::to_path_buf));
    }
    v
}

struct Package {
    entries: HashMap<String, PathBuf>,
}

enum PackageState {
    None,
    Unavailable,
    Ready(Package),
}

static PACKAGE: OnceLock<PackageState> = OnceLock::new();

fn tsv_fields(line: &str) -> Option<Vec<String>> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            '\t' if !quoted => {
                fields.push(field.trim().to_string());
                field.clear();
            }
            _ => field.push(c),
        }
    }
    if quoted { return None; }
    fields.push(field.trim().to_string());
    Some(fields)
}

fn relative_folder(s: &str) -> Option<PathBuf> {
    let p = Path::new(s.trim());
    if p.as_os_str().is_empty() || p.is_absolute() { return None; }
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::Normal(v) => out.push(v),
            _ => return None,
        }
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

fn package_state() -> &'static PackageState {
    PACKAGE.get_or_init(|| {
        let explicit = std::env::var_os("DL_SKINS_DIR")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from);
        let candidate = explicit.or_else(|| {
            std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("Скины")))
                .filter(|p| p.is_dir())
        });
        let Some(root) = candidate else { return PackageState::None };
        let catalog = root.join("catalog.tsv");
        let text = match std::fs::read_to_string(&catalog) {
            Ok(text) => text,
            Err(e) => {
                eprintln!("skins: package {} unavailable: {e}", root.display());
                return PackageState::Unavailable;
            }
        };
        let mut lines = text.lines();
        let Some(header) = lines.next().and_then(tsv_fields) else {
            eprintln!("skins: package {} unavailable: invalid catalog header", root.display());
            return PackageState::Unavailable;
        };
        let key_col = header.iter().position(|v| v.trim_start_matches('\u{feff}').eq_ignore_ascii_case("key"));
        let folder_col = header.iter().position(|v| v.eq_ignore_ascii_case("folder"));
        let (Some(key_col), Some(folder_col)) = (key_col, folder_col) else {
            eprintln!("skins: package {} unavailable: catalog needs key and folder", root.display());
            return PackageState::Unavailable;
        };
        let mut entries = HashMap::new();
        for (n, line) in lines.enumerate() {
            let Some(fields) = tsv_fields(line.trim_end_matches('\r')) else {
                eprintln!("skins: package catalog line {} is malformed: skipped", n + 2);
                continue;
            };
            let key = fields.get(key_col).map(|v| v.trim_start_matches('\u{feff}').trim()).unwrap_or("");
            let folder = fields.get(folder_col).map(String::as_str).unwrap_or("");
            if key.is_empty() || entries.contains_key(key) { continue; }
            let Some(folder) = relative_folder(folder) else {
                eprintln!("skins: package catalog line {} has unsafe folder: skipped", n + 2);
                continue;
            };
            entries.insert(key.to_string(), root.join(folder));
        }
        if entries.is_empty() {
            eprintln!("skins: package {} unavailable: no valid catalog entries", root.display());
            return PackageState::Unavailable;
        }
        eprintln!("skins: package {}", root.display());
        PackageState::Ready(Package { entries })
    })
}

pub(crate) fn package_mode() -> bool {
    !matches!(package_state(), PackageState::None)
}

fn package_entry(key: &str) -> Option<PathBuf> {
    match package_state() {
        PackageState::Ready(p) => p.entries.get(key).cloned(),
        _ => None,
    }
}

pub(crate) fn package_entry_for_ra() -> Option<PathBuf> {
    package_entry("ra")
}

fn find_dir(key: &str, name: &str) -> Option<PathBuf> {
    if package_mode() {
        return package_entry(key).map(|d| d.join("port")).filter(|d| d.is_dir());
    }
    bases()
        .iter()
        // armor_glow (skin_glow.py: the lamps lit) before armor; core.bin and the textures both come from the folder found
        .flat_map(|b| [b.join("assets_local/skins"), b.join("port/assets_local/skins"), b.join("BETA/compare/out/armor_glow"), b.join("BETA/compare/out/armor")])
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
    if h[..4] != [0xb0, 0x0a, 0, 0] || !is_class(&h) {
        return Err("armour slot 0 is not an armour class (not the PAL disc?)".into());
    }
    Ok((at, ms as usize * 2048, (ARMOR_BASE + tx as u64) * 2048, ts as usize * 2048))
}

fn is_class(b: &[u8]) -> bool {
    b.len() >= 12 && b[8] == 0x6b
}

/// `bytes` padded with zeros to `len` (as iso_skin.py writes a slot), None when they do not fit.
fn padded(mut bytes: Vec<u8>, len: usize) -> Option<Vec<u8>> {
    (bytes.len() <= len).then(|| {
        bytes.resize(len, 0);
        bytes
    })
}

/// The Marauder's classes from `skins/ra`: (game class, its textures, [helmet, cap] previews), each padded to slot 0.
fn ra_files(model_len: usize, tex_len: usize) -> Result<(Vec<u8>, Vec<u8>, [(Vec<u8>, Vec<u8>); 2]), String> {
    let d = find_dir("ra", "ra").ok_or("no skins/ra/core.bin")?;
    let rd = |name: &str, len: usize, class: bool| -> Result<Vec<u8>, String> {
        let b = std::fs::read(d.join(name)).map_err(|e| format!("{}: {e}", d.join(name).display()))?;
        if class && !is_class(&b) {
            return Err(format!("{}: not an armour class", d.join(name).display()));
        }
        padded(b, len).ok_or_else(|| format!("{}: bigger than slot 0 ({len} bytes)", d.join(name).display()))
    };
    Ok((
        rd("core.bin", model_len, true)?,
        rd("tex.bin", tex_len, false)?,
        [
            (rd("preview_helmet.bin", model_len, true)?, rd("tex_helmet.bin", tex_len, false)?),
            (rd("preview_cap.bin", model_len, true)?, rd("tex_cap.bin", tex_len, false)?),
        ],
    ))
}

/// At start, before the disc is read and before `cold::install`: finds the skins and registers them with the oracle.
/// `chosen`: player 1's skin from settings.ini (`skin=`), or DL_SKIN without settings.
pub fn start(chosen: &str) {
    let _ = package_mode();
    let (model_at, model_len, tex_at, tex_len) = match slot0() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skins: {e}: no skins");
            return;
        }
    };
    let mut out: Vec<ee_oracle::skin_menu::Skin> = Vec::new();
    let s = |k: &str, white_glow: bool, model, tex| -> Option<ee_oracle::skin_menu::Skin> {
        let Some((name, desc)) = texts(k) else {
            eprintln!("skins: {k}: no names in skin_texts.tsv: skipped");
            return None;
        };
        Some(ee_oracle::skin_menu::Skin { key: k.into(), name, desc, model, tex, preview: None, white_glow })
    };
    match ra_files(model_len, tex_len) {
        Ok((m, t, preview)) if crate::ra_skin::has_assets() => {
            if let Some(skin) = s("ra", false, m, Some(t)) {
                crate::ra_skin::set_index(out.len());
                out.push(ee_oracle::skin_menu::Skin { preview: Some(preview), ..skin });
            }
        }
        Ok(_) => {}
        Err(e) => eprintln!("ra skin: {e}: off"),
    }
    for &(key, dir, white) in LIST {
        let Some(d) = find_dir(key, dir) else { continue };
        let core = std::fs::read(d.join("core.bin")).ok();
        let tex = std::fs::read(d.join("tex128.bin")).or_else(|_| std::fs::read(d.join("tex.bin"))).ok();
        match (core.and_then(|b| padded(b, model_len)), tex.and_then(|b| padded(b, tex_len))) {
            (Some(m), Some(t)) => out.extend(s(key, white, m, Some(t))),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The menu order is the TSV's, every key has all six languages, and the saved keys stay.
    #[test]
    fn list_follows_the_texts() {
        let mut keys: Vec<&str> = Vec::new();
        for l in TEXTS.lines().skip(1) {
            let k = l.split('\t').next().unwrap();
            if keys.last() != Some(&k) {
                keys.push(k);
            }
        }
        assert_eq!(keys[0], "ra");
        assert_eq!(keys[1..].to_vec(), LIST.iter().map(|x| x.0).collect::<Vec<_>>());
        for k in &keys {
            let (n, d) = texts(k).unwrap_or_else(|| panic!("{k}"));
            assert!(n.iter().chain(d.iter()).all(|t| !t.is_empty()), "{k}");
        }
    }
}
