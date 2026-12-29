//! %APPDATA%\Gladiator\settings.ini <-> settings <-> environment variables (SETTINGS-1). Pure logic plus a small atomic
//! writer; no window code. Only active with DL_USER_SETTINGS=1 (Play.bat / Latest.bat) so replays and test runs are not
//! affected. Priority: an environment variable that is already set > the file > the default; "auto" sets no variable.

use crate::input_map::{self, Key, KeyMap, PadMap};
use std::time::{Duration, Instant};

pub const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// DL_BORDERLESS: true = borderless fullscreen, false = window.
    pub borderless: bool,
    /// DL_MONITOR (1 = first); None = auto.
    pub monitor: Option<u32>,
    /// DL_MSAA sample count; None = auto (gpu_check picks the mode; an explicit DL_MSAA turns that off).
    pub msaa: Option<u32>,
    /// DL_ANISO 1..16; None = auto.
    pub aniso: Option<u32>,
    /// DL_RENDER_SCALE 1..3; None = auto.
    pub scale: Option<u32>,
    /// DL_DISPLAY_GAIN in percent, 50..200 step 5.
    pub brightness: u32,
    /// DL_OSD (true = "1"; the counters start hidden otherwise).
    pub fps_counter: bool,
    /// DL_DBG_MENU.
    pub debug_menu: bool,
    /// DL_MOUSE in percent, 10..500.
    pub mouse_sens: u32,
    pub mouse_invert_y: bool,
    /// SKINS-MENU: player 1's skin from the game's Skins list (skins.rs key; empty = the game's own). Written by the menu.
    pub skin: String,
    pub keys: KeyMap,
    pub pad: PadMap,
    /// Keys this version does not know, kept as they were when the file is written again.
    pub unknown: Vec<(String, String)>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            borderless: true,
            monitor: None,
            msaa: None,
            aniso: None,
            scale: None,
            brightness: 120,
            fps_counter: false,
            debug_menu: true,
            mouse_sens: 100,
            mouse_invert_y: false,
            skin: String::new(),
            keys: KeyMap::default(),
            pad: PadMap::default(),
            unknown: Vec::new(),
        }
    }
}

pub const MSAA_CHOICES: [u32; 4] = [1, 2, 4, 8];
pub const ANISO_CHOICES: [u32; 5] = [1, 2, 4, 8, 16];
pub const SCALE_CHOICES: [u32; 3] = [1, 2, 3];

fn parse_bool(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// "auto" -> Some(None); a number in `allowed` -> Some(Some(n)); anything else -> None (keep the default).
fn parse_auto(v: &str, allowed: &[u32]) -> Option<Option<u32>> {
    let v = v.trim();
    if v.eq_ignore_ascii_case("auto") {
        return Some(None);
    }
    let n: u32 = v.parse().ok()?;
    allowed.contains(&n).then_some(Some(n))
}

fn parse_range(v: &str, lo: u32, hi: u32, step: u32) -> Option<u32> {
    let n: u32 = v.trim().parse().ok()?;
    (lo..=hi).contains(&n).then_some(n - (n - lo) % step)
}

fn auto_str(v: Option<u32>) -> String {
    v.map_or("auto".into(), |n| n.to_string())
}

impl Settings {
    /// Parses the file; broken lines and values give the default, unknown keys are kept for writing back.
    pub fn parse(text: &str) -> Self {
        let mut s = Self::default();
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let (k, v) = (k.trim(), v.trim());
            if !s.set(k, v) {
                s.unknown.push((k.to_string(), v.to_string()));
            }
        }
        s
    }

    /// One key; false: the key is unknown (a known key with a bad value is ignored and counts as known).
    pub fn set(&mut self, k: &str, v: &str) -> bool {
        match k {
            "version" => {}
            "display" => match v {
                "borderless" => self.borderless = true,
                "window" => self.borderless = false,
                _ => {}
            },
            "monitor" => {
                if let Some(m) = parse_auto(v, &(1..=16).collect::<Vec<_>>()) {
                    self.monitor = m
                }
            }
            "msaa" => {
                if let Some(m) = parse_auto(v, &MSAA_CHOICES) {
                    self.msaa = m
                }
            }
            "aniso" => {
                if let Some(m) = parse_auto(v, &ANISO_CHOICES) {
                    self.aniso = m
                }
            }
            "scale" => {
                if let Some(m) = parse_auto(v, &SCALE_CHOICES) {
                    self.scale = m
                }
            }
            "brightness" => {
                if let Some(n) = parse_range(v, 50, 200, 5) {
                    self.brightness = n
                }
            }
            "mouse_sens" => {
                if let Some(n) = parse_range(v, 10, 500, 10) {
                    self.mouse_sens = n
                }
            }
            "skin" => self.skin = v.trim().to_string(),
            // SKIN-RA-1's toggle (before the Skins menu): on = the Rift Apart skin
            "ra_skin" => {
                if parse_bool(v) == Some(true) && self.skin.is_empty() {
                    self.skin = "ra".into();
                }
            }
            "fps_counter" | "debug_menu" | "mouse_invert_y" | "pad_invert_y" | "pad_swap_sticks" => {
                if let Some(b) = parse_bool(v) {
                    match k {
                        "fps_counter" => self.fps_counter = b,
                        "debug_menu" => self.debug_menu = b,
                        "mouse_invert_y" => self.mouse_invert_y = b,
                        "pad_invert_y" => self.pad.invert_y = b,
                        _ => self.pad.swap_sticks = b,
                    }
                }
            }
            _ => {
                if let Some(a) = k.strip_prefix("key.") {
                    let Some(i) = input_map::ACTIONS.iter().position(|x| x.0 == a) else { return false };
                    let keys: Vec<Key> = v.split(',').filter_map(input_map::key_from_ini).take(2).collect();
                    if !keys.is_empty() || v.is_empty() {
                        self.keys.keys[i] = [keys.first().copied(), keys.get(1).copied()];
                    }
                } else if let Some(b) = k.strip_prefix("pad.") {
                    let Some(bit) = input_map::PS2_NAMES.iter().position(|x| *x == b) else { return false };
                    if let Some(n) = input_map::PAD_INPUTS.iter().position(|p| p.0 == v) {
                        self.pad.src[bit] = n as u8;
                    }
                } else {
                    return false;
                }
            }
        }
        true
    }

    pub fn to_text(&self) -> String {
        let mut o = format!("version={VERSION}\n");
        let mut kv = |k: &str, v: String| {
            o.push_str(k);
            o.push('=');
            o.push_str(&v);
            o.push('\n');
        };
        kv("display", if self.borderless { "borderless" } else { "window" }.into());
        kv("monitor", auto_str(self.monitor));
        kv("msaa", auto_str(self.msaa));
        kv("aniso", auto_str(self.aniso));
        kv("scale", auto_str(self.scale));
        kv("brightness", self.brightness.to_string());
        kv("fps_counter", (self.fps_counter as u8).to_string());
        kv("debug_menu", (self.debug_menu as u8).to_string());
        kv("mouse_sens", self.mouse_sens.to_string());
        kv("mouse_invert_y", (self.mouse_invert_y as u8).to_string());
        kv("pad_invert_y", (self.pad.invert_y as u8).to_string());
        kv("pad_swap_sticks", (self.pad.swap_sticks as u8).to_string());
        kv("skin", self.skin.clone());
        for (i, a) in input_map::ACTIONS.iter().enumerate() {
            let v: Vec<String> = self.keys.keys[i].iter().flatten().map(|&k| input_map::key_to_ini(k)).collect();
            kv(&format!("key.{}", a.0), v.join(","));
        }
        for (bit, name) in input_map::PS2_NAMES.iter().enumerate() {
            kv(&format!("pad.{name}"), input_map::PAD_INPUTS[self.pad.src[bit] as usize].0.into());
        }
        for (k, v) in &self.unknown {
            kv(k, v.clone());
        }
        o
    }

    /// The variables these settings ask for, each only when `env` does not have it already (the environment wins).
    /// "auto" values give no variable.
    pub fn env_vars(&self, env: impl Fn(&str) -> Option<String>) -> Vec<(&'static str, String)> {
        let pct = |n: u32| {
            let s = format!("{:.2}", n as f64 / 100.0);
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        };
        let mut v: Vec<(&'static str, Option<String>)> = vec![
            ("DL_BORDERLESS", Some(if self.borderless { "1" } else { "0" }.into())),
            ("DL_MONITOR", self.monitor.map(|n| n.to_string())),
            ("DL_MSAA", self.msaa.map(|n| n.to_string())),
            ("DL_ANISO", self.aniso.map(|n| n.to_string())),
            ("DL_RENDER_SCALE", self.scale.map(|n| n.to_string())),
            ("DL_DISPLAY_GAIN", Some(pct(self.brightness))),
            ("DL_OSD", self.fps_counter.then(|| "1".into())),
            ("DL_DBG_MENU", Some(if self.debug_menu { "1" } else { "0" }.into())),
            ("DL_MOUSE", Some(pct(self.mouse_sens))),
        ];
        v.retain(|(k, _)| env(k).is_none());
        v.into_iter().filter_map(|(k, x)| Some((k, x?))).collect()
    }
}

pub fn enabled(env: impl Fn(&str) -> Option<String>) -> bool {
    env("DL_USER_SETTINGS").as_deref() == Some("1")
}

pub fn path() -> Option<std::path::PathBuf> {
    Some(std::path::PathBuf::from(std::env::var_os("APPDATA")?).join("Gladiator").join("settings.ini"))
}

/// Missing or unreadable file: the defaults.
pub fn load(p: &std::path::Path) -> Settings {
    match std::fs::read(p) {
        Ok(b) => Settings::parse(&String::from_utf8_lossy(&b)),
        Err(_) => Settings::default(),
    }
}

/// Writes through a temporary file and a rename, so a crash never leaves half a file.
pub fn save(p: &std::path::Path, s: &Settings) -> std::io::Result<()> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = p.with_extension("ini.tmp");
    std::fs::write(&tmp, s.to_text())?;
    std::fs::rename(&tmp, p)
}

/// At most one write a second; `flush` (leaving the screen, exit) writes what is pending at once.
pub struct Saver {
    last: Option<Instant>,
    pending: bool,
}

impl Saver {
    pub const GAP: Duration = Duration::from_secs(1);

    pub fn new() -> Self {
        Self { last: None, pending: false }
    }

    pub fn changed(&mut self) {
        self.pending = true;
    }

    /// True: write now (and the saver counts it as written).
    pub fn due(&mut self, now: Instant, flush: bool) -> bool {
        if !self.pending || (!flush && self.last.is_some_and(|t| now.duration_since(t) < Self::GAP)) {
            return false;
        }
        self.pending = false;
        self.last = Some(now);
        true
    }
}

impl Default for Saver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn empty_and_garbage_give_defaults() {
        assert_eq!(Settings::parse(""), Settings::default());
        let s = Settings::parse("\u{0}\u{1}junk\n==\n=x\nmsaa=17\nbrightness=-5\nbrightness=9999\nscale=abc\nfps_counter=maybe\n");
        let mut d = Settings::default();
        d.unknown = s.unknown.clone();
        assert_eq!(s, d);
        assert!(s.unknown.iter().all(|(k, _)| !k.starts_with("msaa")));
    }

    #[test]
    fn foreign_file_keeps_unknown_keys() {
        let s = Settings::parse("[section]\nfoo=bar\nkey.nope=0x20\npad.nope=a\nmsaa=4\n");
        assert_eq!(s.msaa, Some(4));
        let t = s.to_text();
        assert!(t.contains("foo=bar\n") && t.contains("key.nope=0x20\n") && t.contains("pad.nope=a\n"));
        assert_eq!(Settings::parse(&t), s);
    }

    #[test]
    fn round_trip() {
        let mut s = Settings::default();
        s.borderless = false;
        s.monitor = Some(2);
        s.msaa = Some(8);
        s.aniso = Some(16);
        s.scale = Some(3);
        s.brightness = 155;
        s.fps_counter = true;
        s.debug_menu = false;
        s.mouse_sens = 250;
        s.mouse_invert_y = true;
        s.pad.invert_y = true;
        s.pad.swap_sticks = true;
        s.keys.bind(4, Key::Vk(0x45));
        s.keys.keys[13] = [None, None];
        s.pad.bind(6, "b");
        let t = s.to_text();
        assert_eq!(Settings::parse(&t), s);
        assert_eq!(Settings::parse(&Settings::default().to_text()), Settings::default());
    }

    #[test]
    fn range_values_snap_to_step() {
        assert_eq!(Settings::parse("brightness=123").brightness, 120);
        assert_eq!(Settings::parse("mouse_sens=10").mouse_sens, 10);
        assert_eq!(Settings::parse("mouse_sens=501").mouse_sens, 100);
    }

    #[test]
    fn environment_wins_and_auto_sets_nothing() {
        let s = Settings::default();
        let v = s.env_vars(none);
        assert!(v.contains(&("DL_DISPLAY_GAIN", "1.2".into())));
        assert!(v.contains(&("DL_BORDERLESS", "1".into())));
        assert!(v.contains(&("DL_MOUSE", "1".into())));
        assert!(!v.iter().any(|(k, _)| *k == "DL_MSAA" || *k == "DL_ANISO" || *k == "DL_OSD"));
        let mut s = s;
        s.msaa = Some(4);
        s.fps_counter = true;
        let env = |k: &str| (k == "DL_MSAA" || k == "DL_DISPLAY_GAIN").then(|| "2".to_string());
        let v = s.env_vars(env);
        assert!(!v.iter().any(|(k, _)| *k == "DL_MSAA" || *k == "DL_DISPLAY_GAIN"));
        assert!(v.contains(&("DL_OSD", "1".into())));
        assert!(enabled(|k| (k == "DL_USER_SETTINGS").then(|| "1".into())));
        assert!(!enabled(none));
    }

    #[test]
    fn saver_throttles_and_flushes() {
        let t0 = Instant::now();
        let mut s = Saver::new();
        assert!(!s.due(t0, false));
        s.changed();
        assert!(s.due(t0, false));
        s.changed();
        assert!(!s.due(t0 + Duration::from_millis(500), false));
        assert!(s.due(t0 + Duration::from_millis(500), true));
        s.changed();
        assert!(s.due(t0 + Duration::from_millis(1600), false));
    }

    #[test]
    fn save_and_load_file() {
        let dir = std::env::temp_dir().join(format!("dl_settings_test_{}", std::process::id()));
        let p = dir.join("settings.ini");
        let mut s = Settings::default();
        s.brightness = 80;
        save(&p, &s).unwrap();
        assert_eq!(load(&p), s);
        assert!(!p.with_extension("ini.tmp").exists());
        assert_eq!(load(&dir.join("missing.ini")), Settings::default());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
