//! SETTINGS-1 stage B: dl-play's side of the GAME SETTINGS list (ee_oracle::pc_menu_host). Loads settings.ini at start
//! (DL_USER_SETTINGS=1 only) and turns it into environment variables, gives the list its values and binding texts, applies
//! and saves what the player changes, and runs the "press a key" capture. Without DL_USER_SETTINGS=1 nothing here is on
//! and dl-play reads its keys and pad exactly as before.

use crate::input_map::{self, Key, KeyMap, PadMap, ACTIONS, PAD_INPUTS, PS2_NAMES};
use crate::user_settings::{self, Saver, Settings};
use ee_oracle::pc_menu::{self, Effect, Kind, Page};
use ee_oracle::pc_menu_host as host;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

static ON: AtomicBool = AtomicBool::new(false);
static MAPS: Mutex<Option<(KeyMap, PadMap)>> = Mutex::new(None);
/// DL_MOUSE as percent (live: the list changes it)
static MOUSE_PCT: AtomicU32 = AtomicU32::new(100);
static MOUSE_INV: AtomicBool = AtomicBool::new(false);
/// the game gets a neutral pad (a binding waits for its key, or for every key to be up again)
static HOLD: AtomicBool = AtomicBool::new(false);

pub fn keymap() -> Option<KeyMap> {
    if !ON.load(Relaxed) {
        return None;
    }
    MAPS.lock().ok()?.as_ref().map(|m| m.0.clone())
}

pub fn pad_map() -> Option<PadMap> {
    if !ON.load(Relaxed) {
        return None;
    }
    MAPS.lock().ok()?.as_ref().map(|m| m.1.clone())
}

/// Mouse speed factor and Y inversion when the settings are on.
pub fn mouse() -> Option<(f32, bool)> {
    ON.load(Relaxed).then(|| (MOUSE_PCT.load(Relaxed) as f32 / 100.0, MOUSE_INV.load(Relaxed)))
}

pub fn hold_input() -> bool {
    HOLD.load(Relaxed)
}

/// The settings file: DL_SETTINGS_FILE (test runs), else %APPDATA%\Gladiator\settings.ini.
fn file_path() -> Option<std::path::PathBuf> {
    match std::env::var_os("DL_SETTINGS_FILE") {
        Some(p) => Some(p.into()),
        None => user_settings::path(),
    }
}

pub fn vk_down(v: u8) -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    unsafe { GetAsyncKeyState(v as i32) as u16 & 0x8000 != 0 }
}

fn pad_label(bit: usize) -> (String, String) {
    const L: [(&str, &str); 16] = [
        ("L2", "L2"), ("R2", "R2"), ("L1", "L1"), ("R1", "R1"), ("TRIANGLE", "ТРЕУГОЛЬНИК"), ("CIRCLE", "КРУГ"),
        ("CROSS", "КРЕСТ"), ("SQUARE", "КВАДРАТ"), ("SELECT", "SELECT"), ("L3", "L3"), ("R3", "R3"), ("START", "START"),
        ("D-PAD UP", "КРЕСТОВИНА ВВЕРХ"), ("D-PAD RIGHT", "КРЕСТОВИНА ВПРАВО"), ("D-PAD DOWN", "КРЕСТОВИНА ВНИЗ"),
        ("D-PAD LEFT", "КРЕСТОВИНА ВЛЕВО"),
    ];
    (L[bit].0.into(), L[bit].1.into())
}

fn pad_input_name(n: &str) -> String {
    match n {
        "leftshoulder" => "LB",
        "rightshoulder" => "RB",
        "lefttrigger" => "LT",
        "righttrigger" => "RT",
        "leftstick" => "LS",
        "rightstick" => "RS",
        "back" => "BACK",
        "start" => "START",
        "dpup" => "D-UP",
        "dpdown" => "D-DOWN",
        "dpleft" => "D-LEFT",
        "dpright" => "D-RIGHT",
        _ => return n.to_ascii_uppercase(),
    }
    .into()
}

/// One item's list value for the settings (Choice index, Toggle 0/1, Range number).
fn values(s: &Settings) -> Vec<(&'static str, i32)> {
    let idx = |c: &[(&str, &str, &str)], ini: String| c.iter().position(|o| o.0 == ini).unwrap_or(0) as i32;
    let auto = |v: Option<u32>| v.map_or("auto".to_string(), |n| n.to_string());
    vec![
        ("fps_counter", s.fps_counter as i32),
        ("brightness", s.brightness as i32),
        ("msaa", idx(pc_menu::MSAA, auto(s.msaa))),
        ("aniso", idx(pc_menu::ANISO, auto(s.aniso))),
        ("scale", idx(pc_menu::SCALE, auto(s.scale))),
        ("display", idx(pc_menu::DISPLAY, if s.borderless { "borderless" } else { "window" }.into())),
        // a screen number from the file that this computer does not have: the window opens on the main one
        ("monitor", idx(pc_menu::monitor_choices(), auto(s.monitor))),
        ("mouse_sens", s.mouse_sens as i32),
        ("debug_menu", s.debug_menu as i32),
        ("pad_invert_y", s.pad.invert_y as i32),
        ("pad_swap_sticks", s.pad.swap_sticks as i32),
    ]
}

/// The ini text of a list value for `key` (None: not one of ours).
fn ini_value(key: &str, v: i32) -> Option<String> {
    let mut items = pc_menu::main_items();
    items.push(pc_menu::Item { key: "pad_invert_y", en: String::new(), ru: String::new(), kind: Kind::Toggle, restart: false });
    items.push(pc_menu::Item { key: "pad_swap_sticks", en: String::new(), ru: String::new(), kind: Kind::Toggle, restart: false });
    let it = items.into_iter().find(|i| i.key == key)?;
    Some(match it.kind {
        Kind::Toggle => (v != 0).then_some("1").unwrap_or("0").into(),
        Kind::Range { .. } => v.to_string(),
        Kind::Choice(c) => c.get(v.max(0) as usize)?.0.into(),
        _ => return None,
    })
}

pub struct Ui {
    s: Settings,
    path: std::path::PathBuf,
    saver: Saver,
    /// binding capture: page, row, keys / pad inputs already down when it started (they do not count)
    cap: Option<(Page, usize, Vec<u8>, Vec<&'static str>)>,
    wait_release: bool,
    wheel_was: bool,
    /// HandleInput count of the screen last field, and fields since it changed (the list is on screen)
    seen: (u64, u32),
}

/// At the start of main, before anything reads the variables. None: DL_USER_SETTINGS is not 1.
pub fn start() -> Option<Ui> {
    if !user_settings::enabled(|k| std::env::var(k).ok()) {
        return None;
    }
    let path = file_path()?;
    // SAFETY: plain system metric query
    let screens = unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetSystemMetrics(windows_sys::Win32::UI::WindowsAndMessaging::SM_CMONITORS) };
    pc_menu::set_monitor_count(screens.max(1) as u32);
    let s = user_settings::load(&path);
    // dl-play restarted after LoadExecPS2 inherits what the file set last time: those are not the player's own variables,
    // so the file (maybe changed in the list since) decides again
    if let Ok(list) = std::env::var("DL_SETTINGS_SET") {
        for k in list.split(',').filter(|k| !k.is_empty()) {
            std::env::remove_var(k);
        }
    }
    let vars = s.env_vars(|k| std::env::var(k).ok());
    for (k, v) in &vars {
        std::env::set_var(k, v);
    }
    std::env::set_var("DL_SETTINGS_SET", vars.iter().map(|v| v.0).collect::<Vec<_>>().join(","));
    let shown: Vec<String> = vars.iter().map(|(k, v)| format!("{k}={v}")).collect();
    // the variable that won (environment or file) is what runs now
    let pct = std::env::var("DL_MOUSE").ok().and_then(|v| v.parse::<f32>().ok()).map_or(s.mouse_sens, |f| (f * 100.0).round() as u32);
    MOUSE_PCT.store(pct, Relaxed);
    // the inversion row is gone: an old file's mouse_invert_y=1 must not stay on with no way to turn it off
    MOUSE_INV.store(false, Relaxed);
    *MAPS.lock().unwrap() = Some((s.keys.clone(), s.pad.clone()));
    ON.store(true, Relaxed);
    host::configure(
        ACTIONS.iter().map(|a| (a.1.to_string(), a.2.to_string())).collect(),
        (0..PS2_NAMES.len()).map(pad_label).collect(),
    );
    let ui = Ui { s, path, saver: Saver::new(), cap: None, wait_release: false, wheel_was: false, seen: (0, u32::MAX) };
    ui.push_all();
    eprintln!("settings: {} (DL_USER_SETTINGS=1) sets {}", ui.path.display(), shown.join(" "));
    Some(ui)
}

impl Ui {
    /// Player 1's skin from the Skins list (skins.rs key; empty = the game's own).
    pub fn skin(&self) -> &str {
        &self.s.skin
    }

    fn push_all(&self) {
        for (k, v) in values(&self.s) {
            host::set_value(k, v);
        }
        for i in 0..ACTIONS.len() {
            let t: Vec<String> = self.s.keys.keys[i].iter().flatten().map(|&k| input_map::key_name(k)).collect();
            host::set_bind_text(Page::Keyboard, i, t.join(" / "));
        }
        for bit in 0..PS2_NAMES.len() {
            host::set_bind_text(Page::Gamepad, bit, pad_input_name(PAD_INPUTS[self.s.pad.src[bit] as usize].0));
        }
    }

    fn maps_changed(&mut self) {
        *MAPS.lock().unwrap() = Some((self.s.keys.clone(), self.s.pad.clone()));
        MOUSE_INV.store(self.s.mouse_invert_y, Relaxed);
        MOUSE_PCT.store(self.s.mouse_sens, Relaxed);
        self.saver.changed();
    }

    /// The list is on screen (its HandleInput ran in the last few fields).
    pub fn menu_open(&self) -> bool {
        self.seen.1 < 4
    }

    /// Menu keys that work whatever the bindings say while the list is open: arrows, Enter (accept), Esc (back) and the
    /// pad's d-pad, A, Start (accept), B (back), as DualShock bits for the list. Enter / Esc / Start stop being Start
    /// there, so a key does not accept and leave at once.
    pub fn nav_fix(&self, active: bool, pad: &[&'static str], buttons: &mut u16) {
        if !self.menu_open() || self.cap.is_some() || self.wait_release || !active {
            return;
        }
        let mut b = 0;
        for (vk, bit) in [(0x26u8, 0x1000u16), (0x27, 0x2000), (0x28, 0x4000), (0x25, 0x8000), (0x0d, 0x40), (0x1b, 0x10)] {
            if vk_down(vk) {
                b |= bit;
            }
        }
        for (n, bit) in [("dpup", 0x1000u16), ("dpright", 0x2000), ("dpdown", 0x4000), ("dpleft", 0x8000), ("a", 0x40), ("start", 0x40), ("b", 0x10)] {
            if pad.contains(&n) {
                b |= bit;
            }
        }
        if vk_down(0x0d) || vk_down(0x1b) || pad.contains(&"start") {
            *buttons &= !0x800;
        }
        *buttons |= b;
    }

    /// Once a field (window thread): list effects, binding capture, the OSD switch, saving. `pad`: P1's physical
    /// inputs held now (PAD_INPUTS names); `wheel`: the scroll wheel this field (+ up, - down).
    pub fn tick(&mut self, active: bool, pad: &[&'static str], wheel: f32, osd: &AtomicBool) {
        let n = host::input_count();
        self.seen = if n != self.seen.0 { (n, 0) } else { (n, self.seen.1.saturating_add(1)) };
        let was_open = self.menu_open();
        // SKINS-MENU: player 1 chose a skin in the game's Skins list (oracle skin_menu.rs)
        if let Some(sel) = ee_oracle::skin_menu::take_changed() {
            self.s.skin = sel.and_then(|i| ee_oracle::skin_menu::skins().get(i)).map_or(String::new(), |k| k.key.clone());
            self.saver.changed();
        }
        for e in host::take_effects() {
            match e {
                Effect::Changed { key, value, .. } => {
                    if let Some(v) = ini_value(key, value) {
                        self.s.set(key, &v);
                        // the next visit's list starts from this value
                        host::set_value(key, value);
                        if key == "fps_counter" {
                            osd.store(self.s.fps_counter, Relaxed);
                        }
                        self.maps_changed();
                    }
                }
                Effect::Defaults(Page::Keyboard) => {
                    self.s.keys = KeyMap::default();
                    self.maps_changed();
                    self.push_all();
                }
                Effect::Defaults(Page::Gamepad) => {
                    self.s.pad = PadMap::default();
                    self.maps_changed();
                    self.push_all();
                }
                Effect::Capture { page, index } => {
                    let keys = (1..=0xfeu8).filter(|&v| vk_down(v)).collect();
                    self.cap = Some((page, index, keys, pad.to_vec()));
                    HOLD.store(true, Relaxed);
                }
                Effect::CaptureCancelled => {
                    self.cap = None;
                    self.wait_release = true;
                }
                _ => {}
            }
        }
        // test runs (no live keyboard): DL_SETTINGS_TEST_KEY=vk (hex) is "pressed" for a keyboard binding
        static TEST_KEY: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
        let test = *TEST_KEY.get_or_init(|| std::env::var("DL_SETTINGS_TEST_KEY").ok().and_then(|v| u8::from_str_radix(v.trim_start_matches("0x"), 16).ok()));
        if let (Some(k), Some((Page::Keyboard, index, ..))) = (test, self.cap.clone()) {
            if self.s.keys.bind(index, Key::Vk(k)) {
                self.maps_changed();
                self.push_all();
                let t: Vec<String> = self.s.keys.keys[index].iter().flatten().map(|&k| input_map::key_name(k)).collect();
                eprintln!("settings: test key {k:#x} bound to {}", ACTIONS[index].0);
                host::capture_done(Some(t.join(" / ")));
                self.cap = None;
                self.wait_release = true;
            }
        }
        if let Some((page, index, keys_before, pad_before)) = self.cap.clone() {
            // keys that were down when the capture began count once they are up again
            let mut keys_before = keys_before;
            keys_before.retain(|&v| vk_down(v));
            let mut pad_before = pad_before;
            pad_before.retain(|n| pad.contains(n));
            if let Some(c) = self.cap.as_mut() {
                c.2 = keys_before.clone();
                c.3 = pad_before.clone();
            }
            let new_key = || (1..=0xfeu8).find(|&v| !keys_before.contains(&v) && vk_down(v));
            let wheel_now = wheel != 0.0 && !self.wheel_was;
            let done: Option<Option<String>> = if active && new_key() == Some(0x1b) {
                Some(None)
            } else {
                match page {
                    Page::Keyboard if active => {
                        let k = if wheel_now {
                            Some(if wheel > 0.0 { Key::WheelUp } else { Key::WheelDown })
                        } else {
                            new_key().map(Key::Vk)
                        };
                        match k {
                            Some(k) if input_map::assignable(k) && self.s.keys.bind(index, k) => {
                                self.maps_changed();
                                self.push_all();
                                let t: Vec<String> = self.s.keys.keys[index].iter().flatten().map(|&k| input_map::key_name(k)).collect();
                                Some(Some(t.join(" / ")))
                            }
                            _ => None,
                        }
                    }
                    Page::Gamepad if active => match pad.iter().find(|n| !pad_before.contains(n)) {
                        Some(n) if self.s.pad.bind(index, n) => {
                            self.maps_changed();
                            self.push_all();
                            Some(Some(pad_input_name(n)))
                        }
                        _ => None,
                    },
                    _ => None,
                }
            };
            if let Some(d) = done {
                host::capture_done(d);
                self.cap = None;
                self.wait_release = true;
            }
        }
        self.wheel_was = wheel != 0.0;
        if self.wait_release && pad.is_empty() && !(1..=0xfeu8).any(vk_down) {
            self.wait_release = false;
            host::released();
        }
        HOLD.store(self.cap.is_some() || self.wait_release, Relaxed);
        let leaving = was_open && !self.menu_open();
        if self.saver.due(Instant::now(), leaving) {
            if let Err(e) = user_settings::save(&self.path, &self.s) {
                eprintln!("settings: cannot write {}: {e}", self.path.display());
            }
        }
    }

    /// Exit: whatever is still pending goes to the file.
    pub fn flush(&mut self) {
        if self.saver.due(Instant::now(), true) {
            let _ = user_settings::save(&self.path, &self.s);
        }
    }
}
