//! Keyboard/mouse and gamepad bindings -> DualShock 2 buttons (SETTINGS-1). Pure logic: no minifb / sdl2 here; the window
//! side asks "is this VK code down" and "is this SDL button down" through closures. The default maps give exactly the
//! bits play.rs read_input / taps_since_last and gamepad.rs BUTTONS give today (tests below hold them to that).

/// One binding source on keyboard/mouse: a Windows virtual-key code (mouse buttons are VK 0x01 / 0x02 / 0x04) or a wheel
/// direction (the wheel holds its button for a few fields, as play.rs does).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Vk(u8),
    WheelUp,
    WheelDown,
}

pub const VK_LBUTTON: u8 = 0x01;

/// What a key can drive: a DualShock 2 button bit, or one direction of the left stick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Button(u16),
    Move(Dir),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Forward,
    Back,
    Left,
    Right,
}

/// Bindable actions in menu order: ini name, menu label (EN, RU), target.
pub const ACTIONS: [(&str, &str, &str, Target); 20] = [
    ("move_forward", "FORWARD", "ВПЕРЁД", Target::Move(Dir::Forward)),
    ("move_back", "BACK", "НАЗАД", Target::Move(Dir::Back)),
    ("move_left", "LEFT", "ВЛЕВО", Target::Move(Dir::Left)),
    ("move_right", "RIGHT", "ВПРАВО", Target::Move(Dir::Right)),
    ("cross", "JUMP (X)", "ПРЫЖОК (X)", Target::Button(0x40)),
    ("square", "SQUARE", "КВАДРАТ", Target::Button(0x80)),
    ("circle", "CIRCLE", "КРУГ", Target::Button(0x20)),
    ("triangle", "TRIANGLE", "ТРЕУГОЛЬНИК", Target::Button(0x10)),
    ("r1", "FIRE (R1)", "ОГОНЬ (R1)", Target::Button(0x8)),
    ("r2", "R2", "R2", Target::Button(0x2)),
    ("l1", "L1", "L1", Target::Button(0x4)),
    ("l2", "L2", "L2", Target::Button(0x1)),
    ("l3", "L3", "L3", Target::Button(0x200)),
    ("r3", "R3", "R3", Target::Button(0x400)),
    ("start", "START", "START", Target::Button(0x800)),
    ("select", "SELECT", "SELECT", Target::Button(0x100)),
    ("up", "D-PAD UP", "КРЕСТОВИНА ВВЕРХ", Target::Button(0x1000)),
    ("right", "D-PAD RIGHT", "КРЕСТОВИНА ВПРАВО", Target::Button(0x2000)),
    ("down", "D-PAD DOWN", "КРЕСТОВИНА ВНИЗ", Target::Button(0x4000)),
    ("left", "D-PAD LEFT", "КРЕСТОВИНА ВЛЕВО", Target::Button(0x8000)),
];

/// Today's keyboard/mouse layout (play.rs read_input): up to two keys per action, in ACTIONS order.
pub const DEFAULT_KEYS: [[Option<Key>; 2]; 20] = {
    const fn k(v: u8) -> Option<Key> {
        Some(Key::Vk(v))
    }
    [
        [k(0x57), None],                         // W
        [k(0x53), None],                         // S
        [k(0x41), None],                         // A
        [k(0x44), None],                         // D
        [k(0x20), None],                         // Space
        [k(0x45), None],                         // E
        [k(0x43), None],                         // C
        [k(0x51), k(0x02)],                      // Q, right mouse button
        [k(VK_LBUTTON), None],                   // left mouse button (only while the mouse is captured)
        [k(0x46), None],                         // F
        [k(0xa0), None],                         // left Shift
        [k(0xa2), None],                         // left Ctrl
        [k(0x52), None],                         // R
        [Some(Key::WheelUp), Some(Key::WheelDown)],
        [k(0x0d), k(0x1b)],                      // Enter, Esc
        [k(0x09), None],                         // Tab
        [k(0x26), None],                         // arrows
        [k(0x27), None],
        [k(0x28), None],
        [k(0x25), None],
    ]
};

/// Keys that keep their own job and are never bound: F4, F7, F10, F11, Alt (both), Win (both).
pub const RESERVED: [u8; 9] = [0x73, 0x76, 0x79, 0x7a, 0x12, 0xa4, 0xa5, 0x5b, 0x5c];

pub fn assignable(k: Key) -> bool {
    match k {
        Key::Vk(v) => v != 0 && !RESERVED.contains(&v),
        _ => true,
    }
}

/// Physical controller inputs by SDL GameController name (the ini value), and today's DualShock bit for each
/// (gamepad.rs BUTTONS plus the two triggers, which count from axis 4096).
pub const PAD_INPUTS: [(&str, u16); 16] = [
    ("leftshoulder", 0x004),
    ("rightshoulder", 0x008),
    ("y", 0x010),
    ("b", 0x020),
    ("a", 0x040),
    ("x", 0x080),
    ("back", 0x100),
    ("leftstick", 0x200),
    ("rightstick", 0x400),
    ("start", 0x800),
    ("dpup", 0x1000),
    ("dpright", 0x2000),
    ("dpdown", 0x4000),
    ("dpleft", 0x8000),
    ("lefttrigger", 0x001),
    ("righttrigger", 0x002),
];

/// PS2 button names for the `pad.<name>` ini keys, by bit index 0..15.
pub const PS2_NAMES: [&str; 16] = [
    "l2", "r2", "l1", "r1", "triangle", "circle", "cross", "square", "select", "l3", "r3", "start", "up", "right", "down", "left",
];

#[derive(Clone, Debug, PartialEq)]
pub struct KeyMap {
    pub keys: [[Option<Key>; 2]; 20],
}

impl Default for KeyMap {
    fn default() -> Self {
        Self { keys: DEFAULT_KEYS }
    }
}

impl KeyMap {
    /// Buttons held this field. `down(vk)`: the key is down; `captured`: the left button counts only then (as today);
    /// `wheel_up` / `wheel_down`: that wheel direction is still inside its hold window.
    pub fn buttons(&self, down: impl Fn(u8) -> bool, captured: bool, wheel_up: bool, wheel_down: bool) -> u16 {
        let mut b = 0;
        for (i, (_, _, _, t)) in ACTIONS.iter().enumerate() {
            let Target::Button(bit) = *t else { continue };
            let on = self.keys[i].iter().flatten().any(|&k| match k {
                Key::Vk(VK_LBUTTON) => captured && down(VK_LBUTTON),
                Key::Vk(v) => down(v),
                Key::WheelUp => wheel_up,
                Key::WheelDown => wheel_down,
            });
            if on {
                b |= bit;
            }
        }
        b
    }

    /// Short presses since the last read (GetAsyncKeyState low bit): wheels are not taps.
    pub fn taps(&self, tapped: impl Fn(u8) -> bool, captured: bool) -> u16 {
        self.buttons(tapped, captured, false, false)
    }

    /// Left stick from the movement keys: (x, y) in -1..=1, -1 = left / forward (as play.rs axis(A, D), axis(W, S)).
    pub fn movement(&self, down: impl Fn(u8) -> bool) -> (i8, i8) {
        let held = |d: Dir| {
            let i = ACTIONS.iter().position(|a| a.3 == Target::Move(d)).unwrap();
            self.keys[i].iter().flatten().any(|&k| matches!(k, Key::Vk(v) if down(v)))
        };
        let axis = |neg: bool, pos: bool| pos as i8 - neg as i8;
        (axis(held(Dir::Left), held(Dir::Right)), axis(held(Dir::Forward), held(Dir::Back)))
    }

    /// Binds `k` to action `i` as its first key; the key leaves every other action (one key, one job). The old first
    /// key becomes the second.
    pub fn bind(&mut self, i: usize, k: Key) -> bool {
        if i >= self.keys.len() || !assignable(k) {
            return false;
        }
        for (j, slot) in self.keys.iter_mut().enumerate() {
            if j != i {
                for s in slot.iter_mut() {
                    if *s == Some(k) {
                        *s = None;
                    }
                }
                if slot[0].is_none() {
                    slot.swap(0, 1);
                }
            }
        }
        let cur = self.keys[i];
        self.keys[i] = if cur[0] == Some(k) { cur } else { [Some(k), cur[0].filter(|&o| o != k)] };
        true
    }
}

/// Controller: which physical input drives each PS2 button (index = bit), plus stick options.
#[derive(Clone, Debug, PartialEq)]
pub struct PadMap {
    /// PAD_INPUTS index per PS2 bit 0..15.
    pub src: [u8; 16],
    pub invert_y: bool,
    pub swap_sticks: bool,
}

impl Default for PadMap {
    fn default() -> Self {
        let mut src = [0u8; 16];
        for (i, (_, bit)) in PAD_INPUTS.iter().enumerate() {
            src[bit.trailing_zeros() as usize] = i as u8;
        }
        Self { src, invert_y: false, swap_sticks: false }
    }
}

impl PadMap {
    /// Buttons from the physical inputs; `pressed(name)` takes a PAD_INPUTS name (triggers: past the 4096 threshold).
    pub fn buttons(&self, pressed: impl Fn(&str) -> bool) -> u16 {
        let mut b = 0;
        for bit in 0..16 {
            if pressed(PAD_INPUTS[self.src[bit] as usize].0) {
                b |= 1 << bit;
            }
        }
        b
    }

    /// Sticks in DualShock report order [rx, ry, lx, ly]: invert Y flips the camera (right) stick, swap exchanges them.
    pub fn sticks(&self, s: [u8; 4]) -> [u8; 4] {
        let mut s = if self.swap_sticks { [s[2], s[3], s[0], s[1]] } else { s };
        if self.invert_y {
            s[1] = 255 - s[1];
        }
        s
    }

    /// PS2 button `bit` is now driven by `input` (a PAD_INPUTS name); the button that had it gets the old source.
    pub fn bind(&mut self, bit: usize, input: &str) -> bool {
        let Some(n) = PAD_INPUTS.iter().position(|p| p.0 == input) else { return false };
        if bit >= 16 {
            return false;
        }
        if let Some(other) = (0..16).find(|&j| j != bit && self.src[j] == n as u8) {
            self.src[other] = self.src[bit];
        }
        self.src[bit] = n as u8;
        true
    }
}

pub fn key_to_ini(k: Key) -> String {
    match k {
        Key::Vk(v) => format!("0x{v:02x}"),
        Key::WheelUp => "wheel_up".into(),
        Key::WheelDown => "wheel_down".into(),
    }
}

pub fn key_from_ini(s: &str) -> Option<Key> {
    let s = s.trim();
    let k = match s {
        "wheel_up" => Key::WheelUp,
        "wheel_down" => Key::WheelDown,
        _ => {
            let v = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                Some(h) => u32::from_str_radix(h, 16).ok()?,
                None => s.parse::<u32>().ok()?,
            };
            Key::Vk(u8::try_from(v).ok()?)
        }
    };
    assignable(k).then_some(k)
}

/// Short display name of a key for the menu (the RU menu shows the same key names).
pub fn key_name(k: Key) -> String {
    let v = match k {
        Key::WheelUp => return "WHEEL UP".into(),
        Key::WheelDown => return "WHEEL DOWN".into(),
        Key::Vk(v) => v,
    };
    match v {
        0x01 => "LMB".into(),
        0x02 => "RMB".into(),
        0x04 => "MMB".into(),
        0x05 => "MOUSE 4".into(),
        0x06 => "MOUSE 5".into(),
        0x08 => "BACKSPACE".into(),
        0x09 => "TAB".into(),
        0x0d => "ENTER".into(),
        0x10 => "SHIFT".into(),
        0x11 => "CTRL".into(),
        0x14 => "CAPS".into(),
        0x1b => "ESC".into(),
        0x20 => "SPACE".into(),
        0x21 => "PAGE UP".into(),
        0x22 => "PAGE DOWN".into(),
        0x23 => "END".into(),
        0x24 => "HOME".into(),
        0x25 => "LEFT".into(),
        0x26 => "UP".into(),
        0x27 => "RIGHT".into(),
        0x28 => "DOWN".into(),
        0x2d => "INSERT".into(),
        0x2e => "DELETE".into(),
        0x30..=0x39 | 0x41..=0x5a => (v as char).to_string(),
        0x60..=0x69 => format!("NUM {}", v - 0x60),
        0x70..=0x87 => format!("F{}", v - 0x6f),
        0xa0 => "L SHIFT".into(),
        0xa1 => "R SHIFT".into(),
        0xa2 => "L CTRL".into(),
        0xa3 => "R CTRL".into(),
        _ => format!("KEY {v:02X}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // play.rs read_input today (copied 23.12): (keys any-down, bit); the left button only while captured; wheel -> R3.
    const TODAY_DOWN: [(&[u8], u16); 15] = [
        (&[0x02, 0x51], 0x10),
        (&[0x20], 0x40),
        (&[0x45], 0x80),
        (&[0x43], 0x20),
        (&[0xa0], 0x4),
        (&[0xa2], 0x1),
        (&[0x46], 0x2),
        (&[0x52], 0x200),
        (&[0x0d, 0x1b], 0x800),
        (&[0x09], 0x100),
        (&[0x26], 0x1000),
        (&[0x27], 0x2000),
        (&[0x28], 0x4000),
        (&[0x25], 0x8000),
        (&[0x01], 0x8),
    ];
    // play.rs taps_since_last MAP (copied 23.12)
    const TODAY_TAPS: [(i32, u16); 17] = [
        (0x01, 0x8), (0x02, 0x10), (0x51, 0x10), (0x20, 0x40), (0x45, 0x80), (0x43, 0x20), (0xa0, 0x4), (0xa2, 0x1),
        (0x46, 0x2), (0x52, 0x200), (0x0d, 0x800), (0x1b, 0x800), (0x09, 0x100), (0x26, 0x1000), (0x27, 0x2000),
        (0x28, 0x4000), (0x25, 0x8000),
    ];

    fn today_buttons(down: &dyn Fn(u8) -> bool, captured: bool, wheel: bool) -> u16 {
        let mut b = 0;
        for (keys, bit) in TODAY_DOWN {
            let on = keys.iter().any(|&k| if k == 1 { captured && down(1) } else { down(k) });
            if on {
                b |= bit;
            }
        }
        if wheel {
            b |= 0x400;
        }
        b
    }

    #[test]
    fn default_keys_match_today_bit_for_bit() {
        let m = KeyMap::default();
        let codes: Vec<u8> = (1..=255).collect();
        for &captured in &[false, true] {
            for &wheel in &[false, true] {
                for &a in &codes {
                    let d = |v: u8| v == a;
                    assert_eq!(m.buttons(d, captured, wheel, false), today_buttons(&d, captured, wheel), "key {a:02x}");
                    assert_eq!(m.buttons(d, captured, false, wheel), today_buttons(&d, captured, wheel), "key {a:02x}");
                }
            }
        }
        for &a in &codes {
            for &b in &codes {
                let d = |v: u8| v == a || v == b;
                assert_eq!(m.buttons(d, true, false, false), today_buttons(&d, true, false));
            }
        }
    }

    #[test]
    fn default_taps_match_today() {
        let m = KeyMap::default();
        for &lmb in &[false, true] {
            for vk in 1..=255u8 {
                let want = TODAY_TAPS.iter().filter(|t| t.0 == vk as i32 && (vk != 1 || lmb)).fold(0, |b, t| b | t.1);
                assert_eq!(m.taps(|v| v == vk, lmb), want, "vk {vk:02x}");
            }
        }
    }

    #[test]
    fn default_movement_is_wasd() {
        let m = KeyMap::default();
        assert_eq!(m.movement(|v| v == 0x57), (0, -1));
        assert_eq!(m.movement(|v| v == 0x53), (0, 1));
        assert_eq!(m.movement(|v| v == 0x41), (-1, 0));
        assert_eq!(m.movement(|v| v == 0x44), (1, 0));
        assert_eq!(m.movement(|v| v == 0x41 || v == 0x44), (0, 0));
    }

    #[test]
    fn default_pad_matches_gamepad_rs() {
        let p = PadMap::default();
        for (name, bit) in PAD_INPUTS {
            assert_eq!(p.buttons(|n| n == name), bit, "{name}");
        }
        assert_eq!(p.sticks([1, 2, 3, 4]), [1, 2, 3, 4]);
    }

    #[test]
    fn bind_moves_key_and_refuses_reserved() {
        let mut m = KeyMap::default();
        assert!(m.bind(4, Key::Vk(0x45))); // cross <- E (was square)
        assert_eq!(m.keys[4], [Some(Key::Vk(0x45)), Some(Key::Vk(0x20))]);
        assert_eq!(m.keys[5], [None, None]);
        for r in RESERVED {
            assert!(!m.bind(0, Key::Vk(r)));
            assert_eq!(key_from_ini(&key_to_ini(Key::Vk(r))), None);
        }
    }

    #[test]
    fn pad_bind_swaps_and_sticks() {
        let mut p = PadMap::default();
        assert!(p.bind(6, "b")); // cross <- B; circle gets A
        assert_eq!(p.buttons(|n| n == "b"), 0x40);
        assert_eq!(p.buttons(|n| n == "a"), 0x20);
        p.invert_y = true;
        p.swap_sticks = true;
        assert_eq!(p.sticks([10, 20, 30, 40]), [30, 255 - 40, 10, 20]);
    }

    #[test]
    fn ini_key_round_trip() {
        for k in [Key::Vk(0x20), Key::Vk(1), Key::WheelUp, Key::WheelDown] {
            assert_eq!(key_from_ini(&key_to_ini(k)), Some(k));
        }
        assert_eq!(key_from_ini("32"), Some(Key::Vk(0x20)));
        assert_eq!(key_from_ini("0x1ff"), None);
        assert_eq!(key_from_ini("garbage"), None);
    }
}
