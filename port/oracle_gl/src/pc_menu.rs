//! The port's settings inside the game's own Game Settings screen (MenuAudioVisual; SETTINGS-1). The host keeps the list,
//! the game draws it: its frame, font, cursor and sounds. This file is the model (items, selection, scrolling, pages,
//! "press a key", RU/EN) and how it maps onto the screen's elements; every call into the game goes through `Game`, so the
//! model is tested with a fake game. Hooking (cold.rs) and the PC side (user_settings / input_map in dl-shot) come later.
//!
//! The screen (PAL main.elf; per-level addresses in docs/settings_menu_levels.tsv): 7 rows, table 0x3d95a0 of
//! {valid u8, cursor elem, label elem, value elem, callback} x 0x14. Labels 2b 2a 28 27 26 25 24, cursors 11..0b, text
//! values 22 21 17 16, volume bars 1e/1f/20, 1b/1c/1d, 18/19/1a (frame, back, fill; the middle ids unverified). 0a / 23 / 15
//! are created and hidden at once: taken here as the cursor / label / value of an 8th row (unverified).

/// Text for an element: a game message (msg_string id: the game's own text in its language) or our own string.
#[derive(Clone, Debug, PartialEq)]
pub enum Text {
    Msg(u32),
    Str(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    En,
    Ru,
}

/// The game, as far as the menu needs it (the host side calls the game's functions; tests use a fake).
pub trait Game {
    fn set_text(&mut self, elem: u32, text: &Text);
    fn set_visible(&mut self, elem: u32, on: bool);
    fn position(&mut self, elem: u32) -> (f32, f32);
    fn set_position(&mut self, elem: u32, x: f32, y: f32);
    fn set_color(&mut self, elem: u32, rgba: u32);
    /// GuiSupport_SetCursorTarget(canvas, 0, elem, 0)
    fn set_cursor(&mut self, elem: u32);
    /// The native row's own callback (table +0x10): dir -1 / +1 changes the value, 0 only redraws it.
    fn native_value(&mut self, row: u8, dir: i32);
    /// Footer line under the list; None: the game's own.
    fn footer(&mut self, text: Option<&Text>);
}

/// Colors of MenuAudioVisual Select/DeselectOption.
pub const COLOR_SELECTED: u32 = 0x80d0_d0d0;
pub const COLOR_NORMAL: u32 = 0x8080_8080;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Main,
    Keyboard,
    Gamepad,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// One of the game's rows: table row, label message, how its value shows.
    Native { row: u8, msg: u32 },
    Toggle,
    /// (ini value, EN, RU)
    Choice(&'static [(&'static str, &'static str, &'static str)]),
    Range { min: i32, max: i32, step: i32 },
    Open(Page),
    /// A binding row of a page (index into the host's binding list); its value text comes from the host.
    Bind(usize),
    Defaults,
    Back,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    /// settings.ini key (empty for rows without a value of their own)
    pub key: &'static str,
    pub en: String,
    pub ru: String,
    pub kind: Kind,
    /// takes effect after a restart
    pub restart: bool,
}

fn item(key: &'static str, en: &str, ru: &str, kind: Kind, restart: bool) -> Item {
    Item { key, en: en.into(), ru: ru.into(), kind, restart }
}

const AUTO: (&str, &str, &str) = ("auto", "AUTO", "АВТО");
pub const MSAA: &[(&str, &str, &str)] = &[AUTO, ("1", "OFF", "ВЫКЛ"), ("2", "2X", "2X"), ("4", "4X", "4X"), ("8", "8X", "8X")];
pub const ANISO: &[(&str, &str, &str)] = &[AUTO, ("1", "1X", "1X"), ("2", "2X", "2X"), ("4", "4X", "4X"), ("8", "8X", "8X"), ("16", "16X", "16X")];
// render scale x the game's 448 lines (the scale stops at 3: no 4K promised)
pub const SCALE: &[(&str, &str, &str)] = &[AUTO, ("1", "448P", "448P"), ("2", "896P", "896P"), ("3", "1344P", "1344P")];
pub const DISPLAY: &[(&str, &str, &str)] = &[("borderless", "BORDERLESS", "БЕЗ РАМКИ"), ("window", "WINDOW", "ОКНО")];
pub const MONITOR: &[(&str, &str, &str)] =
    &[("auto", "MAIN", "ОСНОВНОЙ"), ("1", "SCREEN 1", "ЭКРАН 1"), ("2", "SCREEN 2", "ЭКРАН 2"), ("3", "SCREEN 3", "ЭКРАН 3"), ("4", "SCREEN 4", "ЭКРАН 4")];

/// Screens the system has (the host sets it at start; 0 = unknown: every MONITOR value is listed).
static MONITORS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn set_monitor_count(n: u32) {
    MONITORS.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// MONITOR values that exist on this computer: with one screen the row is not shown at all.
pub fn monitor_choices() -> &'static [(&'static str, &'static str, &'static str)] {
    match MONITORS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => MONITOR,
        n => &MONITOR[..(n as usize + 1).min(MONITOR.len())],
    }
}


/// The main page: the game's rows without 16:9 (Help Text moves up), then ours. A frame-rate row goes first among ours
/// once there is more than one honest value (only 60 works today), so it is not listed.
pub fn main_items() -> Vec<Item> {
    let mut v = vec![
        item("", "", "", Kind::Native { row: 0, msg: 0x2347 }, false),
        item("", "", "", Kind::Native { row: 1, msg: 0x2348 }, false),
        item("", "", "", Kind::Native { row: 2, msg: 0x2349 }, false),
        item("", "", "", Kind::Native { row: 3, msg: 0x234a }, false),
        item("", "", "", Kind::Native { row: 4, msg: 0x3503 }, false),
        item("", "", "", Kind::Native { row: 6, msg: 0x234d }, false),
        item("fps_counter", "FPS COUNTER", "СЧЁТЧИК FPS", Kind::Toggle, false),
        item("brightness", "BRIGHTNESS", "ЯРКОСТЬ", Kind::Range { min: 50, max: 200, step: 5 }, true),
        item("msaa", "ANTI-ALIASING", "СГЛАЖИВАНИЕ", Kind::Choice(MSAA), true),
        item("aniso", "TEXTURE FILTER", "ЧЁТКОСТЬ ТЕКСТУР", Kind::Choice(ANISO), true),
        item("scale", "RESOLUTION", "РАЗРЕШЕНИЕ", Kind::Choice(SCALE), true),
        item("display", "DISPLAY", "ЭКРАН", Kind::Choice(DISPLAY), true),
        item("monitor", "MONITOR", "МОНИТОР", Kind::Choice(monitor_choices()), true),
        item("mouse_sens", "MOUSE SPEED", "СКОРОСТЬ МЫШИ", Kind::Range { min: 10, max: 500, step: 10 }, false),
        item("", "KEYBOARD", "КЛАВИАТУРА", Kind::Open(Page::Keyboard), false),
        item("", "GAMEPAD", "ГЕЙМПАД", Kind::Open(Page::Gamepad), false),
        item("debug_menu", "F7 MENU", "МЕНЮ F7", Kind::Toggle, true),
    ];
    if monitor_choices().len() <= 2 {
        v.retain(|i| i.key != "monitor");
    }
    v
}

/// Element ids of the screen (see the top of the file).
#[derive(Clone, Debug)]
pub struct Elems {
    pub labels: [u32; 8],
    pub cursors: [u32; 8],
    /// native row -> its own text value element (its callback writes there)
    pub pinned: Vec<(u8, u32)>,
    /// native row -> its bar elements
    pub bars: Vec<(u8, [u32; 3])>,
    /// text value elements nobody owns (16:9's, the 8th row's, spares the host finds)
    pub spare: Vec<u32>,
    /// value element -> the slot it sits in on the game's screen
    pub home: Vec<(u32, usize)>,
}

impl Default for Elems {
    fn default() -> Self {
        Self {
            labels: [0x2b, 0x2a, 0x28, 0x27, 0x26, 0x25, 0x24, 0x23],
            cursors: [0x11, 0x10, 0x0f, 0x0e, 0x0d, 0x0c, 0x0b, 0x0a],
            pinned: vec![(0, 0x22), (1, 0x21), (6, 0x16)],
            bars: vec![(2, [0x1e, 0x1f, 0x20]), (3, [0x1b, 0x1c, 0x1d]), (4, [0x18, 0x19, 0x1a])],
            spare: vec![0x17, 0x15],
            home: vec![
                (0x22, 0), (0x21, 1), (0x1e, 2), (0x1f, 2), (0x20, 2), (0x1b, 3), (0x1c, 3), (0x1d, 3), (0x18, 4), (0x19, 4),
                (0x1a, 4), (0x17, 5), (0x16, 6), (0x15, 7),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nav {
    Up,
    Down,
    Left,
    Right,
    Accept,
    Back,
}

/// Menu keys that work whatever the bindings say: arrows, Enter, Esc (VK codes; the host checks edges).
pub const NAV_KEYS: [(u8, Nav); 6] =
    [(0x26, Nav::Up), (0x28, Nav::Down), (0x25, Nav::Left), (0x27, Nav::Right), (0x0d, Nav::Accept), (0x1b, Nav::Back)];

/// The same for the controller's physical buttons (SDL names): d-pad, A = accept, Start = accept, B = back.
pub const NAV_PAD: [(&str, Nav); 7] = [
    ("dpup", Nav::Up),
    ("dpdown", Nav::Down),
    ("dpleft", Nav::Left),
    ("dpright", Nav::Right),
    ("a", Nav::Accept),
    ("start", Nav::Accept),
    ("b", Nav::Back),
];

pub fn nav_from_keys(pressed: impl Fn(u8) -> bool) -> Option<Nav> {
    NAV_KEYS.iter().find(|(k, _)| pressed(*k)).map(|&(_, n)| n)
}

pub fn nav_from_pad(pressed: impl Fn(&str) -> bool) -> Option<Nav> {
    NAV_PAD.iter().find(|(k, _)| pressed(k)).map(|&(_, n)| n)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    None,
    /// the selection moved: the game's move sound
    Moved,
    /// a native row: call its callback with dir
    Native { row: u8, dir: i32 },
    /// one of ours changed (the host updates the settings, the env / renderer, and saves)
    Changed { key: &'static str, value: i32, restart: bool },
    Opened(Page),
    /// wait for a key or button for binding `index` of `page` (the game gets a neutral pad meanwhile)
    Capture { page: Page, index: usize },
    CaptureCancelled,
    Defaults(Page),
    /// Back on the main page: the game's own Back (leave the screen)
    Leave,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Normal,
    Capture(usize),
    /// a key was just bound: menu input waits until every key is up, so it does not act on the menu too
    WaitRelease,
}

pub struct Menu {
    pub lang: Lang,
    pub page: Page,
    pub rows: usize,
    pub sel: usize,
    pub top: usize,
    mode: Mode,
    pub restart_pending: bool,
    main: Vec<Item>,
    keyboard: Vec<Item>,
    gamepad: Vec<Item>,
    values: Vec<(&'static str, i32)>,
    /// value text of each binding row, per page
    bind_text: [Vec<String>; 2],
    pub elems: Elems,
    base: Vec<(u32, (f32, f32))>,
}

fn bind_page(rows: &[(String, String)], extra: Vec<Item>) -> Vec<Item> {
    let mut v = extra;
    for (i, (en, ru)) in rows.iter().enumerate() {
        v.push(Item { key: "", en: en.clone(), ru: ru.clone(), kind: Kind::Bind(i), restart: false });
    }
    v.push(item("", "DEFAULTS", "ПО УМОЛЧАНИЮ", Kind::Defaults, false));
    v.push(item("", "BACK", "НАЗАД", Kind::Back, false));
    v
}

impl Menu {
    /// `rows`: 8, or 7 if the 8th row does not come alive. `keys` / `pad`: binding row labels (EN, RU).
    pub fn new(lang: Lang, rows: usize, keys: &[(String, String)], pad: &[(String, String)]) -> Self {
        let gamepad = bind_page(
            pad,
            vec![
                item("pad_invert_y", "INVERT Y", "ИНВЕРСИЯ Y", Kind::Toggle, false),
                item("pad_swap_sticks", "SWAP STICKS", "ОБМЕН СТИКОВ", Kind::Toggle, false),
            ],
        );
        Self {
            lang,
            page: Page::Main,
            rows: rows.clamp(1, 8),
            sel: 0,
            top: 0,
            mode: Mode::Normal,
            restart_pending: false,
            main: main_items(),
            keyboard: bind_page(keys, Vec::new()),
            gamepad,
            values: Vec::new(),
            bind_text: [vec![String::new(); keys.len()], vec![String::new(); pad.len()]],
            elems: Elems::default(),
            base: Vec::new(),
        }
    }

    pub fn items(&self) -> &[Item] {
        match self.page {
            Page::Main => &self.main,
            Page::Keyboard => &self.keyboard,
            Page::Gamepad => &self.gamepad,
        }
    }

    pub fn value(&self, key: &str) -> i32 {
        self.values.iter().find(|v| v.0 == key).map_or(0, |v| v.1)
    }

    /// Sets a value from the settings (Choice: index into its list; Toggle 0/1; Range: the number).
    pub fn set_value(&mut self, key: &'static str, v: i32) {
        match self.values.iter_mut().find(|x| x.0 == key) {
            Some(x) => x.1 = v,
            None => self.values.push((key, v)),
        }
    }

    pub fn set_bind_text(&mut self, page: Page, index: usize, text: String) {
        let p = if page == Page::Gamepad { 1 } else { 0 };
        if let Some(t) = self.bind_text[p].get_mut(index) {
            *t = text;
        }
    }

    pub fn capturing(&self) -> bool {
        matches!(self.mode, Mode::Capture(_))
    }

    fn fix_scroll(&mut self) {
        let n = self.items().len();
        if self.sel < self.top {
            self.top = self.sel;
        }
        if self.sel >= self.top + self.rows {
            self.top = self.sel + 1 - self.rows;
        }
        self.top = self.top.min(n.saturating_sub(self.rows));
    }

    pub fn more_up(&self) -> bool {
        self.top > 0
    }

    pub fn more_down(&self) -> bool {
        self.top + self.rows < self.items().len()
    }

    fn change(&mut self, dir: i32) -> Effect {
        let it = self.items()[self.sel].clone();
        let v = self.value(it.key);
        let nv = match it.kind {
            Kind::Native { row, .. } => return Effect::Native { row, dir },
            Kind::Toggle => (v == 0) as i32,
            Kind::Choice(c) => (v + dir).rem_euclid(c.len() as i32),
            Kind::Range { min, max, step } => (v + dir * step).clamp(min, max),
            _ => return Effect::None,
        };
        if nv == v {
            return Effect::None;
        }
        self.set_value(it.key, nv);
        self.restart_pending |= it.restart;
        Effect::Changed { key: it.key, value: nv, restart: it.restart }
    }

    pub fn nav(&mut self, n: Nav) -> Effect {
        match self.mode {
            Mode::WaitRelease => return Effect::None,
            Mode::Capture(_) => {
                if n == Nav::Back {
                    self.mode = Mode::Normal;
                    return Effect::CaptureCancelled;
                }
                return Effect::None;
            }
            Mode::Normal => {}
        }
        let len = self.items().len();
        match n {
            Nav::Up | Nav::Down => {
                self.sel = if n == Nav::Up { (self.sel + len - 1) % len } else { (self.sel + 1) % len };
                self.fix_scroll();
                Effect::Moved
            }
            Nav::Left => self.change(-1),
            Nav::Right => self.change(1),
            Nav::Accept => match self.items()[self.sel].kind.clone() {
                Kind::Open(p) => {
                    self.page = p;
                    self.sel = 0;
                    self.top = 0;
                    Effect::Opened(p)
                }
                Kind::Bind(i) => {
                    self.mode = Mode::Capture(i);
                    Effect::Capture { page: self.page, index: i }
                }
                Kind::Defaults => Effect::Defaults(self.page),
                Kind::Back => self.back(),
                Kind::Toggle | Kind::Choice(_) => self.change(1),
                _ => Effect::None,
            },
            Nav::Back => self.back(),
        }
    }

    fn back(&mut self) -> Effect {
        if self.page == Page::Main {
            return Effect::Leave;
        }
        let from = self.page;
        self.page = Page::Main;
        self.sel = self.main.iter().position(|i| i.kind == Kind::Open(from)).unwrap_or(0);
        self.fix_scroll();
        Effect::Opened(Page::Main)
    }

    /// The host bound a key for the row being captured (value text: its new key names).
    pub fn captured(&mut self, text: String) {
        if let Mode::Capture(i) = self.mode {
            self.set_bind_text(self.page, i, text);
            self.mode = Mode::WaitRelease;
        }
    }

    /// Every key and button is up again.
    pub fn released(&mut self) {
        if self.mode == Mode::WaitRelease {
            self.mode = Mode::Normal;
        }
    }

    fn label(&self, it: &Item) -> Text {
        match it.kind {
            Kind::Native { msg, .. } => Text::Msg(msg),
            _ => Text::Str(if self.lang == Lang::Ru { it.ru.clone() } else { it.en.clone() }),
        }
    }

    /// Our value text for a row (None: no value column, or the game draws it).
    pub fn value_text(&self, i: usize) -> Option<String> {
        let it = &self.items()[i];
        let ru = self.lang == Lang::Ru;
        let v = self.value(it.key);
        Some(match it.kind {
            Kind::Toggle => (if v != 0 { if ru { "ВКЛ" } else { "ON" } } else if ru { "ВЫКЛ" } else { "OFF" }).into(),
            Kind::Choice(c) => {
                let o = c[(v.max(0) as usize).min(c.len() - 1)];
                (if ru { o.2 } else { o.1 }).into()
            }
            Kind::Range { .. } => format!("{v}%"),
            Kind::Bind(b) => {
                if self.mode == Mode::Capture(b) && self.sel == i {
                    match (self.page == Page::Gamepad, ru) {
                        (true, true) => "НАЖМИТЕ КНОПКУ",
                        (true, false) => "PRESS A BUTTON",
                        (false, true) => "НАЖМИТЕ КЛАВИШУ",
                        (false, false) => "PRESS A KEY",
                    }
                    .into()
                } else {
                    let p = if self.page == Page::Gamepad { 1 } else { 0 };
                    self.bind_text[p].get(b).cloned().unwrap_or_default()
                }
            }
            Kind::Open(_) => ">".into(),
            _ => return None,
        })
    }

    /// Positions of the screen's elements as the game laid them out: once, after CreateWidgets, before anything moves.
    pub fn capture_layout(&mut self, g: &mut impl Game) {
        let e = &self.elems;
        let ids: Vec<u32> = e.labels.iter().chain(e.cursors.iter()).copied().chain(e.home.iter().map(|h| h.0)).collect();
        self.base = ids.into_iter().map(|id| (id, g.position(id))).collect();
    }

    fn base(&self, id: u32) -> Option<(f32, f32)> {
        self.base.iter().find(|b| b.0 == id).map(|b| b.1)
    }

    /// Where each visible row's parts go: (slot, item, value element(s)). Value elements are assigned so that no element
    /// shows two rows: a native row keeps its own element (its callback writes there), bars stay with their row, the rest
    /// take spare elements; a row with no element left shows its value in the label.
    pub fn layout(&self) -> Vec<(usize, usize, Slot)> {
        let items = self.items();
        let vis: Vec<usize> = (self.top..(self.top + self.rows).min(items.len())).collect();
        let native_vis = |row: u8| vis.iter().any(|&i| matches!(items[i].kind, Kind::Native { row: r, .. } if r == row));
        let mut free: Vec<u32> = self.elems.spare.clone();
        free.extend(self.elems.pinned.iter().filter(|p| !native_vis(p.0)).map(|p| p.1));
        let mut out = Vec::new();
        for (slot, &i) in vis.iter().enumerate() {
            let s = match items[i].kind {
                Kind::Native { row, .. } => {
                    if let Some(p) = self.elems.pinned.iter().find(|p| p.0 == row) {
                        Slot::NativeText(row, p.1)
                    } else if let Some(b) = self.elems.bars.iter().find(|b| b.0 == row) {
                        Slot::Bar(row, b.1)
                    } else {
                        Slot::Nothing
                    }
                }
                _ if self.value_text(i).is_none() => Slot::Nothing,
                _ if !free.is_empty() => Slot::Text(free.remove(0)),
                _ => Slot::InLabel,
            };
            out.push((slot, i, s));
        }
        out
    }

    fn place(&self, g: &mut impl Game, id: u32, slot: usize) {
        let e = &self.elems;
        let slot_y = |s: usize| self.base(e.labels[s]).map_or(0.0, |p| p.1);
        if let (Some((x, y)), Some(&(_, home))) = (self.base(id), e.home.iter().find(|h| h.0 == id)) {
            g.set_position(id, x, y + slot_y(slot) - slot_y(home));
        }
    }

    /// Draws the page: labels, values, colors and the cursor; hides what no visible row uses.
    pub fn render(&self, g: &mut impl Game) {
        let items = self.items();
        let e = &self.elems;
        let mut used: Vec<u32> = Vec::new();
        for (slot, i, s) in self.layout() {
            let color = if i == self.sel { COLOR_SELECTED } else { COLOR_NORMAL };
            let lab = e.labels[slot];
            used.push(lab);
            let mut text = self.label(&items[i]);
            if let (Slot::InLabel, Text::Str(t), Some(v)) = (s, &text, self.value_text(i)) {
                text = Text::Str(format!("{t}  {v}"));
            }
            g.set_visible(lab, true);
            g.set_text(lab, &text);
            g.set_color(lab, color);
            match s {
                Slot::NativeText(row, id) => {
                    used.push(id);
                    self.place(g, id, slot);
                    g.set_visible(id, true);
                    g.native_value(row, 0);
                    g.set_color(id, color);
                }
                Slot::Text(id) => {
                    used.push(id);
                    self.place(g, id, slot);
                    g.set_visible(id, true);
                    g.set_text(id, &Text::Str(self.value_text(i).unwrap_or_default()));
                    g.set_color(id, color);
                }
                Slot::Bar(row, ids) => {
                    for id in ids {
                        used.push(id);
                        self.place(g, id, slot);
                        g.set_visible(id, true);
                    }
                    g.native_value(row, 0);
                }
                Slot::InLabel | Slot::Nothing => {}
            }
            if i == self.sel {
                g.set_cursor(e.cursors[slot]);
            }
        }
        // labels of empty slots and every value element no visible row uses
        let all: Vec<u32> = e.labels.iter().copied().chain(e.home.iter().map(|h| h.0)).chain(e.spare.iter().copied()).collect();
        for id in all {
            if !used.contains(&id) {
                g.set_visible(id, false);
                used.push(id);
            }
        }
        let foot = self
            .restart_pending
            .then(|| Text::Str(if self.lang == Lang::Ru { "ПРИМЕНИТСЯ ПОСЛЕ ПЕРЕЗАПУСКА" } else { "RESTART TO APPLY" }.into()));
        g.footer(foot.as_ref());
    }
}

/// Bytes of §s§ for the game's SetText. EN: ASCII. RU (language 6 of the translation, LANG_BYTE 0x171e75 == 6): the
/// translation's charmap (Translation/release/font/charmap.json, 17.11): Cyrillic letters and «»—… as one or two bytes,
/// and the Latin capitals language 6 re-points to Cyrillic glyphs (D F G I J L N Q R S U W Z) as their two-byte clones.
/// Other languages: the EU font's accented letters as 0x80 xx (Translation/ru_new/xlang.py `dec`; È ì ë ï ù û read off the
/// game's own French / Italian texts: 1ÈRE, così, Droïdes, più, coût, and Latin-1 order). Anything else outside ASCII
/// becomes '?'. No terminating NUL.
pub fn game_bytes(s: &str, lang: Lang) -> Vec<u8> {
    const ACC: &[(char, u8)] = &[
        ('¡', 0x02), ('¿', 0x0a), ('À', 0x0b), ('Á', 0x0c), ('Â', 0x0d), ('Ä', 0x0f), ('Ç', 0x12), ('È', 0x13), ('É', 0x14),
        ('Ê', 0x15), ('Ì', 0x17), ('Í', 0x18), ('Î', 0x19), ('Ñ', 0x1b), ('Ó', 0x1d), ('Ô', 0x1e), ('Ö', 0x20), ('Ù', 0x22),
        ('Ú', 0x23), ('Ü', 0x26), ('ß', 0x27), ('à', 0x28), ('á', 0x29), ('â', 0x2a), ('ä', 0x2c), ('ç', 0x2f), ('è', 0x30),
        ('é', 0x31), ('ê', 0x32), ('ë', 0x33), ('ì', 0x34), ('í', 0x35), ('î', 0x36), ('ï', 0x37), ('ñ', 0x38), ('ò', 0x39),
        ('ó', 0x3a), ('ô', 0x3b), ('ö', 0x3d), ('ù', 0x3f), ('ú', 0x40), ('û', 0x41), ('ü', 0x42), ('Œ', 0x44), ('œ', 0x45),
    ];
    const CYR: &[(char, &[u8])] = &[
        ('Б', &[0x80, 0x51]), ('Г', &[0x80, 0x52]), ('Д', &[0x80, 0x53]), ('Ж', &[0x80, 0x54]), ('З', &[0x80, 0x55]),
        ('И', &[0x80, 0x56]), ('Й', &[0x80, 0x57]), ('Л', &[0x80, 0x58]), ('П', &[0x80, 0x59]), ('Ф', &[0x80, 0x5a]),
        ('Ц', &[0x80, 0x5b]), ('Ч', &[0x80, 0x5c]), ('Ш', &[0x80, 0x5d]), ('Щ', &[0x80, 0x5e]), ('Ъ', &[0x80, 0x5f]),
        ('Ы', &[0x80, 0x60]), ('Ь', &[0x80, 0x61]), ('Э', &[0x80, 0x62]), ('Ю', &[0x80, 0x63]), ('Я', &[0x80, 0x64]),
        ('Ё', &[0x80, 0x65]), ('У', &[0x80, 0x66]), ('б', &[0x5a]), ('в', &[0x49]), ('г', &[0x80, 0x69]), ('д', &[0x55]),
        ('ж', &[0x80, 0x6b]), ('з', &[0x80, 0x6c]), ('и', &[0x46]), ('й', &[0x80, 0x6e]), ('к', &[0x4c]), ('л', &[0x4a]),
        ('м', &[0x4e]), ('н', &[0x47]), ('п', &[0x52]), ('т', &[0x44]), ('ф', &[0x80, 0x75]), ('ц', &[0x80, 0x76]),
        ('ч', &[0x80, 0x77]), ('ш', &[0x80, 0x78]), ('щ', &[0x80, 0x79]), ('ъ', &[0x80, 0x7a]), ('ы', &[0x53]),
        ('ь', &[0x57]), ('э', &[0x80, 0x7d]), ('ю', &[0x80, 0x7e]), ('я', &[0x80, 0x7f]), ('ё', &[0x80, 0x80]),
        ('у', &[0x51]), ('А', b"A"), ('В', b"B"), ('Е', b"E"), ('К', b"K"), ('М', b"M"), ('Н', b"H"), ('О', b"O"),
        ('Р', b"P"), ('С', b"C"), ('Т', b"T"), ('Х', b"X"), ('а', b"a"), ('е', b"e"), ('о', b"o"), ('р', b"p"),
        ('с', b"c"), ('х', b"x"), ('«', &[0x80, 0x05]), ('»', &[0x80, 0x09]), ('—', &[0x80, 0x49]), ('…', &[0x80, 0x4f]),
    ];
    // language 6's re-pointed Latin capitals; their real glyphs are clones after the 208 + 50 new glyphs
    const SLOTS: &str = "DFGIJLNQRSUWZ";
    let mut out = Vec::with_capacity(s.len() * 2);
    for ch in s.chars() {
        if lang == Lang::Ru {
            if let Some(&(_, b)) = CYR.iter().find(|x| x.0 == ch) {
                out.extend_from_slice(b);
                continue;
            }
            if let Some(i) = SLOTS.find(ch) {
                let c = 208 + 50 + i - 127;
                out.extend_from_slice(&[0x80 | (c >> 8) as u8, c as u8]);
                continue;
            }
        } else if let Some(&(_, b)) = ACC.iter().find(|x| x.0 == ch) {
            out.extend_from_slice(&[0x80, b]);
            continue;
        }
        out.push(if ch.is_ascii() && ch != '\0' { ch as u8 } else { b'?' });
    }
    out
}

/// Where a visible row's value goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Slot {
    /// the native row's own text element (its callback fills it)
    NativeText(u8, u32),
    /// the native row's volume bar
    Bar(u8, [u32; 3]),
    /// our text in this element
    Text(u32),
    /// no element left: "LABEL  VALUE" in the label
    InLabel,
    Nothing,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        pos: Vec<(u32, (f32, f32))>,
        visible: Vec<(u32, bool)>,
        text: Vec<(u32, Text)>,
        native: Vec<(u8, i32)>,
        cursor: Option<u32>,
        footer: Option<Text>,
    }

    impl Fake {
        /// rows 30 apart from y = 100; value elements at x 300, labels at x 50
        fn new() -> Self {
            let e = Elems::default();
            let mut f = Fake::default();
            for (s, &l) in e.labels.iter().enumerate() {
                f.pos.push((l, (50.0, 100.0 + 30.0 * s as f32)));
                f.pos.push((e.cursors[s], (20.0, 100.0 + 30.0 * s as f32)));
            }
            for &(id, s) in &e.home {
                f.pos.push((id, (300.0, 102.0 + 30.0 * s as f32)));
            }
            f
        }
        fn vis(&self, id: u32) -> bool {
            self.visible.iter().rev().find(|v| v.0 == id).is_some_and(|v| v.1)
        }
        fn y(&self, id: u32) -> f32 {
            self.pos.iter().rev().find(|p| p.0 == id).unwrap().1 .1
        }
        fn txt(&self, id: u32) -> Option<&Text> {
            self.text.iter().rev().find(|t| t.0 == id).map(|t| &t.1)
        }
    }

    impl Game for Fake {
        fn set_text(&mut self, elem: u32, text: &Text) {
            self.text.push((elem, text.clone()));
        }
        fn set_visible(&mut self, elem: u32, on: bool) {
            self.visible.push((elem, on));
        }
        fn position(&mut self, elem: u32) -> (f32, f32) {
            self.pos.iter().find(|p| p.0 == elem).map_or((0.0, 0.0), |p| p.1)
        }
        fn set_position(&mut self, elem: u32, x: f32, y: f32) {
            self.pos.push((elem, (x, y)));
        }
        fn set_color(&mut self, _: u32, _: u32) {}
        fn set_cursor(&mut self, elem: u32) {
            self.cursor = Some(elem);
        }
        fn native_value(&mut self, row: u8, dir: i32) {
            self.native.push((row, dir));
        }
        fn footer(&mut self, text: Option<&Text>) {
            self.footer = text.cloned();
        }
    }

    fn binds(n: usize) -> Vec<(String, String)> {
        (0..n).map(|i| (format!("A{i}"), format!("Б{i}"))).collect()
    }

    fn menu() -> Menu {
        Menu::new(Lang::En, 8, &binds(20), &binds(16))
    }

    #[test]
    fn scroll_down_up_and_around() {
        let mut m = menu();
        let n = m.items().len();
        assert_eq!(n, 17);
        assert!(!m.more_up() && m.more_down());
        for _ in 0..7 {
            assert_eq!(m.nav(Nav::Down), Effect::Moved);
        }
        assert_eq!((m.sel, m.top), (7, 0));
        m.nav(Nav::Down);
        assert_eq!((m.sel, m.top), (8, 1));
        for _ in 8..n - 1 {
            m.nav(Nav::Down);
        }
        assert_eq!((m.sel, m.top), (n - 1, n - 8));
        assert!(m.more_up() && !m.more_down());
        m.nav(Nav::Down); // wraps to the top
        assert_eq!((m.sel, m.top), (0, 0));
        m.nav(Nav::Up); // and back to the bottom
        assert_eq!((m.sel, m.top), (n - 1, n - 8));
        for _ in 0..7 {
            m.nav(Nav::Up);
        }
        assert_eq!((m.sel, m.top), (n - 8, n - 8));
        m.nav(Nav::Up);
        assert_eq!((m.sel, m.top), (n - 9, n - 9));
    }

    #[test]
    fn native_rows_call_their_own_callback() {
        let mut m = menu();
        let rows: Vec<u8> = m.items().iter().filter_map(|i| if let Kind::Native { row, .. } = i.kind { Some(row) } else { None }).collect();
        assert_eq!(rows, [0, 1, 2, 3, 4, 6]); // 16:9 (row 5) is gone, Help Text moved up
        for (k, &row) in rows.iter().enumerate() {
            m.sel = k;
            assert_eq!(m.nav(Nav::Right), Effect::Native { row, dir: 1 });
            assert_eq!(m.nav(Nav::Left), Effect::Native { row, dir: -1 });
        }
    }

    #[test]
    fn our_values_change_and_restart_shows() {
        let mut m = menu();
        m.set_value("brightness", 120);
        m.sel = 7;
        assert_eq!(m.nav(Nav::Right), Effect::Changed { key: "brightness", value: 125, restart: true });
        m.set_value("brightness", 200);
        assert_eq!(m.nav(Nav::Right), Effect::None); // clamped
        assert!(m.restart_pending); // brightness is a pipeline constant: restart
        m.restart_pending = false;
        m.sel = 8; // msaa: auto -> wraps backwards to 8X
        assert_eq!(m.nav(Nav::Left), Effect::Changed { key: "msaa", value: 4, restart: true });
        assert_eq!(m.value_text(8).as_deref(), Some("8X"));
        assert!(m.restart_pending);
        let mut g = Fake::new();
        m.capture_layout(&mut g);
        m.render(&mut g);
        assert_eq!(g.footer, Some(Text::Str("RESTART TO APPLY".into())));
        m.lang = Lang::Ru;
        m.render(&mut g);
        assert_eq!(g.footer, Some(Text::Str("ПРИМЕНИТСЯ ПОСЛЕ ПЕРЕЗАПУСКА".into())));
    }

    /// Every scroll position of every page: each visible row has its label in its slot, no element shows two rows,
    /// value elements sit on their row's line, bars of rows out of view are hidden, the cursor is on the selected row.
    #[test]
    fn layout_never_shares_an_element() {
        for page in [Page::Main, Page::Keyboard, Page::Gamepad] {
            let mut m = menu();
            m.page = page;
            let mut g = Fake::new();
            m.capture_layout(&mut g);
            let base = |id: u32| Fake::new().pos.iter().find(|p| p.0 == id).unwrap().1;
            for sel in 0..m.items().len() {
                m.sel = sel;
                m.fix_scroll();
                m.render(&mut g);
                let lay = m.layout();
                let mut ids: Vec<u32> = Vec::new();
                for &(slot, i, s) in &lay {
                    assert!(g.vis(m.elems.labels[slot]));
                    let vids: Vec<u32> = match s {
                        Slot::NativeText(_, id) | Slot::Text(id) => vec![id],
                        Slot::Bar(_, b) => b.to_vec(),
                        _ => vec![],
                    };
                    for id in vids {
                        assert!(!ids.contains(&id), "page {page:?} sel {sel}: {id:x} twice");
                        ids.push(id);
                        assert!(g.vis(id));
                        let want = base(id).1 + 30.0 * (slot as f32) - 30.0 * m.elems.home.iter().find(|h| h.0 == id).unwrap().1 as f32;
                        assert_eq!(g.y(id), want, "page {page:?} sel {sel} elem {id:x}");
                    }
                    if let Slot::Text(id) = s {
                        assert_eq!(g.txt(id), Some(&Text::Str(m.value_text(i).unwrap())));
                    }
                    if i == m.sel {
                        assert_eq!(g.cursor, Some(m.elems.cursors[slot]));
                    }
                }
                for (row, b) in m.elems.bars.clone() {
                    let shown = lay.iter().any(|l| matches!(l.2, Slot::Bar(r, _) if r == row));
                    assert_eq!(g.vis(b[0]), shown);
                }
            }
        }
    }

    #[test]
    fn rows_without_an_element_show_the_value_in_the_label() {
        let mut m = menu();
        m.page = Page::Keyboard; // 22 text rows, 5 text elements
        m.set_bind_text(Page::Keyboard, 7, "Q, RMB".into());
        let lay = m.layout();
        assert_eq!(lay.iter().filter(|l| matches!(l.2, Slot::Text(_))).count(), 5);
        let mut g = Fake::new();
        m.capture_layout(&mut g);
        m.sel = 7;
        m.fix_scroll();
        m.render(&mut g);
        let (slot, _, s) = m.layout().into_iter().find(|l| l.1 == 7).unwrap();
        if s == Slot::InLabel {
            assert_eq!(g.txt(m.elems.labels[slot]), Some(&Text::Str("A7  Q, RMB".into())));
        }
    }

    #[test]
    fn native_labels_are_the_games_text() {
        let m = menu();
        let mut g = Fake::new();
        let mut m = m;
        m.capture_layout(&mut g);
        m.render(&mut g);
        assert_eq!(g.txt(0x2b), Some(&Text::Msg(0x2347)));
        assert_eq!(g.txt(0x24), Some(&Text::Str("FPS COUNTER".into()))); // slot 6
        assert!(g.native.contains(&(0, 0)) && g.native.contains(&(2, 0)));
    }

    #[test]
    fn pages_capture_and_no_lockout() {
        let mut m = menu();
        m.sel = m.items().iter().position(|i| i.kind == Kind::Open(Page::Keyboard)).unwrap();
        assert_eq!(m.nav(Nav::Accept), Effect::Opened(Page::Keyboard));
        let n = m.items().len();
        assert_eq!(m.items()[n - 2].kind, Kind::Defaults);
        assert_eq!(m.items()[n - 1].kind, Kind::Back);
        // capture: other keys do nothing, Esc cancels
        assert_eq!(m.nav(Nav::Accept), Effect::Capture { page: Page::Keyboard, index: 0 });
        assert_eq!(m.value_text(0).as_deref(), Some("PRESS A KEY"));
        assert_eq!(m.nav(Nav::Down), Effect::None);
        assert_eq!(m.nav(Nav::Back), Effect::CaptureCancelled);
        // bind, then the menu waits for all keys up
        m.nav(Nav::Accept);
        m.captured("E".into());
        assert_eq!(m.nav(Nav::Down), Effect::None);
        m.released();
        assert_eq!(m.value_text(0).as_deref(), Some("E"));
        // whatever is bound, the fixed keys reach Defaults and Back
        assert_eq!(nav_from_keys(|k| k == 0x26), Some(Nav::Up));
        assert_eq!(nav_from_keys(|k| k == 0x0d), Some(Nav::Accept));
        assert_eq!(nav_from_keys(|k| k == 0x1b), Some(Nav::Back));
        assert_eq!(nav_from_pad(|b| b == "a"), Some(Nav::Accept));
        assert_eq!(nav_from_pad(|b| b == "start"), Some(Nav::Accept));
        assert_eq!(m.nav(nav_from_keys(|k| k == 0x26).unwrap()), Effect::Moved); // wraps to Back
        assert_eq!(m.nav(Nav::Up), Effect::Moved);
        assert_eq!(m.nav(Nav::Accept), Effect::Defaults(Page::Keyboard));
        assert_eq!(m.nav(Nav::Back), Effect::Opened(Page::Main));
        assert_eq!(m.items()[m.sel].kind, Kind::Open(Page::Keyboard));
        assert_eq!(m.nav(Nav::Back), Effect::Leave);
    }

    #[test]
    fn game_text_encoding() {
        assert_eq!(game_bytes("FPS COUNTER", Lang::En), b"FPS COUNTER");
        assert_eq!(game_bytes("ВКЛ", Lang::Ru), [b'B', b'K', 0x80, 0x58]);
        // F and S are Cyrillic in language 6: their Latin glyphs are the clones 0x80 0x84 / 0x80 0x8c
        assert_eq!(game_bytes("FPS", Lang::Ru), [0x80, 0x84, b'P', 0x80, 0x8c]);
        assert_eq!(game_bytes("D", Lang::Ru), [0x80, 0x83]); // first clone right after the bolt icon 0x80 0x82
        assert_eq!(game_bytes("МЕНЮ F7", Lang::Ru), [b'M', b'E', b'H', 0x80, 0x63, b' ', 0x80, 0x84, b'7']);
        assert_eq!(game_bytes("Ж", Lang::En), b"?");
        assert_eq!(game_bytes("DÉJÀ più", Lang::En), [b'D', 0x80, 0x14, b'J', 0x80, 0x0b, b' ', b'p', b'i', 0x80, 0x3f]);
    }

    #[test]
    fn seven_rows_still_work() {
        let mut m = Menu::new(Lang::Ru, 7, &binds(20), &binds(16));
        let mut g = Fake::new();
        m.capture_layout(&mut g);
        m.sel = 16;
        m.fix_scroll();
        assert_eq!(m.top, 10);
        m.render(&mut g);
        assert!(!g.vis(0x23));
        // 7 text rows, 5 text elements: the last rows carry their value in the label
        assert_eq!(g.txt(0x24), Some(&Text::Str("МЕНЮ F7  ВЫКЛ".into())));
    }
}
