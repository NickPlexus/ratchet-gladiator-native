//! Host side of the PC settings menu (SETTINGS-1): runs `pc_menu::Menu` on the game's Game Settings screen
//! (MenuAudioVisual) through the game's own functions. Not wired yet (stage B: `mod` in lib.rs, rules in cold.rs).
//!
//! Hooks (cold.rs `stub` calls these with `c.cold` already put back, as for `hud_rect`; a compiled caller reaches them
//! through `Cpu::hand` -> `cold_entry`, see rec/mod.rs):
//! - `on_init(c, pc)` at Init: the game's Init runs first, then the host reads the layout and draws its list.
//! - `on_handle_input(c, pc)` at HandleInput: the host reads the menu command itself and runs the whole list
//!   (HandleInput is the only caller of ChangeOption / ChangeValue, and the only place Cross and Right can be told
//!   apart: command 1 = Cross and 8 = Right both end in ChangeValue(false)).
//! Both answer false (the game's own code runs) when DL_PC_MENU=0, the code at `pc` is not the screen this level's
//! row of docs/settings_menu_levels.tsv describes, or the host is already inside the screen's code.
//!
//! The PC side (dl-play: settings.ini, renderer, input) talks to this through `configure`, `set_value`,
//! `set_bind_text`, `take_effects` and the capture calls; the game thread picks changes up on its next HandleInput.

use crate::cpu::Cpu;
use crate::pc_menu::{game_bytes, Effect, Game, Lang, Menu, Nav, Page, Text};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// Per-level addresses (settings_menu_levels.py output; one row per ELF, all functions at the same offsets from Init).
const TSV: &str = include_str!("../../../docs/settings_menu_levels.tsv");

/// Text buffers for our strings and two floats for GetPosition: 0x40 bytes per element and canvas. In the EE kernel
/// area that the HLE leaves unused (0x2000..0x100000; ru_font.rs holds 0x20000..0x55640). TODO stage B: confirm in a
/// run that nothing else writes 0x10000..0x14100 (the first use logs if it is not zero).
const BUF_BASE: u32 = 0x1_0000;
const BUF_ELEM: u32 = 0x40;
const BUF_CANVAS: u32 = 0x40 * BUF_ELEM;
const FLOATS: u32 = BUF_BASE + 2 * BUF_CANVAS;
/// The second copy of the screen's panel (its word = the panel's base object id; Panel::Create allocates it once, like the
/// game's own word at `panel`), one per canvas.
const PANEL2: u32 = FLOATS + 0x10;
/// Elements of the second panel are ids | PANEL2_BIT in the model.
const PANEL2_BIT: u32 = 0x100;
/// Its text value elements (the same column as the first panel's: 22 21 17 16 15).
const PANEL2_TEXT: [u32; 5] = [0x22, 0x21, 0x17, 0x16, 0x15];
/// ClearWidgets from Init (main.elf 4bbab0 - 4baad8; same code in every level, checked by its words at run time).
const CLEAR_OFF: u32 = 0xfd8;
/// Settings byte: the game's language (6 = Russian of the translation; Tools/lab/font/cyr_font.py LANG_BYTE).
const LANG_BYTE: u32 = 0x171e75;
/// Menu commands of GuiMain_GetMenuCommand(6) as HandleInput's jump table (main.elf 0x3d1ee0) uses them.
const CMD_ACCEPT: u32 = 1;
const CMD_BACK: u32 = 2;
const CMD_UP: u32 = 5; // ChangeOption(true)
const CMD_DOWN: u32 = 6; // ChangeOption(false)
const CMD_LEFT: u32 = 7; // ChangeValue(true): callback(-1)
const CMD_RIGHT: u32 = 8; // ChangeValue(false): callback(+1)
const CMD_CANCEL: u32 = 13; // SystemCancel
/// GuiMain_PlaySound ids the screen's own callbacks use for a changed value.
const SOUND_CHANGE: u32 = 0x10;

#[derive(Clone, Debug, Default)]
pub struct Addrs {
    pub init: u32,
    pub handle_input: u32,
    pub system_cancel: u32,
    pub get_current_canvas: u32,
    pub element: u32,
    pub set_text: u32,
    pub set_visibility: u32,
    pub set_position: u32,
    pub get_position: u32,
    pub set_color: u32,
    pub set_cursor_target: u32,
    pub get_menu_command: u32,
    pub pop_screen: u32,
    pub play_sound: u32,
    pub sound_core_play: u32,
    pub sound_update: u32,
    pub msg_string: u32,
    pub panel: u32,
    pub panel_create: u32,
    pub set_canvas_layer: u32,
    pub table: u32,
    pub footer_buf: u32,
}

/// All TSV rows (levels with the same addresses repeat; that is fine).
pub fn levels() -> Vec<Addrs> {
    let mut lines = TSV.lines();
    let Some(head) = lines.next() else { return Vec::new() };
    let cols: Vec<&str> = head.split('\t').collect();
    let mut out = Vec::new();
    for l in lines {
        let f: Vec<&str> = l.split('\t').collect();
        let get = |name: &str| -> Option<u32> {
            let i = cols.iter().position(|c| *c == name)?;
            u32::from_str_radix(f.get(i)?.trim(), 16).ok()
        };
        let row = (|| {
            Some(Addrs {
                init: get("Init")?,
                handle_input: get("HandleInput")?,
                system_cancel: get("SystemCancel")?,
                get_current_canvas: get("GetCurrentCanvas")?,
                element: get("Element")?,
                set_text: get("SetText")?,
                set_visibility: get("SetVisibility")?,
                set_position: get("SetPosition")?,
                get_position: get("GetPosition")?,
                set_color: get("SetColor")?,
                set_cursor_target: get("SetCursorTarget")?,
                get_menu_command: get("GetMenuCommand")?,
                pop_screen: get("PopScreen")?,
                play_sound: get("PlaySound")?,
                sound_core_play: get("sound_CorePlay")?,
                sound_update: get("sound_Update")?,
                msg_string: get("msg_string")?,
                panel: get("panel")?,
                panel_create: get("PanelCreate")?,
                set_canvas_layer: get("SetCanvasLayer")?,
                table: get("table")?,
                footer_buf: get("footer_buf")?,
            })
        })();
        if let Some(a) = row {
            out.push(a);
        }
    }
    out
}

/// The pcs to hook (stage B: stub bits + rules): every level's Init and HandleInput, without repeats.
pub fn hook_pcs() -> Vec<u32> {
    let mut v: Vec<u32> = levels().iter().flat_map(|a| [a.init, a.handle_input, a.init + CLEAR_OFF]).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// On with DL_USER_SETTINGS=1 (Play.bat / Latest.bat) or DL_PC_MENU=1; DL_PC_MENU=0 always off. Replays and test runs
/// without either keep the game's own screen (and its instruction counts).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = |n: &str| std::env::var(n).ok();
        match v("DL_PC_MENU").as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => v("DL_USER_SETTINGS").as_deref() == Some("1"),
        }
    })
}

fn levels_cached() -> &'static [Addrs] {
    static L: std::sync::OnceLock<Vec<Addrs>> = std::sync::OnceLock::new();
    L.get_or_init(levels)
}

/// `pc` is one of `hook_pcs` (cheap: the stub path asks this for every hooked pc).
pub fn is_hook(pc: u32) -> bool {
    static S: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    S.get_or_init(hook_pcs).binary_search(&pc).is_ok()
}

/// Entry from `cold::stub`: Init, HandleInput or ClearWidgets of the screen at `pc` (false: the game's own code runs).
pub fn on_hook(c: &mut Cpu, pc: u32) -> bool {
    let Some(a) = addrs_at(c, pc) else { return false };
    if a.init == pc {
        on_init(c, pc)
    } else if a.handle_input == pc {
        on_handle_input(c, pc)
    } else {
        on_clear(c, &a);
        false
    }
}

/// The game's ClearWidgets (`jal ClearCanvasLayer; li a0, 0xf`): its target, if the words are that.
fn clear_canvas_layer(c: &mut Cpu, a: &Addrs) -> Option<u32> {
    let p = a.init + CLEAR_OFF;
    let j = c.mem.fetch(p + 8);
    (c.mem.fetch(p) == 0x27bd_fff0 && c.mem.fetch(p + 0xc) == 0x2404_000f && j >> 26 == 3).then(|| ((j & 0x03ff_ffff) << 2) | (p & 0xf000_0000))
}

/// The screen goes away (its ClearWidgets clears layer 0xf): our second panel's layer goes with it.
fn on_clear(c: &mut Cpu, a: &Addrs) {
    let Some(clear) = clear_canvas_layer(c, a) else { return };
    let layers: Vec<u32> = with(|s| s.layers.iter_mut().filter_map(Option::take).collect());
    if layers.is_empty() {
        return;
    }
    let pc = c.pc;
    hosted(c, pc, |c, ra| {
        for l in layers {
            c.s(4, l as u64);
            c.s(31, ra as u64);
            if !crate::hs::call(c, clear, ra) {
                break;
            }
        }
        false
    });
}

fn jal_to(c: &mut Cpu, at: u32, target: u32) -> bool {
    let w = c.mem.fetch(at);
    w >> 26 == 3 && ((w & 0x03ff_ffff) << 2) | (at & 0xf000_0000) == target
}

/// The level row whose Init (or HandleInput) is `pc` and whose code in RAM is that screen: Init +0x18 calls
/// GetCurrentCanvas, Init +0x34 CreateWidgets... checked by the jal words at fixed offsets (a level overlay with other
/// code at the same address fails them).
fn addrs_at(c: &mut Cpu, pc: u32) -> Option<Addrs> {
    for a in levels_cached() {
        if a.init != pc && a.handle_input != pc && a.init + CLEAR_OFF != pc {
            continue;
        }
        if jal_to(c, a.init + 0x18, a.get_current_canvas)
            && jal_to(c, a.init + 0x60, a.element)
            && jal_to(c, a.handle_input + 0x18, a.get_menu_command)
            && jal_to(c, a.handle_input + 0x50, a.pop_screen)
        {
            return Some(a.clone());
        }
    }
    None
}

#[derive(Default)]
struct Shared {
    keys: Vec<(String, String)>,
    pad: Vec<(String, String)>,
    values: Vec<(&'static str, i32)>,
    bind_text: Vec<(Page, usize, String)>,
    effects: Vec<Effect>,
    /// a value or text changed on the PC side: redraw on the next HandleInput
    dirty: bool,
    capture_end: Option<Option<String>>,
    released: bool,
    capturing: bool,
    /// one menu per canvas (split screen: 0 and 1)
    menus: [Option<Menu>; 2],
    /// canvas layer of the second panel, per canvas
    layers: [Option<u32>; 2],
    /// the screen's Init did not come back to the host: its list is built at the first HandleInput, per canvas
    late: [bool; 2],
    /// a "restart" value changed in this run (the footer says so on later visits too)
    restart: bool,
    logged: bool,
}

static SHARED: Mutex<Option<Shared>> = Mutex::new(None);
/// Inside the screen's own code (the game's Init, a callback): nested hook entries run plain.
static BUSY: AtomicBool = AtomicBool::new(false);
/// HandleInput runs of the list (dl-play: the list is on screen while this moves).
static INPUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn input_count() -> u64 {
    INPUTS.load(Ordering::Relaxed)
}

fn with<R>(f: impl FnOnce(&mut Shared) -> R) -> R {
    let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Shared::default))
}

/// Binding row labels (EN, RU) of the keyboard and gamepad pages (dl-play: input_map::ACTIONS / PS2 names).
pub fn configure(keys: Vec<(String, String)>, pad: Vec<(String, String)>) {
    with(|s| {
        s.keys = keys;
        s.pad = pad;
    });
}

/// A value from the settings (see pc_menu: Choice index, Toggle 0/1, Range number).
pub fn set_value(key: &'static str, v: i32) {
    with(|s| {
        match s.values.iter_mut().find(|x| x.0 == key) {
            Some(x) => x.1 = v,
            None => s.values.push((key, v)),
        }
        for m in s.menus.iter_mut().flatten() {
            m.set_value(key, v);
        }
        s.dirty = true;
    });
}

pub fn set_bind_text(page: Page, index: usize, text: String) {
    with(|s| {
        s.bind_text.retain(|b| !(b.0 == page && b.1 == index));
        s.bind_text.push((page, index, text.clone()));
        for m in s.menus.iter_mut().flatten() {
            m.set_bind_text(page, index, text.clone());
        }
        s.dirty = true;
    });
}

/// What the player did since the last call (Changed, Defaults, Capture...), for dl-play to apply and save.
pub fn take_effects() -> Vec<Effect> {
    with(|s| std::mem::take(&mut s.effects))
}

/// A binding row waits for a key: dl-play gives the game a neutral pad and watches the keys itself.
pub fn capturing() -> bool {
    with(|s| s.capturing)
}

/// The key was bound (`Some(new value text)`) or the capture was cancelled with Esc / B (`None`).
pub fn capture_done(text: Option<String>) {
    with(|s| {
        s.capture_end = Some(text);
        s.capturing = false;
    });
}

/// Every key and button is up again after a binding.
pub fn released() {
    with(|s| s.released = true);
}

/// The menu is on screen (some canvas has one).
pub fn active() -> bool {
    with(|s| s.menus.iter().any(Option::is_some))
}

/// Calls into the game for one hook run; a call that does not come back stops the rest (`ok` false).
struct Ctx<'a> {
    c: &'a mut Cpu,
    a: &'a Addrs,
    ra: u32,
    canvas: u32,
    lang: Lang,
    ok: bool,
}

impl Ctx<'_> {
    fn call(&mut self, f: u32, args: &[u32], fargs: &[f32]) -> u32 {
        if !self.ok {
            return 0;
        }
        for (i, &v) in args.iter().enumerate() {
            self.c.s(4 + i, v as i32 as i64 as u64);
        }
        for (i, &x) in fargs.iter().enumerate() {
            self.c.f[12 + i] = x.to_bits();
        }
        self.c.s(31, self.ra as u64);
        if !crate::hs::call(self.c, f, self.ra) {
            self.ok = false;
            return 0;
        }
        self.c.g(2) as u32
    }

    fn elem(&mut self, id: u32) -> u32 {
        let f = self.a.element;
        let p = if id & PANEL2_BIT != 0 { PANEL2 + 4 * (self.canvas & 1) } else { self.a.panel };
        self.call(f, &[p, id & 0xff], &[])
    }

    fn buf(&self, id: u32) -> u32 {
        // the second panel's text elements (0x15..0x22) use slots 0x30.. (the first panel's ids stop at 0x2b)
        let slot = if id & PANEL2_BIT != 0 { 0x30 + ((id & 0xff) - 0x15) } else { id & 0x3f };
        BUF_BASE + (self.canvas & 1) * BUF_CANVAS + (slot & 0x3f) * BUF_ELEM
    }

    /// A second copy of the screen's panel on a free canvas layer, everything hidden but its 5 text value elements: the
    /// first panel has only 5 for 8 rows. Some(layer) or None (no free layer: values that do not fit go in the label).
    fn second_panel(&mut self) -> Option<u32> {
        let w = PANEL2 + 4 * (self.canvas & 1);
        let (create, set_layer) = (self.a.panel_create, self.a.set_canvas_layer);
        self.call(create, &[w, 0x25, u32::MAX], &[]);
        let id = self.c.mem.rd32(w);
        if !self.ok || id == 0 {
            return None;
        }
        let hex = |n: &str| std::env::var(n).ok().map(|v| v.split(',').filter_map(|x| u32::from_str_radix(x.trim(), 16).ok()).collect::<Vec<u32>>());
        let first = hex("DL_PC_MENU_LAYER").unwrap_or_default();
        let layer = first.into_iter().chain((0x10..=0x22u32).rev()).find(|&l| self.call(set_layer, &[l, id], &[]) != 0)?;
        // test knobs: DL_PC_MENU_P2_KEEP=hex ids left as the game made them (default: the panel's root 0 and the text
        // values); DL_PC_MENU_P2_KEEP=all hides nothing
        let keep_all = std::env::var("DL_PC_MENU_P2_KEEP").is_ok_and(|v| v == "all");
        let keep = hex("DL_PC_MENU_P2_KEEP").filter(|k| !k.is_empty()).unwrap_or_else(|| [0u32].into_iter().chain(PANEL2_TEXT).collect());
        if !keep_all {
            for e in (0..0x2cu32).filter(|e| !keep.contains(e)) {
                self.set_visible(e | PANEL2_BIT, false);
            }
        }
        Some(layer)
    }

    fn put_str(&mut self, at: u32, s: &str) {
        let mut b = game_bytes(s, self.lang);
        b.truncate(BUF_ELEM as usize - 1);
        // a two-byte code cut in half would swallow the NUL
        if b.last().is_some_and(|&x| x == 0x80) {
            b.pop();
        }
        b.push(0);
        for (i, &x) in b.iter().enumerate() {
            self.c.mem.wr8(at + i as u32, x);
        }
    }

    fn text_ptr(&mut self, id: u32, t: &Text) -> u32 {
        match t {
            Text::Msg(m) => {
                let f = self.a.msg_string;
                self.call(f, &[*m], &[])
            }
            Text::Str(s) => {
                let at = self.buf(id);
                self.put_str(at, s);
                at
            }
        }
    }
}

impl Game for Ctx<'_> {
    fn set_text(&mut self, elem: u32, text: &Text) {
        let p = self.text_ptr(elem, text);
        let h = self.elem(elem);
        let f = self.a.set_text;
        self.call(f, &[h, p], &[]);
    }
    fn set_visible(&mut self, elem: u32, on: bool) {
        let h = self.elem(elem);
        let f = self.a.set_visibility;
        self.call(f, &[h, on as u32], &[]);
    }
    fn position(&mut self, elem: u32) -> (f32, f32) {
        let h = self.elem(elem);
        let f = self.a.get_position;
        self.c.mem.wr32(FLOATS, 0);
        self.c.mem.wr32(FLOATS + 4, 0);
        self.call(f, &[h, FLOATS, FLOATS + 4], &[]);
        (f32::from_bits(self.c.mem.rd32(FLOATS)), f32::from_bits(self.c.mem.rd32(FLOATS + 4)))
    }
    fn set_position(&mut self, elem: u32, x: f32, y: f32) {
        let h = self.elem(elem);
        let f = self.a.set_position;
        self.call(f, &[h], &[x, y]);
    }
    fn set_color(&mut self, elem: u32, rgba: u32) {
        let h = self.elem(elem);
        let f = self.a.set_color;
        self.call(f, &[h, rgba], &[]);
    }
    fn set_cursor(&mut self, elem: u32) {
        let h = self.elem(elem);
        let (f, cv) = (self.a.set_cursor_target, self.canvas);
        self.call(f, &[cv, 0, h, 0], &[]);
    }
    fn native_value(&mut self, row: u8, dir: i32) {
        let cb = self.c.mem.rd32(self.a.table + row as u32 * 0x14 + 0x10);
        self.call(cb, &[dir as u32], &[]);
    }
    fn footer(&mut self, text: Option<&Text>) {
        // the game's footer text stays in its sprintf buffer (CreateWidgets), so None puts that back
        let p = match text {
            Some(t) => self.text_ptr(0x13, t),
            None => self.a.footer_buf,
        };
        let h = self.elem(0x13);
        let f = self.a.set_text;
        self.call(f, &[h, p], &[]);
    }
}

/// Runs `f` with all GPRs and interrupts put back afterwards (the screen's functions return nothing). `f` true: the
/// hook is done, the PC is the hook's return address; false: the PC is `pc` again, so the game's own function runs.
fn hosted(c: &mut Cpu, pc: u32, f: impl FnOnce(&mut Cpu, u32) -> bool) -> bool {
    let regs: Vec<u64> = (0..32).map(|r| c.g(r)).collect();
    let ra = regs[31] as u32;
    let eie = c.cp0[12] & 0x1_0000;
    c.cp0[12] &= !0x1_0000;
    let done = f(c, ra);
    c.cp0[12] |= eie;
    for (r, &v) in regs.iter().enumerate() {
        c.s(r, v);
    }
    let to = if done { ra } else { pc };
    c.pc = to;
    c.npc = to.wrapping_add(4);
    done
}

fn rows() -> usize {
    std::env::var("DL_PC_MENU_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
}

/// Builds and draws the list on the screen the game's Init made (`x.canvas` set). None: a call into the game failed.
fn build(x: &mut Ctx, pc: u32) -> Option<Menu> {
    let a = x.a.clone();
    let lang = x.lang;
    let (keys, pad, values, binds, first, restart) = with(|s| {
        let first = !s.logged;
        s.logged = true;
        (s.keys.clone(), s.pad.clone(), s.values.clone(), s.bind_text.clone(), first, s.restart)
    });
    if first {
        let z = (0..BUF_CANVAS * 2 / 4).filter(|i| x.c.mem.rd32(BUF_BASE + i * 4) != 0).count();
        if z != 0 {
            eprintln!("pc-menu: WARNING {z} non-zero words in the buffer area {BUF_BASE:x}");
        }
    }
    let mut m = Menu::new(lang, rows(), &keys, &pad);
    m.restart_pending = restart;
    for (k, v) in values {
        m.set_value(k, v);
    }
    for (p, i, t) in binds {
        m.set_bind_text(p, i, t);
    }
    BUSY.store(true, Ordering::Relaxed);
    // a panel of an earlier visit to this screen that nobody cleared
    if let Some(old) = with(|s| s.layers[x.canvas as usize].take()) {
        if let Some(clear) = clear_canvas_layer(x.c, &a) {
            x.call(clear, &[old], &[]);
        }
    }
    if std::env::var("DL_PC_MENU_PANEL2").map_or(true, |v| v != "0") {
        if let Some(layer) = x.second_panel() {
            with(|s| s.layers[x.canvas as usize] = Some(layer));
            for (k, &id) in PANEL2_TEXT.iter().enumerate() {
                let home = m.elems.home.iter().find(|h| h.0 == id).map(|h| h.1).unwrap_or(k);
                m.elems.spare.push(id | PANEL2_BIT);
                m.elems.home.push((id | PANEL2_BIT, home));
            }
            eprintln!("pc-menu: second panel on layer {layer:x}");
        }
    }
    m.capture_layout(&mut *x);
    if first || std::env::var_os("DL_PC_MENU_PROBE").is_some() {
        // stage B check: where the game put every element of the panel (0x25 of them), the 8th row and spares included
        let pos: Vec<String> = (0..0x25).map(|id| { let (px, py) = x.position(id); format!("{id:x}:{px:.3},{py:.3}") }).collect();
        eprintln!("pc-menu: init {pc:x} canvas {} lang {lang:?} elements {}", x.canvas, pos.join(" "));
    }
    m.render(&mut *x);
    BUSY.store(false, Ordering::Relaxed);
    x.ok.then_some(m)
}

/// Init: the game builds the screen, then the host takes it over.
pub fn on_init(c: &mut Cpu, pc: u32) -> bool {
    if !enabled() || BUSY.load(Ordering::Relaxed) {
        return false;
    }
    let Some(a) = addrs_at(c, pc) else { return false };
    // the canvas this screen opens on: a list left there by an earlier visit must not drive the new one
    let mut canvas = 0usize;
    hosted(c, pc, |c, ra| {
        let mut x = Ctx { c, a: &a, ra, canvas: 0, lang: Lang::En, ok: true };
        let f = a.get_current_canvas;
        canvas = (x.call(f, &[], &[]) & 1) as usize;
        false
    });
    with(|s| {
        s.menus[canvas] = None;
        s.late[canvas] = false;
    });
    let ra = c.g(31) as u32;
    BUSY.store(true, Ordering::Relaxed);
    let back = crate::hs::call(c, pc, ra);
    BUSY.store(false, Ordering::Relaxed);
    if !back {
        // the game's Init was cut short (a vblank unwound the call): it finishes later on its own, so the list is built at
        // the screen's first HandleInput instead
        with(|s| s.late[canvas] = true);
        eprintln!("pc-menu: init {pc:x} canvas {canvas} did not come back: list built at the first HandleInput");
        return true;
    }
    hosted(c, pc, |c, ra| {
        let lang = if c.mem.rd8(LANG_BYTE) == 6 { Lang::Ru } else { Lang::En };
        let mut x = Ctx { c, a: &a, ra, canvas: 0, lang, ok: true };
        let f = a.get_current_canvas;
        x.canvas = x.call(f, &[], &[]) & 1;
        let m = build(&mut x, pc);
        let canvas = x.canvas as usize;
        if m.is_none() {
            // one of our calls into the game was unwound (vblank): the list is not there, try again at HandleInput
            eprintln!("pc-menu: init {pc:x} canvas {canvas}: building the list was cut short, retried at HandleInput");
        }
        with(|s| {
            s.late[canvas] = m.is_none();
            s.menus[canvas] = m;
        });
        // the game's Init has run either way: back to its caller
        true
    });
    true
}

/// HandleInput: the host reads the command and runs the list.
pub fn on_handle_input(c: &mut Cpu, pc: u32) -> bool {
    if !enabled() || BUSY.load(Ordering::Relaxed) {
        return false;
    }
    let Some(a) = addrs_at(c, pc) else { return false };
    // the Progressive Scan countdown dialog: the game's HandleInput does nothing then either
    let gp = c.g(28) as u32;
    if c.mem.rd8(gp.wrapping_sub(0x6085)) != 0 {
        return false;
    }
    // no list anywhere, and none waiting for its late build: the game's own screen
    if !active() && !with(|s| s.late.iter().any(|&l| l)) {
        return false;
    }
    INPUTS.fetch_add(1, Ordering::Relaxed);
    hosted(c, pc, |c, ra| {
        let lang = if c.mem.rd8(LANG_BYTE) == 6 { Lang::Ru } else { Lang::En };
        let mut x = Ctx { c, a: &a, ra, canvas: 0, lang, ok: true };
        let f = a.get_current_canvas;
        let canvas = (x.call(f, &[], &[]) & 1) as usize;
        x.canvas = canvas as u32;
        let Some(mut m) = with(|s| s.menus[canvas].take()) else {
            // Init was cut short: the game finished it since, so the list is built now (this input is not read)
            if with(|s| s.late[canvas]) {
                let m = build(&mut x, pc);
                // one retry only: if it is cut short again the game's own list stays (never a screen without input)
                if m.is_some() {
                    eprintln!("pc-menu: list built late at HandleInput {pc:x} canvas {canvas}");
                } else {
                    eprintln!("pc-menu: late build at {pc:x} canvas {canvas} cut short too: the game's own list stays");
                }
                with(|s| {
                    s.late[canvas] = false;
                    s.menus[canvas] = m;
                });
                return true;
            }
            // no list on this canvas (its Init ran without the host): the game's own HandleInput
            return false;
        };
        BUSY.store(true, Ordering::Relaxed);
        // PC side first: capture over, keys released, new values
        let (end, rel, dirty) = with(|s| (s.capture_end.take(), std::mem::take(&mut s.released), std::mem::take(&mut s.dirty)));
        let mut redraw = dirty;
        match end {
            Some(Some(t)) => {
                m.captured(t);
                redraw = true;
            }
            Some(None) => {
                m.nav(Nav::Back);
                redraw = true;
            }
            None => {}
        }
        if rel {
            m.released();
        }
        let f = a.get_menu_command;
        let cmd = x.call(f, &[6], &[]);
        let nav = match cmd {
            CMD_ACCEPT => Some(Nav::Accept),
            CMD_BACK => Some(Nav::Back),
            CMD_UP => Some(Nav::Up),
            CMD_DOWN => Some(Nav::Down),
            CMD_LEFT => Some(Nav::Left),
            CMD_RIGHT => Some(Nav::Right),
            CMD_CANCEL => {
                let f = a.system_cancel;
                x.call(f, &[], &[]);
                None
            }
            _ => None,
        };
        let mut keep = true;
        if let Some(n) = nav {
            let e = m.nav(n);
            match &e {
                Effect::Moved => {
                    let (p, u) = (a.sound_core_play, a.sound_update);
                    x.call(p, &[0, 0, 0], &[]);
                    x.call(u, &[], &[]);
                }
                Effect::Native { row, dir } => x.native_value(*row, *dir),
                Effect::Changed { .. } | Effect::Opened(_) | Effect::Defaults(_) => {
                    let p = a.play_sound;
                    x.call(p, &[SOUND_CHANGE], &[]);
                }
                Effect::Capture { .. } => with(|s| s.capturing = true),
                Effect::CaptureCancelled => with(|s| s.capturing = false),
                Effect::Leave => {
                    if let (Some(l), Some(clear)) = (with(|s| s.layers[canvas].take()), clear_canvas_layer(x.c, &a)) {
                        x.call(clear, &[l], &[]);
                    }
                    let p = a.pop_screen;
                    x.call(p, &[canvas as u32], &[]);
                    keep = false;
                }
                Effect::None => {}
            }
            if !matches!(e, Effect::None | Effect::Moved | Effect::Native { .. } | Effect::Leave) {
                let r = matches!(e, Effect::Changed { restart: true, .. });
                with(|s| {
                    s.restart |= r;
                    s.effects.push(e.clone())
                });
            }
            redraw |= !matches!(e, Effect::None | Effect::Leave);
        }
        if keep && redraw {
            m.render(&mut x);
        }
        BUSY.store(false, Ordering::Relaxed);
        let ok = x.ok;
        with(|s| s.menus[canvas] = (keep && ok).then_some(m));
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_level_row_parses() {
        let l = levels();
        assert_eq!(l.len(), 48);
        let m = &l[0];
        assert_eq!((m.init, m.handle_input, m.element, m.set_text, m.panel, m.table), (0x4baad8, 0x4bb6a0, 0x4a2798, 0x5062d0, 0x2218e0, 0x3d95a0));
        assert_eq!((m.set_position, m.get_position, m.sound_update, m.footer_buf), (0x5052d0, 0x5055e8, 0x4e17b8, 0x30a460));
        // the screen's call sites the host checks sit at the same offsets in every level
        assert!(l.iter().all(|a| a.handle_input - a.init == 0xbc8 && a.system_cancel - a.init == 0xc68));
        assert_eq!(hook_pcs().len(), 2 * 15);
    }
}
