//! On-screen counters: a few short text lines drawn on the CPU with a 5x7 pixel font into a small picture that
//! `Hw::present_window` copies into the window's top-right corner (`Hw::osd`). Only the characters the counters use.

/// 5x7 glyphs, one byte per row, bit 4 = leftmost column.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
        '3' => [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'D' => [0x1e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1e],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        // the debug menu (dbg_menu.rs)
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        _ => [0; 7],
    }
}

/// Text lines (text, colour as 0..255 RGB) at `scale` screen pixels per font pixel, on a dark box: (width, height, RGBA
/// as half floats in the game target's 0..255 scale, the format `Hw::present_window` reads).
pub fn render(lines: &[(String, [f32; 3])], scale: u32) -> (u32, u32, Vec<u16>) {
    if lines.first().is_some_and(|l| l.0 == MENU_MARK) {
        if let Some(pic) = menu_picture(scale) {
            CENTER.store(true, Relaxed);
            return pic;
        }
        CENTER.store(false, Relaxed);
        return render_lines(&lines[1..], scale);
    }
    CENTER.store(false, Relaxed);
    render_lines(lines, scale)
}

fn render_lines(lines: &[(String, [f32; 3])], scale: u32) -> (u32, u32, Vec<u16>) {
    let s = scale.max(1);
    let (cw, ch, pad) = (6 * s, 9 * s, 3 * s);
    let cols = lines.iter().map(|l| l.0.chars().count() as u32).max().unwrap_or(0);
    let (w, h) = (cols * cw + 2 * pad - s, lines.len() as u32 * ch + 2 * pad - 2 * s);
    let mut px = vec![[10.0f32, 10.0, 12.0, 255.0]; (w * h) as usize];
    for (row, (text, color)) in lines.iter().enumerate() {
        for (col, c) in text.chars().enumerate() {
            let g = glyph(c);
            let (x0, y0) = (pad + col as u32 * cw, pad + row as u32 * ch);
            for (gy, bits) in g.iter().enumerate() {
                for gx in 0..5u32 {
                    if bits >> (4 - gx) & 1 == 0 {
                        continue;
                    }
                    for dy in 0..s {
                        for dx in 0..s {
                            let (x, y) = (x0 + gx * s + dx, y0 + gy as u32 * s + dy);
                            px[(y * w + x) as usize] = [color[0], color[1], color[2], 255.0];
                        }
                    }
                }
            }
        }
    }
    let half = px.iter().flatten().map(|&v| half_of(v)).collect();
    (w, h, half)
}

/// An integer 0..255 (or any value exact in half precision) as an IEEE half float.
fn half_of(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let b = v.to_bits();
    ((((b >> 23) & 0xff) - 127 + 15) << 10 | ((b >> 13) & 0x3ff)) as u16
}

// ---- F7 debug menu picture (dbg_menu.rs in dl-play) ----
//
// Drawn on the CPU like the counters, but centred, alpha-blended (Hw: premultiplied "over") and in the look of the
// game's own menus (vendor / equipment screens): dark red panel, grey bevelled frame, red lines and corner brackets
// outside, a title bar, list rows, the selected row as a red gradient with a white frame and white corner marks,
// button hints at the bottom. Text uses the game's font, read from its RAM by dbg_menu (no asset files).

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// One glyph of the game's font: 4-bit coverage (0..=15), atlas pixels.
#[derive(Clone, Default)]
pub struct Glyph {
    pub w: u32,
    pub h: u32,
    pub a: Vec<u8>,
}

/// The game's font as dbg_menu read it from RAM: glyphs by the game's glyph index, characters mapped to them.
pub struct GameFont {
    pub glyphs: Vec<Glyph>,
    pub map: std::collections::HashMap<char, usize>,
    /// Height of the tallest letter cell (atlas pixels).
    pub cell: u32,
}

#[derive(Clone, PartialEq, Debug)]
pub struct MenuView {
    pub title: String,
    /// (label, value) of every item; `top`..`top + visible` are shown.
    pub rows: Vec<(String, String)>,
    pub sel: usize,
    pub top: usize,
    pub visible: usize,
    pub status: Option<String>,
    pub footer: String,
    pub select: String,
    pub back: String,
}

/// Set by dbg_menu while the menu is open: (generation, view, font). The generation changes with the view.
pub static MENU: Mutex<Option<(u64, MenuView, Arc<GameFont>)>> = Mutex::new(None);
/// The first line text that asks `render` for the menu picture (the lines after it are the plain fallback).
pub const MENU_MARK: &str = "\u{1}dbg-menu";
/// The last picture `render` made is the menu: Hw centres it and blends it.
pub static CENTER: AtomicBool = AtomicBool::new(false);
static CACHE: Mutex<Option<(u64, u32, (u32, u32, Vec<u16>))>> = Mutex::new(None);

/// Where the OSD picture goes in a w x h window: the menu centred, the counters in the top-right corner.
pub fn place(w: u32, h: u32, ow: u32, oh: u32) -> (f32, f32) {
    if CENTER.load(Relaxed) {
        ((w.saturating_sub(ow) / 2) as f32, (h.saturating_sub(oh) / 2) as f32)
    } else {
        (w.saturating_sub(ow + 8) as f32, 8.0)
    }
}

type Rgba = [f32; 4];

/// A canvas in menu units (1 unit = 1 pixel of a 448-line PS2 picture), premultiplied RGBA 0..255.
struct Canvas {
    w: u32,
    h: u32,
    s: f32,
    px: Vec<Rgba>,
}

impl Canvas {
    fn blend(&mut self, x: i32, y: i32, c: [f32; 3], a: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || a <= 0.0 {
            return;
        }
        let d = &mut self.px[(y as u32 * self.w + x as u32) as usize];
        let a = a.min(1.0);
        for k in 0..3 {
            d[k] = c[k] * a + d[k] * (1.0 - a);
        }
        d[3] = 255.0 * a + d[3] * (1.0 - a);
    }

    /// Every pixel whose centre is in the unit rectangle (x, y, w, h) and passes `inside` (unit coordinates).
    fn fill(&mut self, r: [f32; 4], mut color: impl FnMut(f32, f32) -> Option<([f32; 3], f32)>) {
        let s = self.s;
        let (x0, y0) = ((r[0] * s).floor() as i32, (r[1] * s).floor() as i32);
        let (x1, y1) = (((r[0] + r[2]) * s).ceil() as i32, ((r[1] + r[3]) * s).ceil() as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                let (ux, uy) = ((px as f32 + 0.5) / s, (py as f32 + 0.5) / s);
                if ux < r[0] || uy < r[1] || ux >= r[0] + r[2] || uy >= r[1] + r[3] {
                    continue;
                }
                if let Some((c, a)) = color(ux, uy) {
                    self.blend(px, py, c, a);
                }
            }
        }
    }

    fn rect(&mut self, r: [f32; 4], c: [f32; 3], a: f32) {
        self.fill(r, |_, _| Some((c, a)));
    }

    /// A rectangle with its four corners cut at 45 degrees by `cut` units.
    fn bevel(&mut self, r: [f32; 4], cut: f32, mut color: impl FnMut(f32, f32) -> ([f32; 3], f32)) {
        self.fill(r, |x, y| {
            let (dx, dy) = ((x - r[0]).min(r[0] + r[2] - x), (y - r[1]).min(r[1] + r[3] - y));
            (dx + dy >= cut).then(|| color(x, y))
        });
    }

    /// Text at (x, top y) in units, `k` units per atlas pixel. Returns the width in units.
    fn text(&mut self, f: &GameFont, t: &str, x: f32, y: f32, k: f32, c: [f32; 3], draw: bool) -> f32 {
        let mut pen = x;
        for ch in t.chars() {
            let Some(g) = f.map.get(&ch).and_then(|&i| f.glyphs.get(i)).filter(|g| g.w > 0) else {
                pen += f.cell as f32 * 0.3 * k;
                continue;
            };
            if draw {
                let s = self.s;
                let (gx, gy, gw, gh) = (pen, y, g.w as f32 * k, g.h as f32 * k);
                for py in (gy * s).floor() as i32..((gy + gh) * s).ceil() as i32 {
                    for px in (gx * s).floor() as i32..((gx + gw) * s).ceil() as i32 {
                        // bilinear coverage at the pixel centre
                        let ax = ((px as f32 + 0.5) / s - gx) / k - 0.5;
                        let ay = ((py as f32 + 0.5) / s - gy) / k - 0.5;
                        let at = |ix: i32, iy: i32| -> f32 {
                            if ix < 0 || iy < 0 || ix >= g.w as i32 || iy >= g.h as i32 { 0.0 } else { g.a[(iy as u32 * g.w + ix as u32) as usize] as f32 / 15.0 }
                        };
                        let (fx, fy) = (ax.floor(), ay.floor());
                        let (tx, ty) = (ax - fx, ay - fy);
                        let (ix, iy) = (fx as i32, fy as i32);
                        let a = at(ix, iy) * (1.0 - tx) * (1.0 - ty) + at(ix + 1, iy) * tx * (1.0 - ty) + at(ix, iy + 1) * (1.0 - tx) * ty + at(ix + 1, iy + 1) * tx * ty;
                        self.blend(px, py, c, a);
                    }
                }
            }
            pen += (g.w + 1) as f32 * k;
        }
        pen - x
    }

    /// A pad button symbol in a dark disc, centre (cx, cy), radius r units: cross (blue) or circle (red).
    fn button(&mut self, cx: f32, cy: f32, r: f32, cross: bool) {
        self.fill([cx - r, cy - r, 2.0 * r, 2.0 * r], |x, y| {
            let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            if d > r {
                return None;
            }
            let rim = d > r - 0.9;
            let sym = if cross {
                let (u, v) = (x - cx, y - cy);
                ((u - v).abs() < 1.1 || (u + v).abs() < 1.1) && u.abs() < r * 0.5 && v.abs() < r * 0.5
            } else {
                (d - r * 0.45).abs() < 0.8
            };
            Some(if rim { ([120.0, 120.0, 120.0], 1.0) } else if sym { (if cross { [140.0, 170.0, 255.0] } else { [255.0, 110.0, 110.0] }, 1.0) } else { ([12.0, 12.0, 14.0], 0.95) })
        });
    }
}

/// The menu picture at the counters' scale (`scale` = window height / 360), cached per view and scale.
fn menu_picture(scale: u32) -> Option<(u32, u32, Vec<u16>)> {
    let g = MENU.lock().ok()?;
    let (gen, v, f) = g.as_ref()?;
    let mut cache = CACHE.lock().ok()?;
    if let Some((cg, cs, pic)) = cache.as_ref() {
        if cg == gen && *cs == scale {
            return Some(pic.clone());
        }
    }
    let cv = draw_menu(v, f, scale as f32 * 360.0 / 448.0);
    dump_menu(*gen, v, f);
    let pic = (cv.w, cv.h, cv.px.iter().flatten().map(|&c| half_of(c.round().clamp(0.0, 255.0))).collect());
    *cache = Some((*gen, scale, pic.clone()));
    Some(pic)
}

/// DL_DBG_MENU_DUMP=dir: the first 8 menu pictures, each at the 720p, 1080p and 1440p scales, as PAM files
/// (premultiplied RGBA) to check the look without a window.
fn dump_menu(gen: u64, v: &MenuView, f: &GameFont) {
    use std::io::Write;
    let Some(dir) = std::env::var_os("DL_DBG_MENU_DUMP") else { return };
    if gen > 8 {
        return;
    }
    for scale in [2u32, 3, 4] {
        let cv = draw_menu(v, f, scale as f32 * 360.0 / 448.0);
        let path = std::path::Path::new(&dir).join(format!("menu-{gen}-{}.pam", scale * 360));
        let Ok(mut file) = std::fs::File::create(&path) else { continue };
        let _ = write!(file, "P7
WIDTH {}
HEIGHT {}
DEPTH 4
MAXVAL 255
TUPLTYPE RGB_ALPHA
ENDHDR
", cv.w, cv.h);
        let bytes: Vec<u8> = cv.px.iter().flatten().map(|&c| c.round().clamp(0.0, 255.0) as u8).collect();
        let _ = file.write_all(&bytes);
    }
}

fn draw_menu(v: &MenuView, f: &GameFont, s: f32) -> Canvas {
    const M: f32 = 12.0;
    const PW: f32 = 300.0;
    const TITLE: f32 = 22.0;
    const ROW: f32 = 18.0;
    const PAD: f32 = 6.0;
    const FOOT: f32 = 18.0;
    let k = 13.0 / f.cell.max(1) as f32; // letter cells to 13 units, as the game's menus
    let status_h = if v.status.is_some() { 14.0 } else { 0.0 };
    let vis = v.visible.min(v.rows.len()).max(1);
    let ph = TITLE + PAD + vis as f32 * ROW + PAD + status_h + FOOT;
    let (w, h) = (((PW + 2.0 * M) * s).ceil() as u32, ((ph + 2.0 * M) * s).ceil() as u32);
    let mut cv = Canvas { w, h, s, px: vec![[0.0; 4]; (w * h) as usize] };
    let (x0, y0) = (M, M);
    let grey = [150.0, 150.0, 150.0];
    let light = [200.0, 200.0, 200.0];
    let red = [170.0, 22.0, 22.0];
    let white = [235.0, 235.0, 235.0];
    // outside: red lines along the top and bottom, grey corner brackets top-left and bottom-right
    cv.rect([x0 + 34.0, y0 - 6.0, PW - 68.0, 1.3], red, 0.9);
    cv.rect([x0 + 34.0, y0 + ph + 4.7, PW - 68.0, 1.3], red, 0.9);
    cv.rect([x0 - 4.0, y0 + 30.0, 1.3, ph - 60.0], red, 0.6);
    cv.rect([x0 + PW + 2.7, y0 + 30.0, 1.3, ph - 60.0], red, 0.6);
    for (bx, by, sx, sy) in [(x0 - 9.0, y0 - 9.0, 1.0, 1.0), (x0 + PW + 9.0, y0 + ph + 9.0, -1.0, -1.0)] {
        let len = 11.0;
        let (hx, vy) = (if sx > 0.0 { bx } else { bx - len }, if sy > 0.0 { by } else { by - len });
        cv.rect([hx, if sy > 0.0 { by } else { by - 2.4 }, len, 2.4], light, 0.95);
        cv.rect([if sx > 0.0 { bx } else { bx - 2.4 }, vy, 2.4, len], light, 0.95);
        cv.rect([hx + if sx > 0.0 { 2.4 } else { 0.0 }, if sy > 0.0 { by + 2.4 } else { by - 3.6 }, len - 2.4, 1.2], [20.0, 20.0, 20.0], 0.9);
    }
    // frame and body
    cv.bevel([x0, y0, PW, ph], 7.0, |_, _| (grey, 1.0));
    cv.bevel([x0 + 1.0, y0 + 1.0, PW - 2.0, ph - 2.0], 6.0, |_, _| (light, 1.0));
    cv.bevel([x0 + 2.6, y0 + 2.6, PW - 5.2, ph - 5.2], 5.0, |_, y| {
        let t = ((y - y0) / ph).clamp(0.0, 1.0);
        ([70.0 - 40.0 * t, 10.0 - 5.0 * t, 10.0 - 5.0 * t], 0.94)
    });
    // title bar
    cv.rect([x0 + 4.0, y0 + 4.0, PW - 8.0, TITLE - 4.0], [92.0, 12.0, 12.0], 1.0);
    cv.rect([x0 + 3.0, y0 + TITLE, PW - 6.0, 1.4], grey, 1.0);
    let tw = cv.text(f, &v.title, 0.0, 0.0, k, white, false);
    cv.text(f, &v.title, x0 + (PW - tw) / 2.0, y0 + 4.0 + (TITLE - 4.0 - 13.0) / 2.0, k, white, true);
    // rows
    let lx = x0 + 8.0;
    let lw = PW - 16.0;
    let ly = y0 + TITLE + PAD;
    for (i, (label, value)) in v.rows.iter().enumerate().skip(v.top).take(vis) {
        let ry = ly + (i - v.top) as f32 * ROW;
        let r = [lx, ry + 1.0, lw, ROW - 2.0];
        if i == v.sel {
            cv.fill(r, |x, _| {
                let t = ((x - lx) / lw).clamp(0.0, 1.0);
                Some(([150.0 - 80.0 * t, 22.0 - 12.0 * t, 22.0 - 12.0 * t], 1.0))
            });
            cv.rect([r[0], r[1], r[2], 1.2], white, 1.0);
            cv.rect([r[0], r[1] + r[3] - 1.2, r[2], 1.2], white, 1.0);
            cv.rect([r[0], r[1], 1.2, r[3]], white, 1.0);
            cv.rect([r[0] + r[2] - 1.2, r[1], 1.2, r[3]], white, 1.0);
            let (ax, ay, bx, by) = (r[0] + 1.2, r[1] + 1.2, r[0] + r[2] - 1.2, r[1] + r[3] - 1.2);
            cv.fill([ax, ay, 5.0, 5.0], |x, y| ((x - ax) + (y - ay) < 5.0).then_some((white, 1.0)));
            cv.fill([bx - 5.0, by - 5.0, 5.0, 5.0], |x, y| ((bx - x) + (by - y) < 5.0).then_some((white, 1.0)));
        } else {
            cv.rect([r[0], r[1] + r[3], r[2], 0.8], [90.0, 30.0, 30.0], 0.6);
        }
        let ty = ry + (ROW - 13.0) / 2.0;
        cv.text(f, label, lx + 9.0, ty, k, white, true);
        let vw = cv.text(f, value, 0.0, 0.0, k, white, false);
        cv.text(f, value, lx + lw - 9.0 - vw, ty, k, white, true);
    }
    // scroll marks
    let cx = x0 + PW - 20.0;
    if v.top > 0 {
        cv.fill([cx - 5.0, ly - 5.0, 10.0, 4.0], |x, y| ((x - cx).abs() < (y - (ly - 5.0)) * 1.25).then_some((light, 1.0)));
    }
    if v.top + vis < v.rows.len() {
        let by = ly + vis as f32 * ROW + 1.0;
        cv.fill([cx - 5.0, by, 10.0, 4.0], |x, y| ((x - cx).abs() < (by + 4.0 - y) * 1.25).then_some((light, 1.0)));
    }
    // status line
    let mut y = ly + vis as f32 * ROW + PAD;
    if let Some(st) = &v.status {
        let kk = k * 0.8;
        let sw = cv.text(f, st, 0.0, 0.0, kk, white, false);
        cv.text(f, st, x0 + (PW - sw) / 2.0, y, kk, [255.0, 205.0, 90.0], true);
        y += status_h;
    }
    // footer
    cv.rect([x0 + 3.0, y - 1.4, PW - 6.0, 1.4], grey, 1.0);
    cv.rect([x0 + 4.0, y, PW - 8.0, FOOT - 4.0], [52.0, 8.0, 8.0], 1.0);
    let kf = k * 0.85;
    let fy = y + (FOOT - 4.0 - 13.0 * 0.85) / 2.0;
    cv.text(f, &v.footer, x0 + 10.0, fy, kf, white, true);
    let bw = cv.text(f, &v.back, 0.0, 0.0, kf, white, false);
    let sw = cv.text(f, &v.select, 0.0, 0.0, kf, white, false);
    let mut bx = x0 + PW - 10.0 - bw;
    cv.text(f, &v.back, bx, fy, kf, white, true);
    bx -= 9.0;
    cv.button(bx, y + (FOOT - 4.0) / 2.0, 6.5, false);
    bx -= 12.0 + sw;
    cv.text(f, &v.select, bx, fy, kf, white, true);
    bx -= 9.0;
    cv.button(bx, y + (FOOT - 4.0) / 2.0, 6.5, true);
    cv
}

// ---- the game's font, read from RAM (Tools/lab/font/NOTES_RU.md, cyr_font.py) ----

/// Glyph records: u32 count, then 8 bytes per glyph (u16 flags, x, y, p: width (p >> 7) & 31, height (p & 0x7f) / 2;
/// y bit 11 = the icon image). The big menu font (font 1): stock at 0x17c780 / container 0x17cfc0 (boot ELF data,
/// stays in levels), Russian in the translation's block at 0x20000 (ru_font.rs) with 271 glyphs.
const FONT_EU: (usize, usize, u32) = (0x17_c780, 0x17_cfc0, 208);
const FONT_RU: (usize, usize, u32) = (0x2_09c0, 0x2_bb40, 271);
const FONT_RAMP: [u32; 4] = [0x0080_8080, 0x0880_8080, 0x1180_8080, 0x1980_8080];
const RU_UPPER: &str = "БГДЖЗИЙЛПФЦЧШЩЪЫЬЭЮЯЁУ";
const RU_LOWER: &str = "бвгджзийклмнптфцчшщъыьэюяёу";
/// Cyrillic letters drawn with the Latin glyph.
const RU_SAME: &[(char, char)] = &[('А', 'A'), ('В', 'B'), ('Е', 'E'), ('К', 'K'), ('М', 'M'), ('Н', 'H'), ('О', 'O'), ('Р', 'P'), ('С', 'C'), ('Т', 'T'), ('Х', 'X'), ('а', 'a'), ('е', 'e'), ('о', 'o'), ('р', 'p'), ('с', 'c'), ('х', 'x')];
/// Latin capitals the Russian table re-points to Cyrillic; the real Latin glyph is a clone after the Cyrillic ones.
const RU_SLOTS: &str = "DFGIJLNQRSUWZ";

pub fn glyph_index(c: char, ru: bool) -> Option<usize> {
    let c = RU_SAME.iter().find(|p| p.0 == c).map_or(c, |p| p.1);
    match c {
        '«' => Some(132),
        '»' => Some(136),
        '—' => Some(200),
        _ if ru && RU_UPPER.contains(c) => RU_UPPER.chars().position(|x| x == c).map(|i| 208 + i),
        _ if ru && RU_LOWER.contains(c) => RU_LOWER.chars().position(|x| x == c).map(|i| 230 + i),
        _ if ru && RU_SLOTS.contains(c) => RU_SLOTS.chars().position(|x| x == c).map(|i| 258 + i),
        ' '..='~' => Some(c as usize),
        _ => None,
    }
}

/// The game's big menu font from its RAM (None before the game loaded it, or not the PAL disc).
pub fn game_font(ram: &[u8], ru: bool) -> Option<GameFont> {
    use dlcore::gsfull::gs_mem::{a16, a4, luts};
    let (table, cont, count) = if ru { FONT_RU } else { FONT_EU };
    if (ru && &ram[0x2_0000..0x2_0004] != b"RUFN") || u32_at(ram, table) != count || (0..4).any(|j| u32_at(ram, cont + 0x110 + 4 * j) != FONT_RAMP[j]) || ram[cont + 0x40] != 0x14 {
        return None;
    }
    let sz = u32_at(ram, cont + 0x50);
    let (lw, lh) = ((sz & 0xffff).checked_sub(1)?, (sz >> 16).checked_sub(1)?);
    if lw > 10 || lh > 10 {
        return None;
    }
    let (wc, hc) = (1u32 << lw, 1u32 << lh);
    let img = cont + u32_at(ram, cont + 0xd0) as usize;
    if img + (wc * hc * 2) as usize > ram.len() {
        return None;
    }
    // the T4 image is stored as PSMCT16 of half the width and height: swizzle it in, read it back as T4
    let l = luts();
    let mut vram = vec![0u8; 0x40_0000];
    for y in 0..hc {
        for x in 0..wc {
            let a = a16(l, 0, (wc / 64).max(1), x, y);
            let s = img + ((y * wc + x) * 2) as usize;
            vram[a..a + 2].copy_from_slice(&ram[s..s + 2]);
        }
    }
    let (tw, th) = (wc * 2, hc * 2);
    let tbw = (tw / 64).max(2);
    let texel = |u: u32, v: u32| -> u8 {
        if u >= tw || v >= th {
            return 0;
        }
        let n = a4(l, 0, tbw, u, v);
        (vram[n >> 1] >> ((n & 1) * 4)) & 15
    };
    let mut glyphs = Vec::with_capacity(count as usize);
    let mut cell = 0;
    for g in 0..count as usize {
        let r = table + 4 + 8 * g;
        let (x, y, p) = (u16::from_le_bytes([ram[r + 2], ram[r + 3]]) as u32, u16::from_le_bytes([ram[r + 4], ram[r + 5]]) as u32, u16::from_le_bytes([ram[r + 6], ram[r + 7]]) as u32);
        let (w, h) = ((p >> 7) & 31, (p & 0x7f) / 2);
        if y & 0x800 != 0 || w == 0 || h == 0 {
            glyphs.push(Glyph::default());
            continue;
        }
        let (x, y) = (x & (tw - 1), y & (th - 1));
        let a = (0..h).flat_map(|j| (0..w).map(move |i| (i, j))).map(|(i, j)| texel(x + i, y + j)).collect();
        if (b'A'..=b'Z').contains(&(g as u8)) && g < 128 {
            cell = cell.max(h);
        }
        glyphs.push(Glyph { w, h, a });
    }
    let chars = (' '..='~').chain(RU_UPPER.chars()).chain(RU_LOWER.chars()).chain(RU_SAME.iter().map(|p| p.0)).chain(['«', '»', '—']);
    let map = chars.filter_map(|c| Some((c, glyph_index(c, ru)?))).filter(|&(_, i)| i < glyphs.len()).collect();
    (cell > 0).then_some(GameFont { glyphs, map, cell })
}

fn u32_at(ram: &[u8], a: usize) -> u32 {
    u32::from_le_bytes(ram[a..a + 4].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    #[test]
    fn half_floats_and_box_size() {
        assert_eq!(super::half_of(255.0), 0x5bf8);
        assert_eq!(super::half_of(1.0), 0x3c00);
        let (w, h, px) = super::render(&[("FPS 60.0".into(), [255.0; 3])], 2);
        assert_eq!((w, h), (8 * 12 + 12 - 2, 18 + 12 - 4));
        assert_eq!(px.len(), (w * h * 4) as usize);
    }

    /// Look check without the game: DL_TEST_RAMDUMP=<dl-ramdump .ram> DL_TEST_OUT=<dir> cargo test -p dlhw osd -- --ignored
    #[test]
    #[ignore]
    fn menu_from_ram_dump() {
        use super::*;
        let ram = std::fs::read(std::env::var("DL_TEST_RAMDUMP").unwrap()).unwrap();
        let out = std::path::PathBuf::from(std::env::var("DL_TEST_OUT").unwrap());
        for ru in [true, false] {
            let Some(f) = game_font(&ram, ru) else {
                eprintln!("no font ru={ru}");
                continue;
            };
            let t = |en: &str, r: &str| if ru { r.to_string() } else { en.to_string() };
            let rows = vec![
                (t("Planet", "Планета"), t("< DreadZone Interior >", "< Станция «Зоны страха»: внутри >")),
                (t("Restart level", "Перезапуск уровня"), String::new()),
                (t("Bolts", "Болты"), "125000".into()),
                (t("Invincibility", "Бессмертие"), t("On", "Вкл")),
                (t("Full health", "Полное здоровье"), "8/10".into()),
                (t("Infinite ammo", "Бесконечные патроны"), t("Off", "Выкл")),
                (t("Weapon level", "Уровень оружия"), "3".into()),
                (t("Difficulty", "Сложность"), "2".into()),
                (t("Hide HUD", "Скрыть HUD"), t("Off", "Выкл")),
            ];
            for (sel, top) in [(3usize, 0usize), (8, 1)] {
                let v = MenuView { title: t("Debug menu", "Меню отладки"), rows: rows.clone(), sel, top, visible: 8, status: Some(t("Saving is off until restart", "Сохранение выключено до перезапуска")), footer: t("DEBUG", "ОТЛАДКА"), select: t("SELECT", "ВЫБРАТЬ"), back: t("BACK", "НАЗАД") };
                for scale in [2u32, 3] {
                    let cv = draw_menu(&v, &f, scale as f32 * 360.0 / 448.0);
                    let bytes: Vec<u8> = cv.px.iter().flatten().map(|&c| c.round().clamp(0.0, 255.0) as u8).collect();
                    let mut data = format!("P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", cv.w, cv.h).into_bytes();
                    data.extend(bytes);
                    std::fs::write(out.join(format!("menu-{}-sel{sel}-{}.pam", if ru { "ru" } else { "en" }, scale * 360)), data).unwrap();
                }
            }
        }
    }
}
