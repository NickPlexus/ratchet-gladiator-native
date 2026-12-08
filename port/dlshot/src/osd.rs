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
        'D' => [0x1e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1e],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        _ => [0; 7],
    }
}

/// Text lines (text, colour as 0..255 RGB) at `scale` screen pixels per font pixel, on a dark box: (width, height, RGBA
/// as half floats in the game target's 0..255 scale, the format `Hw::present_window` reads).
pub fn render(lines: &[(String, [f32; 3])], scale: u32) -> (u32, u32, Vec<u16>) {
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
}
