//! The level's light table (docs/LEVEL_LIGHT.md, read from RAM; nothing is written). 16 sets of 0x40 bytes: colour 1,
//! direction 1, colour 2, direction 2 (vec4 f32 each). Its address differs per level (L1 0x2673C0, L6 0x263D80, L10
//! 0x264080): found by the f32 row (1.0, 0.8, 0.0, -0.3) at table + 0x340, only where set 0 has a unit direction (an earlier
//! match near 0x21E9xx is a template). Searched once per level, then only read. `dir` is where the light travels: the
//! vector to the light is minus it (checked by Doc on an L13 frame). Shared by the hero skin (SKIN-RA-1) and REMASTER-1.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub colour: [f32; 3],
    pub dir: [f32; 3],
}

const LEVEL_BYTE: usize = 0x21de98;
const KEY: [f32; 4] = [1.0, 0.8, 0.0, -0.3];

fn f(ram: &[u8], a: usize) -> f32 {
    f32::from_le_bytes(ram[a..a + 4].try_into().unwrap())
}

fn v3(ram: &[u8], a: usize) -> [f32; 3] {
    [f(ram, a), f(ram, a + 4), f(ram, a + 8)]
}

fn unit(d: [f32; 3]) -> bool {
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    l.is_finite() && (l - 1.0).abs() < 0.05
}

/// The table start, if `at` holds one.
fn table_at(ram: &[u8], key_at: usize) -> Option<usize> {
    let t = key_at.checked_sub(0x340)?;
    ((0..4).all(|k| f(ram, key_at + 4 * k) == KEY[k]) && unit(v3(ram, t + 0x10))).then_some(t)
}

fn search(ram: &[u8]) -> Option<usize> {
    // the tables seen so far lie at 0x263xxx..0x268xxx
    let end = ram.len().min(0x0040_0000).saturating_sub(0x360);
    (0x0020_0000..end).step_by(16).find_map(|a| table_at(ram, a + 0x340))
}

/// Set 0's two lights of the level in RAM now (None: no table found; callers keep their fixed light).
pub fn level_light(ram: &[u8]) -> Option<[Light; 2]> {
    use std::sync::Mutex;
    // (level byte, table, fields until the next search when none was found)
    static AT: Mutex<(u8, Option<usize>, u32)> = Mutex::new((0xff, None, 0));
    let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
    let level = ram[LEVEL_BYTE];
    let valid = at.1.is_some_and(|t| at.0 == level && table_at(ram, t + 0x340).is_some());
    if !valid {
        if at.0 == level && at.2 > 0 {
            at.2 -= 1;
            return None;
        }
        let found = search(ram);
        if found != at.1 || at.0 != level {
            match found {
                Some(t) => eprintln!("level light: level {level} table at {t:#x}"),
                None => eprintln!("level light: level {level} no table"),
            }
        }
        *at = (level, found, if found.is_some() { 0 } else { 120 });
    }
    let t = at.1?;
    let light = |o: usize| Light { colour: v3(ram, t + o), dir: v3(ram, t + o + 0x10) };
    let l = [light(0), light(0x20)];
    l.iter().all(|x| x.colour.iter().chain(x.dir.iter()).all(|v| v.is_finite())).then_some(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_table_behind_a_template() {
        let mut ram = vec![0u8; 0x0040_0000];
        let put = |ram: &mut Vec<u8>, a: usize, v: [f32; 4]| {
            for (k, x) in v.iter().enumerate() {
                ram[a + 4 * k..a + 4 * k + 4].copy_from_slice(&x.to_le_bytes());
            }
        };
        // a template (no unit direction) first, then the real table
        put(&mut ram, 0x21e9c0 + 0x340, KEY);
        put(&mut ram, 0x2673c0 + 0x340, KEY);
        put(&mut ram, 0x2673c0, [0.46, 0.44, 0.42, 0.0]);
        put(&mut ram, 0x2673d0, [0.651, 0.0, -0.759, 0.0]);
        ram[LEVEL_BYTE] = 1;
        let l = level_light(&ram).expect("table");
        assert_eq!(l[0].colour, [0.46, 0.44, 0.42]);
        assert_eq!(l[0].dir, [0.651, 0.0, -0.759]);
    }
}
