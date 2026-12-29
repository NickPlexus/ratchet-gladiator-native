//! Hero skin swap (path B): draws a replacement model (the Rift Apart Marauder armour, baked by
//! port/run_watch/hero_b/export_hero_skin3.py) instead of the game's armour mesh. The model keeps its own skeleton and
//! mesh (HSKN v3): each of its joints turns with its Gladiator counterpart, the bones keep the model's own lengths.
//!
//! Per field: the EE state at the vblank gives the hero moby (pointer at 0x2305c0, next to the camera record), its joint
//! cache `*(moby+0x58)` (64-byte matrices: three rotation rows + a translation row, raw units), its transform
//! (`moby[0x70]` scale, rows at `moby+0xC0`, position at `moby+0x10`) and the world-to-clip matrix at EE 0x223670
//! (row vector, w in the fourth column). The asset holds two influences per vertex with the bind inverse already
//! applied, so `local = sum w_k (l_k . Pose_jk)`, `world = local . scale/1024 . rows + pos`, `clip = [world,1] . VP`,
//! and the GS window coordinates are the moby VU1 program's: X = 2048 + 1024 x/w, Y = 2048 + 832 y/w,
//! Z = 8388112.5 - 8388079.5 z/w (bigger = nearer). The EE runs one field ahead of the picture: the snapshot taken at
//! the vblank of field n belongs to the picture of field n + 1.
//!
//! dl-play (ra_skin.rs) turns it on from the port's settings (`ra_skin`), `DL_HERO_SKIN=<asset dir>` forces one asset (debug,
//! dl-shot). The level's addresses come from `Addrs` (dbg_menu.rs level table). Since SKIN-RA-1 the vertices are skinned into
//! world space here and projected by the GPU (hero_pass.rs), which also shades them (normal / gloss / metal maps, the level's
//! light, eyes, shell fur). RA-LOAD-2: `hud_snapshot` gives the pose in the menus' preview window (hud_moby_draw: the
//! camera at the origin, XYOFFSET moved to the window's centre, scissor = the window). Local assets only (never published).

use std::path::Path;

#[path = "ra_anim.rs"]
pub mod ra_anim;

pub const HERO_PTR: usize = 0x2305c0;
pub const VIEW_PROJ: usize = 0x223670;
pub const JOINTS: usize = 107;
/// Non-zero while a game menu is open (found by comparing RAM in play and in the pause / skins menus).
pub const MENU_FLAG: usize = 0x222fe0;

/// One level's hero addresses: the hero struct (docs/f7_level_table.tsv) and the level's next-level word, which the frame's
/// globals follow at fixed distances. Checked against RAM dumps on L1 and L6 (moby pointer), L1 / L5 / L6 / L13 (matrix).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Addrs {
    pub hero: usize,
    pub next: usize,
}

impl Addrs {
    /// The station (level 1): HERO_PTR, VIEW_PROJ and MENU_FLAG above.
    pub const STATION: Addrs = Addrs { hero: 0x368f60, next: 0x222c80 };
    /// The hero moby pointer inside the hero struct (station: the same word as the global HERO_PTR).
    pub fn moby_ptr(&self) -> usize {
        self.hero + 0x2ef0
    }
    pub fn view_proj(&self) -> usize {
        self.next + 0x9f0
    }
    pub fn menu_flag(&self) -> usize {
        self.next + 0x360
    }
}

/// Material kinds per texture (parts.txt): armour / cap (PBR with the mat map), skin, fur (skin base + shells), teeth, eye.
pub const KIND_ARMOR: u32 = 0;
pub const KIND_SKIN: u32 = 1;
pub const KIND_FUR: u32 = 2;
pub const KIND_TEETH: u32 = 3;
pub const KIND_EYE: u32 = 4;
/// Fur length at 1.0 in raw model units (skinrender.py FUR_LEN).
const FUR_LEN: f32 = 100.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct Vert {
    pub j: [u32; 4],
    pub w: [f32; 4],
    pub p: [f32; 3],
    pub n: [f32; 3],
    pub uv: [f32; 2],
}

/// The model's skeleton and the Gladiator bind it is driven from.
pub struct Rig {
    /// per model joint: parent (-1 root, parents come first), Gladiator joint, bind position (DL raw model units)
    pub joints: Vec<(i32, u32, [f32; 3])>,
    /// per model joint: growth of its bone from the parent (the arms take Gladiator's lengths); negative -a: the joint
    /// is moved a of the way to its Gladiator joint
    pub grow: Vec<f32>,
    /// per model joint: a second Gladiator joint and its weight; the turn is blended between the two (the spine)
    pub blend: Vec<(u32, f32)>,
    /// Gladiator bind rotation per joint (local = S v + t, S row-major)
    pub dl_s: Vec<[[f32; 3]; 3]>,
    /// Gladiator bind joint positions (-S^-1 t)
    pub dl_bind: Vec<[f32; 3]>,
    /// IK chains: model upper, lower, end joints, Gladiator target and pole joints, flag (1: the target carries the
    /// model end joint's own bind offset from the Gladiator joint: the legs, so the soles meet)
    pub ik: Vec<[u32; 6]>,
    /// model joint names (joints.txt; empty when the asset has none)
    pub names: Vec<String>,
    /// RA-ANIM: anim.bin (the RA walk and run; None without the file or with DL_RA_ANIM=0)
    pub anim: Option<ra_anim::Clips>,
    /// RA-CUTSCENE: sceneface.bin's points and shapes (None without the file)
    pub sceneface: Option<SceneFace>,
}

/// RA-CUTSCENE sceneface.bin (port/run_watch/hero_b/scene_face.py, docs/TASK_RA_CUTSCENE_2026-12-27.md "Rot i brovi"): points
/// on class 8554's face (joint, place in 8554 raw units), the scale of their shift into the RA model's units, and per shape the
/// points' shift at full strength.
pub struct SceneFace {
    pub joint: Vec<u32>,
    pub c: Vec<[f32; 3]>,
    pub sc: [f32; 3],
    pub a: Vec<Vec<[f32; 3]>>,
}

/// "HFAC" v1: u32 points, shapes, rows; u32 joint per point; f32 place per point; f32 sc[3]; f32 shift per shape and point;
/// rows (u32 shape, submesh, vertex, f32 dp[3], dn[3]).
fn read_sceneface(path: &Path) -> Option<(SceneFace, Vec<(u32, u32, u32, [f32; 3], [f32; 3])>)> {
    let b = std::fs::read(path).ok()?;
    if b.len() < 20 || &b[..4] != b"HFAC" || rd_u32(&b, 4) != 1 {
        return None;
    }
    let (nl, ns, nr) = (rd_u32(&b, 8) as usize, rd_u32(&b, 12) as usize, rd_u32(&b, 16) as usize);
    if nl == 0 || nl > 64 || ns == 0 || ns > SCENE_SHAPES {
        return None;
    }
    let v3 = |o: usize| [rd_f32(&b, o), rd_f32(&b, o + 4), rd_f32(&b, o + 8)];
    let mut o = 20;
    mesh_end(&b, o, nl, 4).ok()?;
    let joint: Vec<u32> = (0..nl).map(|i| rd_u32(&b, o + 4 * i)).collect();
    o += 4 * nl;
    mesh_end(&b, o, nl + 1 + ns * nl, 12).ok()?;
    let c: Vec<[f32; 3]> = (0..nl).map(|i| v3(o + 12 * i)).collect();
    o += 12 * nl;
    let sc = v3(o);
    o += 12;
    let a: Vec<Vec<[f32; 3]>> = (0..ns).map(|s| (0..nl).map(|i| v3(o + 12 * (s * nl + i))).collect()).collect();
    o += 12 * ns * nl;
    mesh_end(&b, o, nr, 36).ok()?;
    let rows = (0..nr).map(|k| {
        let q = o + 36 * k;
        (rd_u32(&b, q), rd_u32(&b, q + 4), rd_u32(&b, q + 8), v3(q + 12), v3(q + 24))
    }).filter(|r| r.3.iter().chain(r.4.iter()).all(|v| v.is_finite())).collect();
    joint.iter().all(|&j| (j as usize) < JOINTS).then_some((SceneFace { joint, c, sc, a }, rows))
}

/// Shapes a sceneface.bin may have (Look::scene).
pub const SCENE_SHAPES: usize = 16;

pub struct Sub {
    pub tex: u32,
    pub kind: u32,
    pub verts: Vec<Vert>,
    pub idx: std::sync::Arc<Vec<u32>>,
    pub rig: std::sync::Arc<Rig>,
    /// fur.bin: per vertex length 0..1, comb direction (bind space), ao
    pub fur: Option<std::sync::Arc<Vec<[f32; 5]>>>,
    /// blink.bin / face.bin rows of this submesh: (vertex, dp, dn) at full strength
    pub blink: Vec<(u32, [f32; 3], [f32; 3])>,
    pub face: Vec<(u32, [f32; 3], [f32; 3])>,
    /// RA-CUTSCENE sceneface.bin rows of this submesh: (shape, vertex, dp, dn) at full strength
    pub scene: Vec<(u32, u32, [f32; 3], [f32; 3])>,
    /// eyes: the vertex nearest the texture's middle (the iris: where the eye looks)
    pub iris: Option<u32>,
    /// ao.bin rows of this submesh (0..1 per vertex; empty: no occlusion, 1.0); the armour's shading (RA-LIGHT)
    pub ao: Vec<f32>,
}

/// A texture with its box-filtered mip chain (RGBA8 per level, level 0 first).
pub struct Texture {
    pub w: u32,
    pub h: u32,
    pub levels: Vec<Vec<u8>>,
}

pub struct Asset {
    pub subs: Vec<Sub>,
    pub textures: Vec<Texture>,
    /// mat<i>.rgba per texture index: normal x, y (128 = 0), gloss, metal
    pub mats: Vec<Option<Texture>>,
}

/// Box-filtered mip chain down to 1x1 (without mips the small, detailed maps shimmer).
pub fn mip_chain(w: u32, h: u32, rgba: Vec<u8>) -> Texture {
    let (mut lw, mut lh) = (w, h);
    let mut levels = vec![rgba];
    while lw > 1 || lh > 1 {
        let level = levels.last().unwrap();
        let (nw, nh) = ((lw / 2).max(1), (lh / 2).max(1));
        let mut next = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let at = |xx: u32, yy: u32| level[((yy.min(lh - 1) * lw + xx.min(lw - 1)) * 4 + c) as usize] as u32;
                    next[((y * nw + x) * 4 + c) as usize] = ((at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1) + 2) / 4) as u8;
                }
            }
        }
        levels.push(next);
        (lw, lh) = (nw, nh);
    }
    Texture { w, h, levels }
}

fn read_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut t = std::fs::read(path).map_err(|e| format!("hero skin {name}: {e}"))?;
    if t.len() < 8 {
        return Err(format!("hero skin {name}: incomplete header"));
    }
    let (w, h) = (rd_u32(&t, 0), rd_u32(&t, 4));
    let size = (w as usize).checked_mul(h as usize).and_then(|size| size.checked_mul(4));
    if w == 0 || h == 0 || size != Some(t.len() - 8) {
        return Err(format!("hero skin {name}: size"));
    }
    drop(t.drain(..8));
    Ok((w, h, t))
}

/// "HBLK" rows: (submesh, vertex, dp, dn).
fn read_morph(path: &Path) -> Vec<(u32, u32, [f32; 3], [f32; 3])> {
    let Ok(b) = std::fs::read(path) else { return Vec::new() };
    if b.len() < 8 || &b[..4] != b"HBLK" {
        return Vec::new();
    }
    let n = rd_u32(&b, 4) as usize;
    if mesh_end(&b, 8, n, 32).is_err() {
        return Vec::new();
    }
    (0..n)
        .map(|k| {
            let o = 8 + 32 * k;
            let f = |i: usize| rd_f32(&b, o + 8 + 4 * i);
            (rd_u32(&b, o), rd_u32(&b, o + 4), [f(0), f(1), f(2)], [f(3), f(4), f(5)])
        })
        .filter(|r| r.2.iter().chain(r.3.iter()).all(|v| v.is_finite()))
        .collect()
}

/// One field's pose: what the hero looked like when the EE finished the field.
#[derive(Clone)]
pub struct Pose {
    pub joints: Vec<[[f32; 4]; 4]>,
    pub rows: [[f32; 3]; 3],
    pub pos: [f32; 3],
    pub scale: f32,
    pub vp: [[f32; 4]; 4],
    /// camera position (world), from the matrix
    pub eye: [f32; 3],
    /// the level's main light (level_light.rs): direction to the light, colour; None = the old fixed light
    pub light: Option<([f32; 3], [f32; 3])>,
    /// the game field the pose belongs to (the chest glow pulses on game time: pause and replays give the same picture)
    pub field: u64,
    /// the menus' Moby2d window (screen pixels x0, y0, x1, y1): the model is cut to it; None in play
    pub clip: Option<[f32; 4]>,
    /// the game's glow colour of the armour this field (moby +0x60 / 128, r g b); None = the GLOW_AMP / GLOW_PERIOD pulse
    pub glow: Option<[f32; 3]>,
    /// the menu preview's XYOFFSET in pixels (hud_moby_draw: the screen's origin minus the window centre's offset); None in
    /// play (hw.rs takes it from the scene's draws)
    pub xyoffset: Option<[f32; 2]>,
    /// the hero moby's animation (+0x54) and its phase 0..1 (frame +0x44 over the sequence's frame count; NaN unknown)
    pub anim: u8,
    pub phase: f32,
    /// RA-ANIM: the RA walk / run blend this field (ra_skin.rs sets it in play only; None = the game's own animation)
    pub ra: Option<ra_anim::Mix>,
    /// RA-CUTSCENE: the pose comes from the cutscene Marauder (class 8554, another bind scale): rig_pose brings its turns
    /// back to the armour's scale
    pub scene: bool,
    /// RA-SCENE-2: the game squeezes the head (joints 12..50) under the scene's own helmet: 1 = helmet on, the head's joints
    /// lose their scale (turn kept); 2 = just taken off, only where still squeezed (below SCENE_HEAD_MIN); 0 = left as is
    pub scene_head: u8,
}

/// Chest glow pulse when the game gives no colour (Pose::glow): brightness 1 + GLOW_AMP sin(2 pi field / GLOW_PERIOD).
pub const GLOW_AMP: f32 = 0.25;
pub const GLOW_PERIOD: u64 = 120;

pub fn glow(field: u64) -> f32 {
    1.0 + GLOW_AMP * (std::f32::consts::TAU * (field % GLOW_PERIOD) as f32 / GLOW_PERIOD as f32).sin()
}

/// A projected vertex in GS window coordinates (X, Y in pixels before XYOFFSET, Z 24 bit as f32) with its UV and a
/// simple light term.
#[derive(Clone, Copy, Debug, Default)]
pub struct GsVert {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
    pub uv: [f32; 2],
    pub shade: f32,
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_f32(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn mesh_end(bytes: &[u8], offset: usize, count: usize, stride: usize) -> Result<usize, String> {
    count.checked_mul(stride)
        .and_then(|size| offset.checked_add(size))
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| format!("hero skin mesh.bin: incomplete section at byte {offset}"))
}

fn inv3(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let c = |r: usize, k: usize| {
        let (r1, r2, k1, k2) = ((r + 1) % 3, (r + 2) % 3, (k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    std::array::from_fn(|r| std::array::from_fn(|k| c(k, r) / det))
}

impl Asset {
    pub fn load(dir: &Path) -> Result<Asset, String> {
        let m = std::fs::read(dir.join("mesh.bin")).map_err(|e| format!("hero skin mesh.bin: {e}"))?;
        if m.len() < 12 || &m[..4] != b"HSKN" || rd_u32(&m, 4) != 3 {
            return Err("hero skin mesh.bin: not an HSKN v3 file (bake with export_hero_skin3.py)".into());
        }
        let nj = rd_u32(&m, 8) as usize;
        if nj == 0 {
            return Err("hero skin mesh.bin: missing joints".into());
        }
        let mut o = 12;
        let joint_end = mesh_end(&m, o, nj, 32)?;
        mesh_end(&m, joint_end, 1, JOINTS * 48 + 4)?;
        let (mut joints, mut grow, mut blend) = (Vec::with_capacity(nj), Vec::with_capacity(nj), Vec::with_capacity(nj));
        for _ in 0..nj {
            let parent = rd_u32(&m, o) as i32;
            joints.push((parent, rd_u32(&m, o + 4) % JOINTS as u32, [rd_f32(&m, o + 8), rd_f32(&m, o + 12), rd_f32(&m, o + 16)]));
            grow.push(rd_f32(&m, o + 20));
            blend.push((rd_u32(&m, o + 24) % JOINTS as u32, rd_f32(&m, o + 28).clamp(0.0, 1.0)));
            o += 32;
        }
        let (mut dl_s, mut dl_bind) = (Vec::new(), Vec::new());
        for _ in 0..JOINTS {
            let f = |k: usize| rd_f32(&m, o + 4 * k);
            let sm = [[f(0), f(1), f(2)], [f(3), f(4), f(5)], [f(6), f(7), f(8)]];
            let t = [f(9), f(10), f(11)];
            let si = inv3(&sm);
            dl_bind.push(std::array::from_fn(|r| -(si[r][0] * t[0] + si[r][1] * t[1] + si[r][2] * t[2])));
            dl_s.push(sm);
            o += 48;
        }
        let n = rd_u32(&m, o) as usize;
        o += 4;
        mesh_end(&m, o, n, 12)?;
        let mut subs = Vec::with_capacity(n);
        let mut ntex = 0;
        for _ in 0..n {
            mesh_end(&m, o, 1, 12)?;
            let (tex, nv, ni) = (rd_u32(&m, o), rd_u32(&m, o + 4) as usize, rd_u32(&m, o + 8) as usize);
            o += 12;
            let index_start = mesh_end(&m, o, nv, 64)?;
            mesh_end(&m, index_start, ni, 4)?;
            ntex = ntex.max(tex as usize + 1);
            let mut verts = Vec::with_capacity(nv);
            for _ in 0..nv {
                let f = |k: usize| rd_f32(&m, o + 4 * k);
                let j: [u32; 4] = std::array::from_fn(|k| rd_u32(&m, o + 4 * k).min(nj as u32 - 1));
                verts.push(Vert { j, w: [f(4), f(5), f(6), f(7)], p: [f(8), f(9), f(10)], n: [f(11), f(12), f(13)], uv: [f(14), f(15)] });
                o += 16 * 4;
            }
            let idx = (0..ni).map(|k| rd_u32(&m, o + 4 * k)).collect();
            o += ni * 4;
            subs.push((tex, verts, idx));
        }
        let mut ik = Vec::new();
        if m.get(o..o + 4) == Some(b"IKC2") {
            mesh_end(&m, o, 1, 8)?;
            let n = rd_u32(&m, o + 4) as usize;
            o += 8;
            mesh_end(&m, o, n, 24)?;
            for _ in 0..n {
                let c: [u32; 6] = std::array::from_fn(|k| rd_u32(&m, o + 4 * k));
                if (c[0].max(c[1]).max(c[2]) as usize) < nj && (c[3].max(c[4]) as usize) < JOINTS {
                    ik.push(c);
                }
                o += 24;
            }
        }
        let names: Vec<String> = std::fs::read_to_string(dir.join("joints.txt")).map(|t| t.split_whitespace().map(str::to_string).collect()).unwrap_or_default();
        let names = if names.len() == nj { names } else { Vec::new() };
        let anim = if ra_anim::enabled() { ra_anim::load(dir, nj) } else { None };
        let (sceneface, scene_rows) = read_sceneface(&dir.join("sceneface.bin")).map_or((None, Vec::new()), |(f, r)| (Some(f), r));
        let rig = std::sync::Arc::new(Rig { joints, grow, blend, dl_s, dl_bind, ik, names, anim, sceneface });
        // parts.txt: "<texture index> <part>"; the part picks the material
        let parts: std::collections::HashMap<u32, String> = std::fs::read_to_string(dir.join("parts.txt"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let mut w = l.split_whitespace();
                Some((w.next()?.parse().ok()?, w.next()?.to_string()))
            })
            .collect();
        let kind_of = |tex: u32| match parts.get(&tex).map(String::as_str) {
            Some("head") => KIND_SKIN,
            Some("fur") => KIND_FUR,
            Some("teeth") => KIND_TEETH,
            Some(p) if p.starts_with("eye") => KIND_EYE,
            _ => KIND_ARMOR,
        };
        // fur.bin: "HFUR", u32 submesh, u32 count, then per vertex f32 length, comb[3], ao
        let fur = std::fs::read(dir.join("fur.bin")).ok().filter(|b| b.len() >= 12 && &b[..4] == b"HFUR").and_then(|b| {
            let (s, n) = (rd_u32(&b, 4) as usize, rd_u32(&b, 8) as usize);
            mesh_end(&b, 12, n, 20).ok()?;
            let rows: Vec<[f32; 5]> = (0..n).map(|k| std::array::from_fn(|c| rd_f32(&b, 12 + 20 * k + 4 * c))).collect();
            rows.iter().flatten().all(|v| v.is_finite()).then_some((s, rows))
        });
        let (blink, face) = (read_morph(&dir.join("blink.bin")), read_morph(&dir.join("face.bin")));
        // ao.bin: "HAOC", u32 vertex count, then u8 per vertex in mesh.bin's order (all submeshes); another count: unused
        let total: usize = subs.iter().map(|s| s.1.len()).sum();
        let ao: Vec<f32> = std::fs::read(dir.join("ao.bin"))
            .ok()
            .filter(|b| b.len() >= 8 && &b[..4] == b"HAOC" && rd_u32(b, 4) as usize == total && b.len() >= 8 + total)
            .map_or_else(Vec::new, |b| b[8..8 + total].iter().map(|&x| x as f32 / 255.0).collect());
        let mut ao_at = 0;
        let subs = subs.into_iter().enumerate().map(|(si, (tex, verts, idx))| {
            let nv = verts.len() as u32;
            let rows = |m: &[(u32, u32, [f32; 3], [f32; 3])]| -> Vec<(u32, [f32; 3], [f32; 3])> { m.iter().filter(|r| r.0 as usize == si && r.1 < nv).map(|r| (r.1, r.2, r.3)).collect() };
            let kind = kind_of(tex);
            let iris = (kind == KIND_EYE).then(|| {
                let d = |v: &Vert| (v.uv[0].rem_euclid(1.0) - 0.5).powi(2) + (v.uv[1].rem_euclid(1.0) - 0.5).powi(2);
                (0..verts.len()).min_by(|&a, &b| d(&verts[a]).total_cmp(&d(&verts[b]))).map(|i| i as u32)
            }).flatten();
            let fur = fur.as_ref().filter(|(s, rows)| *s == si && rows.len() == verts.len()).map(|(_, rows)| std::sync::Arc::new(rows.clone()));
            let ao = ao.get(ao_at..ao_at + verts.len()).map_or_else(Vec::new, <[f32]>::to_vec);
            ao_at += verts.len();
            let scene = scene_rows.iter().filter(|r| r.1 as usize == si && r.2 < nv).map(|r| (r.0, r.2, r.3, r.4)).collect();
            Sub { tex, kind, blink: rows(&blink), face: rows(&face), scene, iris, fur, ao, verts, idx: std::sync::Arc::new(idx), rig: rig.clone() }
        }).collect();
        let mut textures = Vec::new();
        let mut mats = Vec::new();
        for i in 0..ntex {
            let (w, h, rgba) = read_rgba(&dir.join(format!("tex{i}.rgba")))?;
            textures.push(mip_chain(w, h, rgba));
            mats.push(read_rgba(&dir.join(format!("mat{i}.rgba"))).ok().map(|(w, h, rgba)| mip_chain(w, h, rgba)));
        }
        Ok(Asset { subs, textures, mats })
    }
}

/// The hero's pose from EE RAM (None when there is no hero moby or the data does not look like one).
/// Why `snapshot` gives nothing this field (debug line for ra_skin.rs).
pub fn snapshot_why(ram: &[u8], a: &Addrs) -> String {
    let moby_word = rd_u32(ram, a.moby_ptr());
    let moby = moby_word as usize & 0x01ff_ffff;
    let cache = rd_u32(ram, moby + 0x58) as usize & 0x01ff_ffff;
    let bad_j = (0..JOINTS * 16).filter(|k| !rd_f32(ram, cache + 4 * k).is_finite()).count();
    let mut vp = [[0f32; 4]; 4];
    for (r, row) in vp.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = rd_f32(ram, a.view_proj() + 16 * r + 4 * c);
        }
    }
    let rec = camera_record(ram, moby_word);
    let vp2 = camera_vp(ram, rec, vp);
    let alt = camera_snapshot(ram).map(|m| eye_of(&camera_vp(ram, rec, m)).is_some());
    format!("bad joint floats {bad_j}, vp finite {}, cam vp finite {}, eye {}, vp at {:x} w row {:?}, snapshot eye {alt:?}", vp.iter().flatten().all(|v| v.is_finite()),
        vp2.iter().flatten().all(|v| v.is_finite()), eye_of(&vp2).is_some(), a.view_proj(), vp[3])
}

/// TWEEN-1 (DL_GPU_CAPTURE_FIELD camera.txt): the world -> clip matrix this field is drawn with, as `snapshot` picks it
/// (the game's shared camera, else the camera record with the stored projection); None in a menu.
pub fn frame_camera(ram: &[u8], a: &Addrs) -> Option<[[f32; 4]; 4]> {
    if rd_u32(ram, a.menu_flag()) != 0 {
        return None;
    }
    let moby_word = rd_u32(ram, a.moby_ptr());
    let stored: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| rd_f32(ram, a.view_proj() + 16 * r + 4 * c)));
    let rec = camera_record(ram, moby_word);
    let frame = if std::env::var_os("DL_RA_FRAME_VIEW").is_some_and(|v| v == "0") { None } else { frame_view(ram, rec, stored) };
    let mut vp = camera_vp(ram, rec, stored);
    if frame.is_none() && eye_of(&vp).is_none() {
        if let Some(m) = camera_snapshot(ram) {
            vp = camera_vp(ram, rec, m);
        }
    }
    let vp = frame.unwrap_or(vp);
    vp.iter().flatten().all(|v| v.is_finite()).then_some(vp)
}

pub fn snapshot(ram: &[u8], a: &Addrs) -> Option<Pose> {
    // the game's menu flag (pause, skins, shop: 1; play, ledge hang, arena: 0); the menus draw their own previews and
    // the hero must not be drawn over them (hud_snapshot: the menus' own previews)
    if rd_u32(ram, a.menu_flag()) != 0 {
        return None;
    }
    let moby_word = rd_u32(ram, a.moby_ptr());
    let mut vp = [[0f32; 4]; 4];
    for (r, row) in vp.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = rd_f32(ram, a.view_proj() + 16 * r + 4 * c);
        }
    }
    let rec = camera_record(ram, moby_word);
    let stored = vp;
    // RA-VIEW: the game's shared camera first (DL_RA_FRAME_VIEW=0: the old path only)
    let frame = if std::env::var_os("DL_RA_FRAME_VIEW").is_some_and(|v| v == "0") { None } else { frame_view(ram, rec, stored) };
    let mut vp = camera_vp(ram, rec, vp);
    // the stored matrix of this level's row can be another one (Kronos after a menu: not invertible): the world -> clip
    // matrix camera_snapshot finds near it
    if frame.is_none() && eye_of(&vp).is_none() {
        if let Some(m) = camera_snapshot(ram) {
            vp = camera_vp(ram, rec, m);
        }
    }
    if let Some(m) = frame {
        vp = m;
    }
    if std::env::var_os("DL_RA_CAM_LOG").is_some() {
        let moby = moby_word as usize & 0x01ff_ffff;
        if (0x100000..ram.len() - 0x20).contains(&moby) {
            let h = [rd_f32(ram, moby + 0x10), rd_f32(ram, moby + 0x14), rd_f32(ram, moby + 0x18), 1.0];
            let c: [f32; 4] = std::array::from_fn(|k| (0..4).map(|i| h[i] * vp[i][k]).sum());
            eprintln!("ra cam: {} eye {:?} hero clip x/w {:.2} y/w {:.2} w {:.1}", if frame.is_some() { "frame view" } else if vp == stored { "stored" } else { "record+proj" }, eye_of(&vp), c[0] / c[3], c[1] / c[3], c[3]);
        }
    }
    moby_pose(ram, moby_word, vp)
}

/// hud_moby_draw (the menus' 3D previews: skin screen, equipment) per overlay, from port/tools/pal_name.py hud_moby_draw
/// (multiplayer menu, levels 1 2 4 5 6 7 8 10 11 13 14 15 41, main menu).
const HUD_MOBY_DRAW: [usize; 15] =
    [0x5e1b00, 0x58d2b0, 0x53f3b0, 0x53f5f0, 0x563cf0, 0x536f70, 0x528558, 0x5405f0, 0x54b370, 0x538050, 0x551ab0, 0x54a770, 0x55c290, 0x4fcc78, 0x46e140];

/// The loaded overlay's hud_moby_state (rac4-decomp hud_moby_draw.c: 8 moby slots, active, window centre offset in 1/16
/// pixels, left, right, top, bottom), read from hud_moby_draw's own `lui v0, hi / addiu s3, v0, lo` after its
/// `addiu sp, sp, -0xa0`; None when no table address holds that code.
pub fn hud_moby_state(ram: &[u8]) -> Option<usize> {
    HUD_MOBY_DRAW.iter().find_map(|&f| {
        let w: [u32; 8] = std::array::from_fn(|i| rd_u32(ram, f + 4 * i));
        if w[0] != 0x27bd_ff60 {
            return None;
        }
        let hi = w.iter().find(|&&x| x >> 16 == 0x3c02)?;
        let lo = w.iter().find(|&&x| x >> 16 == 0x2453)?;
        let at = ((hi & 0xffff) << 16).wrapping_add(*lo as u16 as i16 as i32 as u32) as usize;
        (0x100000..ram.len().saturating_sub(0x40)).contains(&at).then_some(at)
    })
}

/// The menus' preview of the hero (hud_moby_draw: the camera at the origin, the picture moved to the window's centre and
/// cut to it): the pose of the slot moby that is drawn with the hero's class, the matrix the field was drawn with and the
/// window. None while no preview of the hero is up.
pub fn hud_snapshot(ram: &[u8], a: &Addrs, state: usize) -> Option<Pose> {
    if rd_u32(ram, state + 0x20) == 0 {
        return None;
    }
    let hero_word = rd_u32(ram, a.moby_ptr());
    let joints = |m: usize| (0x100000..ram.len() - 0x100).contains(&m).then(|| ram[m + MOBY_JOINTS]);
    if joints(hero_word as usize & 0x01ff_ffff) != Some(JOINTS as u8) {
        return None;
    }
    let moby_word = (0..8).map(|k| rd_u32(ram, state + 4 * k)).find(|&w| w != 0 && joints(w as usize & 0x01ff_ffff) == Some(JOINTS as u8))?;
    // hud_moby_draw draws with the camera at the origin, axes rotZ(-pi) (forward -x, right -y, up z) and the game's
    // projection, but by the vblank the stored matrix is the world camera's again: the preview's matrix is that one
    // applied after taking the point from the preview's camera frame into the world camera's (record rows forward,
    // right, up, position; checked on a station dump: the preview lands in its window)
    let rec = camera_record(ram, hero_word)?;
    let raw: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| rd_f32(ram, a.view_proj() + 16 * r + 4 * c)));
    let world = camera_vp(ram, Some(rec), raw);
    let axis = |r: usize| -> [f32; 3] { std::array::from_fn(|c| rd_f32(ram, rec + 16 * r + 4 * c)) };
    let t: [[f32; 4]; 4] = [
        { let v = scale3(axis(0), -1.0); [v[0], v[1], v[2], 0.0] },
        { let v = scale3(axis(1), -1.0); [v[0], v[1], v[2], 0.0] },
        { let v = axis(2); [v[0], v[1], v[2], 0.0] },
        [rd_f32(ram, rec + 0x30), rd_f32(ram, rec + 0x34), rd_f32(ram, rec + 0x38), 1.0],
    ];
    let vp: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| t[r][k] * world[k][c]).sum()));
    let side: [f32; 4] = std::array::from_fn(|k| rd_u32(ram, state + 0x2c + 4 * k) as i32 as f32);
    let mut pose = moby_pose(ram, moby_word, vp)?;
    // hw.rs hud_edges: in a wide window a menu's 2D layer is narrowed by k toward the screen's centre and its 3D models are
    // moved with their panel (not narrowed): the same for the window and this model
    let k = menu_narrow();
    let half = Some(rd_u32(ram, SCREEN_INFO) as i32 as f32).filter(|w| (256.0..=1024.0).contains(w)).map_or(256.0, |w| w / 2.0);
    let narrow = |x: f32| half + (x - half) * k;
    let moved = narrow((side[0] + side[1] + 1.0) / 2.0) - (side[0] + side[1] + 1.0) / 2.0;
    pose.clip = Some([narrow(side[0]), side[2], narrow(side[1] + 1.0), side[3] + 1.0]);
    // hud_moby_draw: XYOFFSET = screen_info's origin - the window centre's offset (1/16 pixels; 0x7000 / 0x7300 on the station)
    let origin = |o: usize, d: f32| Some(rd_u32(ram, SCREEN_INFO + o) as i32 as f32).filter(|v| (0x6000 as f32..0x8000 as f32).contains(v)).map_or(d, |v| v / 16.0);
    pose.xyoffset = Some([
        origin(0x10, GS_OFX) - rd_u32(ram, state + 0x24) as i32 as f32 / 16.0 - moved,
        origin(0x14, 1840.0) - rd_u32(ram, state + 0x28) as i32 as f32 / 16.0,
    ]);
    Some(pose)
}

/// hw.rs hud_edges' k for a menu (the 4:3 picture's width over the window's; 1: not narrowed), worked out as it does:
/// the game's widescreen mode, DL_WINDOW_ASPECT or the window's aspect, DL_HUD_EDGES=0 / DL_MENU_MODELS=0 off.
fn menu_narrow() -> f32 {
    use std::sync::atomic::Ordering::Relaxed;
    let off = |k: &str| std::env::var_os(k).is_some_and(|v| v == "0");
    if off("DL_HUD_EDGES") || off("DL_MENU_MODELS") || !crate::hw::GAME_WIDESCREEN.load(Relaxed) {
        return 1.0;
    }
    let forced = std::env::var("DL_WINDOW_ASPECT").ok().and_then(|v| match v.split_once(':') {
        Some((a, b)) => Some(a.trim().parse::<f32>().ok()? / b.trim().parse::<f32>().ok()?),
        None => v.trim().parse().ok(),
    });
    let aspect = forced.filter(|a| *a > 0.0).unwrap_or_else(|| f32::from_bits(crate::hw::WINDOW_ASPECT.load(Relaxed)));
    let k = (4.0 / 3.0) / if aspect > 0.0 { aspect } else { 16.0 / 9.0 };
    if k > 0.99 { 1.0 } else { k }
}

/// screen_info (resident: width, height, half sizes, then the GS origin x, y in 1/16 pixels; pal_name.py screen_info).
const SCREEN_INFO: usize = 0x1d3fc0;
/// Moby byte: its class's joint count (107 for the hero and the skin screen's preview of an armour; checked on dumps).
const MOBY_JOINTS: usize = 0x57;

fn moby_pose(ram: &[u8], moby_word: u32, vp: [[f32; 4]; 4]) -> Option<Pose> {
    let moby = moby_word as usize & 0x01ff_ffff;
    if moby < 0x100000 || moby + 0x100 > ram.len() {
        return None;
    }
    let cache = rd_u32(ram, moby + 0x58) as usize & 0x01ff_ffff;
    if cache < 0x100000 || cache + JOINTS * 64 > ram.len() {
        return None;
    }
    let scale = rd_f32(ram, moby + 0x70);
    if !(scale.is_finite() && scale > 0.0 && scale < 100.0) {
        return None;
    }
    let mut joints = vec![[[0f32; 4]; 4]; JOINTS];
    for (j, m) in joints.iter_mut().enumerate() {
        for (r, row) in m.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = rd_f32(ram, cache + 64 * j + 16 * r + 4 * c);
            }
        }
    }
    let mut rows = [[0f32; 3]; 3];
    for (r, row) in rows.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = rd_f32(ram, moby + 0xC0 + 16 * r + 4 * c);
        }
    }
    let pos = [rd_f32(ram, moby + 0x10), rd_f32(ram, moby + 0x14), rd_f32(ram, moby + 0x18)];
    if !joints.iter().flatten().flatten().chain(vp.iter().flatten()).all(|v| v.is_finite()) {
        return None;
    }
    let eye = eye_of(&vp)?;
    // RA-ANIM: the animation (+0x54), its frame (+0x44) and its sequence's frame count (+0x40 -> +0x10)
    let seq = rd_u32(ram, moby + 0x40) as usize & 0x01ff_ffff;
    let count = if (0x100000..ram.len() - 0x20).contains(&seq) { ram[seq + 0x10] } else { 0 };
    let phase = if count > 0 { rd_f32(ram, moby + 0x44) / count as f32 } else { f32::NAN };
    let anim = ram[moby + 0x54];
    Some(Pose { joints, rows, pos, scale, vp, eye, light: None, field: 0, clip: None, glow: None, xyoffset: None, anim, phase, ra: None, scene: false, scene_head: 0 })
}

/// The camera position of a world -> clip matrix (row vectors): the point with clip x = y = w = 0.
pub fn eye_of(vp: &[[f32; 4]; 4]) -> Option<[f32; 3]> {
    let m = [[vp[0][0], vp[1][0], vp[2][0]], [vp[0][1], vp[1][1], vp[2][1]], [vp[0][3], vp[1][3], vp[2][3]]];
    let inv = inv3(&m);
    let e = mul3(&inv, [-vp[3][0], -vp[3][1], -vp[3][3]]);
    e.iter().all(|v| v.is_finite()).then_some(e)
}

fn orthonormal_at(ram: &[u8], at: usize) -> bool {
    (0..3).all(|i| {
        let r: [f32; 3] = std::array::from_fn(|c| rd_f32(ram, at + 16 * i + 4 * c));
        r.iter().all(|v| v.is_finite()) && (dot3(r, r) - 1.0).abs() < 0.05
    })
}

/// The camera record (rows forward, right, up, then the position; the hero moby pointer 0x40 after it). Station:
/// 0x230580; the levels keep it elsewhere (Shaar 0x22cf00): found once by the moby pointer next to it, then cached.
static CAM_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(CAMERA);

fn camera_record(ram: &[u8], moby_word: u32) -> Option<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    let ok = |p: usize| p + 4 <= ram.len() && rd_u32(ram, p) == moby_word && orthonormal_at(ram, p - 0x40);
    let p = CAM_AT.load(Relaxed) + 0x40;
    if ok(p) {
        return Some(p - 0x40);
    }
    static MISS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if MISS.fetch_add(1, Relaxed) % 30 != 0 {
        return None;
    }
    let p = (0x220040..0x240000).step_by(16).find(|&p| ok(p))?;
    CAM_AT.store(p - 0x40, Relaxed);
    eprintln!("hero skin: camera record at {:#x}", p - 0x40);
    Some(p - 0x40)
}

/// DL_REPROJECT: this field's world -> clip matrix (row vectors), None in the menus or when it is not finite.
pub fn camera_snapshot(ram: &[u8]) -> Option<[[f32; 4]; 4]> {
    world_clip(ram, false)
}

/// The stored world -> clip matrix near 0x223670 (raw: as stored, else through camera_vp).
fn world_clip(ram: &[u8], raw: bool) -> Option<[[f32; 4]; 4]> {
    if rd_u32(ram, MENU_FLAG) != 0 {
        return None;
    }
    // 0x223670 on the station (level 1); other levels keep it nearby (Kronos: 0x223470): the first matrix around it
    // that looks like a perspective world -> clip (z column = w column, a big w translation, invertible)
    static AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(VIEW_PROJ);
    let read = |at: usize| -> [[f32; 4]; 4] { std::array::from_fn(|r| std::array::from_fn(|c| rd_f32(ram, at + 16 * r + 4 * c))) };
    let looks = |m: &[[f32; 4]; 4]| {
        if !m.iter().flatten().all(|v| v.is_finite() && v.abs() < 1e7) || m[3][3].abs() < 100.0 {
            return false;
        }
        let wmax = (0..4).map(|r| m[r][3].abs()).fold(0f32, f32::max);
        let zw = (0..4).map(|r| (m[r][2] - m[r][3]).abs()).fold(0f32, f32::max);
        let det = m[0][0] * (m[1][1] * m[2][3] - m[1][3] * m[2][1]) - m[0][1] * (m[1][0] * m[2][3] - m[1][3] * m[2][0])
            + m[0][3] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        zw < 0.01 * wmax && det.abs() > 1e-3
    };
    let mut at = AT.load(std::sync::atomic::Ordering::Relaxed);
    if !looks(&read(at)) {
        at = (0x222000..0x225000).step_by(16).find(|&a| looks(&read(a)))?;
        AT.store(at, std::sync::atomic::Ordering::Relaxed);
        eprintln!("reproject: world -> clip matrix at {at:#x}");
    }
    if raw {
        return Some(read(at));
    }
    let vp = camera_vp(ram, Some(CAM_AT.load(std::sync::atomic::Ordering::Relaxed)), read(at));
    vp.iter().flatten().all(|v| v.is_finite()).then_some(vp)
}

/// The camera record next to the hero pointer: rows (forward, right, up) at 0x230580 and the position at 0x2305b0.
pub const CAMERA: usize = 0x230580;

/// The world-to-clip matrix the frame is really drawn with. 0x223670 holds it in normal play, but some camera modes
/// (hanging from a ledge) draw with another camera and leave it stale; the camera record is current in both. The
/// projection part (camera space -> clip) is taken from frames where 0x223670 agrees with the record and kept.
fn camera_vp(ram: &[u8], record: Option<usize>, stored: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    static PROJ: std::sync::Mutex<Option<[[f32; 4]; 4]>> = std::sync::Mutex::new(None);
    let Some(at) = record.filter(|&at| at + 0x40 <= ram.len()) else { return stored };
    let r: [[f32; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|c| rd_f32(ram, at + 16 * i + 4 * c)));
    let cam: [f32; 3] = std::array::from_fn(|c| rd_f32(ram, at + 0x30 + 4 * c));
    if !r.iter().flatten().chain(cam.iter()).all(|v| v.is_finite()) || (dot3(r[0], r[0]) - 1.0).abs() > 0.05 {
        return stored;
    }
    // view: camera-space (forward, right, up) = (x - cam) R^T; its inverse: x = cs R + cam
    let mut view = [[0f32; 4]; 4];
    for i in 0..3 {
        for c in 0..3 {
            view[i][c] = r[c][i];
        }
        view[3][i] = -dot3(cam, r[i]);
    }
    view[3][3] = 1.0;
    // candidate projection = view^-1 . stored
    let inv: [[f32; 4]; 4] = std::array::from_fn(|i| {
        if i < 3 {
            [r[i][0], r[i][1], r[i][2], 0.0]
        } else {
            [cam[0], cam[1], cam[2], 1.0]
        }
    });
    let p: [[f32; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|c| (0..4).map(|k| inv[i][k] * stored[k][c]).sum()));
    // a perspective projection of (forward, right, up): x from right, y from up, z and w from forward
    let small = |v: f32| v.abs() < 0.02 * p[0][3].abs().max(1.0);
    // RA-ARRIVAL: and no shift (row 3): the record's camera and the stored matrix's camera are the same one (within half a
    // unit). Without this a far camera turned like the record's (the arrival shot) was kept as a projection with its shift
    // and the model went off screen.
    let near = |v: f32, k: f32| v.abs() < 0.5 * k.abs();
    let valid = p[0][3].abs() > 1.0 && small(p[0][0]) && small(p[0][1]) && small(p[1][1]) && small(p[1][2]) && small(p[1][3])
        && small(p[2][0]) && small(p[2][2]) && small(p[2][3]) && p[1][0].abs() > 1.0 && p[2][1].abs() > 1.0
        && near(p[3][0], p[1][0]) && near(p[3][1], p[2][1]) && near(p[3][3], p[0][3]);
    let mut keep = PROJ.lock().unwrap_or_else(|e| e.into_inner());
    if valid {
        *keep = Some(p);
    }
    if std::env::var_os("DL_RA_CAM_LOG").is_some() {
        let eye = |m: &[[f32; 4]; 4]| eye_of(m).map(|e| e.map(|v| v.round()));
        eprintln!("ra cam: record {:?} stored eye {:?} pair valid {valid} kept proj row3 {:?}", cam.map(|v| v.round()), eye(&stored), keep.map(|k| k[3]));
    }
    match *keep {
        Some(p) => std::array::from_fn(|i| std::array::from_fn(|c| (0..4).map(|k| view[i][k] * p[k][c]).sum())),
        None => stored,
    }
}

/// Camera player count (u32); the frame view is single-player only.
const PLAYERS: usize = 0x1721f4;

/// RA-VIEW: the matrix the frame is really drawn with, rebuilt from the game's shared camera (OpenRAC
/// camera_update_view_matrix): every camera (player, cutscene, arrival shot) publishes itself there before drawing, while
/// the player record and the stored view_proj can both be stale. g = record - 0x2c0: eye at g, forward / left / up at
/// g + 0x20 / 0x30 / 0x40, tan of the half angles X / Y at g + 0xfd30 / 0xfd34. None when it does not look valid.
fn frame_view(ram: &[u8], rec: Option<usize>, stored: [[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    // w scale and depth terms of the game's own projection (matches the live view_proj within 0.01)
    const W: f32 = 32.0;
    const DEPTH: f32 = 1.000061;
    if PLAYERS + 4 > ram.len() || rd_u32(ram, PLAYERS) >= 2 {
        return None;
    }
    let g = rec?.checked_sub(0x2c0)?;
    if g + 0xfd38 > ram.len() {
        return None;
    }
    let v3 = |at: usize| -> [f32; 3] { std::array::from_fn(|c| rd_f32(ram, at + 4 * c)) };
    let (eye, fwd, left, up) = (v3(g), v3(g + 0x20), v3(g + 0x30), v3(g + 0x40));
    let (tan_x, tan_y) = (rd_f32(ram, g + 0xfd30), rd_f32(ram, g + 0xfd34));
    if !eye.iter().chain(&fwd).chain(&left).chain(&up).all(|v| v.is_finite()) || !(0.05..3.0).contains(&tan_y) {
        return None;
    }
    let axes = [fwd, left, up];
    if axes.iter().any(|&a| (dot3(a, a) - 1.0).abs() > 0.02)
        || dot3(fwd, left).abs() > 0.02
        || dot3(fwd, up).abs() > 0.02
        || dot3(left, up).abs() > 0.02
    {
        return None;
    }
    let sy = W / (4.0 * tan_y);
    // the screen mode's aspect (sy / sx) is right even in a stale view_proj: column lengths across its w column
    let col = |c: usize| -> [f32; 3] { std::array::from_fn(|i| stored[i][c]) };
    let wc = col(3);
    let wl = len3(wc);
    let across = |c: [f32; 3]| {
        let k = dot3(c, wc) / (wl * wl);
        len3([c[0] - k * wc[0], c[1] - k * wc[1], c[2] - k * wc[2]])
    };
    let (ssx, ssy) = if wl.is_finite() && wl > 1e-3 { (across(col(0)), across(col(1))) } else { (0.0, 0.0) };
    let sx = if ssx.is_finite() && ssy.is_finite() && ssx > 1e-6 && (0.2..5.0).contains(&(ssy / ssx)) {
        sy / (ssy / ssx)
    } else if (0.05..3.0).contains(&tan_x) {
        W / (4.0 * tan_x)
    } else {
        return None;
    };
    let mut m = [[0f32; 4]; 4];
    for i in 0..3 {
        m[i][0] = -sx * left[i];
        m[i][1] = -sy * up[i];
        m[i][3] = W * fwd[i];
        m[i][2] = DEPTH * m[i][3];
    }
    for c in [0, 1, 3] {
        m[3][c] = -(eye[0] * m[0][c] + eye[1] * m[1][c] + eye[2] * m[2][c]);
    }
    m[3][2] = DEPTH * m[3][3] - 2.0;
    m.iter().flatten().all(|v| v.is_finite()).then_some(m)
}

fn mul3(d: &[[f32; 3]; 3], x: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| d[r][0] * x[0] + d[r][1] * x[1] + d[r][2] * x[2])
}

/// The model's joints in this pose: (position, turn from bind) in DL raw model space. D_j = M_j3^T S_j3 is the Gladiator
/// joint's bind -> pose turn (M = joint cache matrix, row-vector form); a root joint sits where its Gladiator joint
/// carries it, a child at its parent plus the parent's turn of the model's own bone.
fn rig_pose(rig: &Rig, pose: &Pose) -> Vec<([f32; 3], [[f32; 3]; 3])> {
    let d: Vec<[[f32; 3]; 3]> = (0..JOINTS)
        .map(|j| {
            let (m, s) = (&pose.joints[j], &rig.dl_s[j]);
            std::array::from_fn(|a| std::array::from_fn(|b| m[0][a] * s[0][b] + m[1][a] * s[1][b] + m[2][a] * s[2][b]))
        })
        .collect();
    let mut d = d;
    if pose.scene {
        // RA-CUTSCENE: class 8554's bind has the armour's joint places and turns at another scale (its S determinant 2.08
        // against 2.91), so its turns come out scaled; the median joint scale is taken out (the head keeps its own ratio)
        let mut s: Vec<f32> = d.iter().map(|m| ra_anim_det(m).cbrt()).filter(|v| v.is_finite() && *v > 1e-3).collect();
        s.sort_by(f32::total_cmp);
        if let Some(&g) = s.get(s.len() / 2) {
            for m in d.iter_mut() {
                *m = m.map(|r| r.map(|x| x / g));
            }
        }
        scene_unsqueeze(&mut d, pose.scene_head);
    }
    // RA-ANIM: the RA walk / run turns into d, its joint places into a copy of the pose
    let ra = ra_anim::apply(rig, pose, &mut d);
    let pose = ra.as_ref().map_or(pose, |r| &r.0);
    let first = place(rig, pose, &d);
    // arm IK: the model's arms are shorter and closer to the body than Gladiator's, and the game draws the weapon in the
    // Gladiator hand: turn the upper arm and forearm so the model's wrist reaches the Gladiator wrist, elbow towards the
    // Gladiator elbow, the hand keeping the Gladiator wrist's turn
    for &[ua, la, wr, tgt, pole, flag] in &rig.ik {
        let (s, e0, w0) = (first[ua as usize].0, first[la as usize].0, first[wr as usize].0);
        let (a, b) = (len3(sub3(e0, s)), len3(sub3(w0, e0)));
        let mut t = xyz(pose.joints[tgt as usize][3]);
        if flag == 1 {
            // only the height of the model's ankle over the Gladiator one (its ankle sits further back in the bind;
            // that offset turned with the foot pushed the boot under the floor when the toes point down)
            let off = [0.0, 0.0, rig.joints[wr as usize].2[2] - rig.dl_bind[tgt as usize][2]];
            t = add3(t, mul3(&d[tgt as usize], off));
        }
        let st = sub3(t, s);
        let target = len3(st);
        let Some(dist) = ik_distance(a, b, target) else {
            // Keep the incoming pose when a chain has collapsed or has no target direction.
            continue;
        };
        let u = scale3(st, 1.0 / target);
        let x = (a * a - b * b + dist * dist) / (2.0 * dist);
        let h = (a * a - x * x).max(0.0).sqrt();
        let mut pv = sub3(xyz(pose.joints[pole as usize][3]), s);
        if flag == 1 && pole >= 1 {
            // knees: 0.3 of "towards Gladiator's knee" + 0.7 of the Gladiator leg's own bend (its knee off the hip -> ankle
            // line; hip = pole - 1), so the model's knees follow the leg instead of meeting (skinview4.py rig, HERO_POLE)
            const OWN: f32 = 0.7;
            let (o, q, k) = (xyz(pose.joints[pole as usize - 1][3]), xyz(pose.joints[tgt as usize][3]), xyz(pose.joints[pole as usize][3]));
            let oq = sub3(q, o);
            let side = sub3(pv, scale3(u, dot3(pv, u)));
            if len3(oq) > 1e-6 && len3(side) > 1e-3 {
                let v = scale3(oq, 1.0 / len3(oq));
                let ko = sub3(k, o);
                let own = sub3(ko, scale3(v, dot3(ko, v)));
                // a straight leg has no bend of its own: keep the old pole
                if len3(own) > 1e-3 {
                    pv = add3(scale3(side, (1.0 - OWN) / len3(side)), scale3(own, OWN / len3(own)));
                }
            }
        }
        let pv = sub3(pv, scale3(u, dot3(pv, u)));
        let pv = if len3(pv) > 1e-3 { scale3(pv, 1.0 / len3(pv)) } else { sub3(e0, s) };
        let pv = scale3(pv, 1.0 / len3(pv).max(1e-6));
        let e = add3(s, add3(scale3(u, x), scale3(pv, h)));
        let w = add3(s, scale3(u, dist));
        let r1 = rot_between(sub3(e0, s), sub3(e, s));
        let fore = mul3(&r1, sub3(w0, e0));
        let r2 = mul33(&rot_between(fore, sub3(w, e)), &r1);
        let (dua, dla) = (rig.joints[ua as usize].1 as usize, rig.joints[la as usize].1 as usize);
        d[dua] = mul33(&r1, &d[dua]);
        for j in [dla, dla + 1] {
            // forearm and its twist joint (the next Gladiator joint)
            if j < JOINTS && rig.joints[wr as usize].1 as usize != j {
                d[j] = mul33(&r2, &d[j]);
            }
        }
    }
    let mut out = place(rig, pose, &d);
    if pose.scene {
        scene_hands(rig, &mut out);
    }
    if let Some((_, ears, w)) = &ra {
        ra_anim::ears(rig, &mut out, ears, *w);
    }
    out
}

fn ra_anim_det(m: &[[f32; 3]; 3]) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// RA-CUTSCENE: the pose of another 107-joint moby (the cutscene Marauder, class 8554) seen with the stored world -> clip
/// matrix: a scene has its own camera, not the player's camera record (camera_vp).
pub fn scene_snapshot(ram: &[u8], a: &Addrs, moby: usize, fresh: bool) -> Option<Pose> {
    if rd_u32(ram, a.menu_flag()) != 0 {
        return None;
    }
    // the level row can be the menu's in the new game's station scene (its matrix stands still): the matrix that looks like
    // this field's perspective one, as stored
    let stored: [[f32; 4]; 4] = world_clip(ram, true)
        .unwrap_or_else(|| std::array::from_fn(|r| std::array::from_fn(|c| rd_f32(ram, a.view_proj() + 16 * r + 4 * c))));
    let vp = scene_camera(ram, stored, fresh).unwrap_or(stored);
    let mut pose = moby_pose(ram, moby as u32, vp)?;
    // its raw units are the armour's / 1.4 (pelvis 1862 against 2607; same turns): the places into armour units and the
    // moby scale down by as much, so the RA model (armour units) stands as tall as class 8554
    for m in pose.joints.iter_mut() {
        for c in 0..3 {
            m[3][c] *= SCENE_UNITS;
        }
    }
    pose.scale /= SCENE_UNITS;
    pose.scene = true;
    Some(pose)
}

/// RA-CUTSCENE: the scene camera on the station (rows forward, right, up at 0x230710, place at 0x230770; found in the new
/// game's scene dumps: with them the stored matrix's projection is the same in fields 4400, 5000, 5600, 6800). The stored
/// matrix stands still while class 8554 is not drawn (the game writes it drawing him), so the projection is learnt while he
/// still is (`fresh`) and the view is taken from this record every field.
const SCENE_CAM_ROWS: usize = 0x230710;
const SCENE_CAM_POS: usize = 0x230770;

fn scene_camera(ram: &[u8], stored: [[f32; 4]; 4], fresh: bool) -> Option<[[f32; 4]; 4]> {
    static PROJ: std::sync::Mutex<Option<[[f32; 4]; 4]>> = std::sync::Mutex::new(None);
    let r: [[f32; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|c| rd_f32(ram, SCENE_CAM_ROWS + 16 * i + 4 * c)));
    let cam: [f32; 3] = std::array::from_fn(|c| rd_f32(ram, SCENE_CAM_POS + 4 * c));
    if !r.iter().flatten().chain(cam.iter()).all(|v| v.is_finite()) || (0..3).any(|i| (dot3(r[i], r[i]) - 1.0).abs() > 0.05) {
        return None;
    }
    let mut view = [[0f32; 4]; 4];
    for i in 0..3 {
        for c in 0..3 {
            view[i][c] = r[c][i];
        }
        view[3][i] = -dot3(cam, r[i]);
    }
    view[3][3] = 1.0;
    let mut keep = PROJ.lock().unwrap_or_else(|e| e.into_inner());
    if fresh {
        let inv: [[f32; 4]; 4] = std::array::from_fn(|i| if i < 3 { [r[i][0], r[i][1], r[i][2], 0.0] } else { [cam[0], cam[1], cam[2], 1.0] });
        let p: [[f32; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|c| (0..4).map(|k| inv[i][k] * stored[k][c]).sum()));
        // a projection only: no shift left (this record is the camera the stored matrix was made from)
        let scale = p[0][3].abs().max(1e-3);
        if p.iter().flatten().all(|v| v.is_finite()) && p[3][0].abs() < 0.01 * scale && p[3][1].abs() < 0.01 * scale && p[3][3].abs() < 0.01 * scale {
            *keep = Some(p);
        }
    }
    let p = (*keep)?;
    Some(std::array::from_fn(|i| std::array::from_fn(|c| (0..4).map(|k| view[i][k] * p[k][c]).sum())))
}

/// Armour raw units per class 8554 raw unit.
pub const SCENE_UNITS: f32 = 1.4;

/// RA-CUTSCENE: how the scene's face moves (each point carried by its joint, seen from the head joint 12: inv(D_12) D_j c - c,
/// times sc), turned into shape weights 0..1 (scene_face.py fit(): least squares with a small ridge, 40 rounds of
/// coordinate descent). Joint turns as in rig_pose (the joint cache and the armour bind, scale taken out per joint), places in
/// armour units (scene_snapshot), so c is taken to armour units and the shift back by 1.4 before sc (which has 1.4 in it).
fn scene_weights(rig: &Rig, f: &SceneFace, pose: &Pose) -> [f32; SCENE_SHAPES] {
    const HEAD: usize = 12;
    let mut w = [0f32; SCENE_SHAPES];
    let turn = |j: usize| -> Option<[[f32; 3]; 3]> {
        let (m, s) = (&pose.joints[j], &rig.dl_s[j]);
        let d: [[f32; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| m[0][a] * s[0][b] + m[1][a] * s[1][b] + m[2][a] * s[2][b]));
        let k = ra_anim_det(&d).cbrt();
        (k.is_finite() && k > 1e-6).then(|| d.map(|r| r.map(|x| x / k)))
    };
    let Some(rh) = turn(HEAD) else { return w };
    let (oh, bh) = (xyz(pose.joints[HEAD][3]), rig.dl_bind[HEAD]);
    let d: Vec<[f32; 3]> = f.joint.iter().zip(&f.c).map(|(&j, c)| {
        let j = j as usize;
        let Some(r) = turn(j) else { return [0.0; 3] };
        let c = scale3(*c, SCENE_UNITS);
        let x = add3(mul3(&r, sub3(c, rig.dl_bind[j])), xyz(pose.joints[j][3]));
        let t: [[f32; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| rh[b][a]));
        let y = add3(mul3(&t, sub3(x, oh)), bh);
        std::array::from_fn(|k| (y[k] - c[k]) / SCENE_UNITS * f.sc[k])
    }).collect();
    let ns = f.a.len().min(SCENE_SHAPES);
    let flat = |s: usize| f.a[s].iter().flatten().copied().collect::<Vec<f32>>();
    let a: Vec<Vec<f32>> = (0..ns).map(flat).collect();
    let dd: Vec<f32> = d.iter().flatten().copied().collect();
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
    let h: Vec<Vec<f32>> = (0..ns).map(|i| (0..ns).map(|k| dot(&a[i], &a[k])).collect()).collect();
    let g: Vec<f32> = (0..ns).map(|i| dot(&a[i], &dd)).collect();
    let lam = 0.02 * (0..ns).map(|i| h[i][i]).fold(0f32, f32::max);
    if !dd.iter().all(|v| v.is_finite()) {
        return w;
    }
    for _ in 0..40 {
        for k in 0..ns {
            let hw: f32 = (0..ns).map(|i| h[k][i] * w[i]).sum();
            w[k] = ((g[k] - hw + h[k][k] * w[k]) / (h[k][k] + lam).max(1e-12)).clamp(0.0, 1.0);
        }
    }
    w
}

/// The rotation of a turn with scale (polar decomposition, Newton: R = (R + R^-T) / 2); None when singular or mirrored.
fn polar(m: &[[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    if !(ra_anim_det(m) > 1e-9) {
        return None;
    }
    let mut r = *m;
    for _ in 0..12 {
        let i = inv3(&r);
        r = std::array::from_fn(|a| std::array::from_fn(|b| 0.5 * (r[a][b] + i[b][a])));
    }
    r.iter().flatten().all(|v| v.is_finite()).then_some(r)
}

/// The smallest scale of a turn whose rotation is r (diagonal of r^T m).
fn min_scale(m: &[[f32; 3]; 3], r: &[[f32; 3]; 3]) -> f32 {
    (0..3).map(|k| (0..3).map(|a| r[a][k] * m[a][k]).sum::<f32>()).fold(f32::INFINITY, f32::min)
}

/// Gladiator head joints the game squeezes under the scene's helmet (class 9383): the head 12 and everything on it.
const SCENE_HEAD: std::ops::RangeInclusive<usize> = 12..=50;
/// Just after the helmet comes off, a head joint still below this scale is taken at 1 (the game's own mimicry stretches
/// above 1: 1.15 / 1.05 in field 5000).
const SCENE_HEAD_MIN: f32 = 0.95;

/// RA-SCENE-2 1: under the scene's helmet the game squeezes the head's joints (main scales 1.11 / 0.57 in field 4400, the
/// head would stick out of class 9383), the RA head and its helmet are taken at the body's scale (median joint scale = 1
/// here; the helmet's 1.38 * 0.2083 = 0.2875 against the class's 0.2917, so 1 within 1.5 %). place() puts the head's
/// children from joint 12's place, so only the turns change.
fn scene_unsqueeze(d: &mut [[[f32; 3]; 3]], head: u8) {
    if head == 0 {
        return;
    }
    for j in SCENE_HEAD {
        let Some(r) = d.get(j).and_then(polar) else { continue };
        if head == 1 || min_scale(&d[j], &r) < SCENE_HEAD_MIN {
            d[j] = r;
        }
    }
}

/// RA-SCENE-2 3: the RA sleeve ends 0.55 of the way from the wrist to the knuckles (refit_ra.py WRIST) while the glove turns
/// about the wrist, so a bent hand left the sleeve (about 590 raw units at 90 degrees). In scenes the hand (wrist and all
/// under it) is moved so the sleeve's end point, carried by the forearm, is where the glove carries it. Not in play: the
/// game draws held weapons at Gladiator's own hand.
fn scene_hands(rig: &Rig, out: &mut [([f32; 3], [[f32; 3]; 3])]) {
    const SLEEVE: f32 = 0.55;
    let n = out.len();
    let model = |g: u32| {
        let name = format!("dl{g}");
        rig.names.iter().position(|x| *x == name).or_else(|| rig.joints.iter().position(|j| j.1 == g)).filter(|&i| i < n)
    };
    // (forearm, wrist, knuckle) per arm: dl_skeleton.txt 55 56 61 and their mirror 77 78 83
    for (fore, wrist, knuckle) in [(55, 56, 61), (77, 78, 83)] {
        let (Some(f), Some(w), Some(k)) = (model(fore), model(wrist), model(knuckle)) else { continue };
        let (bf, bw, bk) = (rig.joints[f].2, rig.joints[w].2, rig.joints[k].2);
        let wr = add3(bw, scale3(sub3(bk, bw), SLEEVE));
        let by_fore = add3(out[f].0, mul3(&out[f].1, sub3(wr, bf)));
        let by_hand = add3(out[w].0, mul3(&out[w].1, sub3(wr, bw)));
        let t = sub3(by_fore, by_hand);
        if !t.iter().all(|v| v.is_finite()) {
            continue;
        }
        let mut kids = vec![false; out.len()];
        kids[w] = true;
        for i in w + 1..out.len() {
            let p = rig.joints[i].0;
            if p >= 0 && kids[p as usize] {
                kids[i] = true;
            }
        }
        for i in (0..out.len()).filter(|&i| kids[i]) {
            out[i].0 = add3(out[i].0, t);
        }
    }
}

/// RA-SCENE-2 2: the class's eyeballs (Gladiator joints 45, 46, children of the head 12) turn in the scenes; their turn in
/// the head (bind space, rotation only) is given to the RA eyes. While the scene's eyes stand still, small jumps of the gaze
/// (1-3 degrees every 0.5-2 s) and our blink; the lids follow the class's (24, 47) and a lowered gaze (the returned blink
/// weight; the flag: its eyes and lids stand still, our blink may add). DL_RA_EYE_LOG=1: one line per
/// field (the scene's turns, the jump).
fn scene_eyes(rig: &Rig, pose: &Pose) -> Option<([[[f32; 3]; 3]; 2], f32, bool)> {
    const HEAD: usize = 12;
    const EYES: [usize; 2] = [45, 46];
    let turn = |j: usize| -> Option<[[f32; 3]; 3]> {
        let (m, s) = (&pose.joints[j], &rig.dl_s[j]);
        let d: [[f32; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| m[0][a] * s[0][b] + m[1][a] * s[1][b] + m[2][a] * s[2][b]));
        polar(&d)
    };
    let h = turn(HEAD)?;
    let ht: [[f32; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| h[b][a]));
    let rel = EYES.map(|j| turn(j).map(|e| mul33(&ht, &e)));
    // the opposite turn is the scene's gaze (checked on field 5016, rs2_flip: the iris stays in sight at the eye's front corner
    // as on the class's own model; the turn as computed rolled it out of sight on the far side)
    let rel = [rel[0]?, rel[1]?].map(|r| std::array::from_fn(|a| std::array::from_fn(|b| r[b][a])));
    // the class's lids (upper 24 and 47: their pitch in the head -42.5 open .. +36.5 closed; rs2_flip log): 0 open .. 1 closed
    let pitch = |t: &[[f32; 3]; 3]| (-t[2][0]).clamp(-1.0, 1.0).asin().to_degrees();
    let shut = [24usize, 47].iter().filter_map(|&j| turn(j).map(|e| ((pitch(&mul33(&ht, &e)) + 42.5) / 79.0).clamp(0.0, 1.0))).fold(0f32, f32::max);
    let angle = |m: &[[f32; 3]; 3]| ((m[0][0] + m[1][1] + m[2][2] - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
    struct Gaze {
        field: u64,
        last: [[[f32; 3]; 3]; 2],
        shut: f32,
        still: u32,
        target: [f32; 2],
        cur: [f32; 2],
        next: u64,
        seed: u64,
    }
    static GAZE: std::sync::Mutex<Gaze> = std::sync::Mutex::new(Gaze { field: u64::MAX, last: [[[0.0; 3]; 3]; 2], shut: 0.0, still: 0, target: [0.0; 2], cur: [0.0; 2], next: 0, seed: 0x9e37_79b9_7f4a_7c15 });
    let mut g = GAZE.lock().unwrap_or_else(|e| e.into_inner());
    if g.field != pose.field {
        let moved = (0..2).map(|i| {
            let lt: [[f32; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| g.last[i][b][a]));
            angle(&mul33(&lt, &rel[i]))
        }).fold(0f32, f32::max);
        g.still = if moved > 0.05 || (shut - g.shut).abs() > 0.01 || g.field == u64::MAX { 0 } else { g.still.saturating_add(1) };
        g.last = rel;
        g.shut = shut;
        g.field = pose.field;
        // the jumps only while the scene's own eyes stand still (20 fields); otherwise back to the scene's gaze
        if g.still >= 20 {
            if pose.field >= g.next {
                let mut rnd = || {
                    g.seed ^= g.seed << 13;
                    g.seed ^= g.seed >> 7;
                    g.seed ^= g.seed << 17;
                    (g.seed >> 40) as f32 / (1u64 << 24) as f32
                };
                let (a, r, wait) = (rnd() * std::f32::consts::TAU, 1.0 + 2.0 * rnd(), 30 + (rnd() * 90.0) as u64);
                // around the middle: a jump goes back towards it when the gaze has drifted
                let t = [g.target[0] + r * a.cos(), g.target[1] + 0.5 * r * a.sin()];
                g.target = if t[0].hypot(t[1]) > 3.0 { [r * a.cos() * 0.5, 0.25 * r * a.sin()] } else { t };
                g.next = pose.field + wait;
            }
        } else {
            g.target = [0.0; 2];
            g.next = pose.field + 30;
        }
        // a jump takes about 3 fields
        let target = g.target;
        for k in 0..2 {
            g.cur[k] += (target[k] - g.cur[k]) * 0.6;
        }
    }
    // yaw about the head's up (bind z), pitch about its side (bind y, + = down)
    let jump = mul33(&rodrigues([0.0, 0.0, 1.0], g.cur[0]), &rodrigues([0.0, 1.0, 0.0], g.cur[1]));
    let turns = rel.map(|r| mul33(&jump, &r));
    // forward is bind x: its drop below the head's level, the lids lower with it (up to 0.35 of a blink at 15 degrees)
    let down = turns.iter().map(|t| pitch(t)).sum::<f32>() * 0.5;
    let lid = (((down - 2.0) / 13.0).clamp(0.0, 1.0) * 0.35).max(shut);
    let own = g.still >= 20;
    if std::env::var_os("DL_RA_EYE_LOG").is_some() {
        let yaw = |t: &[[f32; 3]; 3]| t[1][0].atan2(t[0][0]).to_degrees();
        // the lid joints (dl_skeleton.txt: 47 / 48 and 49 / 50 on the eye; 24, 28 on the other side): their turns in the head
        let lids: Vec<String> = [24usize, 28, 47, 48, 49, 50].iter().map(|&j| turn(j).map_or("-".into(), |e| {
            let r = mul33(&ht, &e);
            format!("{j}:{:.1}/{:.1}", angle(&r), pitch(&r))
        })).collect();
        // which way the head's side (bind +y) and front (+x) face the camera (+1 towards it)
        let at = xyz(pose.joints[HEAD][3]);
        let world = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|c| (p[0] * pose.rows[0][c] + p[1] * pose.rows[1][c] + p[2] * pose.rows[2][c]) * pose.scale / 1024.0 + pose.pos[c]) };
        let wdir = |v: [f32; 3]| { let w = sub3(world(add3(at, v)), world(at)); scale3(w, 1.0 / len3(w).max(1e-9)) };
        let cam = sub3(pose.eye, world(at));
        let cam = scale3(cam, 1.0 / len3(cam).max(1e-9));
        let (side, front) = (dot3(wdir(mul3(&h, [0.0, 1.0, 0.0])), cam), dot3(wdir(mul3(&h, [1.0, 0.0, 0.0])), cam));
        eprintln!("ra eye f{} +y {side:.2} +x {front:.2} scene L {:.2} (yaw {:.2} pitch {:.2}) R {:.2} (yaw {:.2} pitch {:.2}) still {} jump {:.2} {:.2} lid {lid:.2} lids {}", pose.field,
            angle(&rel[0]), yaw(&rel[0]), pitch(&rel[0]), angle(&rel[1]), yaw(&rel[1]), pitch(&rel[1]), g.still, g.cur[0], g.cur[1], lids.join(" "));
    }
    Some((turns, lid, own))
}

fn ik_distance(first: f32, second: f32, target: f32) -> Option<f32> {
    let min = (first - second).abs() + 1.0;
    let max = (first + second) * 0.999;
    if !max.is_finite() || min > max || !target.is_finite() || target < 1e-6 {
        return None;
    }
    Some(target.clamp(min, max))
}

fn xyz(a: [f32; 4]) -> [f32; 3] {
    [a[0], a[1], a[2]]
}
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|c| a[c] + b[c])
}
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|c| a[c] - b[c])
}
fn scale3(a: [f32; 3], k: f32) -> [f32; 3] {
    std::array::from_fn(|c| a[c] * k)
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}
fn mul33(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]))
}
/// The rotation taking direction `a` onto direction `b`.
fn rot_between(a: [f32; 3], b: [f32; 3]) -> [[f32; 3]; 3] {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (a_len, b_len) = (len3(a), len3(b));
    if a_len <= 1e-9 || b_len <= 1e-9 {
        return identity;
    }
    let (a, b) = (scale3(a, 1.0 / a_len), scale3(b, 1.0 / b_len));
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let v = cross(a, b);
    let s = len3(v);
    let c = dot3(a, b).clamp(-1.0, 1.0);
    let (axis, s, c) = if s > 1e-6 {
        (scale3(v, 1.0 / s), s, c)
    } else if c < 0.0 {
        // When the directions oppose each other, choose a stable perpendicular axis.
        let i = (0..3).min_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs())).unwrap();
        let mut basis = [0.0; 3];
        basis[i] = 1.0;
        let axis = cross(a, basis);
        (scale3(axis, 1.0 / len3(axis)), 0.0, -1.0)
    } else {
        return identity;
    };
    let [x, y, z] = axis;
    let skew = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    std::array::from_fn(|r| {
        std::array::from_fn(|q| c * identity[r][q] + (1.0 - c) * axis[r] * axis[q] + s * skew[r][q])
    })
}

/// `a` blended towards `b` by `w`, made a rotation again (Gram-Schmidt) with the mean scale of the two.
fn blend_turn(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3], w: f32) -> [[f32; 3]; 3] {
    let m: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| a[r][c] * (1.0 - w) + b[r][c] * w));
    let col = |k: usize| [m[0][k], m[1][k], m[2][k]];
    let scale = (len3(col(0)) + len3(col(1)) + len3(col(2))) / 3.0;
    let x = scale3(col(0), 1.0 / len3(col(0)).max(1e-9));
    let y = sub3(col(1), scale3(x, dot3(col(1), x)));
    let y = scale3(y, 1.0 / len3(y).max(1e-9));
    let z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    let z = if dot3(z, col(2)) < 0.0 { scale3(z, -1.0) } else { z };
    std::array::from_fn(|r| [x[r] * scale, y[r] * scale, z[r] * scale])
}

/// Places the model's joints from the per-Gladiator-joint turns `d`.
fn place(rig: &Rig, pose: &Pose, d: &[[[f32; 3]; 3]]) -> Vec<([f32; 3], [[f32; 3]; 3])> {
    let mut out: Vec<([f32; 3], [[f32; 3]; 3])> = Vec::with_capacity(rig.joints.len());
    for (i, &(parent, dj, bind)) in rig.joints.iter().enumerate() {
        let (dj2, w2) = rig.blend[i];
        let turn = if w2 > 0.0 { blend_turn(&d[dj as usize], &d[dj2 as usize], w2) } else { d[dj as usize] };
        let at = if parent < 0 || parent as usize >= out.len() {
            let (o, db) = (pose.joints[dj as usize][3], rig.dl_bind[dj as usize]);
            let off = mul3(&turn, std::array::from_fn(|c| bind[c] - db[c]));
            std::array::from_fn(|c| o[c] + off[c])
        } else {
            let (pp, pturn) = out[parent as usize];
            let pb = rig.joints[parent as usize].2;
            let g = rig.grow[i];
            let off = mul3(&pturn, std::array::from_fn(|c| (bind[c] - pb[c]) * g.max(0.0).max((g < 0.0) as u32 as f32)));
            let at: [f32; 3] = std::array::from_fn(|c| pp[c] + off[c]);
            if g < 0.0 {
                // anchored: moved -g of the way to its Gladiator joint (the clavicles: Gladiator's shoulders are wider)
                let o = pose.joints[dj as usize][3];
                std::array::from_fn(|c| at[c] + (o[c] - at[c]) * -g)
            } else {
                at
            }
        };
        out.push((at, turn));
    }
    out
}

/// The face and the ears this field (ra_skin.rs keeps the timers).
#[derive(Clone, Copy, Debug, Default)]
pub struct Look {
    /// 0 open .. 1 closed (blink.bin)
    pub blink: f32,
    /// 0 .. 1 idle smirk (face.bin)
    pub smile: f32,
    /// ear turns in degrees (left, right; + = back)
    pub ears: [f32; 2],
    /// RA-CUTSCENE: sceneface.bin shape weights 0..1 (skin_all fills them from the scene's face)
    pub scene: [f32; SCENE_SHAPES],
    /// RA-SCENE-2: the eyeballs' turns in the head (bind space; lateral < 0 = Gladiator joint 45, else 46), scenes only
    pub eye_turn: Option<[[[f32; 3]; 3]; 2]>,
}

/// One skinned vertex for hero_pass.rs: world position, unit world normal, uv, fur comb (world, along the skin), fur length
/// (world units), fur ao.
pub type WVert = [f32; 13];

fn rodrigues(axis: [f32; 3], deg: f32) -> [[f32; 3]; 3] {
    let (s, c) = deg.to_radians().sin_cos();
    let [x, y, z] = axis;
    let k = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    let kk = mul33(&k, &k);
    std::array::from_fn(|r| std::array::from_fn(|q| (r == q) as u32 as f32 + s * k[r][q] + (1.0 - c) * kk[r][q]))
}

/// Ear turns (skinrender.py HERO_EARS): each ear's three joints turn about the head's (0, +-0.35, 1) axis, the turn spread
/// .55 / .30 / .25 along the ear, children turning with them.
fn turn_ears(rig: &Rig, out: &mut [([f32; 3], [[f32; 3]; 3])], ears: [f32; 2]) {
    let find = |n: &str| rig.names.iter().position(|x| x == n);
    let Some(head) = find("head") else { return };
    let hd = out[head].1;
    let det = hd[0][0] * (hd[1][1] * hd[2][2] - hd[1][2] * hd[2][1]) - hd[0][1] * (hd[1][0] * hd[2][2] - hd[1][2] * hd[2][0])
        + hd[0][2] * (hd[1][0] * hd[2][1] - hd[1][1] * hd[2][0]);
    if !(det.is_finite() && det > 1e-12) {
        return;
    }
    let hd: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| hd[r][c] / det.cbrt()));
    for (side, deg) in [("LF", ears[0]), ("RT", ears[1])] {
        if deg == 0.0 {
            continue;
        }
        let sign = if side == "LF" { 1.0 } else { -1.0 };
        let axis = mul3(&hd, [0.0, 0.35 * sign, 1.0]);
        let axis = scale3(axis, 1.0 / len3(axis).max(1e-9));
        for (k, part) in [(1, 0.55f32), (2, 0.30), (3, 0.25)] {
            let Some(i0) = find(&format!("{side}_ear_{k}")) else { continue };
            let piv = out[i0].0;
            let q = rodrigues(axis, deg * part * sign);
            let mut kids = vec![false; out.len()];
            kids[i0] = true;
            for i in i0 + 1..out.len() {
                let p = rig.joints[i].0;
                if p >= 0 && kids[p as usize] {
                    kids[i] = true;
                }
            }
            for i in (0..out.len()).filter(|&i| kids[i]) {
                out[i].0 = add3(piv, mul3(&q, sub3(out[i].0, piv)));
                out[i].1 = mul33(&q, &out[i].1);
            }
        }
    }
}

/// RA-LIGHT 6: the menus' preview pose holds the head (model joint 12) at scale 1.111 (0.92 in the levels) and 121 nearer
/// the neck (dump raload2dump 10950). Head and its children (the ears) are brought to 0.92 about the head joint, then moved
/// R11 (-130, 0, +180) (neck turn without its scale; forward, left, up; model units). neckview.py `ra`.
fn menu_head(rig: &Rig, out: &mut [([f32; 3], [[f32; 3]; 3])]) {
    const HEAD: usize = 12;
    const NECK: usize = 11;
    if out.len() <= HEAD || rig.names.get(HEAD).is_some_and(|n| n != "head") {
        return;
    }
    let det = |m: &[[f32; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let (sh, sn) = (det(&out[HEAD].1).cbrt(), det(&out[NECK].1).cbrt());
    if !(sh.is_finite() && sh > 1e-4 && sn.is_finite() && sn > 1e-4) {
        return;
    }
    let f = 0.92 / sh;
    let r11: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| out[NECK].1[r][c] / sn));
    let off = mul3(&r11, [-130.0, 0.0, 180.0]);
    let mut kids = vec![false; out.len()];
    kids[HEAD] = true;
    for i in HEAD + 1..out.len() {
        let p = rig.joints[i].0;
        if p >= 0 && kids[p as usize] {
            kids[i] = true;
        }
    }
    let c = out[HEAD].0;
    for i in (0..out.len()).filter(|&i| kids[i]) {
        out[i].0 = add3(add3(c, scale3(sub3(out[i].0, c), f)), off);
        out[i].1 = out[i].1.map(|row| row.map(|x| x * f));
    }
}

/// Skins every submesh into world space (the rig is posed once for all of them). Also gives the posed joints.
pub fn skin_all(subs: &[Sub], pose: &Pose, look: &Look) -> (Vec<Vec<WVert>>, Vec<([f32; 3], [[f32; 3]; 3])>) {
    skin_all_with(subs, pose, look, true)
}

/// `par`: submeshes and vertices on the rayon pool (every vertex is computed alone, so the result is the same bit for bit).
fn skin_all_with(subs: &[Sub], pose: &Pose, look: &Look, par: bool) -> (Vec<Vec<WVert>>, Vec<([f32; 3], [[f32; 3]; 3])>) {
    let Some(first) = subs.first() else { return (Vec::new(), Vec::new()) };
    let mut scene_look;
    let look = if pose.scene {
        // RA-CUTSCENE: the scene's mouth and brows instead of the idle smirk; the blink stays ours
        scene_look = *look;
        scene_look.smile = 0.0;
        if let Some(f) = &first.rig.sceneface {
            scene_look.scene = scene_weights(&first.rig, f, pose);
        }
        if let Some((turns, lid, own)) = scene_eyes(&first.rig, pose) {
            // the class's lids; our blink only while its eyes and lids stand still
            scene_look.eye_turn = Some(turns);
            scene_look.blink = if own { scene_look.blink.max(lid) } else { lid };
        }
        &scene_look
    } else {
        look
    };
    let mut rig = rig_pose(&first.rig, pose);
    if look.ears != [0.0; 2] {
        turn_ears(&first.rig, &mut rig, look.ears);
    }
    if pose.clip.is_some() {
        menu_head(&first.rig, &mut rig);
    }
    let out = if par {
        use rayon::prelude::*;
        subs.par_iter().map(|s| skin(s, &rig, pose, look, true)).collect()
    } else {
        subs.iter().map(|s| skin(s, &rig, pose, look, false)).collect()
    };
    (out, rig)
}

fn skin(sub: &Sub, rig: &[([f32; 3], [[f32; 3]; 3])], pose: &Pose, look: &Look, par: bool) -> Vec<WVert> {
    let k = pose.scale / 1024.0;
    let binds = &sub.rig.joints;
    let r = &pose.rows;
    // morphs before skinning: blink, then the smirk (where both move a vertex the smirk gives way to the closing lid)
    let mut extra: Vec<([f32; 3], [f32; 3])> = Vec::new();
    let scene_on = !sub.scene.is_empty() && look.scene.iter().any(|&w| w > 0.0);
    if (look.blink > 0.0 && !sub.blink.is_empty()) || (look.smile > 0.0 && !sub.face.is_empty()) || scene_on {
        extra = vec![([0.0; 3], [0.0; 3]); sub.verts.len()];
        let mut lid = vec![false; sub.verts.len()];
        for &(v, dp, dn) in &sub.blink {
            lid[v as usize] = true;
            let e = &mut extra[v as usize];
            e.0 = add3(e.0, scale3(dp, look.blink));
            e.1 = add3(e.1, scale3(dn, look.blink));
        }
        for &(v, dp, dn) in &sub.face {
            let w = if lid[v as usize] { look.smile * (1.0 - look.blink) } else { look.smile };
            let e = &mut extra[v as usize];
            e.0 = add3(e.0, scale3(dp, w));
            e.1 = add3(e.1, scale3(dn, w));
        }
        for &(s, v, dp, dn) in &sub.scene {
            let w = look.scene.get(s as usize).copied().unwrap_or(0.0);
            if w > 0.0 {
                let e = &mut extra[v as usize];
                e.0 = add3(e.0, scale3(dp, w));
                e.1 = add3(e.1, scale3(dn, w));
            }
        }
    }
    let world_dir = |n: [f32; 3]| -> [f32; 3] { std::array::from_fn(|c| n[0] * r[0][c] + n[1] * r[1][c] + n[2] * r[2][c]) };
    // RA-SCENE-2: an eye (one submesh each, about 10 % of its vertices past the head's middle) turns about its centre, with
    // the turn of the Gladiator eye on its side
    let eye_turn = look.eye_turn.filter(|_| sub.kind == KIND_EYE && !sub.verts.is_empty()).map(|t| {
        let n = sub.verts.len() as f32;
        let ctr: [f32; 3] = std::array::from_fn(|c| sub.verts.iter().map(|v| v.p[c]).sum::<f32>() / n);
        (t[(ctr[1] >= 0.0) as usize], ctr)
    });
    let one = |(vi, v): (usize, &Vert)| -> WVert {
            let (vp_, vn_) = extra.get(vi).map_or((v.p, v.n), |e| (add3(v.p, e.0), add3(v.n, e.1)));
            let (vp_, vn_) = match eye_turn {
                Some((t, c)) => (add3(c, mul3(&t, sub3(vp_, c))), mul3(&t, vn_)),
                None => (vp_, vn_),
            };
            let fur = sub.fur.as_ref().and_then(|f| f.get(vi));
            let (mut p, mut n, mut comb) = ([0f32; 3], [0f32; 3], [0f32; 3]);
            for i in 0..4 {
                if v.w[i] == 0.0 {
                    continue;
                }
                let (at, turn) = &rig[v.j[i] as usize];
                let b = binds[v.j[i] as usize].2;
                let a = mul3(turn, std::array::from_fn(|c| vp_[c] - b[c]));
                let nn = mul3(turn, vn_);
                for c in 0..3 {
                    p[c] += v.w[i] * (at[c] + a[c]);
                    n[c] += v.w[i] * nn[c];
                }
                if let Some(f) = fur {
                    let cc = mul3(turn, [f[1], f[2], f[3]]);
                    for c in 0..3 {
                        comb[c] += v.w[i] * cc[c];
                    }
                }
            }
            let world: [f32; 3] = std::array::from_fn(|c| (p[0] * r[0][c] + p[1] * r[1][c] + p[2] * r[2][c]) * k + pose.pos[c]);
            let wn = world_dir(n);
            let wn = scale3(wn, 1.0 / len3(wn).max(1e-9));
            let mut o = [0f32; 13];
            o[..3].copy_from_slice(&world);
            o[3..6].copy_from_slice(&wn);
            o[6..8].copy_from_slice(&v.uv);
            if let Some(f) = fur {
                // the comb keeps its length (strength) but lies along the skin; the turns carry the model's scale
                let wc = world_dir(comb);
                let s = len3(n).max(1e-9);
                let wc = sub3(wc, scale3(wn, dot3(wc, wn)));
                o[8..11].copy_from_slice(&scale3(wc, 1.0 / s));
                o[11] = f[0].clamp(0.0, 1.0) * FUR_LEN * k * s;
                o[12] = f[4];
            } else if sub.kind == KIND_ARMOR {
                // the armour's ao (hero_pass light_pbr), 1.0 without ao.bin
                o[12] = sub.ao.get(vi).copied().unwrap_or(1.0);
            }
            o
    };
    if par {
        use rayon::prelude::*;
        sub.verts.par_iter().enumerate().map(one).collect()
    } else {
        sub.verts.iter().enumerate().map(one).collect()
    }
}

/// Clip coordinates of a world point (row vectors).
pub fn clip(vp: &[[f32; 4]; 4], w: [f32; 3]) -> [f32; 4] {
    std::array::from_fn(|col| w[0] * vp[0][col] + w[1] * vp[1][col] + w[2] * vp[2][col] + vp[3][col])
}

/// Shell count and reach for the fur this field. Keep a short shell at distance and grow it smoothly as pixels permit.
pub fn fur_profile_of(verts: &[WVert], vp: &[[f32; 4]; 4], max: u32) -> (u32, f32) {
    if verts.is_empty() || max == 0 {
        return (0, 0.0);
    }
    let n = verts.len() as f32;
    let ctr: [f32; 3] = std::array::from_fn(|c| verts.iter().map(|v| v[c]).sum::<f32>() / n);
    let rad = verts.iter().map(|v| len3(sub3([v[0], v[1], v[2]], ctr))).fold(0f32, f32::max);
    let w = clip(vp, ctr)[3];
    if !(w > 1e-3) {
        return (0, 0.0);
    }
    // GS pixels across the head's radius (1024 px per unit of x / w)
    let px = rad * 1024.0 / w;
    if px < 0.75 {
        return (0, 0.0);
    }
    let reach = (0.2 + 0.8 * ((px - 0.75) / 5.25).clamp(0.0, 1.0)).clamp(0.0, 1.0);
    (((px * 0.8).round() as u32).clamp(1, max), reach)
}

/// The field's hero for hero_pass.rs: skinned subs, the eyes' centre / gaze / lid axis, fur layers and the light (the
/// level's main light, or the old fixed one). `DL_HERO_FUR`: maximum shell layers (default 22, 0 = no shells).
pub fn frame(subs: &[Sub], pose: &Pose, look: &Look, asset: usize) -> crate::hw::hero_pass::HeroFrame {
    use crate::hw::hero_pass::{HeroFrame, HeroSub};
    static FUR_MAX: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let fur_max = *FUR_MAX.get_or_init(|| std::env::var("DL_HERO_FUR").ok().and_then(|v| v.parse().ok()).unwrap_or(22));
    let (verts, joints) = skin_all(subs, pose, look);
    let r = &pose.rows;
    let world_dir = |n: [f32; 3]| -> [f32; 3] {
        let w: [f32; 3] = std::array::from_fn(|c| n[0] * r[0][c] + n[1] * r[1][c] + n[2] * r[2][c]);
        scale3(w, 1.0 / len3(w).max(1e-9))
    };
    let head_up = subs.first().and_then(|s| s.rig.names.iter().position(|n| n == "head")).and_then(|h| joints.get(h)).map(|(_, t)| world_dir([t[0][2], t[1][2], t[2][2]]));
    let (mut fur_layers, mut fur_extent) = (0, 0.0f32);
    let subs: Vec<HeroSub> = subs
        .iter()
        .zip(verts)
        .map(|(s, v)| {
            let eye = (s.kind == KIND_EYE && !v.is_empty()).then(|| {
                let n = v.len() as f32;
                let ctr: [f32; 3] = std::array::from_fn(|c| v.iter().map(|x| x[c]).sum::<f32>() / n);
                let fwd = s.iris.and_then(|i| v.get(i as usize)).map_or([0.0, 0.0, 1.0], |x| {
                    let d = sub3([x[0], x[1], x[2]], ctr);
                    scale3(d, 1.0 / len3(d).max(1e-9))
                });
                [ctr, fwd, head_up.unwrap_or([0.0, 0.0, 1.0])]
            });
            if s.fur.is_some() {
                let (layers, extent) = fur_profile_of(&v, &pose.vp, fur_max);
                fur_layers = fur_layers.max(layers);
                fur_extent = fur_extent.max(extent);
            }
            HeroSub { tex: s.tex, kind: s.kind, verts: v, idx: s.idx.clone(), eye }
        })
        .collect();
    let (light_dir, light_col) = match pose.light {
        // the menus' preview (forward -x, right -y, up z in its frame): a light from the camera, up and to the right
        _ if pose.clip.is_some() => {
            let to_eye = sub3(pose.eye, pose.pos);
            let to_eye = if len3(to_eye) > 1e-3 { scale3(to_eye, 1.0 / len3(to_eye)) } else { [1.0, 0.0, 0.0] };
            let l = add3(add3([0.0, -0.55, 0.0], [0.0, 0.0, 0.8]), scale3(to_eye, 0.55));
            (scale3(l, 1.0 / len3(l)), [1.0; 3])
        }
        Some((d, c)) if len3(d) > 0.5 => (scale3(d, 1.0 / len3(d)), c.map(|x| (x * 2.0).clamp(0.0, 1.6))),
        _ => {
            let l = [0.3f32, 0.5, 0.8];
            (scale3(l, 1.0 / len3(l)), [1.0; 3])
        }
    };
    HeroFrame { asset, subs, vp: pose.vp, eye: pose.eye, light_dir, light_col, fur_layers, fur_extent, ofx: pose.xyoffset.map_or(GS_OFX, |o| o[0]), ofy: pose.xyoffset.map_or(GS_OFY, |o| o[1]), glow: pose.glow.unwrap_or([glow(pose.field); 3]), clip: pose.clip }
}

/// XYOFFSET until the render thread takes the real one from the GS context the hero is drawn into (hw.rs).
pub const GS_OFX: f32 = 1792.0;
pub const GS_OFY: f32 = 1824.0;

/// Skins and projects every vertex of `sub` (GS window coordinates, the moby VU1 program's mapping). Tests and debugging.
pub fn project(sub: &Sub, pose: &Pose) -> Vec<GsVert> {
    let rig = rig_pose(&sub.rig, pose);
    skin(sub, &rig, pose, &Look::default(), false)
        .iter()
        .zip(&sub.verts)
        .map(|(v, src)| {
            let c = clip(&pose.vp, [v[0], v[1], v[2]]);
            let w = c[3];
            GsVert { x: 2048.0 + 1024.0 * c[0] / w, y: 2048.0 + 832.0 * c[1] / w, z: 8388112.5 - 8388079.5 * c[2] / w, w, uv: src.uv, shade: 1.0 }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_sections_must_fit_before_allocating() {
        let bytes = [0; 24];
        assert_eq!(mesh_end(&bytes, 12, 3, 4), Ok(24));
        assert!(mesh_end(&bytes, 12, 4, 4).is_err());
        assert!(mesh_end(&bytes, 12, usize::MAX, 32).is_err());
    }

    #[test]
    fn collapsed_ik_chains_keep_the_incoming_pose() {
        assert_eq!(ik_distance(0.0, 0.0, 8.0), None);
        assert_eq!(ik_distance(0.0, 50.0, 8.0), None);
        assert_eq!(ik_distance(10.0, 10.0, 0.0), None);
        assert_eq!(ik_distance(10.0, 10.0, f32::NAN), None);
        assert_eq!(ik_distance(10.0, 10.0, 5.0), Some(5.0));
        assert_eq!(ik_distance(10.0, 10.0, 30.0), Some(20.0 * 0.999));

        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let identity4 = std::array::from_fn(|row| {
            std::array::from_fn(|col| if row == col { 1.0 } else { 0.0 })
        });
        let rig = Rig {
            joints: vec![(-1, 0, [0.0; 3]), (0, 1, [0.0; 3]), (1, 2, [0.0; 3])],
            grow: vec![1.0; 3],
            blend: vec![(0, 0.0); 3],
            dl_s: vec![identity; JOINTS],
            dl_bind: vec![[0.0; 3]; JOINTS],
            ik: vec![[0, 1, 2, 3, 4, 0]],
            names: Vec::new(),
            anim: None,
            sceneface: None,
        };
        let mut pose = Pose {
            joints: vec![identity4; JOINTS],
            rows: identity,
            pos: [0.0; 3],
            scale: 1.0,
            vp: identity4,
            eye: [0.0; 3],
            light: None,
            field: 0,
            clip: None,
            glow: None,
            xyoffset: None,
            anim: 0,
            phase: 0.0,
            ra: None,
            scene: false,
            scene_head: 0,
        };
        pose.joints[3][3][0] = 8.0;
        assert_eq!(rig_pose(&rig, &pose), vec![([0.0; 3], identity); 3]);
    }

    #[test]
    fn rotation_aligns_opposing_directions() {
        let a = [1.0, 0.0, 0.0];
        for b in [[-1.0, 0.0, 0.0], [-0.99999, 0.004_472_1, 0.0]] {
            let rotation = rot_between(a, b);
            assert!(len3(sub3(mul3(&rotation, a), b)) < 1e-5);
            assert!((len3(mul3(&rotation, [0.0, 1.0, 0.0])) - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn frame_view_centres_the_point_ahead() {
        let mut ram = vec![0u8; 0x241000];
        let put = |ram: &mut Vec<u8>, at: usize, v: &[f32]| {
            for (k, x) in v.iter().enumerate() {
                ram[at + 4 * k..at + 4 * k + 4].copy_from_slice(&x.to_le_bytes());
            }
        };
        let rec = CAMERA;
        let g = rec - 0x2c0;
        let eye = [10.0, 20.0, 5.0];
        put(&mut ram, g, &eye);
        put(&mut ram, g + 0x20, &[0.0, 1.0, 0.0]); // forward
        put(&mut ram, g + 0x30, &[-1.0, 0.0, 0.0]); // left
        put(&mut ram, g + 0x40, &[0.0, 0.0, 1.0]); // up
        put(&mut ram, g + 0xfd30, &[0.6, 0.45]);
        let m = frame_view(&ram, Some(rec), [[0.0; 4]; 4]).expect("frame view");
        let clip = |p: [f32; 3]| -> [f32; 3] {
            let c: [f32; 4] = std::array::from_fn(|k| p[0] * m[0][k] + p[1] * m[1][k] + p[2] * m[2][k] + m[3][k]);
            assert!(c[3] > 0.0);
            [c[0] / c[3], c[1] / c[3], c[3]]
        };
        let ahead = clip([10.0, 120.0, 5.0]);
        assert!(ahead[0].abs() < 1e-4 && ahead[1].abs() < 1e-4);
        assert!(clip([0.0, 120.0, 5.0])[0] < ahead[0]); // to the left
        assert!(clip([10.0, 120.0, 15.0])[1] < ahead[1]); // above
        // a perspective view_proj gives the aspect: the rebuilt matrix keeps it
        let again = frame_view(&ram, Some(rec), m).expect("frame view");
        assert!(again.iter().flatten().zip(m.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-3));
        // two players or a broken camera: the old path
        put(&mut ram, g + 0x30, &[-1.0, 0.5, 0.0]);
        assert!(frame_view(&ram, Some(rec), m).is_none());
        put(&mut ram, g + 0x30, &[-1.0, 0.0, 0.0]);
        ram[PLAYERS..PLAYERS + 4].copy_from_slice(&2u32.to_le_bytes());
        assert!(frame_view(&ram, Some(rec), m).is_none());
    }

    #[test]
    fn parallel_skinning_matches_sequential_bit_for_bit() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let identity4: [[f32; 4]; 4] = std::array::from_fn(|row| std::array::from_fn(|col| if row == col { 1.0 } else { 0.0 }));
        let rig = std::sync::Arc::new(Rig {
            joints: vec![(-1, 0, [0.0; 3]), (0, 1, [1.0, 2.0, 3.0]), (1, 2, [-4.0, 0.5, 7.0])],
            grow: vec![1.0; 3],
            blend: vec![(0, 0.0); 3],
            dl_s: vec![identity; JOINTS],
            dl_bind: vec![[0.0; 3]; JOINTS],
            ik: Vec::new(),
            names: Vec::new(),
            anim: None,
            sceneface: None,
        });
        // a cheap deterministic pseudo-random stream
        let mut seed = 0x1234_5678u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let sub = |kind: u32, n: usize, rnd: &mut dyn FnMut() -> f32| {
            let verts: Vec<Vert> = (0..n)
                .map(|i| Vert {
                    j: [(i % 3) as u32, ((i + 1) % 3) as u32, 0, 2],
                    w: [0.5 + 0.25 * rnd(), 0.3, 0.0, 0.2 * rnd().abs()],
                    p: [100.0 * rnd(), 100.0 * rnd(), 100.0 * rnd()],
                    n: [rnd(), rnd(), rnd()],
                    uv: [rnd(), rnd()],
                })
                .collect();
            let fur = (kind != KIND_ARMOR).then(|| std::sync::Arc::new((0..n).map(|_| [rnd().abs(), rnd(), rnd(), rnd(), rnd().abs()]).collect::<Vec<_>>()));
            Sub {
                tex: 0,
                kind,
                idx: std::sync::Arc::new((0..n as u32).collect()),
                rig: rig.clone(),
                fur,
                blink: (0..n as u32).step_by(7).map(|v| (v, [0.1, -0.2, 0.3], [0.01, 0.02, -0.03])).collect(),
                face: (0..n as u32).step_by(5).map(|v| (v, [-0.3, 0.2, 0.1], [0.0, 0.01, 0.0])).collect(),
                scene: Vec::new(),
                iris: None,
                ao: (0..n).map(|_| rnd().abs()).collect(),
                verts,
            }
        };
        let subs = vec![sub(KIND_ARMOR, 5000, &mut rnd), sub(KIND_EYE, 300, &mut rnd), sub(KIND_FUR, 7000, &mut rnd)];
        let mut joints = vec![identity4; JOINTS];
        joints[1][0] = [0.8, 0.6, 0.0, 0.0];
        joints[1][1] = [-0.6, 0.8, 0.0, 0.0];
        joints[2][3] = [3.0, -2.0, 9.0, 1.0];
        let pose = Pose {
            joints,
            rows: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            pos: [1000.0, -250.0, 37.5],
            scale: 1300.0,
            vp: identity4,
            eye: [0.0; 3],
            light: None,
            field: 0,
            clip: None,
            glow: None,
            xyoffset: None,
            anim: 0,
            phase: 0.0,
            ra: None,
            scene: false,
            scene_head: 0,
        };
        let look = Look { blink: 0.4, smile: 0.7, ears: [0.0; 2], scene: [0.0; SCENE_SHAPES], eye_turn: Some([identity, identity]) };
        let (a, ja) = skin_all_with(&subs, &pose, &look, false);
        let (b, jb) = skin_all_with(&subs, &pose, &look, true);
        assert_eq!(ja, jb);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.len(), y.len());
            assert!(x.iter().flatten().zip(y.iter().flatten()).all(|(p, q)| p.to_bits() == q.to_bits()));
        }
        assert!(a.iter().flatten().flatten().any(|v| *v != 0.0));
    }

    /// DL_HERO_SKIN_TEST=<asset dir>,<ramdump of field N-1>: the projected hero lands where the offline prototype put it
    /// (arena replay session_2211b, field 2010: X about 230..290 px, Y about 260..420 px after XYOFFSET 1792 / 1824).
    #[test]
    fn projects_like_the_prototype() {
        let Ok(spec) = std::env::var("DL_HERO_SKIN_TEST") else { return };
        let (dir, dump) = spec.split_once(',').unwrap();
        let a = Asset::load(Path::new(dir)).unwrap();
        let ram = std::fs::read(dump).unwrap();
        let pose = snapshot(&ram, &Addrs::STATION).expect("hero pose");
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for s in &a.subs {
            for v in project(s, &pose) {
                x0 = x0.min(v.x - GS_OFX);
                x1 = x1.max(v.x - GS_OFX);
                y0 = y0.min(v.y - GS_OFY);
                y1 = y1.max(v.y - GS_OFY);
            }
        }
        eprintln!("hero skin bbox x {x0:.1}..{x1:.1} y {y0:.1}..{y1:.1}");
        assert!(x0 > 150.0 && x1 < 350.0 && y0 > 200.0 && y1 < 448.0);
    }
}
