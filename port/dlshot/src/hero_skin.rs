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
//! light, eyes, shell fur). Local assets only (never published).

use std::path::Path;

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
}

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
    /// eyes: the vertex nearest the texture's middle (the iris: where the eye looks)
    pub iris: Option<u32>,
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
        let rig = std::sync::Arc::new(Rig { joints, grow, blend, dl_s, dl_bind, ik, names });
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
        let subs = subs.into_iter().enumerate().map(|(si, (tex, verts, idx))| {
            let nv = verts.len() as u32;
            let rows = |m: &[(u32, u32, [f32; 3], [f32; 3])]| -> Vec<(u32, [f32; 3], [f32; 3])> { m.iter().filter(|r| r.0 as usize == si && r.1 < nv).map(|r| (r.1, r.2, r.3)).collect() };
            let kind = kind_of(tex);
            let iris = (kind == KIND_EYE).then(|| {
                let d = |v: &Vert| (v.uv[0].rem_euclid(1.0) - 0.5).powi(2) + (v.uv[1].rem_euclid(1.0) - 0.5).powi(2);
                (0..verts.len()).min_by(|&a, &b| d(&verts[a]).total_cmp(&d(&verts[b]))).map(|i| i as u32)
            }).flatten();
            let fur = fur.as_ref().filter(|(s, rows)| *s == si && rows.len() == verts.len()).map(|(_, rows)| std::sync::Arc::new(rows.clone()));
            Sub { tex, kind, blink: rows(&blink), face: rows(&face), iris, fur, verts, idx: std::sync::Arc::new(idx), rig: rig.clone() }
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

pub fn snapshot(ram: &[u8], a: &Addrs) -> Option<Pose> {
    // the game's menu flag (pause, skins, shop: 1; play, ledge hang, arena: 0); the menus draw their own previews and
    // the hero must not be drawn over them
    if rd_u32(ram, a.menu_flag()) != 0 {
        return None;
    }
    let moby_word = rd_u32(ram, a.moby_ptr());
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
    let mut vp = [[0f32; 4]; 4];
    for (r, row) in vp.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = rd_f32(ram, a.view_proj() + 16 * r + 4 * c);
        }
    }
    let rec = camera_record(ram, moby_word);
    let mut vp = camera_vp(ram, rec, vp);
    // the stored matrix of this level's row can be another one (Kronos after a menu: not invertible): the world -> clip
    // matrix camera_snapshot finds near it
    if eye_of(&vp).is_none() {
        if let Some(m) = camera_snapshot(ram) {
            vp = camera_vp(ram, rec, m);
        }
    }
    if !joints.iter().flatten().flatten().chain(vp.iter().flatten()).all(|v| v.is_finite()) {
        return None;
    }
    let eye = eye_of(&vp)?;
    Some(Pose { joints, rows, pos, scale, vp, eye, light: None })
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
    let valid = p[0][3].abs() > 1.0 && small(p[0][0]) && small(p[0][1]) && small(p[1][1]) && small(p[1][2]) && small(p[1][3])
        && small(p[2][0]) && small(p[2][2]) && small(p[2][3]) && p[1][0].abs() > 1.0 && p[2][1].abs() > 1.0;
    let mut keep = PROJ.lock().unwrap_or_else(|e| e.into_inner());
    if valid {
        *keep = Some(p);
    }
    match *keep {
        Some(p) => std::array::from_fn(|i| std::array::from_fn(|c| (0..4).map(|k| view[i][k] * p[k][c]).sum())),
        None => stored,
    }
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
    place(rig, pose, &d)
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

/// Skins every submesh into world space (the rig is posed once for all of them). Also gives the posed joints.
pub fn skin_all(subs: &[Sub], pose: &Pose, look: &Look) -> (Vec<Vec<WVert>>, Vec<([f32; 3], [[f32; 3]; 3])>) {
    let Some(first) = subs.first() else { return (Vec::new(), Vec::new()) };
    let mut rig = rig_pose(&first.rig, pose);
    if look.ears != [0.0; 2] {
        turn_ears(&first.rig, &mut rig, look.ears);
    }
    let out = subs.iter().map(|s| skin(s, &rig, pose, look)).collect();
    (out, rig)
}

fn skin(sub: &Sub, rig: &[([f32; 3], [[f32; 3]; 3])], pose: &Pose, look: &Look) -> Vec<WVert> {
    let k = pose.scale / 1024.0;
    let binds = &sub.rig.joints;
    let r = &pose.rows;
    // morphs before skinning: blink, then the smirk (where both move a vertex the smirk gives way to the closing lid)
    let mut extra: Vec<([f32; 3], [f32; 3])> = Vec::new();
    if (look.blink > 0.0 && !sub.blink.is_empty()) || (look.smile > 0.0 && !sub.face.is_empty()) {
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
    }
    let world_dir = |n: [f32; 3]| -> [f32; 3] { std::array::from_fn(|c| n[0] * r[0][c] + n[1] * r[1][c] + n[2] * r[2][c]) };
    sub.verts
        .iter()
        .enumerate()
        .map(|(vi, v)| {
            let (vp_, vn_) = extra.get(vi).map_or((v.p, v.n), |e| (add3(v.p, e.0), add3(v.n, e.1)));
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
            }
            o
        })
        .collect()
}

/// Clip coordinates of a world point (row vectors).
pub fn clip(vp: &[[f32; 4]; 4], w: [f32; 3]) -> [f32; 4] {
    std::array::from_fn(|col| w[0] * vp[0][col] + w[1] * vp[1][col] + w[2] * vp[2][col] + vp[3][col])
}

/// Shell layers for the fur this field: up to `max` when the head is large on screen, fewer further away, 0 far away.
pub fn fur_layers_of(verts: &[WVert], vp: &[[f32; 4]; 4], max: u32) -> u32 {
    if verts.is_empty() || max == 0 {
        return 0;
    }
    let n = verts.len() as f32;
    let ctr: [f32; 3] = std::array::from_fn(|c| verts.iter().map(|v| v[c]).sum::<f32>() / n);
    let rad = verts.iter().map(|v| len3(sub3([v[0], v[1], v[2]], ctr))).fold(0f32, f32::max);
    let w = clip(vp, ctr)[3];
    if !(w > 1e-3) {
        return 0;
    }
    // GS pixels across the head's radius (1024 px per unit of x / w)
    let px = rad * 1024.0 / w;
    if px < 6.0 {
        0
    } else {
        ((px * 0.8).round() as u32).clamp(2, max)
    }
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
    let mut fur_layers = 0;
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
                fur_layers = fur_layers.max(fur_layers_of(&v, &pose.vp, fur_max));
            }
            HeroSub { tex: s.tex, kind: s.kind, verts: v, idx: s.idx.clone(), eye }
        })
        .collect();
    let (light_dir, light_col) = match pose.light {
        Some((d, c)) if len3(d) > 0.5 => (scale3(d, 1.0 / len3(d)), c.map(|x| (x * 2.0).clamp(0.0, 1.6))),
        _ => {
            let l = [0.3f32, 0.5, 0.8];
            (scale3(l, 1.0 / len3(l)), [1.0; 3])
        }
    };
    HeroFrame { asset, subs, vp: pose.vp, eye: pose.eye, light_dir, light_col, fur_layers, ofx: GS_OFX, ofy: GS_OFY }
}

/// XYOFFSET until the render thread takes the real one from the GS context the hero is drawn into (hw.rs).
pub const GS_OFX: f32 = 1792.0;
pub const GS_OFY: f32 = 1824.0;

/// Skins and projects every vertex of `sub` (GS window coordinates, the moby VU1 program's mapping). Tests and debugging.
pub fn project(sub: &Sub, pose: &Pose) -> Vec<GsVert> {
    let rig = rig_pose(&sub.rig, pose);
    skin(sub, &rig, pose, &Look::default())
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
        };
        let mut pose = Pose {
            joints: vec![identity4; JOINTS],
            rows: identity,
            pos: [0.0; 3],
            scale: 1.0,
            vp: identity4,
            eye: [0.0; 3],
            light: None,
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
