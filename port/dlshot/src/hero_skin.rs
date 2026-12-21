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
//! `DL_HERO_SKIN=<asset dir>` turns it on. Local assets only (never published).

use std::path::Path;

pub const HERO_PTR: usize = 0x2305c0;
pub const VIEW_PROJ: usize = 0x223670;
pub const JOINTS: usize = 107;
/// Non-zero while a game menu is open (found by comparing RAM in play and in the pause / skins menus).
pub const MENU_FLAG: usize = 0x222fe0;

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
}

pub struct Sub {
    pub tex: u32,
    pub verts: Vec<Vert>,
    pub idx: std::sync::Arc<Vec<u32>>,
    pub rig: std::sync::Arc<Rig>,
}

pub struct Texture {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

pub struct Asset {
    pub subs: Vec<Sub>,
    pub textures: Vec<Texture>,
}

/// One field's pose: what the hero looked like when the EE finished the field.
#[derive(Clone)]
pub struct Pose {
    pub joints: Vec<[[f32; 4]; 4]>,
    pub rows: [[f32; 3]; 3],
    pub pos: [f32; 3],
    pub scale: f32,
    pub vp: [[f32; 4]; 4],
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
        let rig = std::sync::Arc::new(Rig { joints, grow, blend, dl_s, dl_bind, ik });
        let subs = subs.into_iter().map(|(tex, verts, idx)| Sub {
            tex, verts, idx: std::sync::Arc::new(idx), rig: rig.clone(),
        }).collect();
        let mut textures = Vec::new();
        for i in 0..ntex {
            let mut t = std::fs::read(dir.join(format!("tex{i}.rgba"))).map_err(|e| format!("hero skin tex{i}.rgba: {e}"))?;
            let Some(pixels) = t.get(8..) else {
                return Err(format!("hero skin tex{i}.rgba: incomplete header"));
            };
            let (w, h) = (rd_u32(&t, 0), rd_u32(&t, 4));
            let size = (w as usize).checked_mul(h as usize).and_then(|size| size.checked_mul(4));
            if w == 0 || h == 0 || size != Some(pixels.len()) {
                return Err(format!("hero skin tex{i}.rgba: size"));
            }
            drop(t.drain(..8));
            textures.push(Texture { w, h, rgba: t });
        }
        Ok(Asset { subs, textures })
    }
}

/// The hero's pose from EE RAM (None when there is no hero moby or the data does not look like one).
pub fn snapshot(ram: &[u8]) -> Option<Pose> {
    // the game's menu flag (pause, skins, shop: 1; play, ledge hang, arena: 0); the menus draw their own previews and
    // the hero must not be drawn over them
    if rd_u32(ram, MENU_FLAG) != 0 {
        return None;
    }
    let moby = rd_u32(ram, HERO_PTR) as usize & 0x01ff_ffff;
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
            *v = rd_f32(ram, VIEW_PROJ + 16 * r + 4 * c);
        }
    }
    let vp = camera_vp(ram, vp);
    if !joints.iter().flatten().flatten().chain(vp.iter().flatten()).all(|v| v.is_finite()) {
        return None;
    }
    Some(Pose { joints, rows, pos, scale, vp })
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
    let vp = camera_vp(ram, read(at));
    vp.iter().flatten().all(|v| v.is_finite()).then_some(vp)
}

/// The camera record next to the hero pointer: rows (forward, right, up) at 0x230580 and the position at 0x2305b0.
pub const CAMERA: usize = 0x230580;

/// The world-to-clip matrix the frame is really drawn with. 0x223670 holds it in normal play, but some camera modes
/// (hanging from a ledge) draw with another camera and leave it stale; the camera record is current in both. The
/// projection part (camera space -> clip) is taken from frames where 0x223670 agrees with the record and kept.
fn camera_vp(ram: &[u8], stored: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    static PROJ: std::sync::Mutex<Option<[[f32; 4]; 4]>> = std::sync::Mutex::new(None);
    let r: [[f32; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|c| rd_f32(ram, CAMERA + 16 * i + 4 * c)));
    let cam: [f32; 3] = std::array::from_fn(|c| rd_f32(ram, CAMERA + 0x30 + 4 * c));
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
        let pv = sub3(xyz(pose.joints[pole as usize][3]), s);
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

/// Skins and projects every vertex of `sub` (GS window coordinates).
pub fn project(sub: &Sub, pose: &Pose) -> Vec<GsVert> {
    let k = pose.scale / 1024.0;
    let light = {
        let l = [0.3f32, 0.5, 0.8];
        let n = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
        [l[0] / n, l[1] / n, l[2] / n]
    };
    let rig = rig_pose(&sub.rig, pose);
    static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let debug = *DEBUG.get_or_init(|| std::env::var_os("DL_HERO_SKIN_DEBUG").is_some()) && sub.tex == 3;
    let mut low = f32::MAX;
    let binds = &sub.rig.joints;
    let out: Vec<GsVert> = sub.verts
        .iter()
        .map(|v| {
            let (mut p, mut n) = ([0f32; 3], [0f32; 3]);
            for i in 0..4 {
                if v.w[i] == 0.0 {
                    continue;
                }
                let (at, turn) = &rig[v.j[i] as usize];
                let b = binds[v.j[i] as usize].2;
                let a = mul3(turn, std::array::from_fn(|c| v.p[c] - b[c]));
                let nn = mul3(turn, v.n);
                for c in 0..3 {
                    p[c] += v.w[i] * (at[c] + a[c]);
                    n[c] += v.w[i] * nn[c];
                }
            }
            let r = &pose.rows;
            let world: [f32; 3] = std::array::from_fn(|c| (p[0] * r[0][c] + p[1] * r[1][c] + p[2] * r[2][c]) * k + pose.pos[c]);
            if debug {
                low = low.min(p[2]);
            }
            let wn: [f32; 3] = std::array::from_fn(|c| n[0] * r[0][c] + n[1] * r[1][c] + n[2] * r[2][c]);
            let len = (wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2]).sqrt().max(1e-9);
            let shade = 0.6 + 0.4 * ((wn[0] * light[0] + wn[1] * light[1] + wn[2] * light[2]) / len).max(0.0);
            let vp = &pose.vp;
            let c: [f32; 4] = std::array::from_fn(|col| world[0] * vp[0][col] + world[1] * vp[1][col] + world[2] * vp[2][col] + vp[3][col]);
            let w = c[3];
            GsVert {
                x: 2048.0 + 1024.0 * c[0] / w,
                y: 2048.0 + 832.0 * c[1] / w,
                z: 8388112.5 - 8388079.5 * c[2] / w,
                w,
                uv: v.uv,
                shade,
            }
        })
        .collect();
    if debug {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 60 < 2 {
            // world units above the hero moby's position (its feet)
            let foot = |j: usize| pose.joints[j][3][2] * k;
            eprintln!("hero skin: lowest point of the {}-vertex boots-texture piece {low:.0} raw (model space); DL toes {:.0} {:.0}", sub.verts.len(), foot(101) / k, foot(106) / k);
            for &[ua, la, wr, tgt, _, flag] in &sub.rig.ik {
                if flag == 1 {
                    let (h, kn, an) = (rig[ua as usize].0, rig[la as usize].0, rig[wr as usize].0);
                    eprintln!(
                        "  leg: RA hip {:.0} knee {:.0} ankle {:.0} | DL hip {:.0} knee {:.0} ankle {:.0} (raw z)",
                        h[2], kn[2], an[2], pose.joints[tgt as usize - 2][3][2], pose.joints[tgt as usize - 1][3][2], pose.joints[tgt as usize][3][2]
                    );
                }
            }
        }
    }
    out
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
        };
        let mut pose = Pose {
            joints: vec![identity4; JOINTS],
            rows: identity,
            pos: [0.0; 3],
            scale: 1.0,
            vp: identity4,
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
        let pose = snapshot(&ram).expect("hero pose");
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for s in &a.subs {
            for v in project(s, &pose) {
                x0 = x0.min(v.x - 1792.0);
                x1 = x1.max(v.x - 1792.0);
                y0 = y0.min(v.y - 1824.0);
                y1 = y1.max(v.y - 1824.0);
            }
        }
        eprintln!("hero skin bbox x {x0:.1}..{x1:.1} y {y0:.1}..{y1:.1}");
        assert!(x0 > 150.0 && x1 < 350.0 && y0 > 200.0 && y1 < 448.0);
    }
}
