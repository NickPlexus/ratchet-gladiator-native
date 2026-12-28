//! RA-ANIM (docs/TASK_RA_ANIM_2026-12-27.md): the Rift Apart walk and run on the RA Marauder skin only. A submodule of
//! hero_skin.rs (both binaries take it from there).
//!
//! anim.bin (local only, port/run_watch/hero_b/anim_pack.py): "RANM", u32 version 1, u32 clips, u32 joints; per clip u32 id
//! (0 walk, 1 run), u32 frames, f32 phase offset (RA phase = Gladiator phase + offset); then every clip's frames x joints x
//! (quaternion xyzw, position xyz) f32. Joint j < 107: the Gladiator joint's turn from its bind (rig_pose's D_j) and its
//! place (the joint cache's row 3, raw model units); j >= 107: the model's own joints (the ears), turn and place.
//!
//! Game side (ra_skin.rs, once per field): the hero moby's animation (+0x54), frame (+0x44) and its sequence's frame count
//! (+0x40 -> +0x10) give the phase; walk 6, run 7 and the weapon runs 0x56 0x5C 0x5E 0x60 are replaced. `Track` keeps the
//! weights on game fields (GUEST_FIELDS), so a pause or a replay gives the same picture. Nothing is written to EE memory.

use super::{Pose, Rig, JOINTS};
use std::path::Path;

/// Gladiator joints of the legs (hips, knees, ankles, balls, toes; both sides) and the pelvis.
const LEGS: std::ops::Range<usize> = 97..107;
const PELVIS: usize = 5;
/// Sole joints (ankles, balls, toes) and how far the RA soles may sit above or below the game's (raw units).
const SOLES: [usize; 6] = [99, 100, 101, 104, 105, 106];
const SOLE_SLACK: f32 = 60.0;
/// Fields for a blend in and a normal blend out; the quick blend out (jump, attack, damage, hang).
const IN_FIELDS: f32 = 8.0;
const QUICK_FIELDS: f32 = 4.0;

pub struct Clip {
    pub id: u32,
    pub frames: usize,
    pub offset: f32,
    /// frames x joints
    pub q: Vec<[f32; 4]>,
    pub p: Vec<[f32; 3]>,
}

pub struct Clips {
    pub joints: usize,
    pub clips: Vec<Clip>,
}

/// anim.bin of an asset folder; None without the file or with one that does not fit the model (`joints`: its joint count).
pub fn load(dir: &Path, joints: usize) -> Option<Clips> {
    let b = std::fs::read(dir.join("anim.bin")).ok()?;
    let u = |o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()));
    let f = |o: usize| b.get(o..o + 4).map(|s| f32::from_le_bytes(s.try_into().unwrap()));
    if b.get(..4) != Some(b"RANM") || u(4)? != 1 {
        eprintln!("ra anim: {}: not RANM v1", dir.display());
        return None;
    }
    let (n, nj) = (u(8)? as usize, u(12)? as usize);
    if nj < JOINTS || nj > joints || n == 0 || n > 16 {
        eprintln!("ra anim: {}: {nj} joints for a {joints}-joint model: off", dir.display());
        return None;
    }
    let mut o = 16 + 12 * n;
    let mut clips = Vec::with_capacity(n);
    for c in 0..n {
        let (id, frames, offset) = (u(16 + 12 * c)?, u(20 + 12 * c)? as usize, f(24 + 12 * c)?);
        if frames == 0 || frames > 1000 || !offset.is_finite() {
            return None;
        }
        let (mut q, mut p) = (Vec::with_capacity(frames * nj), Vec::with_capacity(frames * nj));
        for _ in 0..frames * nj {
            let v: [f32; 7] = std::array::from_fn(|k| f(o + 4 * k).unwrap_or(f32::NAN));
            if !v.iter().all(|x| x.is_finite()) {
                eprintln!("ra anim: {}: short or broken file: off", dir.display());
                return None;
            }
            q.push(qnorm([v[0], v[1], v[2], v[3]]));
            p.push([v[4], v[5], v[6]]);
            o += 28;
        }
        clips.push(Clip { id, frames, offset, q, p });
    }
    eprintln!("ra anim: {} clips, {nj} joints ({})", clips.len(), dir.display());
    Some(Clips { joints: nj, clips })
}

/// `DL_RA_ANIM`: 1 (default in this build) = on, 0 = the game's own animation.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_RA_ANIM").map_or(true, |v| v.trim() != "0"))
}

/// The hero's animation this field (moby +0x54, +0x44 / sequence frame count).
pub fn is_walk_run(anim: u8) -> bool {
    matches!(anim, 6 | 7 | 0x56 | 0x5C | 0x5E | 0x60)
}

/// What rig_pose blends this field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mix {
    /// the game's phase (0..1) of the clips (the clip's own offset is added when sampling)
    pub phase: f32,
    /// 0 walk .. 1 run
    pub run: f32,
    /// 0 the game's legs .. 1 RA legs
    pub weight: f32,
    /// 0 legs only .. 1 the whole body and the ears (times weight)
    pub full: f32,
}

/// One field of game state for `Track`.
#[derive(Clone, Copy, Debug)]
pub struct Game {
    pub anim: u8,
    pub phase: f32,
    /// nothing in the hands: the whole body may take RA's (else legs only, the hands stay on the weapon)
    pub empty: bool,
    /// the hero left the ground states (jump, attack, damage, hang): the quick blend out
    pub quick: bool,
}

/// One player's blend state, stepped on game fields.
#[derive(Clone, Copy, Debug)]
pub struct Track {
    field: u64,
    mix: Mix,
    /// phase per field while walking or running (kept going while blending out)
    rate: f32,
    on: bool,
}

impl Default for Track {
    fn default() -> Self {
        Track { field: u64::MAX, mix: Mix { phase: 0.0, run: 0.0, weight: 0.0, full: 0.0 }, rate: 0.0, on: false }
    }
}

impl Track {
    pub fn step(&mut self, field: u64, g: Game) -> Option<Mix> {
        if self.field == u64::MAX || field < self.field || field - self.field > 600 {
            // first field, a replay restarted or a long gap: start over
            *self = Track::default();
            self.field = field.saturating_sub(1);
        }
        let n = (field - self.field) as f32;
        if n > 0.0 {
            self.field = field;
            let m = &mut self.mix;
            let on = is_walk_run(g.anim) && g.phase.is_finite();
            let toward = |v: f32, t: f32, fields: f32| if v < t { (v + n / fields).min(t) } else { (v - n / fields).max(t) };
            if on {
                let run = (g.anim != 6) as u8 as f32;
                if self.on && m.weight > 0.0 {
                    let d = (g.phase - m.phase).rem_euclid(1.0);
                    // a jump back or a long step (a new animation began): keep the old rate
                    if d < 0.25 * n {
                        self.rate = d / n;
                    }
                } else {
                    self.rate = 0.0;
                }
                m.phase = g.phase.rem_euclid(1.0);
                m.run = if m.weight <= 0.0 { run } else { toward(m.run, run, IN_FIELDS) };
                m.full = if m.weight <= 0.0 { g.empty as u8 as f32 } else { toward(m.full, g.empty as u8 as f32, IN_FIELDS) };
                m.weight = toward(m.weight, 1.0, IN_FIELDS);
            } else {
                m.phase = (m.phase + self.rate * n).rem_euclid(1.0);
                m.weight = toward(m.weight, 0.0, if g.quick { QUICK_FIELDS } else { IN_FIELDS });
            }
            self.on = on;
        }
        (self.mix.weight > 0.0).then_some(self.mix)
    }
}

/// The joints of a clip at a phase (0..1, the clip's offset added): frames interpolated (nlerp, linear).
fn sample(c: &Clip, nj: usize, phase: f32) -> (Vec<[f32; 4]>, Vec<[f32; 3]>) {
    let x = (phase + c.offset).rem_euclid(1.0) * c.frames as f32;
    let i0 = (x.floor() as usize).min(c.frames - 1);
    let i1 = (i0 + 1) % c.frames;
    let a = (x - x.floor()).clamp(0.0, 1.0);
    let q = (0..nj).map(|j| nlerp(c.q[i0 * nj + j], c.q[i1 * nj + j], a)).collect();
    let p = (0..nj).map(|j| lerp3(c.p[i0 * nj + j], c.p[i1 * nj + j], a)).collect();
    (q, p)
}

/// The RA joints for a mix: walk and run blended.
fn ra_joints(clips: &Clips, m: &Mix) -> Option<(Vec<[f32; 4]>, Vec<[f32; 3]>)> {
    let nj = clips.joints;
    let get = |id: u32| clips.clips.iter().find(|c| c.id == id);
    let (walk, run) = (get(0), get(1));
    match (walk, run) {
        (Some(w), Some(r)) if m.run > 0.0 && m.run < 1.0 => {
            let (qa, pa) = sample(w, nj, m.phase);
            let (qb, pb) = sample(r, nj, m.phase);
            Some((qa.iter().zip(&qb).map(|(a, b)| nlerp(*a, *b, m.run)).collect(), pa.iter().zip(&pb).map(|(a, b)| lerp3(*a, *b, m.run)).collect()))
        }
        _ => {
            let c = if m.run >= 0.5 { run.or(walk) } else { walk.or(run) }?;
            Some(sample(c, nj, m.phase))
        }
    }
}

/// rig_pose, before placing: the turns `d` and (in the returned pose) the joint places blended towards RA's; the second
/// value: the ears' RA turns (model joint, turn without scale) and their weight, for `ears` after placing.
pub fn apply(rig: &Rig, pose: &Pose, d: &mut [[[f32; 3]; 3]]) -> Option<(Pose, Vec<(usize, [f32; 4])>, f32)> {
    let clips = rig.anim.as_ref()?;
    let m = pose.ra?;
    if m.weight <= 0.0 || d.len() < JOINTS || pose.joints.len() < JOINTS {
        return None;
    }
    let (q, p) = ra_joints(clips, &m)?;
    let (w, full) = (m.weight.clamp(0.0, 1.0), m.full.clamp(0.0, 1.0));
    let native = |j: usize| [pose.joints[j][3][0], pose.joints[j][3][1], pose.joints[j][3][2]];
    // RA's joints hang from the pelvis: the game's (legs only) or RA's own (the whole body)
    let anchor = lerp3(native(PELVIS), p[PELVIS], full);
    let mut at: Vec<[f32; 3]> = (0..JOINTS).map(|j| add3(sub3(p[j], p[PELVIS]), anchor)).collect();
    // soles: RA's lowest no more than SOLE_SLACK above or below the game's; past that the whole body moves (not the leg)
    let low = |f: &dyn Fn(usize) -> [f32; 3]| SOLES.iter().map(|&j| f(j)[2]).fold(f32::INFINITY, f32::min);
    let diff = low(&|j| at[j]) - low(&native);
    let dz = if diff.is_finite() { diff - diff.clamp(-SOLE_SLACK, SOLE_SLACK) } else { 0.0 };
    for a in &mut at {
        a[2] -= dz;
    }
    let mut out = pose.clone();
    for j in 0..JOINTS {
        let wj = if LEGS.contains(&j) { w } else { w * full };
        // every joint follows the pelvis height fix by the legs' weight (at[] carries it by wj, the rest added here)
        let mut pos = lerp3(native(j), at[j], wj);
        pos[2] -= dz * (w - wj);
        out.joints[j][3][..3].copy_from_slice(&pos);
        let s = det3(&d[j]).cbrt();
        if wj <= 0.0 || !(s.is_finite() && s > 1e-6) {
            continue;
        }
        let qn = mat_quat(&d[j].map(|r| r.map(|x| x / s)));
        d[j] = quat_mat(nlerp(qn, q[j], wj)).map(|r| r.map(|x| x * s));
    }
    let ears: Vec<(usize, [f32; 4])> = (JOINTS..clips.joints.min(rig.joints.len()))
        .filter(|&i| rig.names.get(i).is_some_and(|n| n.contains("_ear_")))
        .map(|i| (i, q[i]))
        .collect();
    Some((out, ears, w * full))
}

/// After placing: the ears take RA's turns (by `w`, the head's scale kept), each placed again from its parent.
pub fn ears(rig: &Rig, out: &mut [([f32; 3], [[f32; 3]; 3])], ears: &[(usize, [f32; 4])], w: f32) {
    if w <= 0.0 {
        return;
    }
    for &(i, q) in ears {
        let Some(&(parent, _, bind)) = rig.joints.get(i) else { continue };
        if parent < 0 || parent as usize >= i || i >= out.len() {
            continue;
        }
        let t = out[i].1;
        let s = det3(&t).cbrt();
        if !(s.is_finite() && s > 1e-6) {
            continue;
        }
        let qb = nlerp(mat_quat(&t.map(|r| r.map(|x| x / s))), q, w);
        out[i].1 = quat_mat(qb).map(|r| r.map(|x| x * s));
        let (pp, pt) = out[parent as usize];
        let pb = rig.joints[parent as usize].2;
        out[i].0 = add3(pp, super::mul3(&pt, sub3(bind, pb)));
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
}
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|c| a[c] + b[c])
}
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|c| a[c] - b[c])
}
fn det3(m: &[[f32; 3]; 3]) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}
fn qnorm(q: [f32; 4]) -> [f32; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-12 { q.map(|x| x / l) } else { [0.0, 0.0, 0.0, 1.0] }
}
/// Normalised linear blend on the shorter arc.
fn nlerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let s = if dot < 0.0 { -1.0 } else { 1.0 };
    qnorm(std::array::from_fn(|k| a[k] * (1.0 - t) + b[k] * s * t))
}
/// Rotation matrix (column vectors: v' = M v, as D_j) -> quaternion xyzw (scipy's convention, anim_pack.py).
fn mat_quat(m: &[[f32; 3]; 3]) -> [f32; 4] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s]
    };
    qnorm(q)
}
fn quat_mat(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [x, y, z, w] = q;
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quaternion_round_trip() {
        for q in [[0.0, 0.0, 0.0, 1.0], qnorm([0.3, -0.5, 0.1, 0.8]), qnorm([0.9, 0.1, -0.2, 0.05]), qnorm([-0.1, 0.7, 0.7, 0.02])] {
            let r = mat_quat(&quat_mat(q));
            let dot: f32 = (0..4).map(|k| q[k] * r[k]).sum();
            assert!((dot.abs() - 1.0).abs() < 1e-4, "{q:?} -> {r:?}");
        }
    }

    #[test]
    fn blends_in_and_out_on_game_fields() {
        let walk = |phase| Game { anim: 6, phase, empty: true, quick: false };
        let idle = Game { anim: 0, phase: 0.0, empty: true, quick: false };
        let mut t = Track::default();
        assert_eq!(t.step(100, idle), None);
        let m = t.step(101, walk(0.0)).unwrap();
        assert!((m.weight - 1.0 / 8.0).abs() < 1e-6 && m.full == 1.0 && m.run == 0.0);
        // the same field again (a vblank without a new field, a pause): nothing moves
        assert_eq!(t.step(101, walk(0.5)), Some(m));
        for f in 102..=108 {
            t.step(f, walk((f - 101) as f32 * 0.03));
        }
        assert_eq!(t.step(109, walk(0.24)).unwrap().weight, 1.0);
        // blend out keeps the phase going at the last rate
        let out = t.step(110, idle).unwrap();
        assert!((out.weight - 7.0 / 8.0).abs() < 1e-6 && (out.phase - 0.27).abs() < 1e-4);
        // a jump: the quick blend out
        let jump = Game { anim: 0x14, phase: 0.0, empty: true, quick: true };
        assert!((t.step(111, jump).unwrap().weight - 0.625).abs() < 1e-6);
        assert!(t.step(114, jump).is_none());
    }

    #[test]
    fn weapon_in_hand_blends_to_legs_only() {
        let mut t = Track::default();
        let run = |empty| Game { anim: 7, phase: 0.1, empty, quick: false };
        for f in 1..=10 {
            t.step(f, run(true));
        }
        let m = t.step(11, Game { anim: 0x5C, ..run(false) }).unwrap();
        assert!((m.full - 7.0 / 8.0).abs() < 1e-6 && m.weight == 1.0 && m.run == 1.0);
    }
}
