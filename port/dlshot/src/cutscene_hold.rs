use dlcore::gsfull::gs::Capture;

// State slots are CAP_REGS positions + 1; ZBUF_2 is the extra slot 32.
const FRAME: usize = 29;
const TEST: usize = 24;
const ZBUF: usize = 31;

#[derive(Default, Debug, PartialEq)]
pub struct Structure {
    pub world: bool,
    pub service: bool,
    pub black: bool,
}

pub fn inspect(cap: &Capture) -> Structure {
    let mut result = Structure::default();
    let mut transfer_widths = 0;
    let mut depth_triangles = 0;
    let main = cap.main_fbp.unwrap_or(dlcore::gsfull::MAIN_FBP) as u64;
    for (ty, v, si) in &cap.prims {
        let s = &cap.states[*si as usize];
        let at = s[0];
        let c = ((at >> 9) & 1) as usize;
        let frame = s[FRAME + c];
        if matches!(*ty, 3..=5) {
            let depth = v[0].z != v[1].z || v[0].z != v[2].z;
            // Scratch-target geometry does not establish a complete main image.
            depth_triangles += usize::from(frame & 511 == main && depth);
            if depth_triangles >= 32 {
                result.world = true;
                return result;
            }
        }
        if *ty == 6 {
            let test = s[TEST + c];
            let zbuf = s[ZBUF + c];
            let width = (frame >> 16) & 63;
            // Texture-copy ladder into narrow scratch targets, with depth writes
            // masked. Match draw state and shape, independent of VU program/PC.
            if at == 0x316 && test == 0x30802 && zbuf == 0x1_0000_0000
                && frame & 511 != main && matches!(width, 1 | 2 | 4)
                && v[0].x != v[1].x && v[0].y != v[1].y
            {
                transfer_widths |= width;
            }
            if frame & 511 == main && at & 0x10 == 0
                && v[0].rgba[..3] == [0, 0, 0] && v[1].rgba[..3] == [0, 0, 0]
                && v[0].x.abs_diff(v[1].x) >= 512 * 16
                && v[0].y.abs_diff(v[1].y) >= 400 * 16
            { result.black = true; }
        }
    }
    result.service = transfer_widths == 7;
    result
}

#[derive(Default)]
pub struct Hold {
    last_world: Option<(u64, std::time::Instant)>,
    last_seq: Option<u64>,
}

impl Hold {
    pub fn reset(&mut self) { *self = Self::default(); }

    pub fn update(&mut self, seq: u64, s: &Structure, now: std::time::Instant) -> bool {
        if self.last_seq.is_some_and(|last| seq <= last || seq - last > 10) { self.reset(); }
        self.last_seq = Some(seq);
        if s.world {
            self.last_world = Some((seq, now));
            return false;
        }
        let candidate = s.service && !s.black;
        let hold = candidate && self.last_world.is_some_and(|(field, at)|
            seq - field <= 18 && now.saturating_duration_since(at) <= std::time::Duration::from_millis(500));
        if !hold { self.last_world = None; }
        hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dlcore::gsfull::gs::Vtx;
    use std::time::{Duration, Instant};

    #[test]
    fn capture_register_slots_match() {
        use dlcore::gsfull::gs::CAP_REGS;
        for (slot, register) in [(FRAME, 0x4c), (TEST, 0x47), (ZBUF, 0x4e)] {
            assert_eq!(CAP_REGS[slot - 1], register);
            if slot != ZBUF { assert_eq!(CAP_REGS[slot], register + 1); }
        }
        // gs captures ZBUF_2 separately in states[32].
        assert_eq!(CAP_REGS.len(), 31);
    }

    #[test]
    fn only_main_target_depth_establishes_world() {
        let mut cap = Capture::default();
        cap.main_fbp = Some(0xf4);
        cap.states.push([0; 33]);
        cap.states[0][FRAME] = 0x1e0;
        let mut vertices = [Vtx { x: 32768, y: 32768, ..Default::default() }; 3];
        vertices[0].z = 100_000;
        vertices[1].z = 110_000;
        vertices[2].z = 120_000;
        cap.prims = vec![(4, vertices, 0); 5018];
        assert!(!inspect(&cap).world);
        cap.states[0][FRAME] = 0xf4;
        cap.prims.truncate(31);
        assert!(!inspect(&cap).world);
        cap.prims.push((4, vertices, 0));
        assert!(inspect(&cap).world); // Q and collapsed XY do not affect this test.
        cap.states[0][0] = 1 << 9;
        assert!(!inspect(&cap).world);
        cap.states[0][FRAME + 1] = 0xf4;
        assert!(inspect(&cap).world);
        cap.main_fbp = Some(0x80);
        assert!(!inspect(&cap).world);
        for (_, v, _) in &mut cap.prims { v[1].z = v[0].z; v[2].z = v[0].z; }
        cap.states[0][FRAME + 1] = 0x80;
        assert!(!inspect(&cap).world);
    }

    #[test]
    fn transfer_ladder_and_black_main_sprite() {
        let mut cap = Capture::default();
        cap.main_fbp = Some(0xf4);
        let vertices = [
            Vtx { x: 0, y: 0, ..Default::default() },
            Vtx { x: 512 * 16, y: 448 * 16, ..Default::default() },
            Vtx::default(),
        ];
        for width in [1, 2, 4] {
            let mut state = [0; 33];
            state[0] = 0x316;
            state[FRAME + 1] = (width << 16) | 0x1e0;
            state[TEST + 1] = 0x30802;
            state[ZBUF + 1] = 0x1_0000_0000;
            cap.prims.push((6, vertices, cap.states.len() as u32));
            cap.states.push(state);
        }
        assert!(inspect(&cap).service);
        cap.states[2][TEST + 1] = 0;
        assert!(!inspect(&cap).service);
        cap.states[2][TEST + 1] = 0x30802;
        let mut black = [0; 33];
        black[FRAME] = 0xf4;
        cap.states.push(black);
        cap.prims.push((6, vertices, 3));
        assert!(inspect(&cap).black);
        cap.states[3][FRAME] = 0x1e0;
        assert!(!inspect(&cap).black);
    }

    #[test]
    fn bounded_hold_and_immediate_return() {
        let now = Instant::now();
        let world = Structure { world: true, ..Default::default() };
        let service = Structure { service: true, ..Default::default() };
        let mut h = Hold::default();
        assert!(!h.update(10, &service, now)); // no previous full image
        assert!(!h.update(11, &world, now));
        for seq in 12..=29 { assert!(h.update(seq, &service, now)); }
        assert!(!h.update(30, &service, now)); // cannot stick on a long load
        assert!(!h.update(31, &service, now));
        assert!(!h.update(32, &world, now));
        assert!(h.update(33, &service, now));
        assert!(!h.update(34, &world, now)); // first world is never hidden
        assert!(h.update(35, &service, now + Duration::from_millis(500)));
        assert!(!h.update(36, &service, now + Duration::from_millis(501)));
    }

    #[test]
    fn menu_black_movie_and_discontinuity_disarm() {
        let now = Instant::now();
        let world = Structure { world: true, ..Default::default() };
        let service = Structure { service: true, ..Default::default() };
        for negative in [Structure::default(), Structure { black: true, ..service }] {
            let mut h = Hold::default();
            h.update(1, &world, now);
            assert!(!h.update(2, &negative, now));
            assert!(!h.update(3, &service, now));
        }
        let mut h = Hold::default();
        h.update(1, &world, now);
        h.reset(); // movie path
        assert!(!h.update(2, &service, now));
        h.update(3, &world, now);
        assert!(!h.update(14, &service, now));
        h.update(15, &world, now);
        assert!(!h.update(1, &service, now));
    }
}
