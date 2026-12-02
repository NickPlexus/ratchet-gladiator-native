//! Host-side player for the game's PSS movies (MPEG-2 video + five PS-ADPCM audio tracks in private stream 1).
//!
//! The retail player (front-end overlay 0x4efef8) needs the PS2's IPU and a streaming 989snd; the port plays the movie
//! itself instead: `oracle_gl::MOVIE_HOOK` calls [`play`] with the disc LBA the game passed, [`play`] demuxes the stream,
//! decodes the video (pure-Rust MPEG-2 decoder, `oxideav-mpeg12video`, MIT) and the ADPCM audio and paces both on one clock.
//! Frames go to the window through `sink`, samples to `ee_oracle::snd_lle::SAMPLES` (the audio device queue).

use std::io::{Read, Seek, SeekFrom};
use std::sync::mpsc::{sync_channel, RecvTimeoutError};
use std::time::{Duration, Instant};

const SECTOR: u64 = 2048;
/// The movie's packs are 8 sectors each (16 KB).
const PACK: usize = 8 * SECTOR as usize;

/// One decoded picture: RGBA8, `w` x `h`.
pub struct Picture {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

/// PS2 ADPCM (VAG) decoder state of one channel.
#[derive(Default, Clone, Copy)]
struct Vag {
    h1: i32,
    h2: i32,
}

const VAG_COEF: [(i32, i32); 5] = [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)];

impl Vag {
    /// One 16-byte frame -> 28 samples.
    fn frame(&mut self, f: &[u8], out: &mut [i16; 28]) {
        let shift = (f[0] & 0xf) as u32;
        let pred = ((f[0] >> 4) as usize).min(4);
        let (c1, c2) = VAG_COEF[pred];
        for i in 0..28 {
            let byte = f[2 + i / 2];
            let nib = if i % 2 == 0 { byte & 0xf } else { byte >> 4 } as i32;
            let mut s = (nib << 12) as i16 as i32 >> shift.min(12);
            s += (self.h1 * c1 + self.h2 * c2 + 32) >> 6;
            let s = s.clamp(-32768, 32767);
            self.h2 = self.h1;
            self.h1 = s;
            out[i] = s as i16;
        }
    }
}

/// An SS2 audio track (`SShd` + `SSbd` header, then interleaved ADPCM): bytes in, stereo samples out.
struct Track {
    buf: Vec<u8>,
    header_done: bool,
    rate: u32,
    channels: usize,
    interleave: usize,
    vag: [Vag; 2],
    /// decoded stereo frames not yet handed out
    pcm: Vec<(i16, i16)>,
}

impl Track {
    fn new() -> Track {
        Track { buf: Vec::new(), header_done: false, rate: 48000, channels: 2, interleave: 0x20, vag: [Vag::default(); 2], pcm: Vec::new() }
    }

    fn push(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
        if !self.header_done {
            // SShd (size 0x18) then SSbd: 8-byte chunk headers
            if self.buf.len() < 40 {
                return;
            }
            if &self.buf[..4] == b"SShd" {
                let u = |o: usize| u32::from_le_bytes(self.buf[o..o + 4].try_into().unwrap());
                self.rate = u(12);
                self.channels = (u(16) as usize).clamp(1, 2);
                self.interleave = (u(20) as usize).max(16);
                self.buf.drain(..40);
            }
            self.header_done = true;
        }
        let group = self.interleave * self.channels;
        let mut used = 0;
        while self.buf.len() - used >= group {
            let blk = &self.buf[used..used + group];
            let mut chan = vec![Vec::<i16>::new(); self.channels];
            for (c, out) in chan.iter_mut().enumerate() {
                let mut tmp = [0i16; 28];
                for f in blk[c * self.interleave..(c + 1) * self.interleave].chunks_exact(16) {
                    self.vag[c].frame(f, &mut tmp);
                    out.extend_from_slice(&tmp);
                }
            }
            for i in 0..chan[0].len() {
                let l = chan[0][i];
                let r = if self.channels > 1 { chan[1][i] } else { l };
                self.pcm.push((l, r));
            }
            used += group;
        }
        self.buf.drain(..used);
    }
}

fn yuv_to_rgba(fb: &oxideav_mpeg12video::FrameBuffer) -> Picture {
    let (w, h) = (fb.width, fb.height);
    let mut rgba = vec![255u8; w * h * 4];
    let (ys, cbs, crs) = (fb.y.samples(), fb.cb.samples(), fb.cr.samples());
    let cw = fb.cb.width();
    for y in 0..h {
        for x in 0..w {
            let yy = ys[y * w + x] as i32 - 16;
            let ci = (y / 2) * cw + x / 2;
            let cb = cbs[ci] as i32 - 128;
            let cr = crs[ci] as i32 - 128;
            let c = 298 * yy;
            let o = (y * w + x) * 4;
            rgba[o] = ((c + 409 * cr + 128) >> 8).clamp(0, 255) as u8;
            rgba[o + 1] = ((c - 100 * cb - 208 * cr + 128) >> 8).clamp(0, 255) as u8;
            rgba[o + 2] = ((c + 516 * cb + 128) >> 8).clamp(0, 255) as u8;
        }
    }
    Picture { w: w as u32, h: h as u32, rgba }
}

const FPS: [f64; 9] = [25.0, 23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0];

/// Play the PSS range specified by the game. Returns the number of pictures presented and whether it was skipped.
pub fn play(
    mut iso: std::fs::File, lba: u32, length: u32, track_id: u8,
    sink: &dyn Fn(Picture), audio: &dyn Fn(&[(i16, i16)]), skip: &mut dyn FnMut() -> bool,
) -> (u64, bool) {
    let start = u64::from(lba) * SECTOR;
    if length < PACK as u32 || !iso.metadata().is_ok_and(|m| start + u64::from(length) <= m.len())
        || iso.seek(SeekFrom::Start(start)).is_err()
    {
        return (0, false);
    }
    let (ptx, prx) = sync_channel::<Picture>(6);
    let (atx, arx) = std::sync::mpsc::channel::<Vec<(i16, i16)>>();
    let (ftx, frx) = std::sync::mpsc::channel::<f64>();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    let worker = std::thread::spawn(move || {
        let mut dec = oxideav_mpeg12video::SequenceDecoder::new();
        let mut track = Track::new();
        let mut fps_sent = false;
        let mut block = vec![0u8; PACK];
        'outer: for _ in 0..length as usize / PACK {
            if stop2.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            if iso.read_exact(&mut block).is_err() {
                break;
            }
            if block[..4] != [0, 0, 1, 0xba] {
                break;
            }
            let mut o = 14 + (block[13] & 7) as usize;
            while o + 6 <= PACK && block[o..o + 3] == [0, 0, 1] {
                let sid = block[o + 3];
                if sid == 0xb9 {
                    break 'outer;
                }
                let len = u16::from_be_bytes([block[o + 4], block[o + 5]]) as usize;
                let end = (o + 6 + len).min(PACK);
                if (sid == 0xe0 || sid == 0xbd) && o + 9 <= end {
                    let hl = block[o + 8] as usize;
                    let payload = &block[(o + 9 + hl).min(end)..end];
                    if sid == 0xe0 {
                        if !fps_sent && payload.len() > 8 && payload[..4] == [0, 0, 1, 0xb3] {
                            let _ = ftx.send(FPS[(payload[7] & 0xf).min(8) as usize]);
                            fps_sent = true;
                        }
                        dec.push(payload);
                    } else if payload.len() > 4 && payload[0] == 0xff && payload[3] == track_id {
                        track.push(&payload[4..]);
                    }
                }
                o = end;
            }
            // video: everything the decoder can finish now
            while let Ok(Some(f)) = dec.next_frame() {
                if ptx.send(yuv_to_rgba(&f.frame)).is_err() {
                    break 'outer;
                }
            }
            if !track.pcm.is_empty() {
                let _ = atx.send(std::mem::take(&mut track.pcm));
            }
        }
        drop(ftx);
        dec.finish();
        while let Ok(Some(f)) = dec.next_frame() {
            if ptx.send(yuv_to_rgba(&f.frame)).is_err() {
                break;
            }
        }
        let _ = atx.send(track.pcm);
    });

    let fps = frx.recv_timeout(Duration::from_secs(5)).unwrap_or(25.0);
    let frame_dt = Duration::from_secs_f64(1.0 / fps);
    // wait for a first picture and some audio, so both start together
    let mut pending: std::collections::VecDeque<(i16, i16)> = Default::default();
    let mut audio_given = 0u64; // stereo frames handed to the device queue
    let first = match prx.recv_timeout(Duration::from_secs(10)) {
        Ok(p) => p,
        Err(_) => {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            drop(prx);
            let _ = worker.join();
            return (0, false);
        }
    };
    let t0 = Instant::now();
    let mut idx = 0u64;
    let mut cur = Some(first);
    let mut ended_video = false;
    let mut skipped = false;
    while !ended_video {
        skipped = skip();
        if skipped {
            break;
        }
        if let Some(p) = cur.take() {
            sink(p);
        }
        // audio: keep ~250 ms ahead of the clock in the device queue
        while let Ok(a) = arx.try_recv() {
            pending.extend(a);
        }
        let want = ((t0.elapsed().as_secs_f64() + 0.25) * 48000.0) as u64;
        if want > audio_given && !pending.is_empty() {
            let n = ((want - audio_given) as usize).min(pending.len());
            let chunk: Vec<(i16, i16)> = pending.drain(..n).collect();
            audio(&chunk);
            audio_given += n as u64;
        }
        idx += 1;
        let due = t0 + frame_dt * idx as u32;
        loop {
            match prx.recv_timeout(Duration::from_millis(30)) {
                Ok(p) => {
                    if let Some(wait) = due.checked_duration_since(Instant::now()) {
                        std::thread::sleep(wait);
                    }
                    cur = Some(p);
                    break;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    ended_video = true;
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    skipped = skip();
                    if skipped {
                        break;
                    }
                }
            }
        }
        if skipped {
            break;
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    // let the rest of the sound play out when the movie ended by itself (a skip cuts it)
    if ended_video && !skipped {
        while let Ok(a) = arx.try_recv() {
            pending.extend(a);
        }
        let rest: Vec<(i16, i16)> = pending.drain(..).collect();
        let (mut off, step) = (0usize, 4800usize);
        while off < rest.len() {
            skipped = skip();
            if skipped {
                break;
            }
            let end = (off + step).min(rest.len());
            audio(&rest[off..end]);
            off = end;
            std::thread::sleep(Duration::from_millis(95));
        }
    }
    drop(prx);
    let _ = worker.join();
    (idx, skipped)
}
