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

/// The title's "Press START" over a picture (`ee_oracle::TitleText`, game counter `n`): the drawer's blink
/// (0x449d20: t = (cos(pi * ((n % 100) / 50 - 1)) + 1) / 2 between its two colours), shadow then text, GS blending
/// (Cs - Cd) * As + Cd with As = vertex alpha x texel alpha.
pub fn title_overlay(p: &mut Picture, t: &ee_oracle::TitleText, n: u32) {
    let f = (n % 100) as f32 / 50.0 - 1.0;
    let k = ((std::f32::consts::PI * f).cos() + 1.0) * 0.5;
    let ch = |c: u32, i: u32| ((c >> (8 * i)) & 0xff) as f32;
    let main: [f32; 4] = std::array::from_fn(|i| ch(t.colors[0], i as u32) * (1.0 - k) + ch(t.colors[1], i as u32) * k);
    let shadow: [f32; 4] = std::array::from_fn(|i| ch(t.shadow, i as u32));
    let (pw, ph) = (p.w as i64, p.h as i64);
    let (sw, sh) = (t.w.max(1) as i64, t.h.max(1) as i64);
    let ya = (t.y0 as i64 * ph).div_euclid(sh).max(0);
    let yb = (((t.y0 as i64 + t.bh as i64) * ph + sh - 1) / sh).min(ph);
    let xa = (t.x0 as i64 * pw).div_euclid(sw).max(0);
    let xb = (((t.x0 as i64 + t.bw as i64) * pw + sw - 1) / sw).min(pw);
    for py in ya..yb {
        let sy = py * sh / ph - t.y0 as i64;
        if sy < 0 || sy >= t.bh as i64 {
            continue;
        }
        for px in xa..xb {
            let sx = px * sw / pw - t.x0 as i64;
            if sx < 0 || sx >= t.bw as i64 {
                continue;
            }
            let k = (sy * t.bw as i64 + sx) as usize;
            let o = ((py * pw + px) * 4) as usize;
            for (cov, col) in [(t.shadow_cov[k], shadow), (t.main_cov[k], main)] {
                if cov == 0 {
                    continue;
                }
                let a = (col[3] * cov as f32 / (128.0 * 128.0)).min(1.0);
                for c in 0..3 {
                    let d = p.rgba[o + c] as f32;
                    p.rgba[o + c] = (col[c].min(255.0) * a + d * (1.0 - a)).round() as u8;
                }
            }
        }
    }
}

/// Movie subtitles (`ee_oracle::MovieSubs`) at game field `n`: the lines showing then, each layer's colour faded by
/// the drawer's level against the level it was captured at (normal lines: alpha and brightness, "*" lines: alpha),
/// GS blending Cd + (Cs - Cd) * As (As = alpha x coverage, may exceed 1), clamped.
pub fn subs_overlay(p: &mut Picture, s: &ee_oracle::MovieSubs, n: i32) {
    let (pw, ph) = (p.w as i64, p.h as i64);
    let (sw, sh) = (s.w.max(1) as i64, s.h.max(1) as i64);
    for l in s.lines.iter().filter(|l| l.start <= n && n <= l.end) {
        let r = ee_oracle::SubLine::level(l.star, l.start, l.end, n).max(0) as f32 / l.cap.max(1) as f32;
        let k = if l.star { 1.0 } else { r };
        for y in &l.layers {
            let ch = |i: u32| ((y.rgba >> (8 * i)) & 0xff) as f32;
            let col = [ch(0) * k, ch(1) * k, ch(2) * k, ch(3) * r];
            let ya = (y.y0 as i64 * ph).div_euclid(sh).max(0);
            let yb = (((y.y0 as i64 + y.bh as i64) * ph + sh - 1).div_euclid(sh)).min(ph);
            let xa = (y.x0 as i64 * pw).div_euclid(sw).max(0);
            let xb = (((y.x0 as i64 + y.bw as i64) * pw + sw - 1).div_euclid(sw)).min(pw);
            for py in ya..yb {
                let sy = py * sh / ph - y.y0 as i64;
                if sy < 0 || sy >= y.bh as i64 {
                    continue;
                }
                for px in xa..xb {
                    let sx = px * sw / pw - y.x0 as i64;
                    if sx < 0 || sx >= y.bw as i64 {
                        continue;
                    }
                    let cov = y.cov[(sy * y.bw as i64 + sx) as usize];
                    if cov == 0 {
                        continue;
                    }
                    let a = col[3] * cov as f32 / (128.0 * 128.0);
                    let o = ((py * pw + px) * 4) as usize;
                    for c in 0..3 {
                        let d = p.rgba[o + c] as f32;
                        p.rgba[o + c] = (d + (col[c].min(255.0) - d) * a).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }
}

/// HD movie pack (port/tools/movie_pack): an MPEG-2 video stream `<pack>/<lba as 8 hex digits>.m2v` shown instead of the
/// disc's picture, same frame count and rate; the sound still comes from the disc. The pack directory is DL_MOVIE_PACK
/// (0: off), else `movies_hd` next to the executable.
fn hd_stream(lba: u32) -> Option<(std::path::PathBuf, Vec<u8>)> {
    let dir = match std::env::var_os("DL_MOVIE_PACK") {
        Some(v) if v == "0" => return None,
        Some(v) => std::path::PathBuf::from(v),
        None => std::env::current_exe().ok()?.parent()?.join("movies_hd"),
    };
    let path = dir.join(format!("{lba:08x}.m2v"));
    let data = std::fs::read(&path).ok()?;
    (data.len() > 12 && data[..4] == [0, 0, 1, 0xb3]).then_some((path, data))
}

/// The pack's pictures in order, decoded several GOPs at a time on the rayon pool (one 1080p MPEG-2 decoder is ~3x
/// too slow for 25 fps). The pack is cut at its GOP headers (closed GOPs, see movie_pack.py); each piece gets the
/// stream's sequence header in front.
fn hd_pictures(hd: Vec<u8>, ptx: std::sync::mpsc::SyncSender<Picture>, stop: std::sync::Arc<std::sync::atomic::AtomicBool>) {
    use rayon::prelude::*;
    let mut cuts: Vec<usize> = hd.windows(4).enumerate().filter(|(_, w)| *w == [0, 0, 1, 0xb8]).map(|(i, _)| i).collect();
    if cuts.is_empty() {
        cuts.push(hd.len());
    }
    let head = &hd[..cuts[0]];
    let mut pieces: Vec<&[u8]> = cuts.windows(2).map(|w| &hd[w[0]..w[1]]).collect();
    if cuts[0] < hd.len() {
        pieces.push(&hd[*cuts.last().unwrap()..]);
    }
    let par = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 8);
    for group in pieces.chunks(par) {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let pics: Vec<Vec<Picture>> = group.par_iter().map(|piece| {
            let mut d = oxideav_mpeg12video::SequenceDecoder::new();
            let mut buf = head.to_vec();
            buf.extend_from_slice(piece);
            d.push(&buf);
            d.finish();
            let mut v = Vec::new();
            while let Ok(Some(f)) = d.next_frame() {
                v.push(yuv_to_rgba(&f.frame));
            }
            v
        }).collect();
        for p in pics.into_iter().flatten() {
            if ptx.send(p).is_err() {
                return;
            }
        }
    }
}

const FPS: [f64; 9] = [25.0, 23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0];

/// Play the PSS range specified by the game. Returns the number of pictures presented and whether it was skipped.
pub fn play(
    mut iso: std::fs::File, lba: u32, length: u32, track_id: u8,
    sink: &dyn Fn(Picture, f64), audio: &dyn Fn(&[(i16, i16)]), skip: &mut dyn FnMut() -> bool,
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
    let hd = hd_stream(lba);
    if let Some((path, data)) = &hd {
        eprintln!("movie: HD pack {} ({} bytes)", path.display(), data.len());
    }
    let hd = hd.map(|h| h.1);
    let worker = std::thread::spawn(move || {
        let mut dec = oxideav_mpeg12video::SequenceDecoder::new();
        // the pack's pictures come from their own decoding thread; the disc's packs give the sound only
        let hd_thread = hd.map(|hd| {
            let (ptx, stop) = (ptx.clone(), stop2.clone());
            std::thread::spawn(move || hd_pictures(hd, ptx, stop))
        });
        let hd = hd_thread.is_some();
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
                        if !hd {
                            dec.push(payload);
                        }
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
        if let Some(t) = hd_thread {
            let _ = atx.send(std::mem::take(&mut track.pcm));
            let _ = t.join();
        }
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
    let (mut max_late, mut dropped) = (Duration::ZERO, 0u64);
    while !ended_video {
        skipped = skip();
        if skipped {
            break;
        }
        if let Some(p) = cur.take() {
            // the picture's time on the movie's own clock (dropped pictures still count)
            sink(p, idx as f64 / fps);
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
        let mut due = t0 + frame_dt * idx as u32;
        loop {
            match prx.recv_timeout(Duration::from_millis(30)) {
                Ok(p) => {
                    if let Some(wait) = due.checked_duration_since(Instant::now()) {
                        std::thread::sleep(wait);
                    } else {
                        // the audio runs on the wall clock: a picture later than a whole frame is dropped so the
                        // video catches up instead of drifting behind the sound for the rest of the movie
                        let late = Instant::now() - due;
                        max_late = max_late.max(late);
                        if late > frame_dt {
                            dropped += 1;
                            idx += 1;
                            due = t0 + frame_dt * idx as u32;
                            continue;
                        }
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
    eprintln!("movie: {fps:.2} fps, {idx} frames in {:.2} s (video clock {:.2} s), latest picture {} ms, dropped {dropped}",
        t0.elapsed().as_secs_f64(), (frame_dt * idx as u32).as_secs_f64(), max_late.as_millis());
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
