//! The GS-full pipeline: the `Job` stream ee-oracle produces per field (VIF1 chains, GIF DMA) -> VIF1 front end + VU1
//! (`vif.rs`, `vu1.rs`, native microprograms) -> the software GS (`gs.rs`) -> the CRTC read (`crtc.rs`) -> the game's
//! picture as an RGBA image.
//!
//! `Pipe` / `raster` / `crtc::present` are the whole pipeline on one thread (what the proof harness drives, field by
//! field). `start` runs it as two more threads behind bounded channels, so that the throughput is that of the slowest
//! stage and not the sum:
//!
//!   EE thread (retail.rs) --FieldIn--> "gsfull-vu1": VIF1 + VU1 --Field--> "gsfull-gs": raster + CRTC read -> slot
//!
//! A stage blocks (parks) while its neighbour has not caught up; none can be dropped (Jobs carry state such as texture
//! uploads). The newest finished picture is taken with `GsFull::take`.
//!
//! Environment: RAC_GSFULL_THREADS=N rasteriser workers (default: `threads()`), RAC_GSFULL_QUEUE=N fields per channel
//! (default 1), RAC_GSFULL_LOG=1 one stderr line per field (hash, ms per stage), RAC_GSFULL_DUMP=DIR raw RGBA of every
//! presented field to DIR/fNNNN.rgba.
use super::crtc::{present, Crtc};
use super::gs::Gs;
use super::vif::{Out, Vif1};
use super::vu1::Vu1;
use ee_oracle::gs::Job;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Fields a channel between two stages holds (RAC_GSFULL_QUEUE overrides).
pub const QUEUE: usize = 1;

/// One EE field as the oracle hands it over: the graphics jobs and the CRTC registers at the end of the field.
pub struct FieldIn {
    /// Render this field normally but retain the last presented picture during the PAL Vox loader wait.
    pub suppress_present: bool,
    pub jobs: Vec<Job>,
    pub crtc: Crtc,
    pub main_fbp: u32,
    /// The game's open menu screen at the end of the field (ee_oracle::cold::ui_state)
    pub ui: Option<u32>,
    pub ee_timing: Option<(Instant, Instant)>,
}

/// The GS-bound qwords of one field and where each run came from (see `Out::segs`).
#[derive(Default)]
pub struct Field {
    pub suppress_present: bool,
    packets: Option<PacketData>,
    pub qs: Vec<u128>,
    pub segs: Vec<(u32, u8, u8)>,
    /// GS -> memory downloads (madr, qwc), one per segment of path `PATH_DOWNLOAD`, in order.
    pub downloads: Vec<(u32, u32)>,
    /// What the CRTC shows once the field is drawn.
    pub crtc: Crtc,
    pub main_fbp: u32,
    pub ui: Option<u32>,
    /// DISPFB of the last job (what ee-oracle reported when that job was kicked).
    pub job_dispfb: u64,
    /// VIF1 + VU1 time of this field, ns, and the VU1 error count so far.
    pub vu_ns: u64,
    pub vu_cycles: u64,
    pub vu_errors: u64,
    /// The EE field number (0 = the first field run in this session).
    pub field: u64,
    pub timing: Option<super::gs::FieldTiming>,
    /// Native ties of this field (their markers are in `qs`).
    pub ties: super::ties::TieField,
}

/// [PC] (speed) The qword buffers of fields already drawn: a field's GS stream is megabytes, and allocating it fresh every
/// field cost page faults and reallocation copies on the VU1 thread.
static QS_POOL: Mutex<Vec<Vec<u128>>> = Mutex::new(Vec::new());

fn take_qs() -> Vec<u128> {
    QS_POOL.lock().ok().and_then(|mut p| p.pop()).unwrap_or_else(|| Vec::with_capacity(1 << 16))
}

impl Drop for Field {
    fn drop(&mut self) {
        let mut qs = std::mem::take(&mut self.qs);
        if qs.capacity() == 0 {
            return;
        }
        qs.clear();
        if let Ok(mut p) = QS_POOL.lock() {
            if p.len() < 8 {
                p.push(qs);
            }
        }
    }
}

#[cfg(windows)]
fn thread_cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut core::ffi::c_void;
        fn QueryThreadCycleTime(thread: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0;
    // The pseudo-handle belongs to the calling thread and needs no closing.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    cycles
}

#[cfg(not(windows))]
fn thread_cycles() -> u64 {
    0
}

/// VIF1 + VU1 state that lives across fields.
pub struct Pipe {
    vif: Vif1,
    pub vu: Vu1,
    pub out: Out,
    packet_capture: bool,
    packet_job: usize,
    packet_words: usize,
}

#[derive(Default)]
struct PacketData {
    vif: Vec<u8>,
    jobs: Vec<u8>,
    gif: Vec<u128>,
    segs: Vec<(usize, u8, u8)>,
    failed: bool,
}

// Counts all diagnostic buffers, including in-flight chunks and writer backlog.
const PACKET_MEMORY_LIMIT: usize = 32 << 20;
static PACKET_MEMORY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn packet_reserve<T>(v: &mut Vec<T>, additional: usize) -> Result<(), &'static str> {
    let needed = v.len().checked_add(additional).ok_or("size overflow")?;
    if needed <= v.capacity() { return Ok(()); }
    let capacity = needed.checked_next_power_of_two().ok_or("size overflow")?;
    let bytes = (capacity - v.capacity()).checked_mul(std::mem::size_of::<T>()).ok_or("size overflow")?;
    PACKET_MEMORY.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
        used.checked_add(bytes).filter(|&n| n <= PACKET_MEMORY_LIMIT)
    }).map_err(|_| "32 MiB capture memory limit")?;
    if v.try_reserve_exact(capacity - v.len()).is_err() {
        PACKET_MEMORY.fetch_sub(bytes, Ordering::Relaxed);
        return Err("allocation refused");
    }
    Ok(())
}

impl Drop for PacketData {
    fn drop(&mut self) {
        PACKET_MEMORY.fetch_sub(self.vif.capacity() + self.jobs.capacity()
            + self.gif.capacity() * std::mem::size_of::<u128>()
            + self.segs.capacity() * std::mem::size_of::<(usize, u8, u8)>(), Ordering::Relaxed);
    }
}

impl PacketData {
    fn fail(&mut self) {
        *self = Self::default();
        self.failed = true;
    }
}

struct PacketText<'a>(&'a mut Vec<u8>);
impl std::fmt::Write for PacketText<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        packet_reserve(self.0, s.len()).map_err(|_| std::fmt::Error)?;
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

struct PacketWriter {
    ranges: Vec<(u64, u64)>,
    tx: SyncSender<(u64, PacketData, String)>,
}

impl PacketWriter {
    fn new() -> Option<Self> {
        let dir = std::path::PathBuf::from(std::env::var_os("DL_PACKET_CAPTURE_DIR")?);
        let spec = std::env::var("DL_PACKET_CAPTURE_FIELDS").unwrap_or_default();
        let mut ranges = Vec::new();
        for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let parsed = (|| {
                let (a, b) = item.split_once('-').unwrap_or((item, item));
                let a = a.trim().parse::<u64>().ok()?;
                let b = b.trim().parse::<u64>().ok()?;
                (a > 0 && b >= a).then_some((a, b))
            })();
            match parsed {
                Some(range) => ranges.push(range),
                None => {
                    eprintln!("packet capture disabled: invalid field range {item:?}");
                    return None;
                }
            }
        }
        if ranges.is_empty() {
            eprintln!("packet capture disabled: DL_PACKET_CAPTURE_FIELDS is empty");
            return None;
        }
        let (tx, rx) = sync_channel::<(u64, PacketData, String)>(1);
        match std::thread::Builder::new().name("gsfull-packets".into()).spawn(move || {
            use std::io::Write;
            while let Ok((field, data, meta)) = rx.recv() {
                let path = dir.join(format!("f{field:06}"));
                let result = (|| -> std::io::Result<()> {
                    // A directory is complete only after metadata.txt has been written.
                    std::fs::create_dir_all(&dir)?;
                    std::fs::create_dir(&path)?;
                    let mut vif = std::io::BufWriter::new(std::fs::File::create(path.join("vif1.bin"))?);
                    vif.write_all(&data.vif)?;
                    vif.flush()?;
                    let mut gif = std::io::BufWriter::new(std::fs::File::create(path.join("gs_field.bin"))?);
                    for q in &data.gif {
                        gif.write_all(&q.to_le_bytes())?;
                    }
                    gif.flush()?;
                    let mut segs = std::io::BufWriter::new(std::fs::File::create(path.join("gs_field_segs.txt"))?);
                    for (offset, path, prog) in &data.segs {
                        writeln!(segs, "{offset} {path} {prog}")?;
                    }
                    segs.flush()?;
                    std::fs::write(path.join("vif1_jobs.txt"), &data.jobs)?;
                    std::fs::write(path.join("metadata.txt"), meta)?;
                    Ok(())
                })();
                match result {
                    Ok(()) => eprintln!("packet capture: field {field} written to {}", path.display()),
                    Err(e) => eprintln!("packet capture: field {field} FAILED at {}: {e}", path.display()),
                }
            }
        }) {
            Ok(_) => Some(Self { ranges, tx }),
            Err(e) => {
                eprintln!("packet capture disabled: writer thread: {e}");
                None
            }
        }
    }

    fn selected(&self, field: u64) -> bool {
        self.ranges.iter().any(|&(a, b)| a <= field && field <= b)
    }

    fn submit(&self, field: u64, data: PacketData, meta: String) {
        if data.failed { return; }
        if let Err(e) = self.tx.try_send((field, data, meta)) {
            let reason = match e {
                std::sync::mpsc::TrySendError::Full(_) => "writer queue full",
                std::sync::mpsc::TrySendError::Disconnected(_) => "writer disconnected",
            };
            eprintln!("packet capture: field {field} SKIPPED: {reason}");
        }
    }
}

impl Pipe {
    /// `state`: a savestate directory (vu1Memory.bin / vu1MicroMem.bin start VU1 as the savestate left it).
    /// An empty `state` (a cold boot without RAC_GSFULL_STATE) starts VU1 blank: the boot uploads its own programs (MPG).
    pub fn new(state: &str) -> Option<Pipe> {
        let blank = || Some(vec![0u8; 16 << 10]);
        let d = if state.is_empty() { blank() } else { std::fs::read(format!("{state}/vu1Memory.bin")).ok() }?;
        let mi = if state.is_empty() { blank() } else { std::fs::read(format!("{state}/vu1MicroMem.bin")).ok() }?;
        let w: Vec<u32> = mi.get(..64)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let out = Out { prog: super::vif::identify(&w), ..Default::default() };
        Some(Pipe {
            vif: Vif1::new(), vu: Vu1::new(&d, &mi), out,
            packet_capture: false, packet_job: 0, packet_words: 0,
        })
    }

    /// One field's jobs in, its GS qwords out.
    pub fn process(&mut self, jobs: Vec<Job>, crtc: Crtc, main_fbp: u32) -> Field {
        let f = self.process_jobs(jobs, crtc, main_fbp);
        // RAC_GSFULL_QDUMP=<file>: the field's GS qwords (debug; overwritten each field).
        if let Some(p) = std::env::var_os("RAC_GSFULL_QDUMP") {
            let b: Vec<u8> = f.qs.iter().flat_map(|x| x.to_le_bytes()).collect();
            let _ = std::fs::write(p, b);
        }
        f
    }

    fn process_jobs(&mut self, jobs: impl IntoIterator<Item = Job>, crtc: Crtc, main_fbp: u32) -> Field {
        let mut f = Field::default();
        (f.crtc, f.main_fbp, f.qs) = (crtc, main_fbp, take_qs());
        self.append_jobs(&mut f, jobs);
        f
    }

    fn append_jobs(&mut self, f: &mut Field, jobs: impl IntoIterator<Item = Job>) {
        if self.packet_capture && f.packets.is_none() {
            f.packets = Some(PacketData::default());
        }
        for j in jobs {
            if let Some(data) = f.packets.as_mut().filter(|d| !d.failed) {
                use std::fmt::Write;
                let result = (|| -> Result<(), &'static str> {
                    match &j {
                        Job::Vif1(w, marks, disp) => {
                            writeln!(PacketText(&mut data.jobs),
                                "job {} VIF1 word_offset {} word_count {} dispfb {:#x} marks {:?}",
                                self.packet_job, self.packet_words, w.len(), disp, marks
                            ).map_err(|_| "job metadata allocation/limit")?;
                            packet_reserve(&mut data.vif, w.len().checked_mul(4).ok_or("size overflow")?)?;
                            for word in w { data.vif.extend_from_slice(&word.to_le_bytes()); }
                            self.packet_words += w.len();
                        }
                        Job::Gif(qs, disp) => {
                            writeln!(PacketText(&mut data.jobs), "job {} GIF qwords {} dispfb {:#x}", self.packet_job, qs.len(), disp)
                                .map_err(|_| "job metadata allocation/limit")?;
                        }
                        Job::Download(madr, qwc) => {
                            writeln!(PacketText(&mut data.jobs), "job {} DOWNLOAD madr {:#x} qwc {}", self.packet_job, madr, qwc)
                                .map_err(|_| "job metadata allocation/limit")?;
                        }
                    }
                    Ok(())
                })();
                if let Err(reason) = result {
                    eprintln!("packet capture: VIF input discarded: {reason}");
                    data.fail();
                }
                self.packet_job += 1;
            }
            match j {
                Job::Vif1(w, marks, disp) => {
                    f.job_dispfb = disp;
                    // [PC] (speed) VIF1 appends to the field's qwords in place (segment starts are then absolute) instead of
                    // building them apart and copying them over.
                    std::mem::swap(&mut self.out.qs, &mut f.qs);
                    std::mem::swap(&mut self.out.ties, &mut f.ties);
                    self.out.segs.clear();
                    self.vif.feed(&w, &marks, &mut self.vu, &mut self.out);
                    std::mem::swap(&mut self.out.qs, &mut f.qs);
                    std::mem::swap(&mut self.out.ties, &mut f.ties);
                    ee_oracle::gs::recycle_words(w);
                    f.segs.extend_from_slice(&self.out.segs);
                }
                Job::Gif(qs, disp) => {
                    f.job_dispfb = disp;
                    f.segs.push((f.qs.len() as u32, 3, 0));
                    f.qs.extend(qs);
                }
                Job::Download(madr, qwc) => {
                    f.segs.push((f.qs.len() as u32, PATH_DOWNLOAD, 0));
                    f.downloads.push((madr, qwc));
                }
            }
        }
        f.vu_errors = self.vu.st.errors;
    }
}

// VIF1 DMA masks QWC to 16 bits. This value travels in the same FIFO as
// graphics jobs, so the consumer can match a fence to its CRTC snapshot.
const EE_FIELD_END: u32 = u32::MAX;

pub fn end_ee_field(tx: &Sender<Job>) -> bool {
    tx.send(Job::Download(0, EE_FIELD_END)).is_ok()
}

struct FieldChunk {
    field: Field,
    last: bool,
}

/// `Field::segs` path code of a GS -> memory download point (no qwords).
pub const PATH_DOWNLOAD: u8 = 0xd;

/// Feeds a field to the GS. `hud` marks the segments after the last PATH1 one (the widescreen HUD rule's input).
pub fn raster(g: &mut Gs, f: &Field) {
    if let Some(capture) = g.capture.as_mut() {
        capture.main_fbp = Some(f.main_fbp);
    }
    let last1 = f.segs.iter().rposition(|s| s.1 == 1).map(|x| x as i64).unwrap_or(-1);
    let mut tie_base = 0;
    if let Some(capture) = g.capture.as_mut() {
        capture.hud_start = None;
        capture.field_start = capture.prims.len();
        capture.path1.clear();
        if !f.ties.is_empty() {
            tie_base = capture.ties.append(&f.ties);
        }
    }
    g.tie_base = tie_base;
    let mut dl = f.downloads.iter();
    for (i, seg) in f.segs.iter().enumerate() {
        if last1 >= 0 && i as i64 == last1 + 1 {
            if let Some(capture) = g.capture.as_mut() {
                capture.hud_start = Some(capture.prims.len());
            }
        }
        if seg.1 == PATH_DOWNLOAD {
            if let Some(&(madr, qwc)) = dl.next() {
                g.download(madr, qwc);
            }
            continue;
        }
        g.hud = (i as i64) > last1;
        let end = f.segs.get(i + 1).map(|s| s.0 as usize).unwrap_or(f.qs.len());
        g.path = seg.1;
        g.prog = seg.2;
        let before = g.capture.as_ref().map(|c| c.prims.len());
        g.gif_slice(&f.qs[seg.0 as usize..end]);
        if let (1, Some(b), Some(c)) = (seg.1, before, g.capture.as_mut()) {
            let n = c.prims.len();
            match c.path1.last_mut() {
                _ if n <= b => {}
                Some(r) if r.1 == b => r.1 = n,
                _ => c.path1.push((b, n)),
            }
        }
    }
    // A slow frame cut by the vblank right after a PATH1 segment (its rest comes next field) still drew a world: its HUD
    // is empty. With None the whole field counted as 2D and the HUD rule moved pieces of the world (co-op 33 under load:
    // light vertical strips, HUD text torn apart).
    if last1 >= 0 && last1 as usize + 1 == f.segs.len() {
        if let Some(c) = g.capture.as_mut() {
            c.hud_start = Some(c.prims.len());
        }
    }
}

/// FNV-1a of a byte image (the frame hashes of the logs and tests).
pub fn hash(b: &[u8]) -> u64 {
    b.chunks(8).fold(0xcbf2_9ce4_8422_2325u64, |h, c| {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// One presented picture.
pub struct Frame {
    /// The EE field it was drawn for (0 = the first field run in this session).
    pub field: u64,
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

/// Counters of one stage (all times in ns).
#[derive(Default)]
pub struct Stage {
    pub fields: AtomicU64,
    /// Time spent working, and blocked waiting for the neighbours (input empty / output full).
    pub busy_ns: AtomicU64,
    pub wait_ns: AtomicU64,
    pub last_ns: AtomicU64,
    pub max_ns: AtomicU64,
}

impl Stage {
    pub fn work(&self, ns: u64) {
        self.fields.fetch_add(1, Ordering::Relaxed);
        self.busy_ns.fetch_add(ns, Ordering::Relaxed);
        self.last_ns.store(ns, Ordering::Relaxed);
        self.max_ns.fetch_max(ns, Ordering::Relaxed);
    }

    pub fn wait(&self, ns: u64) {
        self.wait_ns.fetch_add(ns, Ordering::Relaxed);
    }

    /// Mean working ms per field over the session so far.
    pub fn mean_ms(&self) -> f64 {
        self.busy_ns.load(Ordering::Relaxed) as f64 / self.fields.load(Ordering::Relaxed).max(1) as f64 / 1e6
    }

    /// Mean blocked ms per field.
    pub fn wait_ms(&self) -> f64 {
        self.wait_ns.load(Ordering::Relaxed) as f64 / self.fields.load(Ordering::Relaxed).max(1) as f64 / 1e6
    }

    pub fn max_ms(&self) -> f64 {
        self.max_ns.load(Ordering::Relaxed) as f64 / 1e6
    }
}

/// The capture published by GS and whether it can still publish another.
#[derive(Default)]
struct CaptureSlot {
    pending: Option<super::gs::Capture>,
    closed: bool,
    /// a movie picture (RGBA8, w, h) for the window; the host's movie player (dl-play) fills it
    movie: Option<(u32, u32, Vec<u8>)>,
}

/// The GS-full threads' shared state.
#[derive(Default)]
pub struct GsFull {
    slot: Mutex<Option<Frame>>,
    /// The EE thread (retail.rs fills it: `Machine::frame` as work, the send into the pipeline as wait), the VIF1 + VU1
    /// stage, and the raster + CRTC read stage.
    pub ee: Stage,
    pub vu: Stage,
    pub ras: Stage,
    /// A thread ended (a panic or the channel closed).
    pub dead: AtomicBool,
    /// Size of the newest picture (the window stretches it to 4:3, or to 16:9 in wide mode).
    dims: AtomicU32,
    /// 16:9 view (`wide.rs`): the picture holds a squeezed 16:9 image, to be shown at 16:9.
    pub wide: bool,
    /// GPU renderer (dl-play, DL_GPU unset or not 0): the GS stage captures prims (`Gs::hw_only`) instead of drawing.
    pub gpu: bool,
    no_frame_drop: bool,
    caps: Mutex<CaptureSlot>,
    capture_ready: Condvar,
    recycled_cap: Mutex<Option<super::gs::Capture>>,
    /// GS -> memory download bytes (EE address, bytes) waiting for the EE thread to write them into RAM.
    pub downloads: Mutex<Vec<(u32, Vec<u8>)>>,
    /// Downloads delivered so far and the wake-up for the EE thread that waits for them (`oracle_gl::dl_sync`).
    pub delivered: std::sync::atomic::AtomicU64,
    pub dl_ready: Condvar,
    /// Highest capture number the GPU thread has completely handled (downloads queued), and the capture number of each queued download.
    pub gpu_done: std::sync::atomic::AtomicU64,
    pub barrier_off: std::sync::atomic::AtomicBool,
    /// Highest capture number the GPU thread has taken (debug)
    pub gpu_taken: std::sync::atomic::AtomicU64,
    /// Highest field the raster stage has finished, and the highest capture number it has published (fields without draws publish nothing).
    pub published: std::sync::atomic::AtomicU64,
    pub last_cap: std::sync::atomic::AtomicU64,
    pub dl_seq: Mutex<Vec<u64>>,
    /// The main target's pixels (FBP 0xF4, 512 x 448, PSMCT32) at the first field, to start the GPU target from.
    init: Mutex<Option<Vec<u32>>>,
}

impl GsFull {
    /// Wake consumers before joining the renderer and destroying its Win32 window.
    pub fn stop_render(&self) {
        {
            let mut slot = self.caps.lock().unwrap_or_else(|e| e.into_inner());
            slot.closed = true;
            slot.pending = None;
            slot.movie = None;
            self.capture_ready.notify_all();
        }
        let _downloads = self.downloads.lock().unwrap_or_else(|e| e.into_inner());
        self.barrier_off.store(true, std::sync::atomic::Ordering::Relaxed);
        self.dl_ready.notify_all();
    }

    /// The newest finished picture (each is handed out once).
    /// Wait for the newest captured field, or for the GS producer to finish.
    pub fn wait_capture(&self) -> Option<super::gs::Capture> {
        let slot = self.caps.lock().ok()?;
        let mut slot = self.capture_ready.wait_while(slot, |slot| slot.pending.is_none() && !slot.closed).ok()?;
        if slot.closed { return None; }
        let cap = slot.pending.take();
        if cap.as_ref().is_some_and(|cap| self.no_frame_drop || cap.gif_dump.is_some()) {
            self.capture_ready.notify_one();
        }
        cap
    }

    /// Hands a movie picture to the GPU thread (it replaces one that was not taken yet).
    pub fn push_movie(&self, w: u32, h: u32, rgba: Vec<u8>) {
        if let Ok(mut slot) = self.caps.lock() {
            slot.movie = Some((w, h, rgba));
            self.capture_ready.notify_all();
        }
    }

    /// Like `wait_capture`, but a movie picture ends the wait too (`Err(picture)`).
    pub fn wait_capture_or_movie(&self) -> Result<Option<super::gs::Capture>, (u32, u32, Vec<u8>)> {
        let Ok(slot) = self.caps.lock() else { return Ok(None) };
        let Ok(mut slot) = self.capture_ready.wait_while(slot, |slot| slot.pending.is_none() && slot.movie.is_none() && !slot.closed) else { return Ok(None) };
        if slot.closed { return Ok(None); }
        if let Some(m) = slot.movie.take() {
            return Err(m);
        }
        let cap = slot.pending.take();
        if cap.as_ref().is_some_and(|cap| self.no_frame_drop || cap.gif_dump.is_some()) {
            self.capture_ready.notify_one();
        }
        Ok(cap)
    }

    /// Adds finished downloads (of capture `seq`) to the queue the EE thread drains.
    pub fn push_downloads(&self, v: &mut Vec<(u32, Vec<u8>)>, seq: u64) {
        if v.is_empty() {
            return;
        }
        if let (Ok(mut d), Ok(mut q)) = (self.downloads.lock(), self.dl_seq.lock()) {
            q.extend(std::iter::repeat(seq).take(v.len()));
            d.append(v);
        }
    }

    /// The GPU thread is done with capture `seq` (its downloads, if any, are queued).
    pub fn mark_done(&self, seq: u64) {
        self.gpu_done.fetch_max(seq, std::sync::atomic::Ordering::SeqCst);
        if let Ok(_g) = self.downloads.lock() {
            self.dl_ready.notify_all();
        }
    }

    /// EE side of the barrier: waits (1 s at most: the first frames of a level can wait for shader compilation) until capture `wait_for` is done, then moves the downloads of captures <= `upto` into `ram`.
    pub fn wait_downloads(&self, wait_for: u64, upto: u64, ram: &mut [u8]) {
        let Ok(d) = self.downloads.lock() else { return };
        // the first frames of a level can keep the GPU thread busy for a second or more (HD textures): the EE waits for it, once; after a timeout the barrier is off
        let ok = if wait_for > 0 && !self.barrier_off.load(std::sync::atomic::Ordering::Relaxed) {
            self.dl_ready.wait_timeout_while(d, std::time::Duration::from_secs(1), |_| !self.barrier_off.load(std::sync::atomic::Ordering::Relaxed) && !(self.published.load(std::sync::atomic::Ordering::SeqCst) >= wait_for && self.gpu_done.load(std::sync::atomic::Ordering::SeqCst) >= self.last_cap.load(std::sync::atomic::Ordering::SeqCst)))
                .map(|(g, t)| {
                    if t.timed_out() {
                                                self.barrier_off.store(true, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("download barrier switched off: timed out waiting for field {wait_for} (gpu done {}, published {}, last capture {}, taken {})", self.gpu_done.load(std::sync::atomic::Ordering::SeqCst), self.published.load(std::sync::atomic::Ordering::SeqCst), self.last_cap.load(std::sync::atomic::Ordering::SeqCst), self.gpu_taken.load(std::sync::atomic::Ordering::SeqCst));
                    }
                    g
                })
        } else {
            Ok(d)
        };
        let Ok(mut d) = ok else { return };
        let Ok(mut q) = self.dl_seq.lock() else { return };
        let n = q.iter().take_while(|&&s| s <= upto).count();
        q.drain(..n);
        for (madr, b) in d.drain(..n) {
            let a = (madr & 0x01ff_fff0) as usize;
            if a + b.len() <= ram.len() {
                ram[a..a + b.len()].copy_from_slice(&b);
            }
        }
    }

    pub fn recycle_capture(&self, mut cap: super::gs::Capture) {
        cap.clear();
        if let Ok(mut slot) = self.recycled_cap.lock() {
            *slot = Some(cap);
        }
    }

    pub fn take_init(&self) -> Option<Vec<u32>> {
        self.init.lock().ok()?.take()
    }

    pub fn take(&self) -> Option<Frame> {
        self.slot.lock().ok()?.take()
    }

    /// Pictures drawn so far.
    pub fn fields(&self) -> u64 {
        self.ras.fields.load(Ordering::Relaxed)
    }

    /// Mean ms per field of the slowest stage's work.
    pub fn mean_ms(&self) -> f64 {
        self.vu.mean_ms().max(self.ras.mean_ms())
    }

    /// Size (w, h) of the newest picture.
    pub fn dims(&self) -> (u32, u32) {
        let d = self.dims.load(Ordering::Relaxed);
        (d >> 16, d & 0xffff)
    }

    /// One line with the mean ms per field of every stage over the session so far.
    pub fn report(&self) -> String {
        format!(
            "EE frame() {:.2} ms (max {:.2}, blocked on send {:.2}), vif+vu1 {:.2} ms (max {:.2}, blocked {:.2}), raster+read {:.2} ms (max {:.2}, blocked {:.2})",
            self.ee.mean_ms(),
            self.ee.max_ms(),
            self.ee.wait_ms(),
            self.vu.mean_ms(),
            self.vu.max_ms(),
            self.vu.wait_ms(),
            self.ras.mean_ms(),
            self.ras.max_ms(),
            self.ras.wait_ms()
        )
    }
}

/// Rasteriser workers: RAC_GSFULL_THREADS, else `default_threads()`.
pub fn threads() -> usize {
    std::env::var("RAC_GSFULL_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(default_threads)
}

/// Measured default (GS_integrate.md, stage G-2): enough workers to finish a busy field inside the budget, few enough
/// to leave cores to the other stages and the game. A third of the logical cores, 2..8.
pub fn default_threads() -> usize {
    (std::thread::available_parallelism().map_or(8, |n| n.get()) / 3).clamp(2, 8)
}

fn queue_len() -> usize {
    std::env::var("RAC_GSFULL_QUEUE").ok().and_then(|v| v.parse().ok()).unwrap_or(QUEUE)
}

/// Marks the shared state dead when a stage's thread ends.
struct Flag {
    shared: Arc<GsFull>,
    closes_capture: bool,
}
impl Drop for Flag {
    fn drop(&mut self) {
        self.shared.dead.store(true, Ordering::SeqCst);
        if self.closes_capture {
            let mut slot = self.shared.caps.lock().unwrap_or_else(|e| e.into_inner());
            slot.closed = true;
            self.shared.capture_ready.notify_all();
        }
    }
}

/// Starts the GS-full threads for the savestate `state` (its GS.bin is the starting local memory). The sender takes one
/// `FieldIn` per EE field; one with no jobs draws nothing and presents nothing.
pub fn start(state: &str, early_jobs: Option<Receiver<Job>>, gpu: bool) -> Option<(SyncSender<FieldIn>, Arc<GsFull>)> {
    // An empty `state` (cold boot): blank local memory, as the console's GS after the BIOS.
    let vram = if state.is_empty() { Some(vec![0u8; super::gs_mem::VRAM_SIZE]) } else { Gs::load_vram(&format!("{state}/GS.bin")) }?;
    let mut pipe = Pipe::new(state)?;
    // native ties draw on the GPU only
    if !gpu {
        pipe.vif.tie.on = 0;
    }
    let wide = super::wide::enabled();
    let no_frame_drop = gpu && std::env::var_os("DL_GPU_NO_FRAME_DROP").is_some_and(|v| v == "1");
    let shared = Arc::new(GsFull { wide, gpu, no_frame_drop, ..Default::default() });
    let q = queue_len();
    let (tx, rx) = sync_channel::<FieldIn>(q);
    let (ftx, frx) = sync_channel::<FieldChunk>(q);
    // Whole-field HUD lookahead and whole-field qword dumps use the legacy path.
    let stream_jobs = gpu && !wide && std::env::var_os("RAC_GSFULL_QDUMP").is_none()
        && std::env::var_os("DL_GS_STREAM_JOBS").is_some_and(|v| v == "1");
    let nthreads = threads();
    let log = std::env::var("RAC_GSFULL_LOG").is_ok_and(|v| v != "0");
    let trace_cycles = gpu && std::env::var_os("DL_TRACE_SLOW_PRESENT").is_some_and(|v| v != "0");
    let dump = std::env::var("RAC_GSFULL_DUMP").ok();
    let packets = PacketWriter::new();
    let packet_ranges = packets.as_ref().map(|p| p.ranges.clone()).unwrap_or_default();
    // Diagnostics: RAC_GSFULL_DROP=1 discards every field in the first stage (the EE thread then runs alone).
    let drop_fields = std::env::var("RAC_GSFULL_DROP").is_ok_and(|v| v != "0");
    // Stage 1: VIF1 + VU1.
    let sh = shared.clone();
    std::thread::Builder::new()
        .name("gsfull-vu1".into())
        .stack_size(64 << 20)
        .spawn(move || {
            let _flag = Flag { shared: sh.clone(), closes_capture: false };
            let mut n = 0u64;
            let aot_mode = pipe.vu.aot_mode;
            let diff_field = std::env::var("DL_VU1_DIFF_FIELD")
                .ok()
                .and_then(|field| field.parse::<u64>().ok());
            let trace_packet = std::env::var("DL_VU1_PACKET").ok().map(|spec| {
                let (field, file) = spec.split_once(',').expect("DL_VU1_PACKET=field,file");
                let bytes = std::fs::read(file).expect("VU1 packet prefix");
                assert!(!bytes.is_empty() && bytes.len() % 16 == 0, "expected a GIF packet prefix");
                let packet: Vec<u128> = bytes.chunks_exact(16)
                    .map(|word| u128::from_le_bytes(word.try_into().unwrap()))
                    .collect();
                (field.parse::<u64>().expect("VU1 packet field"), packet)
            });
            let mut previous_diff = None;
            // DL_VU1PROF_WIN=a,b: the uncovered / bailed VU1 runs of fields a..b (needs DL_VU1PROF=1), printed at field b.
            let prof_win: Option<(u64, u64)> = std::env::var("DL_VU1PROF_WIN").ok()
                .and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))));
            loop {
                pipe.packet_capture = packet_ranges.iter().any(|&(a, b)| a <= n + 1 && n + 1 <= b);
                pipe.packet_job = 0;
                pipe.packet_words = 0;
                if let Some((a, b)) = prof_win {
                    if n == a {
                        pipe.vu.aot.bail_at.clear();
                        pipe.vu.aot.native = 0;
                        pipe.vu.aot.bails = 0;
                        pipe.vu.aot.interp = 0;
                    } else if n == b {
                        let a = &pipe.vu.aot;
                        eprintln!("vu1 aot window: native {} bails {} interp {}", a.native, a.bails, a.interp);
                        let mut v: Vec<_> = a.bail_at.iter().collect();
                        v.sort_by(|x, y| y.1.cmp(x.1));
                        for ((id, pc), c) in v.iter().take(40) {
                            eprintln!("  prog {id} {} {:#x} x{c}", if pc & 0x8000_0000 != 0 { "entry" } else { "bail" }, pc & 0x7fff_ffff);
                        }
                        eprintln!("vu1 native time {:.1} ms total", a.native_ns as f64 / 1e6);
                        let mut b: Vec<_> = a.bail_ns.iter().collect();
                        b.sort_by(|x, y| y.1.cmp(x.1));
                        for ((id, pc), ns) in b.iter().take(12) {
                            eprintln!("  bail-time prog {id} {pc:#x}: {:.1} ms", **ns as f64 / 1e6);
                        }
                    }
                }
                if let Some((field, compared, differed)) = previous_diff.take() {
                    eprintln!(
                        "VU1AOT field {field}: {} compared, {} differed",
                        pipe.vu.aot.compared - compared,
                        pipe.vu.aot.differed - differed,
                    );
                    for message in pipe.vu.diff_log.drain(..) {
                        eprintln!("{message}");
                    }
                    pipe.vu.aot_mode = aot_mode;
                }
                if diff_field == Some(n + 1) {
                    pipe.vu.diff_log.clear();
                    pipe.vu.aot_mode = super::vu1::AotMode::Diff;
                    previous_diff = Some((n + 1, pipe.vu.aot.compared, pipe.vu.aot.differed));
                }
                if let Some((field, packet)) = &trace_packet {
                    pipe.out.trace_packet = (*field == n + 1).then(|| packet.clone());
                }
                if let Some(jobs) = &early_jobs {
                    let mut f = Field::default();
                    let mut started = None;
                    let mut done = None;
                    let mut work = 0;
                    let mut cycles = 0;
                    loop {
                        let waiting = Instant::now();
                        let Ok(job) = jobs.recv() else { return };
                        sh.vu.wait(waiting.elapsed().as_nanos() as u64);
                        if matches!(job, Job::Download(0, EE_FIELD_END)) {
                            break;
                        }
                        let start = Instant::now();
                        started.get_or_insert(start);
                        let before = if log || trace_cycles { thread_cycles() } else { 0 };
                        pipe.append_jobs(&mut f, Some(job));
                        let stop = Instant::now();
                        work += (stop - start).as_nanos() as u64;
                        done = Some(stop);
                        if log || trace_cycles {
                            cycles += thread_cycles().saturating_sub(before);
                        }
                    }
                    let Ok(inp) = rx.recv() else { break };
                    f.field = n;
                    n += 1;
                    let (Some(vif_start), Some(vif_done)) = (started, done) else { continue };
                    f.crtc = inp.crtc;
                    f.main_fbp = inp.main_fbp;
                    f.suppress_present = inp.suppress_present;
                    f.ui = inp.ui;
                    f.vu_ns = work;
                    f.vu_cycles = cycles;
                    f.timing = inp.ee_timing.map(|(ee_start, ee_ready)| super::gs::FieldTiming {
                        field: f.field + 1, ee_start, ee_ready, vif_start, vif_done,
                        gs_start: vif_done, capture_ready: vif_done,
                        gs_work_ns: 0, gs_cycles: 0, gs_publish_wait_ns: 0, vif_cycles: cycles,
                    });
                    sh.vu.work(work);
                    let waiting = Instant::now();
                    if ftx.send(FieldChunk { field: f, last: true }).is_err() {
                        break;
                    }
                    sh.vu.wait(waiting.elapsed().as_nanos() as u64);
                    continue;
                }
                let t = Instant::now();
                let Ok(inp) = rx.recv() else { break };
                sh.vu.wait(t.elapsed().as_nanos() as u64);
                let field = n;
                n += 1;
                if inp.jobs.is_empty() || drop_fields {
                    continue;
                }
                let t = Instant::now();
                let measure_cycles = log || inp.ee_timing.is_some();
                let before = if measure_cycles { thread_cycles() } else { 0 };
                let mut work = 0;
                let mut handoff_wait = 0;
                let mut jobs = inp.jobs.into_iter();
                if stream_jobs {
                    while jobs.len() > 1 {
                        let start = Instant::now();
                        let mut part = pipe.process_jobs(jobs.next(), inp.crtc, inp.main_fbp);
                        part.field = field;
                        part.suppress_present = inp.suppress_present;
                        part.ui = inp.ui;
                        let ready = Instant::now();
                        work += (ready - start).as_nanos() as u64;
                        if ftx.send(FieldChunk { field: part, last: false }).is_err() {
                            return;
                        }
                        handoff_wait += ready.elapsed().as_nanos() as u64;
                    }
                }
                let start = Instant::now();
                let mut f = if stream_jobs {
                    pipe.process_jobs(jobs, inp.crtc, inp.main_fbp)
                } else {
                    pipe.process(jobs.collect(), inp.crtc, inp.main_fbp)
                };
                f.field = field;
                f.suppress_present = inp.suppress_present;
                f.ui = inp.ui;
                let done = Instant::now();
                f.vu_ns = work + (done - start).as_nanos() as u64;
                f.vu_cycles = if measure_cycles { thread_cycles().saturating_sub(before) } else { 0 };
                f.timing = inp.ee_timing.map(|(ee_start, ee_ready)| super::gs::FieldTiming {
                    field: field + 1, ee_start, ee_ready, vif_start: t, vif_done: done,
                    gs_start: done, capture_ready: done,
                    gs_work_ns: 0, gs_cycles: 0, gs_publish_wait_ns: 0, vif_cycles: f.vu_cycles,
                });
                sh.vu.work(f.vu_ns);
                let t = Instant::now();
                if ftx.send(FieldChunk { field: f, last: true }).is_err() {
                    break;
                }
                sh.vu.wait(handoff_wait + t.elapsed().as_nanos() as u64);
            }
        })
        .ok()?;
    // Stage 2: the software GS and the CRTC read.
    let sh = shared.clone();
    std::thread::Builder::new()
        .name("gsfull-gs".into())
        .stack_size(64 << 20)
        .spawn(move || {
            let _flag = Flag { shared: sh.clone(), closes_capture: true };
            // GPU mode: the software GS only keeps VRAM (uploads, copies, CLUT), so its queue runs inline (no back-end round trips)
            let mut g = Gs::new(vram, if sh.gpu { 0 } else { nthreads });
            if wide {
                super::wide::apply_hud(&mut g);
            }
            let mut spare = None::<super::gs::Capture>;
            let mut capture_start = None;
            let mut capture_ns = 0;
            let mut capture_cycles = 0;
            let mut capture_qwords = 0;
            let mut previous_evictions = 0;
            let dump_fields: Vec<u64> = std::env::var("DL_GPU_CAPTURE_FIELD")
                .unwrap_or_default()
                .split(',')
                .filter_map(|field| field.trim().parse().ok())
                .collect();
            // DL_DUMP_LOWDRAW=1: keep every field's GIF stream; dl-play writes the ones that turn out to be nearly empty
            let dump_low = std::env::var_os("DL_DUMP_LOWDRAW").is_some_and(|v| v == "1");
            let mut packet_data = None::<PacketData>;
            loop {
                let t = Instant::now();
                let Ok(FieldChunk { field: mut f, last }) = frx.recv() else {
                    if packet_data.is_some() {
                        eprintln!("packet capture: incomplete field discarded: GS input closed");
                    }
                    break;
                };
                sh.ras.wait(t.elapsed().as_nanos() as u64);
                let t = Instant::now();
                if packets.as_ref().is_some_and(|p| p.selected(f.field + 1)) {
                    let data = packet_data.get_or_insert_with(PacketData::default);
                    let result = (|| -> Result<(), &'static str> {
                        if data.failed { return Ok(()); }
                        if let Some(mut input) = f.packets.take() {
                            if input.failed { return Err("VIF input allocation/limit"); }
                            // Transfer the first chunk without another multi-megabyte copy.
                            if data.vif.is_empty() && data.jobs.is_empty() {
                                std::mem::swap(&mut data.vif, &mut input.vif);
                                std::mem::swap(&mut data.jobs, &mut input.jobs);
                            } else {
                                packet_reserve(&mut data.vif, input.vif.len())?;
                                packet_reserve(&mut data.jobs, input.jobs.len())?;
                                data.vif.extend_from_slice(&input.vif);
                                data.jobs.extend_from_slice(&input.jobs);
                            }
                        }
                        let offset = data.gif.len();
                        packet_reserve(&mut data.segs, f.segs.len())?;
                        packet_reserve(&mut data.gif, f.qs.len())?;
                        data.segs.extend(f.segs.iter().map(|&(start, path, prog)| (offset + start as usize, path, prog)));
                        data.gif.extend_from_slice(&f.qs);
                        Ok(())
                    })();
                    if let Err(reason) = result {
                        eprintln!("packet capture: field {} SKIPPED: {reason}", f.field + 1);
                        data.fail();
                    }
                }

                if sh.gpu {
                    let measure_cycles = log || trace_cycles;
                    let before = if measure_cycles { thread_cycles() } else { 0 };
                    if !g.hw_only {
                        g.hw_only = true;
                        let px = g.read_px(0, f.main_fbp * 32, super::MAIN_FBW, super::MAIN_W, super::main_height(f.main_fbp));
                        if let Ok(mut s) = sh.init.lock() {
                            *s = Some(px);
                        }
                    }
                    if g.capture.is_none() {
                        capture_start = Some(t);
                        previous_evictions = g.tex_evictions;
                        g.capture = Some(spare.take()
                            .or_else(|| sh.recycled_cap.lock().ok()?.take())
                            .unwrap_or_default());
                    }
                    if dump_low || dump_fields.contains(&(f.field + 1)) {
                        let dump = g.capture.as_mut().unwrap().gif_dump.get_or_insert_with(|| super::gs::GifDump {
                            field: f.field + 1,
                            qwords: Vec::new(),
                            segments: Vec::new(),
                        });
                        let offset = dump.qwords.len() as u32;
                        dump.segments.extend(f.segs.iter().map(|&(start, path, prog)| (offset + start, path, prog)));
                        dump.qwords.extend_from_slice(&f.qs);
                    }
                    raster(&mut g, &f);
                    sh.push_downloads(&mut g.downloads, f.field + 1);
                    capture_ns += t.elapsed().as_nanos() as u64;
                    capture_qwords += f.qs.len();
                    if measure_cycles {
                        capture_cycles += thread_cycles().saturating_sub(before);
                    }
                    if !last {
                        continue;
                    }
                    let mut cap = g.capture.take().unwrap();
                    let capture_started = capture_start.take().unwrap_or(t);
                    sh.ras.work(capture_ns);
                    let capture_prims = cap.prims.len();
                    if let Some(data) = packet_data.take().filter(|d| !d.failed) {
                        let meta = format!(
                            "format DL_PACKET_CAPTURE_V1\nfield {}\nvif1.bin: concatenated little-endian u32 words\nvif1_jobs.txt: zero-based job index; absolute VIF word offsets; marks in Rust Debug notation, relative to their job\nGS segments: absolute zero-based qword offset, decimal PATH, decimal program; final end is EOF; PATH 13 is a download with no qwords\ngs_field.bin: little-endian u128 qwords\nvif_words {}\ngif_qwords {}\nprimitives {}\nvu1_errors_total {}\njob_dispfb {:#x}\ncrtc {:x?}\nsnapshot unavailable: no GPU readback requested\n",
                            f.field + 1, data.vif.len() / 4, data.gif.len(),
                            capture_prims, f.vu_errors, f.job_dispfb, f.crtc
                        );
                        if let Some(writer) = &packets {
                            writer.submit(f.field + 1, data, meta);
                        }
                    }
                    let publishing = f.timing.map(|_| Instant::now());
                    let write_slot = sh.caps.lock().and_then(|slot| sh.capture_ready.wait_while(slot, |slot| {
                        !slot.closed && slot.pending.as_ref().is_some_and(|cap| sh.no_frame_drop || cap.gif_dump.is_some())
                    }));
                    if let Ok(mut s) = write_slot {
                        if s.closed { break; }
                        let publish_wait = publishing.map_or(0, |started| started.elapsed().as_nanos() as u64);
                        // a capture the GPU thread has not taken is dropped, but not its downloads
                        if let Some(mut old) = s.pending.take() {
                            old.downloads.append(&mut cap.downloads);
                            std::mem::swap(&mut old.downloads, &mut cap.downloads);
                            spare = Some(old);
                        }
                        cap.field_timing = f.timing.map(|mut timing| {
                            timing.gs_start = capture_started;
                            timing.capture_ready = Instant::now();
                            timing.gs_work_ns = capture_ns;
                            timing.gs_cycles = capture_cycles;
                            timing.gs_publish_wait_ns = publish_wait;
                            timing
                        });
                        cap.seq = f.field + 1;
                        cap.suppress_present = f.suppress_present;
                        cap.ui = f.ui;
                        sh.last_cap.store(cap.seq, std::sync::atomic::Ordering::SeqCst);
                        s.pending = Some(cap);
                        drop(s);
                        sh.capture_ready.notify_one();
                    }
                    sh.published.store(f.field + 1, std::sync::atomic::Ordering::SeqCst);
                    if let Ok(_g) = sh.downloads.lock() {
                        sh.dl_ready.notify_all();
                    }
                    if log {
                        eprintln!(
                            "gsfull: field {} vif+vu1 {:.2} ms, capture {:.2} ms, {} qw, {} prims, {} texture evictions, vu1 errors {}, thread cycles {} {}",
                            f.field + 1, f.vu_ns as f64 / 1e6, capture_ns as f64 / 1e6,
                            capture_qwords, capture_prims, g.tex_evictions - previous_evictions, f.vu_errors,
                            f.vu_cycles, capture_cycles
                        );
                    }
                    if let Some(old) = spare.as_mut() {
                        old.clear();
                    }
                    capture_ns = 0;
                    capture_qwords = 0;
                    capture_cycles = 0;
                    continue;
                }
                raster(&mut g, &f);
                sh.push_downloads(&mut g.downloads, f.field + 1);
                let pic = present(&mut g, &f.crtc);
                if let Some(data) = packet_data.take().filter(|d| !d.failed) {
                    let meta = format!(
                        "format DL_PACKET_CAPTURE_V1\nfield {}\nvif1.bin: concatenated little-endian u32 words\nvif1_jobs.txt: zero-based job index; absolute VIF word offsets; marks in Rust Debug notation, relative to their job\nGS segments: absolute zero-based qword offset, decimal PATH, decimal program; final end is EOF; PATH 13 is a download with no qwords\ngs_field.bin: little-endian u128 qwords\nvif_words {}\ngif_qwords {}\nprimitives unavailable: software renderer has no Capture primitive list\nvu1_errors_total {}\njob_dispfb {:#x}\ncrtc {:x?}\nsnapshot {}x{} hash {:016x}; pixels not retained\n",
                        f.field + 1, data.vif.len() / 4, data.gif.len(),
                        f.vu_errors, f.job_dispfb, f.crtc,
                        pic.w, pic.h, hash(&pic.rgba)
                    );
                    if let Some(writer) = &packets {
                        writer.submit(f.field + 1, data, meta);
                    }
                }
                let ns = t.elapsed().as_nanos() as u64;
                sh.ras.work(ns);
                super::gs_raster::PROBE_FIELD.fetch_add(1, Ordering::Relaxed);
                if log {
                    eprintln!(
                        "gsfull: field {} hash {:016x} {}x{} vif+vu1 {:.2} ms, raster+read {:.2} ms, {} qw, vu1 errors {}",
                        f.field,
                        hash(&pic.rgba),
                        pic.w,
                        pic.h,
                        f.vu_ns as f64 / 1e6,
                        ns as f64 / 1e6,
                        f.qs.len(),
                        f.vu_errors
                    );
                }
                // RAC_GSFULL_BUFDUMP=FIELD:DIR (debug): the CRTC registers and the buffers at FBP 0, 0x80, 0xf0 of that field as RGBA.
                if let Ok(v) = std::env::var("RAC_GSFULL_BUFDUMP") {
                    if let Some((n, d)) = v.split_once(':') {
                        if n.parse::<u64>().ok() == Some(f.field as u64) {
                            let _ = std::fs::create_dir_all(d);
                            let _ = std::fs::write(format!("{d}/crtc.txt"), format!("{:x?}", f.crtc));
                            for fbp in [0u64, 0x80, 0xf0, 0x140] {
                                let mut c = f.crtc;
                                c.pmode = 1;
                                c.dispfb[0] = (c.dispfb[0] & !0x1ff) | fbp;
                                let p = present(&mut g, &c);
                                let _ = std::fs::write(format!("{d}/b{:x}_{}x{}.rgba", fbp, p.w, p.h), &p.rgba);
                            }
                        }
                    }
                }
                if let Some(d) = &dump {
                    let _ = std::fs::create_dir_all(d);
                    let _ = std::fs::write(format!("{d}/f{:04}.rgba", f.field), &pic.rgba);
                }
                sh.dims.store(pic.w << 16 | pic.h, Ordering::Relaxed);
                if let Ok(mut s) = sh.slot.lock() {
                    *s = Some(Frame { field: f.field, w: pic.w, h: pic.h, rgba: pic.rgba });
                }
            }
        })
        .ok()?;
    Some((tx, shared))
}
