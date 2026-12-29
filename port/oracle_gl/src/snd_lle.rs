//! DL_SND_LLE=1: the game's own 989snd.irx runs on the IOP interpreter (crate iop989) instead of the HLE driver
//! (snd989). The EE's RPC calls to the sound servers are forwarded to it, its SIF DMA writes land in EE memory, and
//! its SPU2 output (48 kHz stereo) is queued in `SAMPLES` for the host's audio device.
//!
//! In a cold boot the modules come from the player's disc. DL_989SND can replace the main module for diagnostics.

use iop989::kernel::Kernel;
use iop989::Iop;
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Mutex, OnceLock};

/// 48 kHz stereo frames the host's audio device takes from (the device callback runs on another thread).
pub static SAMPLES: Mutex<VecDeque<(i16, i16)>> = Mutex::new(VecDeque::new());
/// Keep at most this many frames queued (a stalled device must not grow it).
const MAX_QUEUED: usize = 48_000;

struct Lle {
    cpu: Iop,
    k: Kernel,
    us_acc: f64,
    rpcs: u64,
    failed: bool,
}

/// What the EE thread asks of the sound thread (the IOP and SPU2 run there, in order, so the result does not depend on timing).
enum Msg {
    /// One video field of IOP time (`hz` = the field rate).
    Field(f64),
    /// An RPC to a 989snd server; the EE thread waits for the reply (it is blocked meanwhile, so its RAM can be read).
    Rpc { sid: u32, fno: u32, data: Vec<u8>, rsize: usize, ee_base: usize, ee_len: usize },
    /// An EE -> IOP DMA.
    IopWrite(u32, Vec<u8>),
}

type Writes = Vec<(u32, Vec<u8>)>;

struct RpcOut {
    out: Option<Vec<u8>>,
    writes: Writes,
}

struct Worker {
    tx: std::sync::mpsc::Sender<Msg>,
    field_rx: std::sync::mpsc::Receiver<Writes>,
    rpc_rx: std::sync::mpsc::Receiver<RpcOut>,
    /// A field job was posted and its SIF DMA writes have not been applied to the EE yet (they are, at the next vblank).
    inflight: bool,
    /// The field rate of a vblank whose field job was not posted yet: it goes out right after the first RPC of the field, so
    /// the IOP time of the field overlaps with the rest of the EE's frame instead of holding up that first RPC.
    pending_hz: Option<f64>,
}

static WORKER: Mutex<Option<Worker>> = Mutex::new(None);
/// Nanoseconds the EE thread spent in `rpc` / `field` (waiting for the sound thread included): the log prints them per field.
pub static EE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Of EE_NS: RPC replies waited for while the field job (posted after the frame's first RPC) was still queued or running.
/// The order RPC, field, RPC is the deterministic one: such a reply needs that field's IOP time (dl-play.log "snd-ee").
pub static FIELD_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FIELD_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Every RPC: the EE's time from posting it to having the reply (RPC_RT_NS), the sound thread's time running it (RPC_WORK_NS),
/// and how many. Round trip minus work minus FIELD_WAIT_NS is the cost of the hand-over itself (waking the threads).
pub static RPC_RT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static RPC_WORK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static RPCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// DL_SND_SPIN=us (default 200, 0 = off): the EE thread polls a reply / field result this long before it sleeps on it, and
/// the sound thread polls for the next job this long after each one, so a quick hand-over costs no thread wake-up. Only
/// the way the threads wait changes: the jobs, their order and their results stay the same.
fn spin_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| std::env::var("DL_SND_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(200))
}

/// `rx.recv()` after polling it for up to `spin_us`.
fn recv_spin<T>(rx: &std::sync::mpsc::Receiver<T>) -> Result<T, std::sync::mpsc::RecvError> {
    let us = spin_us();
    if us > 0 {
        let t = std::time::Instant::now();
        loop {
            match rx.try_recv() {
                Ok(v) => return Ok(v),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return Err(std::sync::mpsc::RecvError),
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            if t.elapsed().as_micros() as u64 >= us {
                break;
            }
            for _ in 0..64 {
                std::hint::spin_loop();
            }
        }
    }
    rx.recv()
}
static FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Bytes of the stream-channel read (cmd 56) the driver has still to DMA to the EE: (first EE address, end address, bytes left)
static STREAM: Mutex<Option<(u32, u32, i64)>> = Mutex::new(None);

// Sound ahead of a slow game (idea from Tools/ratchet3-pc-remaster port/uya/src/audio.rs `mix`, GPL-3.0-or-later): when the EE
// has not posted a field for a while and the device queue runs low, the sound thread runs the IOP on in short steps so the
// device keeps playing. The fields that follow still get their full time (no debt), so repeated sounds keep their rhythm.
// The steps' SIF DMA writes stay in the kernel's queue and reach the EE with the next job (RPC or field), in their order.
// Live play only: play.rs turns it on with an audio device and no replay; dl-shot and replays never do (determinism).
static AHEAD_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A movie plays its own sound into `SAMPLES`: no steps meanwhile.
static AHEAD_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Short steps run so far (dl-play.log prints them with the underruns).
pub static AHEAD_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The sound thread looks at the queue this often while no job comes.
const AHEAD_WAKE: std::time::Duration = std::time::Duration::from_millis(2);
/// Frames (48 kHz): start below ~33 ms of queued sound, stop at ~67 ms. The decision is by queue level, not by how late
/// the field is: 17-25 ms fields are never "overdue" yet drain the queue (crackle at 35-55 FPS, 24.12). At a steady 60 FPS
/// the queue stays near play.rs TARGET_QUEUE (3200) minus one field, above the start level, so no steps run. The stop level
/// equals TARGET_QUEUE, so a device that ran dry restarts after the steps instead of waiting for the next field.
const AHEAD_LOW: usize = 1600;
const AHEAD_TARGET: usize = 3200;
/// IOP time of one step: an RPC that arrives meanwhile waits at most this long (plus its own run).
const AHEAD_STEP_US: u64 = 2000;

/// Live play with an audio device and no replay: lets the sound thread run ahead of slow fields. DL_SND_AHEAD=0 keeps it off.
pub fn set_ahead(on: bool) {
    let on = on && !std::env::var_os("DL_SND_AHEAD").is_some_and(|v| v == "0");
    AHEAD_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// True while a movie owns the audio queue.
pub fn hold_ahead(hold: bool) {
    AHEAD_HOLD.store(hold, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the sound thread should run one more short step: the queue is low (below `AHEAD_LOW` to start, below
/// `AHEAD_TARGET` to go on once started).
fn ahead_wanted(topping: bool, queued: usize) -> bool {
    queued < if topping { AHEAD_TARGET } else { AHEAD_LOW }
}

/// The SPU2 frames made so far go to the device queue.
fn push_out(l: &mut Lle) {
    if !l.k.spu.out.is_empty() {
        let mut q = SAMPLES.lock().unwrap();
        q.extend(l.k.spu.out.drain(..));
        while q.len() > MAX_QUEUED {
            q.pop_front();
        }
    }
}

/// An EE -> IOP DMA (the game's sceSifSetDma): the bytes land in the real driver's IOP RAM.
pub fn iop_write(dst: u32, bytes: &[u8]) {
    if let Some(w) = WORKER.lock().unwrap().as_ref() {
        let _ = w.tx.send(Msg::IopWrite(dst, bytes.to_vec()));
    }
}

fn stream_request(client: u32, fno: u32, data: &[u8]) -> Option<(u32, u32, i64)> {
    if client != 0x1bd500 || fno != 77 {
        return None;
    }
    let word = |at: usize| Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?));
    let count = word(0)? as usize;
    if count > data.len().saturating_sub(4) / 4 {
        return None;
    }
    let mut at = 4;
    let mut request = None;
    for _ in 0..count {
        let header = word(at)?;
        let len = (header >> 16) as i16;
        if len < 0 {
            return None;
        }
        let args = at + 4;
        let end = args.checked_add((len as usize + 3) & !3)?;
        data.get(args..end)?;
        if header as u16 == 56 {
            if len < 12 {
                return None;
            }
            let bytes = word(args + 4)?.checked_mul(2048)?;
            let dest = word(args + 8)? & 0x01ff_ffff;
            let end = dest.checked_add(bytes)?;
            if end > 0x0200_0000 {
                return None;
            }
            // The stream channel has one current request; later commands replace it.
            request = Some((dest, end, bytes as i64));
        }
        at = end;
    }
    request
}

fn register_rpc_stream(client: u32, fno: u32, data: &[u8], r: &RpcOut) -> bool {
    if r.out.is_none() {
        return false;
    }
    let request = stream_request(client, fno, data);
    if let Some(request) = request {
        *STREAM.lock().unwrap() = Some(request);
    }
    request.is_some()
}

/// True while the driver is still delivering the data of a stream read.
pub fn stream_pending() -> bool {
    !FAILED.load(std::sync::atomic::Ordering::Relaxed) && STREAM.lock().unwrap().as_ref().is_some_and(|s| s.2 > 0)
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_SND_LLE").is_ok_and(|v| v != "0"))
}

fn disc_modules(iso: &mut std::fs::File) -> Option<(Vec<u8>, Vec<u8>)> {
    // PAL sector 1001 contains the global WAD headers. The misc header's IRX pair is a relative sector range.
    const SECTOR: u64 = 2048;
    let mut misc = [0; 0x18];
    iso.seek(SeekFrom::Start(1001 * SECTOR + 0x648)).ok()?;
    iso.read_exact(&mut misc).ok()?;
    let word = |data: &[u8], at: usize| {
        data.get(at..at + 4).map(|w| u32::from_le_bytes(w.try_into().unwrap()))
    };
    if word(&misc, 0)? != 0x50 {
        return None;
    }
    let start = u64::from(word(&misc, 4)?) + u64::from(word(&misc, 0x10)?);
    let sectors = word(&misc, 0x14)?;
    if !(1..=2048).contains(&sectors) {
        return None;
    }
    let mut compressed = vec![0; sectors as usize * SECTOR as usize];
    iso.seek(SeekFrom::Start(start * SECTOR)).ok()?;
    iso.read_exact(&mut compressed).ok()?;
    let irx = crate::wad::decompress(&compressed).ok()?;
    let module = |at| {
        let start = u64::from(word(&irx, at)?);
        let size = u64::from(word(&irx, at + 4)?);
        let data = irx.get(start as usize..(start + size) as usize)?;
        data.starts_with(b"\x7fELF").then(|| data.to_vec())
    };
    Some((module(0x38)?, module(0xc0)?))
}

fn fallback_module(ee: &[u8]) -> Option<Vec<u8>> {
    for p in ["../Unpacked/eu_full/globals/misc/irx/989snd.bin", "Unpacked/eu_full/globals/misc/irx/989snd.bin"] {
        if let Ok(b) = std::fs::read(p) {
            return Some(b);
        }
    }
    // next to the executable or any folder above it (the EXE may run from another working directory)
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().skip(1) {
            if let Ok(b) = std::fs::read(dir.join("Unpacked/eu_full/globals/misc/irx/989snd.bin")) {
                return Some(b);
            }
        }
    }
    // the loaded copy in EE memory: find the module name, walk back to the ELF header, size from the section table
    let name = b"989snd_Library";
    let at = ee.windows(name.len()).position(|w| w == name)?;
    let start = (at.saturating_sub(0x40000)..=at).rev().find(|&i| ee.get(i..i + 4) == Some(b"\x7fELF"))?;
    let u32at = |o: usize| u32::from_le_bytes(ee[start + o..start + o + 4].try_into().unwrap()) as usize;
    let u16at = |o: usize| u16::from_le_bytes(ee[start + o..start + o + 2].try_into().unwrap()) as usize;
    let size = u32at(0x20) + u16at(0x2e) * u16at(0x30);
    ee.get(start..start + size).map(|s| s.to_vec())
}

fn boot(ee: &[u8], iso: Option<&std::fs::File>) -> Option<Lle> {
    let mut iso = iso.and_then(|disc| disc.try_clone().ok());
    let disc = iso.as_mut().and_then(disc_modules);
    let override_elf = std::env::var_os("DL_989SND").and_then(|path| std::fs::read(path).ok());
    let (main, extension) = match disc {
        Some((main, extension)) => (override_elf.unwrap_or(main), Some(extension)),
        None => (override_elf.or_else(|| fallback_module(ee))?, None),
    };
    let mut cpu = Iop::new();
    let m = cpu.load_irx(&main, 0x40000).ok()?;
    // Load both images before snd989 registers its exports. astrm imports those exports.
    let extension = extension.and_then(|elf| {
        let base = (m.base + m.size + 63) & !63;
        cpu.load_irx(&elf, base).ok()
    });
    let mut k = Kernel::new(&mut cpu, m.gp, 0x100000);
    k.log = std::env::var("DL_SND_LLE_LOG").is_ok();
    k.iso = iso;
    k.spawn_boot(m.entry, 0x1f_0000);
    let e = k.pump(&mut cpu, 50_000_000);
    eprintln!("snd_lle: 989snd started ({e:?}), {} servers", k.servers.len());
    // the module init (fno 0, flags 0): the game's cold boot never sends it over SIF, and without it the driver has no semaphores
    // (WaitSema -1 -> "989snd Error cause 32" -> it shuts itself down)
    let init = k.rpc(&mut cpu, 0x123456, 0, &[0u8; 4], 12);
    eprintln!("snd_lle: init fno 0 -> {}", if init.is_some() { "ok" } else { "FAILED" });
    if let Some(module) = extension {
        k.spawn_module(module.entry, module.gp, 0x1f_0000);
        let result = k.pump(&mut cpu, 50_000_000);
        eprintln!("snd_lle: astrm started ({result:?})");
    } else {
        eprintln!("snd_lle: astrm module unavailable");
    }
    Some(Lle { cpu, k, us_acc: 0.0, rpcs: 0, failed: false })
}

fn apply_writes(writes: Writes, ee: &mut [u8]) {
    static LOG: OnceLock<bool> = OnceLock::new();
    let log = *LOG.get_or_init(|| std::env::var_os("DL_SND_LLE_LOG").is_some());
    for (dst, bytes) in writes {
        if log {
            eprintln!("snd_lle: SIF DMA -> EE {dst:#x} {} bytes {:02x?}", bytes.len(), &bytes[..bytes.len().min(16)]);
        }
        if let Some(st) = STREAM.lock().unwrap().as_mut() {
            let d = dst & 0x01ff_ffff;
            if d >= st.0 && d < st.1 {
                st.2 -= bytes.len() as i64;
            }
        }
        let a = (dst & 0x01ff_fff0) as usize;
        if a + bytes.len() <= ee.len() {
            ee[a..a + bytes.len()].copy_from_slice(&bytes);
        }
    }
}

/// The sound thread: owns the IOP, runs the jobs in the order they were posted.
fn worker_main(mut l: Lle, rx: std::sync::mpsc::Receiver<Msg>, field_tx: std::sync::mpsc::Sender<Writes>, rpc_tx: std::sync::mpsc::Sender<RpcOut>) {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::mpsc::RecvTimeoutError;
    // no steps before the first field (boot, loading)
    let mut last_field: Option<std::time::Instant> = None;
    let mut topping = false;
    loop {
        // DL_SND_SPIN: the next job often follows at once (several RPCs per frame): poll before sleeping on the queue
        let spun = if topping || spin_us() == 0 {
            None
        } else {
            let t = std::time::Instant::now();
            loop {
                match rx.try_recv() {
                    Ok(m) => break Some(m),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
                if t.elapsed().as_micros() as u64 >= spin_us() {
                    break None;
                }
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
            }
        };
        let m = if let Some(m) = spun { m } else { match last_field {
            Some(_) if AHEAD_ON.load(Relaxed) => match rx.recv_timeout(if topping { std::time::Duration::ZERO } else { AHEAD_WAKE }) {
                Ok(m) => m,
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => {
                    let queued = SAMPLES.lock().unwrap().len();
                    topping = !AHEAD_HOLD.load(Relaxed) && ahead_wanted(topping, queued);
                    if topping {
                        let _ = l.k.audio_field(&mut l.cpu, AHEAD_STEP_US, 3_000_000);
                        push_out(&mut l);
                        AHEAD_STEPS.fetch_add(1, Relaxed);
                    }
                    continue;
                }
            },
            _ => match rx.recv() {
                Ok(m) => m,
                Err(_) => return,
            },
        } };
        match m {
            Msg::IopWrite(dst, bytes) => {
                if l.k.log {
                    eprintln!("snd_lle: EE->IOP DMA {dst:#x} {} bytes {:02x?}", bytes.len(), &bytes[..bytes.len().min(16)]);
                }
                for (i, b) in bytes.iter().enumerate() {
                    l.cpu.wr8((dst & 0x1f_ffff) + i as u32, *b);
                }
            }
            Msg::Rpc { sid, fno, data, rsize, ee_base, ee_len } => {
                l.k.ee_base = ee_base;
                l.k.ee_len = ee_len;
                let tw = std::time::Instant::now();
                let out = l.k.rpc(&mut l.cpu, sid, fno, &data, rsize);
                RPC_WORK_NS.fetch_add(tw.elapsed().as_nanos() as u64, Relaxed);
                l.k.ee_base = 0;
                l.rpcs += 1;
                if l.k.log {
                    eprintln!("snd_lle: rpc sid {sid:#x} fno {fno} ({} bytes in, {rsize} out) -> {}", data.len(), if out.is_some() { "ok" } else { "FAILED" });
                    if let Some(b) = &out {
                        eprintln!("snd_lle:   reply {:02x?} send {:02x?}", &b[..b.len().min(16)], &data[..data.len().min(24)]);
                    }
                }
                let writes = std::mem::take(&mut l.k.ee_writes);
                if rpc_tx.send(RpcOut { out, writes }).is_err() {
                    return;
                }
            }
            Msg::Field(hz) => {
                l.us_acc += 1e6 / hz;
                let us = l.us_acc as u64;
                l.us_acc -= us as f64;
                let _ = l.k.audio_field(&mut l.cpu, us, 20_000_000);
                let writes = std::mem::take(&mut l.k.ee_writes);
                debug_wav(&l);
                push_out(&mut l);
                (last_field, topping) = (Some(std::time::Instant::now()), false);
                if field_tx.send(writes).is_err() {
                    return;
                }
            }
        }
    }
}

/// An EE RPC call to a 989snd client. `client` 0x1bd500 = the command client (sid 0x123456), the bank clients
/// 0x1bd528 / 0x1c2040 = the loading server (sid 0x123457). Some(new stream read) when answered here.
#[allow(clippy::too_many_arguments)]
pub fn rpc(ee: &mut [u8], iso: Option<&std::fs::File>, client: u32, fno: u32, send: u32, ssize: u32, recv: u32, rsize: u32) -> Option<bool> {
    let t = std::time::Instant::now();
    let r = rpc_inner(ee, iso, client, fno, send, ssize, recv, rsize);
    EE_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    r
}

#[allow(clippy::too_many_arguments)]
fn rpc_inner(ee: &mut [u8], iso: Option<&std::fs::File>, client: u32, fno: u32, send: u32, ssize: u32, recv: u32, rsize: u32) -> Option<bool> {
    static BOOT_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if BOOT_FAILED.load(std::sync::atomic::Ordering::Relaxed) || FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let mut g = WORKER.lock().unwrap();
    if g.is_none() {
        match boot(ee, iso) {
            Some(l) => {
                let (tx, rx) = std::sync::mpsc::channel();
                let (field_tx, field_rx) = std::sync::mpsc::channel();
                let (rpc_tx, rpc_rx) = std::sync::mpsc::channel();
                std::thread::Builder::new().name("snd-iop".into()).spawn(move || worker_main(l, rx, field_tx, rpc_tx)).expect("sound thread");
                *g = Some(Worker { tx, field_rx, rpc_rx, inflight: false, pending_hz: None });
            }
            None => {
                // once: the HLE driver answers from here on
                BOOT_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                eprintln!("snd_lle: 989snd module not found: sound stays off");
                return None;
            }
        }
    }
    let Some(w) = g.as_mut() else { return None };
    let sid = if client == 0x1bd500 { 0x123456 } else { 0x123457 };
    let data: Vec<u8> = if send != 0 && ssize > 0 {
        let a = (send & 0x01ff_ffff) as usize;
        ee.get(a..a + ssize as usize).map(|s| s.to_vec()).unwrap_or_default()
    } else {
        Vec::new()
    };
    if w.tx.send(Msg::Rpc { sid, fno, data: data.clone(), rsize: rsize as usize, ee_base: ee.as_ptr() as usize, ee_len: ee.len() }).is_err() {
        FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    let (behind, tw) = (w.inflight, std::time::Instant::now());
    let Ok(r) = recv_spin(&w.rpc_rx) else {
        FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
        return None;
    };
    let rt = tw.elapsed().as_nanos() as u64;
    RPC_RT_NS.fetch_add(rt, std::sync::atomic::Ordering::Relaxed);
    RPCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if behind {
        FIELD_WAIT_NS.fetch_add(rt, std::sync::atomic::Ordering::Relaxed);
        FIELD_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // the field job posted at the last vblank ran before this RPC (same queue): its SIF DMA writes reach the EE now
    if w.inflight {
        w.inflight = false;
        if let Ok(writes) = recv_spin(&w.field_rx) {
            apply_writes(writes, ee);
        }
    }
    // Previous field writes belong to the old request. Register the copied RPC payload
    // only on success, before this RPC's DMA and the new (possibly synchronous) field.
    let stream_read = register_rpc_stream(client, fno, &data, &r);
    match r.out {
        Some(b) => {
            if recv != 0 && rsize > 0 {
                let a = (recv & 0x01ff_ffff) as usize;
                let mut b = b;
                // DL_SND_LLE_RES=1: the HLE driver's init replies carry -1 as the result; try that with the real driver
                if fno == 42 && b.len() >= 8 && std::env::var("DL_SND_LLE_RES").is_ok() {
                    b[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
                }
                if a + b.len() <= ee.len() {
                    ee[a..a + b.len()].copy_from_slice(&b);
                }
            }
        }
        None => {
            // the server did not finish: give the game the neutral reply (-1 framing) and stop forwarding
            let command = (fno == 77).then(|| data.get(4..8)).flatten();
            eprintln!("snd_lle: RPC {fno} failed (batch command {command:02x?}); falling back to HLE");
            FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
    }
    apply_writes(r.writes, ee);
    // the field job of this vblank starts now (it runs while the EE goes on with the frame)
    if let Some(hz) = w.pending_hz.take() {
        w.inflight = w.tx.send(Msg::Field(hz)).is_ok();
        // DL_SND_SYNC=1 (measuring): the EE waits for the field job right away; same events in the same order, no overlap
        static SYNC: OnceLock<bool> = OnceLock::new();
        if w.inflight && *SYNC.get_or_init(|| std::env::var_os("DL_SND_SYNC").is_some()) {
            w.inflight = false;
            if let Ok(writes) = w.field_rx.recv() {
                apply_writes(writes, ee);
            }
        }
    }
    Some(stream_read)
}

/// One video field: the previous field's SIF DMA writes reach the EE now, and the sound thread starts the next field's IOP time
/// (timers, SPU2 mixing); the EE does not wait for it. (`hz` = the field rate.)
pub fn field(ee: &mut [u8], hz: f64) {
    let t = std::time::Instant::now();
    field_inner(ee, hz);
    EE_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

fn field_inner(ee: &mut [u8], hz: f64) {
    if FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut g = WORKER.lock().unwrap();
    let Some(w) = g.as_mut() else { return };
    if w.inflight {
        w.inflight = false;
        match recv_spin(&w.field_rx) {
            Ok(writes) => apply_writes(writes, ee),
            Err(_) => {
                FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
        }
    }
    // a field job still waiting for an RPC that never came goes out first
    if let Some(prev) = w.pending_hz.take() {
        if w.tx.send(Msg::Field(prev)).is_ok() {
            if let Ok(writes) = w.field_rx.recv() {
                apply_writes(writes, ee);
            }
        }
    }
    w.pending_hz = Some(hz);
}

fn debug_wav(l: &Lle) {
    if let Ok(path) = std::env::var("DL_SND_WAV") {
        // debug: the whole output into a WAV (rewritten every 120 fields)
        static WAV: Mutex<(Vec<i16>, u32)> = Mutex::new((Vec::new(), 0));
        let mut w = WAV.lock().unwrap();
        for (a, b) in l.k.spu.out.iter() {
            w.0.push(*a);
            w.0.push(*b);
        }
        w.1 += 1;
        if w.1 % 120 == 0 {
            let n = (w.0.len() * 2) as u32;
            let mut f = Vec::with_capacity(44 + n as usize);
            f.extend_from_slice(b"RIFF");
            f.extend_from_slice(&(36 + n).to_le_bytes());
            f.extend_from_slice(b"WAVEfmt ");
            f.extend_from_slice(&16u32.to_le_bytes());
            f.extend_from_slice(&1u16.to_le_bytes());
            f.extend_from_slice(&2u16.to_le_bytes());
            f.extend_from_slice(&48000u32.to_le_bytes());
            f.extend_from_slice(&(48000u32 * 4).to_le_bytes());
            f.extend_from_slice(&4u16.to_le_bytes());
            f.extend_from_slice(&16u16.to_le_bytes());
            f.extend_from_slice(b"data");
            f.extend_from_slice(&n.to_le_bytes());
            for v in &w.0 {
                f.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write(&path, f);
        }
    }
}

/// DL_SND_REC=<file>: records every EE call to the 989snd clients (whichever driver answers) and every video field as
/// text lines, so the iop989 bench (`replay989`) can run the game's real command stream offline:
///   `F` = one field;  `R <client hex> <fno> <rsize> <send bytes hex>` = one RPC.
static REC: Mutex<Option<std::io::BufWriter<std::fs::File>>> = Mutex::new(None);

fn rec_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Ok(p) = std::env::var("DL_SND_REC") else { return false };
        match std::fs::File::create(&p) {
            Ok(f) => {
                *REC.lock().unwrap() = Some(std::io::BufWriter::new(f));
                eprintln!("snd_rec: recording 989snd calls to {p}");
                true
            }
            Err(e) => {
                eprintln!("snd_rec: cannot create {p}: {e}");
                false
            }
        }
    })
}

pub fn record_rpc(ee: &[u8], client: u32, fno: u32, send: u32, ssize: u32, rsize: u32) {
    if !rec_on() || !(client == 0x1bd500 || client == 0x1bd528 || client == 0x1c2040) {
        return;
    }
    use std::io::Write;
    let a = (send & 0x01ff_ffff) as usize;
    let data = if send != 0 && ssize > 0 { ee.get(a..a + ssize as usize).unwrap_or(&[]) } else { &[] };
    let hex: String = data.iter().map(|b| format!("{b:02x}")).collect();
    if let Some(w) = REC.lock().unwrap().as_mut() {
        let _ = writeln!(w, "R {client:x} {fno} {rsize} {hex}");
    }
}

pub fn record_field() {
    if !rec_on() {
        return;
    }
    use std::io::Write;
    if let Some(w) = REC.lock().unwrap().as_mut() {
        let _ = writeln!(w, "F");
        let _ = w.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The device pulls `chunk` frames every chunk/48 ms and, like play.rs, (re)starts only with TARGET_QUEUE (3200) frames
    /// queued; a field brings one 60 Hz field of frames every `field_ms`; the sound thread checks every AHEAD_WAKE and adds
    /// AHEAD_STEP_US of frames per step while `ahead_wanted`. Returns (underruns, steps).
    fn simulate(field_ms: f64, chunk: f64, ahead: bool) -> (u32, u32) {
        let (mut queue, mut started, mut underruns, mut steps) = (3200.0f64, false, 0, 0);
        let (step_frames, field_frames) = (AHEAD_STEP_US as f64 * 0.048, 800.0);
        let (mut next_field, mut next_pull, mut topping) = (field_ms, 0.0f64, false);
        for t in 0..60_000u32 {
            let t = t as f64 * 0.25;
            if t >= next_field {
                next_field += field_ms;
                queue += field_frames;
                topping = false;
            }
            if ahead && t % AHEAD_WAKE.as_millis() as f64 == 0.0 {
                topping = ahead_wanted(topping, queue as usize);
                while topping {
                    queue += step_frames;
                    steps += 1;
                    topping = ahead_wanted(topping, queue as usize);
                }
            }
            if t >= next_pull {
                next_pull += chunk / 48.0;
                if !started && queue >= 3200.0 {
                    started = true;
                }
                if started {
                    if queue < chunk {
                        (queue, started) = (0.0, false);
                        underruns += 1;
                    } else {
                        queue -= chunk;
                    }
                }
            }
        }
        (underruns, steps)
    }

    #[test]
    fn ahead_feeds_slow_fields_only() {
        for chunk in [48.0, 480.0] {
            // 40 ms fields: starved without the steps
            assert!(simulate(40.0, chunk, false).0 > 10);
            // 35-60 FPS and slower: no underrun with the steps
            for ms in [17.0, 18.0, 20.0, 22.0, 24.0, 25.0, 27.0, 33.0, 40.0] {
                let (underruns, steps) = simulate(ms, chunk, true);
                assert_eq!(underruns, 0, "{ms} ms fields, {chunk} frame pulls");
                // no debt: the steps make up the missing sound, not much more (15 s run, 96 frames a step)
                let missing = 15_000.0 * 48.0 * (1.0 - 1000.0 / 60.0 / ms);
                assert!((steps as f64 * 96.0) < missing + 3200.0, "{ms} ms: {steps} steps");
            }
            // steady 60 FPS: never a step
            assert_eq!(simulate(1000.0 / 60.0, chunk, true), (0, 0));
        }
    }

    fn batch(commands: &[(u16, &[u8])]) -> Vec<u8> {
        let mut data = (commands.len() as u32).to_le_bytes().to_vec();
        for &(cid, args) in commands {
            data.extend_from_slice(&cid.to_le_bytes());
            data.extend_from_slice(&(args.len() as u16).to_le_bytes());
            data.extend_from_slice(args);
            while data.len() & 3 != 0 {
                data.push(0);
            }
        }
        data
    }

    fn read_args(sectors: u32, dest: u32) -> Vec<u8> {
        [123u32, sectors, dest].into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn sif_stream_batch_validation() {
        let args = read_args(2, 0x8000_1000);
        let data = batch(&[(17, &[1]), (56, &args), (33, &[])]);
        assert_eq!(stream_request(0x1bd500, 77, &data), Some((0x1000, 0x2000, 4096)));
        assert_eq!(stream_request(0x1bd528, 77, &data), None);
        assert_eq!(stream_request(0x1bd500, 42, &data), None);
        assert_eq!(stream_request(0x1bd500, 77, &batch(&[(33, &[])])), None);
        for end in 0..data.len() {
            assert_eq!(stream_request(0x1bd500, 77, &data[..end]), None);
        }
        let mut bad = data.clone();
        bad[6..8].copy_from_slice(&(-1i16).to_le_bytes());
        assert_eq!(stream_request(0x1bd500, 77, &bad), None);
        for args in [vec![0; 8], read_args(u32::MAX, 0x1000), read_args(2, 0x01ff_f800)] {
            assert_eq!(stream_request(0x1bd500, 77, &batch(&[(56, &args)])), None);
        }
        let mut commands = vec![(33, &[][..]); 17];
        commands.push((56, &args));
        assert!(stream_request(0x1bd500, 77, &batch(&commands)).is_some());
        let next = read_args(1, 0x3000);
        assert_eq!(stream_request(0x1bd500, 77, &batch(&[(56, &args), (56, &next)])), Some((0x3000, 0x3800, 2048)));
    }

    #[test]
    fn sif_stream_immediate_dma_accounting() {
        let mut ee = vec![0; 0x4000];
        let data = batch(&[(56, &read_args(2, 0x1000))]);
        *STREAM.lock().unwrap() = Some((0x1000, 0x1800, 2048));
        // The previous field completes the old read, even when the new destination is identical.
        apply_writes(vec![(0x1000, vec![1; 2048])], &mut ee);
        assert!(!stream_pending());
        let r = RpcOut { out: Some(vec![]), writes: vec![(0x1000, vec![2; 2048])] };
        assert!(register_rpc_stream(0x1bd500, 77, &data, &r));
        apply_writes(r.writes, &mut ee);
        assert_eq!(*STREAM.lock().unwrap(), Some((0x1000, 0x2000, 2048)));
        assert_eq!(ee[0x1000], 2);
        // Neither another RPC nor a failed/malformed batch resets the remaining byte count.
        let ok = RpcOut { out: Some(vec![]), writes: vec![] };
        let failed = RpcOut { out: None, writes: vec![] };
        assert!(!register_rpc_stream(0x1bd500, 77, &batch(&[(33, &[])]), &ok));
        assert!(!register_rpc_stream(0x1bd500, 77, &data, &failed));
        assert!(!register_rpc_stream(0x1bd500, 77, &data[..data.len() - 1], &ok));
        assert_eq!(*STREAM.lock().unwrap(), Some((0x1000, 0x2000, 2048)));
        // The current field, including DL_SND_SYNC, uses the same accounting after the RPC.
        apply_writes(vec![(0x1800, vec![3; 2048])], &mut ee);
        assert!(!stream_pending());
        assert_eq!(ee[0x1800], 3);
        // A whole read delivered inside the RPC must stay completed when HLE publishes busy later.
        let r = RpcOut { out: Some(vec![]), writes: vec![(0x1000, vec![4; 4096])] };
        assert!(register_rpc_stream(0x1bd500, 77, &data, &r));
        apply_writes(r.writes, &mut ee);
        assert!(!stream_pending());
        *STREAM.lock().unwrap() = None;
    }
}
