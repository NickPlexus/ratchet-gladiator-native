//! DL_SND_LLE=1: the game's own 989snd.irx runs on the IOP interpreter (crate iop989) instead of the HLE driver
//! (snd989). The EE's RPC calls to the sound servers are forwarded to it, its SIF DMA writes land in EE memory, and
//! its SPU2 output (48 kHz stereo) is queued in `SAMPLES` for the host's audio device.
//!
//! The module's bytes are taken from (in this order): the file named by DL_989SND, `../Unpacked/eu_full/globals/misc/irx/
//! 989snd.bin`, or the copy of it the game loaded into EE memory (scan for the module name).

use iop989::kernel::Kernel;
use iop989::Iop;
use std::collections::VecDeque;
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

static LLE: Mutex<Option<Lle>> = Mutex::new(None);

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DL_SND_LLE").is_ok_and(|v| v != "0"))
}

fn module_bytes(ee: &[u8]) -> Option<Vec<u8>> {
    if let Ok(p) = std::env::var("DL_989SND") {
        if let Ok(b) = std::fs::read(&p) {
            return Some(b);
        }
    }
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

fn boot(ee: &[u8]) -> Option<Lle> {
    let elf = module_bytes(ee)?;
    let mut cpu = Iop::new();
    let m = cpu.load_irx(&elf, 0x40000).ok()?;
    let mut k = Kernel::new(&mut cpu, m.gp, 0x100000);
    k.log = std::env::var("DL_SND_LLE_LOG").is_ok();
    k.iso = std::env::var("ORACLE_ISO").ok().and_then(|p| std::fs::File::open(p).ok());
    k.spawn_boot(m.entry, 0x1f_0000);
    let e = k.pump(&mut cpu, 50_000_000);
    eprintln!("snd_lle: 989snd started ({e:?}), {} servers", k.servers.len());
    Some(Lle { cpu, k, us_acc: 0.0, rpcs: 0, failed: false })
}

fn apply_dma(l: &mut Lle, ee: &mut [u8]) {
    for (dst, bytes) in l.k.ee_writes.drain(..) {
        if l.k.log {
            eprintln!("snd_lle: SIF DMA -> EE {dst:#x} {} bytes {:02x?}", bytes.len(), &bytes[..bytes.len().min(16)]);
        }
        let a = (dst & 0x01ff_fff0) as usize;
        if a + bytes.len() <= ee.len() {
            ee[a..a + bytes.len()].copy_from_slice(&bytes);
        }
    }
}

/// An EE RPC call to a 989snd client. `client` 0x1bd500 = the command client (sid 0x123456), the bank clients
/// 0x1bd528 / 0x1c2040 = the loading server (sid 0x123457). True when it was answered here.
#[allow(clippy::too_many_arguments)]
pub fn rpc(ee: &mut [u8], client: u32, fno: u32, send: u32, ssize: u32, recv: u32, rsize: u32) -> bool {
    static BOOT_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if BOOT_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let mut g = LLE.lock().unwrap();
    if g.is_none() {
        *g = boot(ee);
        if g.is_none() {
            // once: the HLE driver answers from here on
            BOOT_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
            eprintln!("snd_lle: 989snd module not found: sound stays off");
        }
    }
    let Some(l) = g.as_mut() else { return false };
    if l.failed {
        return false;
    }
    let sid = if client == 0x1bd500 { 0x123456 } else { 0x123457 };
    let data: Vec<u8> = if send != 0 && ssize > 0 {
        let a = (send & 0x01ff_ffff) as usize;
        ee.get(a..a + ssize as usize).map(|s| s.to_vec()).unwrap_or_default()
    } else {
        Vec::new()
    };
    let out = l.k.rpc(&mut l.cpu, sid, fno, &data, rsize as usize);
    l.rpcs += 1;
    if std::env::var("DL_SND_LLE_LOG").is_ok() {
        eprintln!("snd_lle: rpc sid {sid:#x} fno {fno} ({} bytes in, {rsize} out) -> {}", data.len(), if out.is_some() { "ok" } else { "FAILED" });
    }
    match out {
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
            eprintln!("snd_lle: rpc failed, sound off from here");
            l.failed = true;
            return false;
        }
    }
    apply_dma(l, ee);
    true
}

/// One video field: the IOP's clock moves on, its timers fire, the SPU2 mixes (`hz` = the field rate).
pub fn field(ee: &mut [u8], hz: f64) {
    let mut g = LLE.lock().unwrap();
    let Some(l) = g.as_mut() else { return };
    if l.failed {
        return;
    }
    l.us_acc += 1e6 / hz;
    let us = l.us_acc as u64;
    l.us_acc -= us as f64;
    l.k.advance(us);
    l.k.fire_timers(&mut l.cpu);
    let _ = l.k.pump(&mut l.cpu, 20_000_000);
    apply_dma(l, ee);
    if !l.k.spu.out.is_empty() {
        let mut q = SAMPLES.lock().unwrap();
        q.extend(l.k.spu.out.drain(..));
        while q.len() > MAX_QUEUED {
            q.pop_front();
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
