//! Replays a 989snd call trace recorded by the game (`DL_SND_REC=<file>` in oracle_gl) on the IOP bench and writes the
//! SPU2 output as a 48 kHz stereo WAV, so sound can be checked by ear without running the game.
//!   replay989 <989snd.irx> <disc.iso> <trace.txt> <out.wav> [hz=59.94] [max_fields]
//! Trace lines: `F` = one video field, `R <client hex> <fno> <rsize> <send hex>` = one RPC.
use iop989::kernel::Kernel;
use iop989::Iop;
use std::io::{BufRead, Write};

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).filter_map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()).collect()
}

fn write_wav(path: &str, s: &[(i16, i16)]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let data = (s.len() * 4) as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    for v in [16u32] {
        f.write_all(&v.to_le_bytes())?;
    }
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&48_000u32.to_le_bytes())?;
    f.write_all(&(48_000u32 * 4).to_le_bytes())?;
    f.write_all(&4u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data.to_le_bytes())?;
    for (l, r) in s {
        f.write_all(&l.to_le_bytes())?;
        f.write_all(&r.to_le_bytes())?;
    }
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: replay989 <989snd.irx> <disc.iso> <trace.txt> <out.wav> [hz] [max_fields]");
        std::process::exit(2);
    }
    let hz: f64 = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(59.94);
    let max_fields: u64 = a.get(6).and_then(|v| v.parse().ok()).unwrap_or(u64::MAX);
    let elf = std::fs::read(&a[1]).expect("read irx");
    let mut cpu = Iop::new();
    let m = cpu.load_irx(&elf, 0x40000).expect("load irx");
    let mut k = Kernel::new(&mut cpu, m.gp, 0x100000);
    k.log = std::env::var("LOG").is_ok();
    k.spu.log = k.log;
    k.iso = std::fs::File::open(&a[2]).ok();
    k.spawn_boot(m.entry, 0x1f_0000);
    let e = k.pump(&mut cpu, 50_000_000);
    eprintln!("boot: {e:?}, {} servers", k.servers.len());
    // the module init (command fno 0, flags 0): the game's cold boot never sends it over SIF (see snd_lle::boot)
    let r = k.rpc(&mut cpu, 0x123456, 0, &[0u8; 4], 12);
    eprintln!("init fno 0 -> {:?}", r.map(|b| b.len()));

    let trace = std::io::BufReader::new(std::fs::File::open(&a[3]).expect("trace"));
    let (mut fields, mut rpcs, mut failed, mut us_acc) = (0u64, 0u64, 0u64, 0f64);
    let mut out: Vec<(i16, i16)> = Vec::new();
    for line in trace.lines() {
        let line = line.expect("trace line");
        let mut it = line.split_whitespace();
        match it.next() {
            Some("F") => {
                fields += 1;
                us_acc += 1e6 / hz;
                let us = us_acc as u64;
                us_acc -= us as f64;
                k.advance(us);
                k.fire_timers(&mut cpu);
                let _ = k.pump(&mut cpu, 20_000_000);
                out.extend(k.spu.out.drain(..));
                k.ee_writes.clear();
                if fields % 600 == 0 {
                    eprintln!("field {fields}: rpcs {rpcs} failed {failed} key-ons {} trans {} KB", k.spu.kon_count, k.spu.trans_bytes / 1024);
                }
                if fields >= max_fields {
                    break;
                }
            }
            Some("R") => {
                let client = u32::from_str_radix(it.next().unwrap_or("0"), 16).unwrap_or(0);
                let fno: u32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                let rsize: usize = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                let data = unhex(it.next().unwrap_or(""));
                let sid = if client == 0x1bd500 { 0x123456 } else { 0x123457 };
                rpcs += 1;
                let reply = k.rpc(&mut cpu, sid, fno, &data, rsize);
                if rpcs <= 12 {
                    let hex: String = reply.as_deref().unwrap_or(&[]).iter().map(|b| format!("{b:02x}")).collect();
                    eprintln!("rpc #{rpcs} client {client:x} fno {fno} send {} B -> reply {hex}", data.len());
                }
                if reply.is_none() {
                    failed += 1;
                    if failed <= 10 {
                        eprintln!("field {fields}: rpc client {client:x} fno {fno} FAILED");
                    }
                }
                k.ee_writes.clear();
            }
            _ => {}
        }
    }
    let peak = out.iter().map(|(l, r)| (*l as i32).abs().max((*r as i32).abs())).max().unwrap_or(0);
    eprintln!("done: {fields} fields, {rpcs} rpcs ({failed} failed), key-ons {}, {} samples ({:.1} s), peak {peak}",
        k.spu.kon_count, out.len(), out.len() as f64 / 48_000.0);
    if !k.spu.unknown.is_empty() {
        let mut u: Vec<_> = k.spu.unknown.iter().collect();
        u.sort_by(|a, b| b.1.cmp(a.1));
        for (what, n) in u.iter().take(30) {
            eprintln!("  unhandled {what} x{n}");
        }
    }
    write_wav(&a[4], &out).expect("write wav");
    eprintln!("wrote {}", a[4]);
}
