//! Milestone 2: load 989snd.irx, run its start function, then let its threads run on the mini kernel and make an
//! RPC call (sound command 0x4d batch / direct) the way the EE would.
//!   run989 <989snd.irx> [disc.iso]
use iop989::kernel::Kernel;
use iop989::{Iop, RunEnd};

fn main() {
    let path = std::env::args().nth(1).expect("989snd.irx path");
    let elf = std::fs::read(&path).expect("read irx");
    let mut cpu = Iop::new();
    let m = cpu.load_irx(&elf, 0x40000).expect("load");
    let mut k = Kernel::new(&mut cpu, m.gp, 0x100000);
    k.log = true;
    k.iso = std::env::args().nth(2).and_then(|p| std::fs::File::open(p).ok());
    k.spawn_boot(m.entry, 0x1f_0000);
    // the threads the module started
    for round in 0..4 {
        let e = k.pump(&mut cpu, 20_000_000);
        eprintln!("pump {round}: {e:?} icount {} halted {:?}", cpu.icount, cpu.halted);
        if e == RunEnd::Halted {
            break;
        }
        if !k.idle_advance(5000) {
            break;
        }
    }
    fn w(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn cmd(cid: i16, args: &[u32]) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend((1u32).to_le_bytes());
        o.extend(cid.to_le_bytes());
        o.extend(((args.len() * 4) as i16).to_le_bytes());
        o.extend(w(args));
        o
    }
    let show = |name: &str, r: Option<Vec<u8>>| match r {
        Some(b) => eprintln!("rpc {name} -> {:02x?}", b),
        None => eprintln!("rpc {name} -> FAILED"),
    };
    let flags: u32 = std::env::var("FLAGS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let r = k.rpc(&mut cpu, 0x123456, 0, &w(&[flags]), 12);
    show("direct 0 (init)", r);
    let r = k.rpc(&mut cpu, 0x123456, 42, &w(&[7, 0x8000, 0, 0]), 12);
    show("direct 42", r);
    for (cid, args) in [(9i16, vec![1u32, 0x1fa]), (9, vec![0, 0x2b8]), (96, vec![0, 6, 0x3b]), (56, vec![0x96724, 9, 0x2481e0]), (76, vec![0xbfe87362, 9, 0, 0, 0, 0, 0])] {
        let r = k.rpc(&mut cpu, 0x123456, 77, &cmd(cid, &args), 12);
        show(&format!("batch cid {cid}"), r);
    }
    // run the clock for some fields: 4 timer ticks per field
    for f in 0..6 {
        k.advance(16_683);
        k.fire_timers(&mut cpu);
        let e = k.pump(&mut cpu, 5_000_000);
        eprintln!("field {f}: {e:?} t={} us", k.now_us);
        if e == RunEnd::Halted { break; }
    }
    for t in &k.threads {
        eprintln!("thread {} prio {} state {:?}", t.id, t.prio, t.st);
    }
    eprintln!("spu: {} key-ons, {} bytes transferred, {} samples mixed, unhandled {:?}", k.spu.kon_count, k.spu.trans_bytes, k.spu.out.len(), k.spu.unknown);
    eprintln!("servers {:?} queues {:?}", k.servers, k.queues);
    eprintln!("unknown imports used: {:?}", k.unknown);
}
