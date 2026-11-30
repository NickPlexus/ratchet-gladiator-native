//! A minimal IOP kernel for the interpreter: threads (priority scheduling, sleep / wakeup / delay), semaphores,
//! a virtual clock, the sifcmd RPC servers of the module and a few library functions. Anything it does not know is
//! logged and answered with 0.

use crate::{Host, Import, ImportRes, Iop, RunEnd};
use std::collections::HashMap;

/// Pseudo import stubs (addresses outside RAM, installed in `Iop::stubs`).
pub const EXIT_STUB: u32 = 0xffff_1000;
pub const RPC_RET_STUB: u32 = 0xffff_1008;
pub const IRQ_RET_STUB: u32 = 0xffff_1010;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Wait {
    Sleep,
    Delay(u64),
    Sema(u32),
    Rpc(u32),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum St {
    Dormant,
    Ready,
    Wait(Wait),
}

#[derive(Clone)]
pub struct Ctx {
    pub r: [u32; 32],
    pub hi: u32,
    pub lo: u32,
    pub pc: u32,
    pub npc: u32,
}

pub struct Thread {
    pub id: u32,
    pub entry: u32,
    pub stack: u32,
    pub stack_size: u32,
    pub prio: u32,
    pub st: St,
    pub wakeups: u32,
    pub ctx: Ctx,
    pub order: u64,
    /// The context of the RPC loop while a call runs on this thread.
    pub saved_rpc: Option<Ctx>,
}

pub struct Sema {
    pub count: i32,
    pub max: i32,
    pub waiters: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct Server {
    pub id: u32,
    pub func: u32,
    pub buf: u32,
    pub qd: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Timer {
    pub period_us: f64,
    pub handler: u32,
    pub arg: u32,
    pub running: bool,
    pub next_us: f64,
}

pub const IRQ_STACK: u32 = 0x1e_8000;

pub struct Kernel {
    /// sceCdCallback: the function the driver wants called when a disc command finishes (cdvdman ord 37), and how many
    /// finished commands still wait for it (run as an interrupt: `run_cd_callbacks`).
    pub cd_cb: u32,
    pub cd_pending: u32,
    pub spu: crate::libsd::Libsd,
    /// The disc image: sceCdRead reads from it.
    pub iso: Option<std::fs::File>,
    /// SIF DMA to the EE (IOP -> EE): (EE address, bytes), for the host to apply.
    pub ee_writes: Vec<(u32, Vec<u8>)>,
    pub timers: Vec<Timer>,
    irq_done: bool,
    in_irq: bool,
    irq_finished: bool,
    pub threads: Vec<Thread>,
    /// Index into `threads` of the running thread.
    pub cur: Option<usize>,
    pub semas: Vec<Sema>,
    pub heap: u32,
    pub now_us: u64,
    pub servers: Vec<Server>,
    pub queues: HashMap<u32, u32>,
    pub log: bool,
    seq: u64,
    dirty: bool,
    gp: u32,
    rpc_result: Option<u32>,
    pub calls: u64,
    pub unknown: HashMap<(String, u32), u64>,
    /// libsd / cdvdman / timrman calls are given to this hook first (None = not handled here).
    pub ext: Option<Box<dyn FnMut(&mut Iop, &Import, [u32; 4]) -> Option<u32> + Send>>,
}

pub fn name_of(lib: &str, ord: u32) -> &'static str {
    match (lib, ord) {
        ("sysmem", 4) => "AllocSysMemory",
        ("sysmem", 5) => "FreeSysMemory",
        ("loadcore", 6) => "RegisterLibraryEntries",
        ("intrman", 17) => "CpuSuspendIntr",
        ("intrman", 18) => "CpuResumeIntr",
        ("sifcmd", 14) => "sceSifInitRpc",
        ("sifcmd", 17) => "sceSifRegisterRpc",
        ("sifcmd", 19) => "sceSifSetRpcQueue",
        ("sifcmd", 22) => "sceSifRpcLoop",
        ("sifcmd", 23) => "sceSifRemoveRpc?",
        ("sysclib", 12) => "memcpy",
        ("sysclib", 13) => "memmove",
        ("sysclib", 14) => "memset",
        ("sysclib", 29) => "strncmp",
        ("sysclib", 36) => "strtol",
        ("thbase", 4) => "CreateThread",
        ("thbase", 5) => "DeleteThread",
        ("thbase", 6) => "StartThread",
        ("thbase", 10) => "TerminateThread",
        ("thbase", 20) => "GetThreadId",
        ("thbase", 24) => "SleepThread",
        ("thbase", 25) => "WakeupThread",
        ("thbase", 26) => "iWakeupThread",
        ("thbase", 33) => "DelayThread",
        ("thbase", 39) => "USec2SysClock",
        ("thsemap", 4) => "CreateSema",
        ("thsemap", 5) => "DeleteSema",
        ("thsemap", 6) => "SignalSema",
        ("thsemap", 7) => "iSignalSema",
        ("thsemap", 8) => "WaitSema",
        ("thsemap", 9) => "PollSema",
        ("stdio", 4) => "printf",
        _ => "?",
    }
}

impl Kernel {
    pub fn new(cpu: &mut Iop, gp: u32, heap: u32) -> Kernel {
        for s in [EXIT_STUB, RPC_RET_STUB, IRQ_RET_STUB] {
            cpu.stubs.insert(s, Import { lib: "kernel".into(), ord: s & 0xff });
        }
        Kernel { cd_cb: 0, cd_pending: 0, spu: crate::libsd::Libsd::new(), iso: None, ee_writes: Vec::new(), timers: Vec::new(), irq_done: false, in_irq: false, irq_finished: false, threads: Vec::new(), cur: None, semas: Vec::new(), heap, now_us: 0, servers: Vec::new(), queues: HashMap::new(), log: false, seq: 0, dirty: false, gp, rpc_result: None, calls: 0, unknown: HashMap::new(), ext: None }
    }

    /// Runs a module's start function as its own thread (the loader's), highest priority.
    pub fn spawn_boot(&mut self, entry: u32, stack_top: u32) -> u32 {
        let id = self.threads.len() as u32 + 1;
        let mut ctx = Ctx { r: [0; 32], hi: 0, lo: 0, pc: entry, npc: entry + 4 };
        ctx.r[28] = self.gp;
        ctx.r[29] = stack_top;
        ctx.r[31] = EXIT_STUB;
        self.threads.push(Thread { id, entry, stack: stack_top - 0x4000, stack_size: 0x4000, prio: 1, st: St::Dormant, wakeups: 0, ctx, order: 0, saved_rpc: None });
        let i = self.threads.len() - 1;
        self.make_ready(i);
        id
    }

    fn alloc(&mut self, size: u32) -> u32 {
        let p = self.heap;
        self.heap += (size + 63) & !63;
        p
    }

    fn tidx(&self, tid: u32) -> Option<usize> {
        if tid == 0 {
            return self.cur;
        }
        self.threads.iter().position(|t| t.id == tid)
    }

    fn save(&mut self, cpu: &Iop) {
        if let Some(i) = self.cur {
            self.threads[i].ctx = Ctx { r: cpu.r, hi: cpu.hi, lo: cpu.lo, pc: cpu.pc, npc: cpu.npc };
        }
    }

    fn load(&mut self, cpu: &mut Iop, i: usize) {
        let c = self.threads[i].ctx.clone();
        cpu.r = c.r;
        cpu.hi = c.hi;
        cpu.lo = c.lo;
        cpu.pc = c.pc;
        cpu.npc = c.npc;
        self.cur = Some(i);
    }

    fn make_ready(&mut self, i: usize) {
        self.seq += 1;
        self.threads[i].st = St::Ready;
        self.threads[i].order = self.seq;
        self.dirty = true;
    }

    fn pick(&self) -> Option<usize> {
        self.threads.iter().enumerate().filter(|(_, t)| t.st == St::Ready).min_by_key(|(_, t)| (t.prio, t.order)).map(|(i, _)| i)
    }

    /// The virtual clock moves on: delayed threads whose time came become ready.
    pub fn advance(&mut self, us: u64) {
        self.now_us += us;
        let now = self.now_us;
        for i in 0..self.threads.len() {
            if let St::Wait(Wait::Delay(t)) = self.threads[i].st {
                if t <= now {
                    self.make_ready(i);
                }
            }
        }
    }

    pub fn next_wake(&self) -> Option<u64> {
        self.threads.iter().filter_map(|t| if let St::Wait(Wait::Delay(w)) = t.st { Some(w) } else { None }).min()
    }

    /// Runs the machine: threads in priority order until all wait (Idle), `budget` instructions passed, or a halt.
    pub fn pump(&mut self, cpu: &mut Iop, budget: u64) -> RunEnd {
        let start = cpu.icount;
        loop {
            if self.cur.is_none() {
                match self.pick() {
                    Some(i) => self.load(cpu, i),
                    None => return RunEnd::Yield,
                }
            }
            let left = budget.saturating_sub(cpu.icount - start);
            if left == 0 {
                return RunEnd::Budget;
            }
            match cpu.run(self, left) {
                RunEnd::Yield => {
                    self.cur = None;
                    if self.pick().is_none() {
                        return RunEnd::Yield;
                    }
                }
                RunEnd::Returned => return RunEnd::Returned,
                e => return e,
            }
        }
    }

    /// Runs the handlers of the hardware timers that came due (an interrupt: on its own stack, to completion).
    pub fn fire_timers(&mut self, cpu: &mut Iop) {
        self.run_cd_callbacks(cpu);
        for ti in 0..self.timers.len() {
            let mut guard = 0;
            while self.timers[ti].running && self.timers[ti].next_us <= self.now_us as f64 && guard < 16 {
                guard += 1;
                let (h, arg) = (self.timers[ti].handler, self.timers[ti].arg);
                self.timers[ti].next_us += self.timers[ti].period_us;
                self.run_irq(cpu, h, arg);
                // the SPU2 runs on: 200 samples (48 kHz) per 240 Hz tick
                self.spu.mix(crate::libsd::SAMPLES_PER_TICK);
            }
        }
    }

    /// Delivers the disc-command-finished interrupts (reason 1 = sceCdRead) to the driver's sceCdCallback function.
    /// True when at least one ran.
    pub fn run_cd_callbacks(&mut self, cpu: &mut Iop) -> bool {
        let mut ran = false;
        while self.cd_pending > 0 && self.cd_cb != 0 {
            self.cd_pending -= 1;
            let cb = self.cd_cb;
            self.run_irq(cpu, cb, 1);
            ran = true;
        }
        if self.cd_cb == 0 {
            self.cd_pending = 0;
        }
        ran
    }

    fn run_irq(&mut self, cpu: &mut Iop, handler: u32, arg: u32) {
        self.save(cpu);
        let (r, hi, lo, pc, npc) = (cpu.r, cpu.hi, cpu.lo, cpu.pc, cpu.npc);
        let prev = self.cur;
        self.cur = None;
        cpu.r[4] = arg;
        cpu.r[29] = IRQ_STACK;
        cpu.r[31] = IRQ_RET_STUB;
        cpu.pc = handler;
        cpu.npc = handler + 4;
        self.irq_done = false;
        self.irq_finished = false;
        self.in_irq = true;
        let mut left = 2_000_000u64;
        while !self.irq_finished && left > 0 {
            let before = cpu.icount;
            match cpu.run(self, left) {
                RunEnd::Halted | RunEnd::Budget => break,
                _ => {}
            }
            left = left.saturating_sub(cpu.icount - before + 1);
        }
        cpu.r = r;
        cpu.hi = hi;
        cpu.lo = lo;
        cpu.pc = pc;
        cpu.npc = npc;
        self.in_irq = false;
        // the interrupted thread keeps its state; the scheduler decides who runs next (a thread the handler woke may be better)
        self.cur = prev;
        self.save(cpu);
        self.cur = None;
        self.dirty = false;
    }

    /// Idle: moves the clock to the next delayed thread (at most `max_us`). False when nothing is waiting for time.
    pub fn idle_advance(&mut self, max_us: u64) -> bool {
        match self.next_wake() {
            Some(w) if w > self.now_us => {
                let d = (w - self.now_us).min(max_us);
                self.advance(d);
                true
            }
            Some(_) => {
                self.advance(0);
                true
            }
            None => false,
        }
    }

    /// An EE RPC call (sceSifCallRpc) to the server registered for `sid`: runs it on the server's thread and returns
    /// `recv_len` bytes of the result the handler returns a pointer to.
    pub fn rpc(&mut self, cpu: &mut Iop, sid: u32, fno: u32, data: &[u8], recv_len: usize) -> Option<Vec<u8>> {
        let sv = self.servers.iter().find(|s| s.id == sid)?.clone();
        let tid = *self.queues.get(&sv.qd)?;
        let ti = self.tidx(tid)?;
        if self.threads[ti].st != St::Wait(Wait::Rpc(sv.qd)) {
            eprintln!("iop rpc {sid:#x}: server thread {tid} is {:?}", self.threads[ti].st);
            return None;
        }
        for (i, b) in data.iter().enumerate() {
            cpu.wr8(sv.buf + i as u32, *b);
        }
        let c = self.threads[ti].ctx.clone();
        let mut call = c.clone();
        call.pc = sv.func;
        call.npc = sv.func + 4;
        call.r[4] = fno;
        call.r[5] = sv.buf;
        call.r[6] = data.len() as u32;
        call.r[31] = RPC_RET_STUB;
        call.r[29] = (c.r[29] & !7).wrapping_sub(0x100);
        self.threads[ti].saved_rpc = Some(c);
        self.threads[ti].ctx = call;
        self.rpc_result = None;
        self.make_ready(ti);
        // a thread of higher priority than the one that was running may take over: save what runs
        self.save(cpu);
        self.cur = None;
        let mut guard = 0;
        while self.rpc_result.is_none() {
            let end = self.pump(cpu, 20_000_000);
            if self.rpc_result.is_some() {
                break;
            }
            match end {
                RunEnd::Yield => {
                    if self.run_cd_callbacks(cpu) {
                        continue;
                    }
                    if !self.idle_advance(1000) {
                        eprintln!("iop rpc {sid:#x} fno {fno}: server never finished (all threads wait)");
                        return None;
                    }
                }
                RunEnd::Halted => {
                    eprintln!("iop halted in rpc: {:?} pc {:#x}", cpu.halted, cpu.pc);
                    return None;
                }
                RunEnd::Budget => {
                    guard += 1;
                    if guard > 5 {
                        eprintln!("iop rpc {sid:#x} fno {fno}: budget exhausted at pc {:#x}", cpu.pc);
                        return None;
                    }
                }
                RunEnd::Returned => {}
            }
        }
        let p = self.rpc_result.take().unwrap();
        let out: Vec<u8> = (0..recv_len as u32).map(|i| cpu.rd8(p + i)).collect();
        Some(out)
    }

    fn do_import(&mut self, cpu: &mut Iop, imp: &Import) -> u32 {
        let a = [cpu.r[4], cpu.r[5], cpu.r[6], cpu.r[7]];
        if let Some(f) = self.ext.as_mut() {
            if let Some(v) = f(cpu, imp, a) {
                return v;
            }
        }
        match (imp.lib.as_str(), imp.ord) {
            ("kernel", o) if o == EXIT_STUB & 0xff => {
                if let Some(i) = self.cur {
                    self.threads[i].st = St::Dormant;
                    self.dirty = true;
                }
                0
            }
            ("kernel", o) if o == IRQ_RET_STUB & 0xff => {
                self.irq_done = true;
                0
            }
            ("kernel", o) if o == RPC_RET_STUB & 0xff => {
                self.rpc_result = Some(cpu.r[2]);
                if let Some(i) = self.cur {
                    if let Some(c) = self.threads[i].saved_rpc.take() {
                        self.threads[i].ctx = c;
                    }
                    let qd = self.queues.iter().find(|(_, &t)| t == self.threads[i].id).map(|(q, _)| *q).unwrap_or(0);
                    self.threads[i].st = St::Wait(Wait::Rpc(qd));
                    self.dirty = true;
                }
                0
            }
            ("sysmem", 4) => self.alloc(a[1]),
            ("sysmem", 5) => 0,
            ("intrman", _) | ("loadcore", _) | ("sifman", 5 | 29) | ("sifcmd", 14) => 0,
            ("stdio", 4) => {
                let s = cpu.cstr(a[0]);
                if self.log {
                    eprint!("  [iop] {}", fmt_printf(cpu, &s, [a[1], a[2], a[3]]));
                }
                0
            }
            ("sysclib", 12) | ("sysclib", 13) => {
                let src: Vec<u8> = (0..a[2]).map(|i| cpu.rd8(a[1] + i)).collect();
                for (i, b) in src.iter().enumerate() {
                    cpu.wr8(a[0] + i as u32, *b);
                }
                a[0]
            }
            ("sysclib", 14) => {
                for i in 0..a[2] {
                    cpu.wr8(a[0] + i, a[1] as u8);
                }
                a[0]
            }
            ("sysclib", 29) => {
                for i in 0..a[2] {
                    let (x, y) = (cpu.rd8(a[0] + i), cpu.rd8(a[1] + i));
                    if x != y {
                        return (x as i32 - y as i32) as u32;
                    }
                    if x == 0 {
                        break;
                    }
                }
                0
            }
            ("thbase", 4) => {
                // ThreadParam: attr, option, thread func, stack size, initial priority
                let (entry, ssize, prio) = (cpu.rd32(a[0] + 8), cpu.rd32(a[0] + 12), cpu.rd32(a[0] + 16));
                let stack = self.alloc(ssize.max(0x400));
                let id = self.threads.len() as u32 + 1;
                let mut ctx = Ctx { r: [0; 32], hi: 0, lo: 0, pc: entry, npc: entry + 4 };
                ctx.r[28] = self.gp;
                ctx.r[29] = stack + ssize.max(0x400) - 16;
                ctx.r[31] = EXIT_STUB;
                self.threads.push(Thread { id, entry, stack, stack_size: ssize, prio, st: St::Dormant, wakeups: 0, ctx, order: 0, saved_rpc: None });
                if self.log {
                    eprintln!("  [iop] thread {id}: entry {entry:#x} prio {prio} stack {ssize:#x}");
                }
                id
            }
            ("thbase", 6) => match self.tidx(a[0]) {
                Some(i) if self.threads[i].st == St::Dormant => {
                    self.threads[i].ctx.r[4] = a[1];
                    let e = self.threads[i].entry;
                    self.threads[i].ctx.pc = e;
                    self.threads[i].ctx.npc = e + 4;
                    self.make_ready(i);
                    0
                }
                _ => -1i32 as u32,
            },
            ("thbase", 10) => {
                if let Some(i) = self.tidx(a[0]) {
                    self.threads[i].st = St::Dormant;
                    self.dirty = true;
                }
                0
            }
            ("thbase", 20) => self.cur.map(|i| self.threads[i].id).unwrap_or(0),
            ("thbase", 24) => {
                let Some(i) = self.cur else { return 0 };
                if self.threads[i].wakeups > 0 {
                    self.threads[i].wakeups -= 1;
                } else {
                    self.threads[i].st = St::Wait(Wait::Sleep);
                    self.dirty = true;
                }
                0
            }
            ("thbase", 25) | ("thbase", 26) => match self.tidx(a[0]) {
                Some(i) => {
                    if self.threads[i].st == St::Wait(Wait::Sleep) {
                        self.make_ready(i);
                    } else {
                        self.threads[i].wakeups += 1;
                    }
                    0
                }
                None => -1i32 as u32,
            },
            ("thbase", 33) => {
                // DelayThread(usec)
                let Some(i) = self.cur else { return 0 };
                self.threads[i].st = St::Wait(Wait::Delay(self.now_us + a[0] as u64));
                self.dirty = true;
                0
            }
            ("thbase", 39) => {
                // USec2SysClock(usec, SysClock *): 36.864 MHz
                let c = a[0] as u64 * 36864 / 1000;
                cpu.wr32(a[1], c as u32);
                cpu.wr32(a[1] + 4, (c >> 32) as u32);
                0
            }
            ("thsemap", 4) => {
                // SemaParam: attr, option, initial, max
                let (init, max) = (cpu.rd32(a[0] + 8) as i32, cpu.rd32(a[0] + 12) as i32);
                self.semas.push(Sema { count: init, max, waiters: Vec::new() });
                self.semas.len() as u32
            }
            ("thsemap", 5) => 0,
            ("thsemap", o) if (6..=9).contains(&o) && (a[0] == 0 || a[0] as usize > self.semas.len()) => {
                if self.log {
                    eprintln!("  [iop] bad semaphore id {:#x} in thsemap.{o} (ra {:#x}, module +{:#x})", a[0], cpu.r[31], cpu.r[31].wrapping_sub(0x40000));
                }
                -1i32 as u32
            }
            ("thsemap", 6) | ("thsemap", 7) => {
                let s = a[0] as usize - 1;
                if let Some(pos) = (0..self.semas[s].waiters.len()).min_by_key(|&k| {
                    let t = self.tidx(self.semas[s].waiters[k]).unwrap();
                    (self.threads[t].prio, self.threads[t].order)
                }) {
                    let tid = self.semas[s].waiters.remove(pos);
                    let t = self.tidx(tid).unwrap();
                    self.make_ready(t);
                } else {
                    self.semas[s].count = (self.semas[s].count + 1).min(self.semas[s].max.max(1));
                }
                0
            }
            ("thsemap", 8) => {
                let s = a[0] as usize - 1;
                if self.semas[s].count > 0 {
                    self.semas[s].count -= 1;
                } else {
                    let Some(i) = self.cur else { return -1i32 as u32 };
                    self.threads[i].st = St::Wait(Wait::Sema(a[0]));
                    let id = self.threads[i].id;
                    self.semas[s].waiters.push(id);
                    self.dirty = true;
                }
                0
            }
            ("thsemap", 9) => {
                let s = a[0] as usize - 1;
                if self.semas[s].count > 0 {
                    self.semas[s].count -= 1;
                    0
                } else {
                    -419i32 as u32
                }
            }
            ("cdvdman", 6) => {
                // sceCdRead(lsn, sectors, buf, mode*): synchronous here
                use std::io::{Read, Seek, SeekFrom};
                let mut ok = 0;
                if let Some(f) = self.iso.as_mut() {
                    let mut buf = vec![0u8; a[1] as usize * 2048];
                    if f.seek(SeekFrom::Start(a[0] as u64 * 2048)).is_ok() && f.read_exact(&mut buf).is_ok() {
                        for (i, b) in buf.iter().enumerate() {
                            cpu.wr8(a[2] + i as u32, *b);
                        }
                        ok = 1;
                    }
                }
                if self.log {
                    eprintln!("  [iop] sceCdRead lsn {:#x} sectors {} -> buf {:#x}: {}", a[0], a[1], a[2], if ok == 1 { "ok" } else { "FAILED" });
                }
                if ok == 1 {
                    self.cd_pending += 1; // the disc interrupt follows: the driver's callback signals the waiting thread
                }
                ok
            }
            ("cdvdman", 37) => {
                // sceCdCallback(func): returns the previous callback
                let prev = self.cd_cb;
                self.cd_cb = a[0];
                prev
            }
            ("cdvdman", 11) => 0,
            ("cdvdman", 4) | ("cdvdman", 5) => 1,
            ("sifman", 8) => {
                // sceSifSetDma(SifDmaTransfer *t, count): {src, dest, size, attr} each (IOP -> EE)
                for k in 0..a[1] {
                    let t = a[0] + 16 * k;
                    let (src, dst, size) = (cpu.rd32(t), cpu.rd32(t + 4), cpu.rd32(t + 8));
                    let bytes: Vec<u8> = (0..size).map(|i| cpu.rd8(src + i)).collect();
                    if self.log {
                        eprintln!("  [iop] SifSetDma {size:#x} bytes {src:#x} -> EE {dst:#x}");
                    }
                    self.ee_writes.push((dst, bytes));
                }
                1
            }
            ("libsd", o) => {
                let spu = &mut self.spu;
                match o {
                    4 => {
                        if self.log {
                            eprintln!("  [spu] SdInit({:#x})", a[0]);
                        }
                        0
                    }
                    5 => {
                        spu.set_param(a[0], a[1]);
                        0
                    }
                    6 => spu.get_param(a[0]),
                    7 => {
                        spu.set_switch(a[0], a[1]);
                        0
                    }
                    8 => spu.get_switch(a[0]),
                    9 => {
                        spu.set_addr(a[0], a[1]);
                        0
                    }
                    10 => spu.get_addr(a[0]),
                    11 => {
                        spu.set_core_attr(a[0], a[1]);
                        0
                    }
                    23 => {
                        // sceSdSetEffectAttr(core, attr*): {int core; int mode; short depth_L, depth_R; int delay; int feedback}
                        let at = a[1];
                        let (mode, dl, dr) = (cpu.rd32(at + 4), cpu.rd32(at + 8) as u16 as i16, (cpu.rd32(at + 8) >> 16) as u16 as i16);
                        self.spu.set_effect_attr(a[0], mode, dl, dr);
                        0
                    }
                    13 => crate::libsd::Libsd::note2pitch(a[0] as i32, a[1] as i32, a[2] as i32, a[3] as i32),
                    17 => {
                        // sceSdVoiceTrans(channel, mode, iop_addr, spu_addr, size): size on the stack
                        let size = cpu.rd32(cpu.r[29] + 0x10);
                        let data: Vec<u8> = (0..size).map(|i| cpu.rd8(a[2] + i)).collect();
                        if self.log {
                            eprintln!("  [spu] VoiceTrans ch {} mode {:#x}: {:#x} bytes iop {:#x} -> spu {:#x}", a[0], a[1], size, a[2], a[3]);
                        }
                        self.spu.voice_trans(a[1], &data, a[3]);
                        size
                    }
                    18 | 19 | 20 | 26 | 31 => {
                        if self.log {
                            eprintln!("  [spu] libsd.{o}({:#x}, {:#x}, {:#x}, {:#x})", a[0], a[1], a[2], a[3]);
                        }
                        if o == 19 || o == 20 { 1 } else { 0 }
                    }
                    _ => 0,
                }
            }
            ("timrman", 4) => {
                self.timers.push(Timer::default());
                self.timers.len() as u32
            }
            ("timrman", 20) => {
                // (timer, compare in 36.864 MHz ticks, handler, argument)
                if self.timers.is_empty() {
                    self.timers.push(Timer::default());
                }
                let ti = (a[0] as usize).min(self.timers.len() - 1);
                self.timers[ti] = Timer { period_us: a[1] as f64 * 1e6 / 36_864_000.0, handler: a[2], arg: a[3], running: false, next_us: 0.0 };
                if self.log {
                    eprintln!("  [iop] timer {ti}: every {:.1} us handler {:#x} arg {:#x}", self.timers[ti].period_us, a[2], a[3]);
                }
                0
            }
            ("timrman", 22) | ("timrman", 23) => {
                let ti = (a[0] as usize).min(self.timers.len().saturating_sub(1));
                let now = self.now_us as f64;
                if let Some(t) = self.timers.get_mut(ti) {
                    if !t.running {
                        t.running = true;
                        t.next_us = now + t.period_us;
                    }
                }
                0
            }
            ("timrman", 24) => {
                let ti = (a[0] as usize).min(self.timers.len().saturating_sub(1));
                if let Some(t) = self.timers.get_mut(ti) {
                    t.running = false;
                }
                0
            }
            ("sifcmd", 17) => {
                // sceSifRegisterRpc(sd, id, func, buf, cfunc, cbuf, qd): the last three are on the stack
                let sp = cpu.r[29];
                let qd = cpu.rd32(sp + 0x18);
                self.servers.push(Server { id: a[1], func: a[2], buf: a[3], qd });
                if self.log {
                    eprintln!("  [iop] rpc server {:#x}: func {:#x} buf {:#x} queue {:#x}", a[1], a[2], a[3], qd);
                }
                0
            }
            ("sifcmd", 19) => {
                // sceSifSetRpcQueue(qd, thread id)
                self.queues.insert(a[0], a[1]);
                0
            }
            ("sifcmd", 22) => {
                // sceSifRpcLoop(qd): the thread waits for calls
                let i = self.cur.unwrap();
                self.threads[i].st = St::Wait(Wait::Rpc(a[0]));
                self.dirty = true;
                0
            }
            _ => {
                *self.unknown.entry((imp.lib.clone(), imp.ord)).or_insert(0) += 1;
                if self.log {
                    eprintln!("  [iop] unhandled {}.{} ({:x}, {:x}, {:x}, {:x})", imp.lib, imp.ord, a[0], a[1], a[2], a[3]);
                }
                0
            }
        }
    }
}

fn fmt_printf(cpu: &mut Iop, f: &str, args: [u32; 3]) -> String {
    let mut out = String::new();
    let mut it = f.chars().peekable();
    let mut k = 0;
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        while matches!(it.peek(), Some(x) if x.is_ascii_digit() || *x == '.' || *x == '-' || *x == 'l') {
            it.next();
        }
        let v = args.get(k).copied().unwrap_or(0);
        match it.next() {
            Some('d') | Some('i') | Some('u') => { out += &(v as i32).to_string(); k += 1; }
            Some('x') | Some('X') => { out += &format!("{v:x}"); k += 1; }
            Some('s') => { out += &cpu.cstr(v); k += 1; }
            Some('%') => out.push('%'),
            Some(o) => out.push(o),
            None => {}
        }
    }
    out
}

impl Host for Kernel {
    fn import(&mut self, cpu: &mut Iop, imp: &Import) -> ImportRes {
        self.calls += 1;
        let a = [cpu.r[4], cpu.r[5], cpu.r[6], cpu.r[7]];
        self.dirty = false;
        let ret = self.do_import(cpu, imp);
        if self.irq_done && imp.lib == "kernel" {
            self.irq_done = false;
            self.irq_finished = true;
            return ImportRes::Yield;
        }
        if self.log && imp.lib != "kernel" && imp.lib != "stdio" {
            eprintln!("  import {}.{} {} ({:x}, {:x}, {:x}, {:x}) -> {:x} ra {:x}", imp.lib, imp.ord, name_of(&imp.lib, imp.ord), a[0], a[1], a[2], a[3], ret, cpu.r[31].wrapping_sub(0x40000));
        }
        if !self.dirty || self.in_irq {
            return ImportRes::Ret(ret);
        }
        // a thread state changed: save the caller as returning `ret`, then run the best ready thread
        if imp.lib == "kernel" {
            // thread exit / rpc return: the caller's context is dead or restored, do not save
        } else {
            cpu.r[2] = ret;
            cpu.pc = cpu.r[31];
            cpu.npc = cpu.pc.wrapping_add(4);
            self.save(cpu);
        }
        self.dirty = false;
        match self.pick() {
            Some(i) => {
                self.load(cpu, i);
                ImportRes::Resume
            }
            None => {
                self.cur = None;
                ImportRes::Yield
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sif_dma_queues_a_copy_for_the_ee() {
        let mut cpu = Iop::new();
        let mut kernel = Kernel::new(&mut cpu, 0, 0x100000);
        cpu.r[4] = 0x100;
        cpu.r[5] = 1;
        cpu.wr32(0x100, 0x200);
        cpu.wr32(0x104, 0x123400);
        cpu.wr32(0x108, 3);
        cpu.ram[0x200..0x203].copy_from_slice(&[10, 20, 30]);
        let dma = Import { lib: "sifman".into(), ord: 8 };
        assert_eq!(kernel.do_import(&mut cpu, &dma), 1);
        assert_eq!(kernel.ee_writes, vec![(0x123400, vec![10, 20, 30])]);
    }
}
