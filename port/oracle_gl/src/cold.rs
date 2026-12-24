//! Cold boot of R&C1 from the ISO (RACE.md step 4): the retail boot ELF (SCES_509.16) runs in a zeroed machine with no
//! PCSX2 savestate and no BIOS image. `boot` builds the `Cpu` and the `Kernel` (the small HLE of what the BIOS would
//! provide: syscalls by number, INTC/DMAC handler lists and interrupt dispatch, SIF registers, a few rules for
//! libkernel/SIF code that probes hardware); `step` is the cold replacement of `Cpu::step_rec`. Nothing here is used
//! by the savestate paths (`Machine::load`); `Machine::cold` is the entry point.
//! Console language (what the BIOS would report through GetOsdConfigParam): env COLD_LANG = en fr de es it (or the OSD
//! number 1..5; default English) or `set_language` before `Machine::cold`; see `language`.
//! Hook rules (text, one per line; `HOOKS` plus an optional extra file, env COLD_HOOKS):
//!   ret PC VAL | w32 PC ADDR VAL | w32r PC REG OFF VAL | jmp PC TARGET | trace PC N | stop PC
use crate::cpu::Cpu;
use crate::mem::{Mem, D_STAT, INTC_MASK, INTC_STAT};
use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU32, Ordering};

pub const TRAMP: u32 = 0x8000_0300;
/// One PAL field in EE instructions (294.912 MHz / 50) when nothing waits at the vblank poll. The cold kernel uses
/// `ver::period()` (the same in PAL mode, shorter for NTSC).
pub const PERIOD: u64 = 5_900_000;
/// Power-on register set applied by `boot` (bits of env COLD_PWR, see there).
pub const PWR_DEFAULT: u32 = 0xf;

/// Console language the cold kernel reports to the game (GetOsdConfigParam, syscall 0x4b), as the PS2 OSD language number:
/// 1 English, 2 French, 3 Spanish, 4 German, 5 Italian are the five languages of the PAL disc (0 Japanese and 6+ are not on it:
/// the game prints a debug line and falls back to English). The game maps the number to its own language word 0x15ed88
/// (FUN_0023d3xx: 1 -> 0, 2 -> 2, 3 -> 4, 4 -> 3, 5 -> 5) and loads the front end's language pack for it.
pub const OSD_ENGLISH: u32 = 1;
static LANGUAGE: AtomicU32 = AtomicU32::new(u32::MAX);

/// Chooses the language of the next `Machine::cold` (call before it; overrides env COLD_LANG). `osd` as `parse_language`.
pub fn set_language(osd: u32) {
    LANGUAGE.store(osd & 0x1f, Ordering::Relaxed);
}

/// OSD language number of a language name or number: en/eng/english, fr/fra/fre/french, de/deu/ger/german/deutsch,
/// es/spa/spanish/espanol, it/ita/italian/italiano (case does not matter), or the number itself (0..31).
pub fn parse_language(s: &str) -> Option<u32> {
    let t = s.trim().to_ascii_lowercase();
    Some(match t.as_str() {
        "en" | "eng" | "english" => 1,
        "fr" | "fra" | "fre" | "french" | "francais" => 2,
        "es" | "spa" | "spanish" | "espanol" => 3,
        "de" | "deu" | "ger" | "german" | "deutsch" => 4,
        "it" | "ita" | "italian" | "italiano" => 5,
        _ => return t.parse::<u32>().ok().filter(|&n| n < 32),
    })
}

/// The OSD language number a cold boot reports: `set_language`, else env COLD_LANG, else English. A COLD_LANG value that
/// `parse_language` cannot read is reported on stderr and gives English.
pub fn language() -> u32 {
    let set = LANGUAGE.load(Ordering::Relaxed);
    if set != u32::MAX {
        return set;
    }
    match std::env::var("COLD_LANG") {
        Ok(v) => parse_language(&v).unwrap_or_else(|| {
            eprintln!("cold: COLD_LANG={v:?} is not a language (en fr de es it, or the OSD number 1..5): English");
            OSD_ENGLISH
        }),
        Err(_) => OSD_ENGLISH,
    }
}

/// The console's OSD settings word (GetOsdConfigParam): bit 0 spdif, bits 1-2 screen type (0 4:3, 1 full, 2 16:9), bit 3 video
/// output, bit 4 japLanguage, bits 5-12 ps1drv, bits 13-15 version (2), bits 16-20 language (`language()`), bits 21-31 timezone
/// offset. Defaults: English, 4:3 (env COLD_ASPECT 0..3), time zone 0; with the host clock on (clock::set_real) the time zone is
/// the host's standard offset, so the game's own clock conversion (boot 0x12d6d8) shows local time.
pub(crate) fn osd_config_word() -> u32 {
    let aspect = std::env::var("COLD_ASPECT").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let zone = if crate::clock::real() { crate::clock::osd_zone_bits(crate::clock::zone()) } else { 0 };
    2 << 13 | (language() & 0x1f) << 16 | (aspect & 3) << 1 | zone
}

pub struct Hnd {
    pub id: u32,
    pub cause: u32,
    pub func: u32,
    gp: u32,
    arg: u32,
}

pub struct Saved {
    r: [u128; 32],
    hi: u128,
    lo: u128,
    sa: u32,
    f: [u32; 32],
    facc: u32,
    fcr31: u32,
    epc: u32,
    queue: Vec<(u32, u32, u32)>,
    cause: u32,
    pub dmac: bool,
}

#[derive(Default)]
pub struct Kernel {
    pub intc: Vec<Hnd>,
    pub dmac: Vec<Hnd>,
    pub next_id: u32,
    pub stack: Vec<Saved>,
    pub irq_cnt: HashMap<(bool, u32), u64>,
    pub sif_reg: HashMap<u32, u32>,
    pub sys_seen: HashMap<i32, u64>,
    pub unhandled: HashMap<i32, u64>,
    pub threads: Vec<(u32, u32, u32)>,
    pub heap_end: u32,
    pub rules_ret: HashMap<u32, u64>,
    /// `movie PC`: the movie player. The host handles the disc stream (a0 = LBA, a1 = byte length).
    pub rules_movie: std::collections::HashSet<u32>,
    pub rules_w32: HashMap<u32, Vec<(u32, u32)>>,
    pub rules_jmp: HashMap<u32, u32>,
    /// `guard PC ADDR LEN FNV32`: the rules at PC apply only while the LEN bytes at ADDR hash (FNV-1a) to FNV32. For rules in
    /// OVERLAY code (another function lives at the same address in a level).
    pub guards: HashMap<u32, (u32, u32, u32)>,
    pub frames: u64,
    pub sema: HashMap<u32, (i32, i32)>,
    pub sema_next: u32,
    pub sema_blocked: HashMap<u32, u64>,
    pub trace: HashMap<u32, u32>,
    pub stops: HashSet<u32>,
    pub rules_w32r: HashMap<u32, Vec<(usize, u32, u32)>>,
    /// `hudmesh PC HADDR`: the level's HUD mesh draw (a0 mesh, a1 x, a2 y, f13 y scale) is tuned for the 448-line PAL screen;
    /// HADDR holds the game's screen height (448 PAL, 416 on the NTSC path). Scale the mesh by H/448 and keep the 4096 px wrap
    /// bias of far origins (radar bezel, full map frame: |y| >= 2048 relies on the 16-bit GS coordinate wrap) unscaled.
    pub rules_hudmesh: HashMap<u32, u32>,
    /// `scenetick PC LUI ADDIU`: the level's in-engine scene sequencer: +1 per game frame to its scene frame counter (+0x74),
    /// ended by the length (+0x80, halfword) authored in 50 Hz frames; its page timer (+0x78) already follows the video mode.
    /// Holds +0x74 on some frames so it advances 50 / field_hz per frame. The struct base is decoded from the function's
    /// own `lui` (PC+LUI) and `addiu` (PC+ADDIU).
    pub rules_scenetick: HashMap<u32, (u32, u32)>,
    pub scene_acc: f64,
    /// `horplus PC LUI ADDIU`: the level's camera FOV setup (struct from `lui`/`addiu` at PC+LUI / PC+ADDIU). The game's
    /// widescreen option keeps the 4:3 horizontal FOV (+0xb0) and narrows the vertical one (+0xb4 /= 4/3, Vert-); widen +0xb0
    /// by the window's aspect / (4/3) instead and keep the vertical FOV of 4:3 (Hor+, `horplus_begin`/`horplus_end`).
    /// DL_HORPLUS=0 turns it off.
    pub rules_horplus: HashMap<u32, (u32, u32)>,
    /// `titledemo PC`: the front end's movie index map (PAL 0x4e3a20). The title cycle's third step (queue 0x23a900 = 3)
    /// plays the attract demo (movie 1) only in 4:3; in the game's widescreen mode it repeats the title (movie 0).
    /// Asks for the demo in widescreen too, without "Press START" over it (mode 0x21db58 = 0) as in 4:3. DL_TITLE_DEMO=0: off.
    pub rules_titledemo: HashSet<u32>,
    /// `tiesplit PC`: the level's static object (tie) draw. The game stops at 1023 objects per view (12-bit offsets in its
    /// scratchpad list); a wide view of a big scene has more, and whole object kinds vanished. `tie_draw` hides the
    /// smallest ones instead. DL_TIE_SPLIT=0: off.
    pub rules_tiesplit: HashSet<u32>,
    pub tie_busy: bool,
    /// `hudrect PC`: the level's HUD box function (a0..a3 <- x0, x1, y0, y1 px: box * HUD size + the split view's offset).
    /// It scales the view's y offset by a fixed 448 (PAL) instead of the HUD height (416 on the NTSC path), so in the lower
    /// split view the radar map (its quad and scissor) sat 16 lines below its mask and bezel (`hud_rect`). DL_HUDRECT=0: off.
    pub rules_hudrect: HashSet<u32>,
    /// `hudclip PC`: the level's HUD scissor function (the same box sum); it scales the view's y offset by a float it loads
    /// (+0x94 / +0x98) that holds 448 on the NTSC path too: the lower view's radar map scissor and its markers' clip started
    /// 16 lines low (`hud_clip`). DL_HUDRECT=0: off (both rules).
    pub rules_hudclip: HashSet<u32>,
    pub hudrect_busy: bool,
    /// horplus is running the camera function itself (its nested entry runs plain)
    pub horplus_busy: bool,
    /// Wide view (DL_WIDEVIEW, on by default): +0xb0 stays wide after the camera function. Recent (game value, wide value)
    /// pairs, so a +0xb0 that still holds a wide value we wrote (or one the game saved and put back) maps back to the game's.
    pub horplus_pairs: [(u32, u32); 8],
    pub horplus_next: usize,
    pub horplus_calls: u32,
    pub pads: Vec<(u64, u64, u16)>,
    pub hooked: Vec<bool>,
    pub next_vb: u64,
    pub prof: Option<HashMap<u32, u32>>,
    pub fault_info: Option<String>,
    /// Savestate machine with hook rules only (env COLD_HOOKS on `Machine::load`): no kernel HLE, no field timer.
    pub hooks_only: bool,
    pub stopif: HashMap<u32, Vec<(usize, u32)>>,
    pub tracer: HashMap<u32, u32>,
    /// pctrace PC SKIP COUNT: record the executed pc ranges of COUNT calls (after SKIP) from PC until it returns
    pub pctrace: HashMap<u32, (u32, u32, Option<(usize, u32)>)>,
    /// memat PC REG OFF NW N: print NW words at (REG + OFF) at the next N executions of PC
    pub memat: HashMap<u32, Vec<(usize, u32, u32, u32)>>,
    pub pcact: Option<PcAct>,
    /// What GetOsdConfigParam (syscall 0x4b) stores: fixed at `boot` (`osd_config_word`).
    pub osd_word: u32,
}

pub struct PcAct {
    pub entry: u32,
    pub ra: u32,
    pub sp: u32,
    pub ranges: Vec<(u32, u32)>,
    pub regs: String,
    pub icount: u64,
}

pub fn iso_find(f: &mut std::fs::File, want: &str) -> Option<(u32, u32)> {
    let mut rd = |lba: u32, n: usize| {
        let mut b = vec![0u8; n * 2048];
        f.seek(SeekFrom::Start(lba as u64 * 2048)).ok()?;
        f.read_exact(&mut b).ok()?;
        Some(b)
    };
    let pvd = rd(16, 1)?;
    if &pvd[1..6] != b"CD001" {
        return None;
    }
    let u32at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (lba, size) = (u32at(&pvd, 156 + 2), u32at(&pvd, 156 + 10));
    let d = rd(lba, (size as usize).div_ceil(2048))?;
    let mut o = 0;
    while o < size as usize {
        let l = d[o] as usize;
        if l == 0 {
            o = (o / 2048 + 1) * 2048;
            continue;
        }
        let nl = d[o + 32] as usize;
        let name = String::from_utf8_lossy(&d[o + 33..o + 33 + nl]).to_string();
        if name == want {
            return Some((u32at(&d, o + 2), u32at(&d, o + 10)));
        }
        o += l;
    }
    None
}

pub fn read_hooks(t: &str, k: &mut Kernel, hooked: &mut [bool]) {
    let h = |s: &str| u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap();
    for l in t.lines() {
        let mut w: Vec<&str> = l.split_whitespace().collect();
        if w.is_empty() || w[0].starts_with('#') {
            continue;
        }
        // A rule for one disc only: "pal RULE.." / "usa RULE.." (addresses above 0x15ef00 differ between the discs).
        if w[0] == "pal" || w[0] == "usa" {
            if w[0] != crate::ver::disc().tag() {
                continue;
            }
            w.remove(0);
        }
        let pc = h(w[1]);
        hooked[(pc >> 2) as usize & 0x7f_ffff] = true;
        match w[0] {
            "ret" => {
                k.rules_ret.insert(pc, h(w[2]) as u64);
            }
            "movie" => {
                k.rules_movie.insert(pc);
            }
            "w32" => k.rules_w32.entry(pc).or_default().push((h(w[2]), h(w[3]))),
            "jmp" => {
                k.rules_jmp.insert(pc, h(w[2]));
            }
            // w32r PC REGNO OFF VAL: store VAL at (register REGNO + OFF)
            "w32r" => k.rules_w32r.entry(pc).or_default().push((w[2].parse().unwrap(), h(w[3]), h(w[4]))),
            "hudmesh" => {
                k.rules_hudmesh.insert(pc, h(w[2]));
            }
            "titledemo" => {
                k.rules_titledemo.insert(pc);
            }
            "tiesplit" => {
                k.rules_tiesplit.insert(pc);
            }
            "hudrect" => {
                k.rules_hudrect.insert(pc);
            }
            "hudclip" => {
                k.rules_hudclip.insert(pc);
            }
            "horplus" => {
                k.rules_horplus.insert(pc, (h(w[2]), h(w[3])));
                // UpdateOcclusion, for `horplus_resync` (which checks this rule's guard)
                hooked[((pc - 0x270) >> 2) as usize & 0x7f_ffff] = true;
            }
            "scenetick" => {
                k.rules_scenetick.insert(pc, (h(w[2]), h(w[3])));
            }
            "trace" => {
                k.trace.insert(pc, w[2].parse().unwrap());
            }
            "stop" => {
                k.stops.insert(pc);
            }
            // guard PC ADDR LEN FNV32: rules at PC apply only if the code at ADDR (LEN bytes, hex) hashes to FNV32 (FNV-1a)
            "guard" => {
                k.guards.insert(pc, (h(w[2]), h(w[3]), h(w[4])));
            }
            // stopif PC REGNO VAL: stop when the low 32 bits of the register equal VAL
            "stopif" => k.stopif.entry(pc).or_default().push((w[2].parse().unwrap(), h(w[3]))),
            // tracer PC N: print all GPRs (low 32 bits) at the next N executions
            "tracer" => {
                k.tracer.insert(pc, w[2].parse().unwrap());
            }
            "pctrace" => {
                let f = if w.len() >= 6 { Some((w[4].parse().unwrap(), h(w[5]))) } else { None };
                k.pctrace.insert(pc, (w[2].parse().unwrap(), w[3].parse().unwrap(), f));
            }
            "memat" => k.memat.entry(pc).or_default().push((w[2].parse().unwrap(), h(w[3]), w[4].parse().unwrap(), w[5].parse().unwrap())),
            _ => eprintln!("hooks: unknown rule {l}"),
        }
    }
}

fn ret(c: &mut Cpu, v: u64) {
    c.s(2, v);
    let ra = c.g(31) as u32;
    c.pc = ra;
    c.npc = ra.wrapping_add(4);
}

fn save(c: &Cpu, queue: Vec<(u32, u32, u32)>, cause: u32, dmac: bool) -> Saved {
    Saved { r: c.r, hi: c.hi, lo: c.lo, sa: c.sa, f: c.f, facc: c.facc, fcr31: c.fcr31, epc: c.cp0[14], queue, cause, dmac }
}

/// The CPU took INT0/INT1 (vector 0x80000200): run the registered handlers for the lowest pending cause, as the BIOS
/// dispatcher would, each on the interrupted stack; the trampoline address is their return address.
fn dispatch(c: &mut Cpu, k: &mut Kernel) {
    let (i0, i1) = c.mem.irq_lines();
    let (mut queue, mut cause, mut dmac) = (Vec::new(), 0, false);
    if i0 {
        let st = c.mem.hw32(INTC_STAT) & c.mem.hw32(INTC_MASK) & 0x7fff;
        cause = st.trailing_zeros();
        queue = k.intc.iter().filter(|h| h.cause == cause).map(|h| (h.func, h.gp, h.arg)).collect();
    } else if i1 {
        dmac = true;
        let d = c.mem.hw32(D_STAT);
        let st = (d & 0x3ff) & (d >> 16) & 0x3ff;
        if st != 0 {
            cause = st.trailing_zeros();
            queue = k.dmac.iter().filter(|h| h.cause == cause || h.cause == u32::MAX).map(|h| (h.func, h.gp, h.arg)).collect();
        } else {
            cause = 31; // MFIFO empty / bus error style bits: acknowledged below
        }
    }
    *k.irq_cnt.entry((dmac, cause)).or_insert(0) += 1;
    let s = save(c, queue, cause, dmac);
    k.stack.push(s);
    next_handler(c, k);
}

fn ack(c: &mut Cpu, dmac: bool, cause: u32) {
    if dmac {
        let v = if cause < 10 { 1 << cause } else { 0x6000 | 0x8000 };
        c.mem.wr32(D_STAT, v);
    } else if cause < 16 {
        c.mem.wr32(INTC_STAT, 1 << cause);
    }
    c.mem.mark_dirty();
}

fn next_handler(c: &mut Cpu, k: &mut Kernel) {
    let top = k.stack.last_mut().unwrap();
    if let Some((func, gp, arg)) = (!top.queue.is_empty()).then(|| top.queue.remove(0)) {
        let sp = (top.r[29] as u32 & !0xf).wrapping_sub(0x200);
        let cause = top.cause;
        c.s(4, cause as u64);
        c.s(5, arg as u64);
        c.s(6, 0);
        c.s(28, gp as u64);
        c.s(29, sp as u64);
        c.s(31, TRAMP as u64);
        c.pc = func;
        c.npc = func.wrapping_add(4);
        return;
    }
    let s = k.stack.pop().unwrap();
    ack(c, s.dmac, s.cause);
    c.r = s.r;
    c.hi = s.hi;
    c.lo = s.lo;
    c.sa = s.sa;
    c.f = s.f;
    c.facc = s.facc;
    c.fcr31 = s.fcr31;
    c.cp0[12] &= !2;
    crate::irq_off(4, s.epc, k.stack.len() as u32, c.icount);
    c.pc = s.epc;
    c.npc = s.epc.wrapping_add(4);
    c.mem.mark_dirty();
}

/// The cold-boot kernel: syscalls the oracle's own HLE (hle.rs) cannot do without the BIOS in RAM. Returns false to
/// let hle.rs handle the number (it returns 0 for most).
pub fn syscall(c: &mut Cpu, k: &mut Kernel, pc: u32) -> bool {
    let n = c.g(3) as u32 as i32;
    let (a0, a1, a2, a3) = (c.g(4) as u32, c.g(5) as u32, c.g(6) as u32, c.g(7) as u32);
    *k.sys_seen.entry(n).or_insert(0) += 1;
    let v: i64 = match n.unsigned_abs() {
        // SetupThread(gp, stack, size, args, root): the stack top the crt0 runs on; args block = argc, argv, strings.
        0x3c => {
            let top = if a1 == u32::MAX { 0x0200_0000 } else { a1.wrapping_add(a2) };
            if a3 != 0 {
                // argv[0] the boot path; DL_BOOT_ARGS (separated by U+001F or |): the arguments of a LoadExecPS2 restart
                let extra: Vec<String> = std::env::var("DL_BOOT_ARGS").ok().filter(|v| !v.is_empty()).map(|v| v.split(['\u{1f}', '|']).map(str::to_owned).collect()).unwrap_or_default();
                let mut args = vec![format!("cdrom0:\\{};1", crate::ver::disc().boot_file())];
                args.extend(extra);
                let n = args.len() as u32;
                c.mem.wr32(a3, n);
                let mut at = a3 + 4 + 4 * n + 0xc & !0xf;
                at = at.max(a3 + 0x10);
                for (i, s) in args.iter().enumerate() {
                    c.mem.wr32(a3 + 4 + 4 * i as u32, at);
                    for b in s.bytes().chain(std::iter::once(0)) {
                        c.mem.wr8(at, b);
                        at += 1;
                    }
                }
            }
            c.s(28, a0 as u64);
            top.wrapping_sub(0x2a0) as i64
        }
        // SetupHeap(base, size) returns the heap start; EndOfHeap its end.
        0x3d => {
            k.heap_end = a0.wrapping_add(a1);
            a0 as i64
        }
        0x3e => k.heap_end as i64,
        // AddIntcHandler(cause, fn, next, arg) / AddDmacHandler(channel, fn, next, arg): the handler list the BIOS keeps.
        0x10 | 0x12 => {
            k.next_id += 1;
            let h = Hnd { id: k.next_id, cause: a0, func: a1, gp: c.g(28) as u32, arg: a3 };
            let id = h.id;
            if n.unsigned_abs() == 0x10 { k.intc.push(h) } else { k.dmac.push(h) }
            id as i64
        }
        0x11 | 0x13 => {
            let l = if n.unsigned_abs() == 0x11 { &mut k.intc } else { &mut k.dmac };
            let before = l.len();
            l.retain(|h| !(h.cause == a0 && h.id == a1));
            (l.len() != before) as i64 - 1
        }
        // EnableIntc/DisableIntc(cause): INTC_MASK is write-1-to-toggle.
        0x14 | 0x15 | 0x1c | 0x1d => {
            let en = matches!(n.unsigned_abs(), 0x14 | 0x1c);
            let m = c.mem.hw32(INTC_MASK);
            let cur = m >> a0 & 1 != 0;
            if cur != en {
                c.mem.wr32(INTC_MASK, 1 << a0);
            }
            c.mem.mark_dirty();
            (cur != en) as i64
        }
        // EnableDmac/DisableDmac(channel): D_STAT mask bits 16.. toggle on write.
        0x16 | 0x17 | 0x1e | 0x1f => {
            let en = matches!(n.unsigned_abs(), 0x16 | 0x1e);
            let d = c.mem.hw32(D_STAT);
            let cur = d >> (16 + a0) & 1 != 0;
            if cur != en {
                c.mem.wr32(D_STAT, 1 << (16 + a0));
            }
            c.mem.mark_dirty();
            (cur != en) as i64
        }
        // Semaphores with real counts: ee_sema {count, max_count, init_count, wait_threads, attr, option}.
        0x40 => {
            k.sema_next += 1;
            let id = 0x200 + k.sema_next;
            k.sema.insert(id, (c.mem.rd32(a0 + 8) as i32, c.mem.rd32(a0 + 4) as i32));
            id as i64
        }
        0x41 => {
            k.sema.remove(&a0);
            a0 as i64
        }
        0x42 | 0x43 => {
            if let Some(s) = k.sema.get_mut(&a0) {
                if s.0 < s.1 {
                    s.0 += 1;
                }
            }
            a0 as i64
        }
        // WaitSema: no scheduler, so a wait on a zero count cannot be served; counted and let through.
        0x44 => {
            if let Some(s) = k.sema.get_mut(&a0) {
                if s.0 > 0 {
                    s.0 -= 1;
                } else {
                    *k.sema_blocked.entry(pc).or_insert(0) += 1;
                }
            }
            a0 as i64
        }
        0x45 | 0x46 => match k.sema.get_mut(&a0) {
            Some(s) if s.0 > 0 => {
                s.0 -= 1;
                a0 as i64
            }
            _ => -419,
        },
        0x20 => {
            // ThreadParam: attr, entry, stack, stack_size, gp, prio (read at a0)
            let (entry, stack, size) = (c.mem.rd32(a0 + 4), c.mem.rd32(a0 + 8), c.mem.rd32(a0 + 12));
            k.threads.push((entry, stack, size));
            0x100 + k.threads.len() as i64
        }
        0x22 => {
            eprintln!("StartThread id {a0:#x} arg {a1:#x} (not run: no scheduler) entry {:08x}", k.threads.get((a0 as usize).wrapping_sub(0x101)).map_or(0, |t| t.0));
            0
        }
        // 0x76 sceSifDmaStat is left to hle.rs (-1: finished). 0x78 sceSifSetDChain: nothing to chain.
        0x78 => 0,
        // GetOsdConfigParam(u32 *p): the console's OSD settings word (`osd_config_word`, language from `language()`). With the host
        // clock on the word is built again at every call, so its time zone and the summer time flag (hle.rs 0x6f) are read together
        // at the moment of the save (a session can cross a summer time change); otherwise it is the word fixed at boot.
        0x4b => {
            if a0 != 0 {
                let w = if crate::clock::real() { osd_config_word() } else { k.osd_word };
                c.mem.wr32(a0, w);
            }
            0
        }
        // sceSifSetReg(reg, val) / sceSifGetReg(reg): reg 4 is SMFLG; the IOP's boot-end/cmd-init bits come up at once.
        0x79 => {
            k.sif_reg.insert(a0, a1);
            0
        }
        0x7a => {
            let v = k.sif_reg.get(&a0).copied().unwrap_or(0);
            (if a0 == 4 { v | 0x7_0000 } else { v }) as i64
        }
        // kCopyBytes(dst, src, n) into kernel memory: the LoadExecPS2 wrapper puts the program and argv there (the base its
        // GetSyscallHandler-like call returns, 0 here); only the kernel area below 0x80000 is written.
        0x5a => {
            if a0 < 0x8_0000 && a2 <= 0x8_0000 - a0 {
                for i in 0..a2 {
                    let b = c.mem.rd8(a1.wrapping_add(i));
                    c.mem.wr8(a0 + i, b);
                }
            }
            0
        }
        0x04 | 0x06 | 0x07 => {
            if n.unsigned_abs() == 6 {
                // LoadExecPS2(file, argc, argv): the PAL game restarts its own program to leave a level (argv "BOPT=…", …)
                let rd_str = |c: &mut Cpu, a: u32| -> String {
                    let mut s = Vec::new();
                    for i in 0..256 {
                        match c.mem.rd8(a.wrapping_add(i)) {
                            0 => break,
                            b => s.push(b),
                        }
                    }
                    String::from_utf8_lossy(&s).into_owned()
                };
                let file = rd_str(c, a0);
                let args: Vec<String> = (0..a1.min(16)).map(|i| { let p = c.mem.rd32(a2 + 4 * i); rd_str(c, p) }).collect();
                eprintln!("LoadExecPS2 {file:?} {args:?}");
                if let Ok(mut g) = crate::LOAD_EXEC.lock() {
                    *g = Some((file, args));
                }
            }
            c.stop = Some(format!("game called Exit/LoadExecPS2/ExecPS2 ({n:#x}) at {pc:08x} a0 {a0:08x} a1 {a1:08x} a2 {a2:08x}"));
            0
        }
        0x23 | 0x24 => {
            c.stop = Some(format!("ExitThread at {pc:08x}"));
            0
        }
        _ => {
            *k.unhandled.entry(n).or_insert(0) += 1;
            return false;
        }
    };
    c.s(2, v as u64);
    true
}

/// Built-in rules (boot ELF addresses, PAL v1.00); see coldboot.md "Run 2" for the why of each.
pub const HOOKS: &str = include_str!("cold_hooks.txt");
/// Gladiator PAL: the same libkernel / SIF rules at its addresses (= Deadlocked NTSC-U boot code, symbols_core.text.txt).
pub const HOOKS_GL: &str = include_str!("cold_hooks_gl.txt");

/// A cold-boot machine: the ELF from the ISO in zeroed RAM, Status as at an ELF entry, pad idle.
pub fn boot(iso_path: &str, stubs_path: &str, extra_hooks: Option<&str>) -> Result<(Cpu, Kernel), String> {
    let mut iso = std::fs::File::open(iso_path).map_err(|e| format!("iso {iso_path}: {e}"))?;
    // The disc (PAL SCES_509.16 or USA SCUS_971.99) and the video mode the game will pick from SYSTEM.CNF.
    crate::ver::from_iso(iso_path);
    let boot = crate::ver::disc().boot_file();
    let (lba, size) = iso_find(&mut iso, &format!("{boot};1")).ok_or_else(|| format!("no known boot ELF (SCES_509.16, SCUS_971.99, SCES_532.85) in the ISO {iso_path}"))?;
    let mut elf = vec![0u8; size as usize];
    iso.seek(SeekFrom::Start(lba as u64 * 2048)).map_err(|e| e.to_string())?;
    iso.read_exact(&mut elf).map_err(|e| e.to_string())?;
    let u32at = |o: usize| u32::from_le_bytes(elf[o..o + 4].try_into().unwrap());
    let entry = u32at(24);
    let (ph, phn) = (u32at(28) as usize, u16::from_le_bytes(elf[44..46].try_into().unwrap()) as usize);
    let mut m = Mem::new();
    for i in 0..phn {
        let o = ph + 32 * i;
        let (ty, off, va, fsz) = (u32at(o), u32at(o + 4) as usize, u32at(o + 8) as usize, u32at(o + 16) as usize);
        if ty == 1 {
            m.ram[va..va + fsz].copy_from_slice(&elf[off..off + fsz]);
        }
    }
    let mut c = Cpu::new(m);
    // Debug (env COLD_VU0D=file): preload VU0 data memory (e.g. a savestate's vu0Memory.bin) to test whether the game relies on it.
    if let Some(b) = std::env::var("COLD_VU0D").ok().and_then(|p| std::fs::read(p).ok()) {
        let n = b.len().min(c.mem.vu0d.len());
        c.mem.vu0d[..n].copy_from_slice(&b[..n]);
    }
    c.pc = entry;
    c.npc = entry + 4;
    // Status at an ELF's entry: CU0..3 usable, IM bits for INT0/INT1 set, EDI set; EIE clear until the game's `ei`.
    // VU0 power-on state (a savestate restores it from regs.bin): vf0 = (0,0,0,1.0) is a hardware constant the VU0 macro code
    // uses (vmulw/vdiv/vclip against vf0.w); R register in the 1.x range.
    c.vf[0] = [0, 0, 0, 0x3f80_0000];
    c.vi[20] = 0x3f80_0000;
    c.cp0[12] = 0x7002_0c01;
    c.cp0[15] = 0x0000_2e20; // PRId (R5900)
    // Debug (env COLD_PWR=hex bitmask): the other power-on values every savestate has (Run 6 audit): 1 VU0 I (vi21), 2 fcr31, 4 COP0 Compare, 8 COP0 Config.
    let pwr = std::env::var("COLD_PWR").ok().and_then(|v| u32::from_str_radix(&v, 16).ok()).unwrap_or(PWR_DEFAULT);
    if pwr & 1 != 0 {
        c.vi[21] = 0x362e_9c14;
    }
    if pwr & 2 != 0 {
        c.fcr31 = 0x0100_0001;
    }
    if pwr & 4 != 0 {
        c.cp0[11] = 1;
    }
    if pwr & 8 != 0 {
        c.cp0[16] = 0x73443;
    }
    c.iso = std::fs::File::open(iso_path).ok();
    crate::load_stubs(&mut c, stubs_path);
    c.add_stub(crate::PAD_READ, 18, "pad_read");
    let mut pad = [0u8; 18];
    pad[0] = 0xff;
    pad[1] = 0xff;
    pad[2..6].copy_from_slice(&[0x80; 4]);
    c.pad = Some(pad);
    if let Ok(w) = std::env::var("COLD_WATCH") {
        let (lo, hi) = w.split_once('-').expect("COLD_WATCH=lo-hi (hex scratchpad offsets)");
        c.mem.watch = Some((usize::from_str_radix(lo, 16).unwrap(), usize::from_str_radix(hi, 16).unwrap()));
    }
    let mut k = Kernel::default();
    let mut hk = vec![false; 1 << 23];
    read_hooks(if crate::ver::disc() == crate::ver::Disc::Gladiator { HOOKS_GL } else { HOOKS }, &mut k, &mut hk);
    if let Some(p) = extra_hooks {
        if let Ok(t) = std::fs::read_to_string(p) {
            read_hooks(&t, &mut k, &mut hk);
        }
    }
    k.hooked = hk;
    k.next_vb = crate::ver::period();
    k.osd_word = osd_config_word();
    Ok((c, k))
}

/// Kernel space and hook rules at one pc (called from `Cpu::stub`, i.e. only for pcs `install` marked in `stub_bits`,
/// from the interpreter and from the dispatcher in front of compiled code). True: the pc was handled (no instruction runs).
pub fn stub(c: &mut Cpu, pc: u32) -> bool {
    let Some(mut k) = c.cold.take() else { return false };
    if crate::pc_menu_host::is_hook(pc) {
        // GAME SETTINGS (pc_menu_host): the game's own calls need the kernel in place
        c.cold = Some(k);
        if crate::pc_menu_host::on_hook(c, pc) {
            return true;
        }
        let Some(back) = c.cold.take() else { return false };
        k = back;
    }
    if crate::skin_menu::is_hook(pc) {
        // Extra - Skins (skin_menu): our items, texts and armour loads
        c.cold = Some(k);
        if crate::skin_menu::on_hook(c, pc) {
            return true;
        }
        let Some(back) = c.cold.take() else { return false };
        k = back;
    }
    if let Some(hp) = horplus_begin(c, &mut k, pc) {
        // Run the camera function with the widened horizontal FOV. DL_WIDEVIEW=0: give the game its own value back after it.
        k.horplus_busy = true;
        c.cold = Some(k);
        let ra = c.g(31) as u32;
        crate::hs::call(c, pc, ra);
        if let Some(k) = c.cold.as_mut() {
            k.horplus_busy = false;
        }
        horplus_end(c, hp);
        return true;
    }
    if k.rules_tiesplit.contains(&pc) && !k.tie_busy && tie_split_on() && guard_ok(c, &k, pc) {
        k.tie_busy = true;
        c.cold = Some(k);
        tie_draw(c, pc);
        if let Some(k) = c.cold.as_mut() {
            k.tie_busy = false;
        }
        return true;
    }
    if k.rules_hudrect.contains(&pc) && !k.hudrect_busy && hudrect_on() && guard_ok(c, &k, pc) && c.mem.fetch(pc + 0x98) == 0x3c01_43e0 {
        k.hudrect_busy = true;
        c.cold = Some(k);
        hud_rect(c, pc);
        if let Some(k) = c.cold.as_mut() {
            k.hudrect_busy = false;
        }
        return true;
    }
    if k.rules_hudclip.contains(&pc)
        && !k.hudrect_busy
        && hudrect_on()
        && guard_ok(c, &k, pc)
        && c.mem.fetch(pc + 0x7c) >> 16 == 0xc428
        && c.mem.fetch(pc + 0x98) >> 16 == 0xc424
    {
        k.hudrect_busy = true;
        c.cold = Some(k);
        hud_clip(c, pc);
        if let Some(k) = c.cold.as_mut() {
            k.hudrect_busy = false;
        }
        return true;
    }
    if k.rules_movie.contains(&pc) && guard_ok(c, &k, pc) {
        // These run the game's own 2D drawers: the kernel must be in place for their syscalls and interrupts.
        c.cold = Some(k);
        let title = title_text(c);
        if let Ok(mut g) = crate::TITLE_TEXT.lock() {
            *g = title;
        }
        let subs = movie_subs(c, pc);
        if let Ok(mut g) = crate::MOVIE_SUBS.lock() {
            *g = subs;
        }
        c.pc = pc;
        c.npc = pc.wrapping_add(4);
        let Some(back) = c.cold.take() else { return false };
        k = back;
    }
    let r = stub_k(c, &mut k, pc);
    c.cold = Some(k);
    r
}

fn tie_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DL_TIE_SPLIT").is_none_or(|v| v != "0"))
}

fn hudrect_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DL_HUDRECT").is_none_or(|v| v != "0"))
}

/// `hudrect` (see `rules_hudrect`): runs the box function, then moves y0 / y1 of a view below the top by the game's offset
/// (fraction * 448) minus fraction * the HUD height. The offset alone comes from a first run with the HUD height (the float
/// the function loads with its own `lui` / `lwc1` at +0xe0 / +0xe4) set to 0. Top views and the single player: offset 0,
/// the game's result untouched.
fn hud_rect(c: &mut Cpu, pc: u32) {
    let ra = c.g(31) as u32;
    let args: [u64; 4] = [4, 5, 6, 7].map(|r| c.g(r));
    let hat = (c.mem.fetch(pc + 0xe0) << 16).wrapping_add(c.mem.fetch(pc + 0xe4) as u16 as i16 as i32 as u32);
    let h = f32::from_bits(c.mem.rd32(hat));
    let mut off = 0;
    if h > 0.0 && h != 448.0 {
        // no interrupt handler while the HUD height reads 0
        let eie = c.cp0[12] & 0x1_0000;
        c.cp0[12] &= !0x1_0000;
        c.mem.wr32(hat, 0);
        let back = crate::hs::call(c, pc, ra);
        c.mem.wr32(hat, h.to_bits());
        c.cp0[12] |= eie;
        if !back {
            return;
        }
        off = c.mem.rd32(args[2] as u32) as i32;
        for (r, v) in [4, 5, 6, 7].into_iter().zip(args) {
            c.s(r, v);
        }
        c.s(31, ra as u64);
    }
    if !crate::hs::call(c, pc, ra) {
        return;
    }
    let d = hudrect_shift(off, h);
    if d != 0 {
        for p in [args[2] as u32, args[3] as u32] {
            let v = c.mem.rd32(p) as i32;
            c.mem.wr32(p, v.wrapping_sub(d) as u32);
        }
    }
}

/// `hudclip` (see `rules_hudclip`): runs the scissor function with the view-offset height it loads (`lui` / `lwc1` at
/// +0x94 / +0x98) set to the HUD height it loads (+0x78 / +0x7c) for the call, then puts the game's value back.
fn hud_clip(c: &mut Cpu, pc: u32) {
    let ra = c.g(31) as u32;
    let at = |c: &mut Cpu, o: u32| (c.mem.fetch(pc + o) << 16).wrapping_add(c.mem.fetch(pc + o + 4) as u16 as i16 as i32 as u32);
    let (hat, vat) = (at(c, 0x78), at(c, 0x94));
    let (h, v) = (c.mem.rd32(hat), c.mem.rd32(vat));
    if f32::from_bits(h) <= 0.0 || h == v {
        crate::hs::call(c, pc, ra);
        return;
    }
    let eie = c.cp0[12] & 0x1_0000;
    c.cp0[12] &= !0x1_0000;
    c.mem.wr32(vat, h);
    crate::hs::call(c, pc, ra);
    c.mem.wr32(vat, v);
    c.cp0[12] |= eie;
}

/// Lines to move a box up: the game's view offset `off` (fraction * 448) minus fraction * the HUD height `h`.
fn hudrect_shift(off: i32, h: f32) -> i32 {
    if off <= 0 || h <= 0.0 {
        return 0;
    }
    off - (off as f32 * h / 448.0).round() as i32
}

/// The guard of the rules at `pc` holds (or there is none): this level's code is loaded there.
fn guard_ok(c: &Cpu, k: &Kernel, pc: u32) -> bool {
    let Some(&(a, l, x)) = k.guards.get(&pc) else { return true };
    let code = c.mem.ram.get(a as usize..(a + l) as usize).unwrap_or(&[]);
    code.iter().fold(0x811c_9dc5u32, |h, &b| (h ^ b as u32).wrapping_mul(0x0100_0193)) == x
}

/// The tie draw (PAL level 10: 0x5ec540, the same code in every level). Its list builder stops at 1023 objects per view and
/// the light cache has as many slots, so a wide view of a big scene lost whole object kinds (walls). Count the objects the
/// builder will take (its own tests, 0x5ecfa8..0x5ed0a8) and, above the limit, hide the smallest on screen for this call
/// with the instance's own skip bit (+0x1e bit 2). Every address comes from the code of the list builder.
fn tie_draw(c: &mut Cpu, pc: u32) {
    const KEEP: usize = 1020;
    let ra = c.g(31) as u32;
    let gp = c.g(28) as u32;
    let tie = (c.mem.fetch(pc + 0x38) & 0x3ff_ffff) << 2;
    let imm = |c: &mut Cpu, o: u32| c.mem.fetch(tie + o) as u16 as i16 as i32 as u32;
    let addr = |c: &mut Cpu, o: u32| (c.mem.fetch(tie + o) << 16).wrapping_add(c.mem.fetch(tie + o + 4) as u16 as i16 as i32 as u32);
    let (classes, bits, cam, view) = (addr(c, 0x34), addr(c, 0xb4), addr(c, 0x134), addr(c, 0x198));
    let at = [0x30, 0x40, 0x98].map(|o| gp.wrapping_add(imm(c, o)));
    let (n, inst, far) = (c.mem.rd32(at[0]).min(256), c.mem.rd32(at[1]), c.mem.rd32(at[2]) >> 4);
    let f = |c: &mut Cpu, a: u32| f32::from_bits(c.mem.rd32(a));
    let v3 = |c: &mut Cpu, a: u32| [f(c, a), f(c, a + 4), f(c, a + 8)];
    let (eye, m) = (v3(c, cam + 0x140), [v3(c, cam), v3(c, cam + 0x10), v3(c, cam + 0x20)]);
    let near = f(c, view + 0xa0) / 1024.0;
    let (tan, sec) = ([f(c, view + 0xb0), f(c, view + 0xb4)], [f(c, view + 0x1f0), f(c, view + 0x1f4)]);

    let mut seen: Vec<(f32, u32)> = Vec::new();
    for i in 0..n {
        let class = c.mem.rd32(classes + 4 * i);
        if c.mem.rd16(class + 0x3c) & 9 != 0 {
            continue;
        }
        let first = inst.wrapping_add(c.mem.rd32(class + 0x20) << 5);
        for j in 0..c.mem.rd16(class + 0x3e) as u32 {
            let t = first.wrapping_add(j << 5);
            let mask = c.mem.rd8(t + 0x10);
            let cell = c.mem.rd8(t + 0x11) as u32;
            if c.mem.rd8(t + 0x1e) & 4 != 0 || c.mem.rd8(bits + cell) & mask == 0 {
                continue;
            }
            let (pos, r) = (v3(c, t), f(c, t + 0xc));
            let d = [pos[0] - eye[0], pos[1] - eye[1], pos[2] - eye[2]];
            let e: [f32; 3] = std::array::from_fn(|k| m[0][k] * d[0] + m[1][k] * d[1] + m[2][k] * d[2]);
            let max = ((c.mem.rd8(t + 0x1c) as u32).min(far) << 4) as f32;
            let side = |k: usize| tan[k] * e[2] + sec[k] * r - e[k].abs() < 0.0;
            if max < e[2] || near >= e[2] + r || side(0) || side(1) {
                continue;
            }
            seen.push((r / e[2].max(r), t));
        }
    }
    let hide = seen.len().saturating_sub(KEEP);
    if hide > 0 {
        seen.select_nth_unstable_by(hide - 1, |a, b| a.0.total_cmp(&b.0));
        for &(_, t) in &seen[..hide] {
            let v = c.mem.rd8(t + 0x1e);
            c.mem.wr8(t + 0x1e, v | 4);
        }
    }
    crate::hs::call(c, pc, ra);
    for &(_, t) in &seen[..hide] {
        let v = c.mem.rd8(t + 0x1e);
        c.mem.wr8(t + 0x1e, v & !4);
    }
    // DL_TIE_LOG=1: this count next to the game's own (they agree unless the view is over the limit)
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LOG.get_or_init(|| std::env::var_os("DL_TIE_LOG").is_some()) {
        let used = gp.wrapping_add(imm(c, 0xe24));
        eprintln!("ties: seen {} hidden {hide} drawn {}", seen.len(), c.mem.rd32(used) / 4);
    }
}

// PAL level, first extent store, fill entry, occupancy bitmap.
const GRID: &[(u8, u32, u32, u32)] = &[
    (1, 0x590bec, 0x55fe88, 0x297130),
    (2, 0x542cec, 0x511fb8, 0x293cb0),
    (4, 0x542f2c, 0x512220, 0x293c30),
    (5, 0x56762c, 0x536860, 0x294070),
    (6, 0x53a8ac, 0x509b90, 0x293af0),
    (7, 0x52be94, 0x4fb308, 0x293a70),
    (8, 0x543f2c, 0x513218, 0x293af0),
    (10, 0x54ecac, 0x51df90, 0x293df0),
    (11, 0x53b98c, 0x50ad78, 0x293b70),
    (13, 0x5553ec, 0x524618, 0x293df0),
    (14, 0x54e0ac, 0x51d450, 0x293cb0),
    (15, 0x55fbcc, 0x52eef8, 0x293c70),
];

// PAL menu screens from the game's own state (docs/agents/summaries/ui_state_levels.md): level, the menu mode stack
// (player 0: current mode +4, depth +0xc; 0x3c per player), its push function, the vendor / bot shop menu (phase +0).
const UI_STATE: &[(u8, u32, u32, u32)] = &[
    (1, 0x32ef00, 0x5e0630, 0x3351c8),
    (2, 0x32ba80, 0x5908a8, 0x331d48),
    (4, 0x32ba00, 0x590450, 0x331cc8),
    (5, 0x32be40, 0x5b65e0, 0x332108),
    (6, 0x32b8c0, 0x588630, 0x331b88),
    (7, 0x32b840, 0x57b608, 0x331b08),
    (8, 0x32b8c0, 0x593010, 0x331b88),
    (10, 0x32bbc0, 0x59d948, 0x331e88),
    (11, 0x32b940, 0x58a6e8, 0x331c08),
    (13, 0x32bbc0, 0x5a3f90, 0x331e88),
    (14, 0x32ba80, 0x59dff8, 0x331d48),
    (15, 0x32ba40, 0x5ae830, 0x331d08),
    // multiplayer 41..74: one code (checked against every PAL ELF: same push, stack and vendor references)
    (41, 0x30da80, 0x5484c8, 0x313d48),
];

/// The game's open menu screen: Some(0) none, Some(mode) its menu mode (pause 1, weapons 4, challenges 2/0xe, ...;
/// 0x100 the vendor / bot shop); None unknown (other disc or level, or the level's push function is not the expected
/// code: the overlay is not loaded yet). The HUD layout (dlshot hw.rs hud_edges) uses it instead of guessing from the
/// prims. DL_UI_STATE=0: always None.
pub fn ui_state(ram: &[u8]) -> Option<u32> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("DL_UI_STATE").is_none_or(|v| v != "0"))
        || crate::ver::disc() != crate::ver::Disc::Gladiator
    {
        return None;
    }
    let rd = |a: u32| ram.get(a as usize..a as usize + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let level = *ram.get(0x21de98)?;
    // co-op 21..35 runs the code of 1..15, multiplayer 41..74 one code (oracle_gl rec code_level)
    let code = match level { 21..=35 => level - 20, 41..=74 => 41, l => l };
    let &(_, stack, push, vendor) = UI_STATE.iter().find(|e| e.0 == code)?;
    // push: lui v0,0x22; lw v0,lo(v0) (the split screen flag: its offset differs per level, e8a4 on L01, e774 on L02,
    // e754 on L15); li a2,0x3c; then lui v1 / addiu v1 = the stack
    let w: Vec<u32> = (0..12).map(|i| rd(push + i * 4)).collect::<Option<_>>()?;
    let hi = w[3..8].iter().find(|&&x| x >> 16 == 0x3c03)?;
    let lo = w[5..11].iter().find(|&&x| x >> 16 == 0x2463)?;
    if w[0] != 0x3c02_0022 || w[1] >> 16 != 0x8c42 || w[2] != 0x2406_003c || (hi << 16).wrapping_add(*lo as u16 as i16 as u32) != stack {
        static BAD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if BAD.fetch_or(1 << (level & 31), std::sync::atomic::Ordering::Relaxed) & (1 << (level & 31)) == 0 {
            eprintln!("ui: L{level:02} push {push:08x} not the expected code {w:08x?}");
        }
        return None;
    }
    let (mode, depth, phase) = (rd(stack + 4)?, rd(stack + 0xc)?, rd(vendor)?);
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let key = u64::from(level) << 56 | u64::from(mode & 0xffff) << 32 | u64::from(depth & 0xffff) << 16 | u64::from(phase & 0xffff);
    if SEEN.swap(key, std::sync::atomic::Ordering::Relaxed) != key {
        eprintln!("ui: L{level:02} mode {mode:#x} depth {depth} vendor phase {phase}");
    }
    // Between two screens the stack shows mode 0 with depth > 0 for a few fields: still the menu that was open
    // (leaving the menu layout there flipped the screens to the game layout and back). Never entered from there.
    static LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let ui = if mode != 0 {
        mode
    } else if phase == 2 {
        0x100
    } else if depth != 0 {
        LAST.load(std::sync::atomic::Ordering::Relaxed)
    } else {
        0
    };
    LAST.store(ui, std::sync::atomic::Ordering::Relaxed);
    Some(ui)
}

// The stores are inside an AOT block. At the fill entry even the JAL delay
// slot has retired, so interpreter and compiled callers share the stack layout.
fn guard_grid(c: &mut Cpu, pc: u32) {
    let ra = c.g(31) as u32;
    let Some(&(level, site, _, dst)) = GRID.iter().find(|&&(_, s, f, _)| f == pc && ra == s + 16) else { return };
    let sp = c.g(29) as u32;
    if crate::ver::disc() != crate::ver::Disc::Gladiator || c.mem.rd8(0x21de98) != level
        || sp < 0x10000 || sp & 15 != 0 || sp as usize > c.mem.ram.len() - 0x350
        || c.g(4) as u32 != dst || c.g(5) as u32 != 0
        || c.mem.fetch(site - 4) != 0x0007_30c0 || c.mem.fetch(site) != 0xafa2_0124
        || c.mem.fetch(site + 4) != 0xafa3_0128 || c.mem.fetch(site + 8) != (0x0c00_0000 | (pc >> 2))
        || c.mem.fetch(site + 12) != 0xafa7_0120 || c.mem.fetch(pc) != 0xac85_0000
        || c.mem.fetch(pc + 4) != 0x20c6_fffc || c.mem.fetch(site + 0x684) != 0x2e42_0008
    { return; }
    // Producer bounds each coordinate to 0..7, storing one bit per cell
    // at bitmap[x*8+y]. The consumer trusts all three signed loop limits.
    let dims = [0x120, 0x124, 0x128].map(|off| c.mem.rd32(sp + off));
    if dims.iter().all(|&d| d <= 8) && c.g(6) as u32 == dims[0] * 8
        && ![0x230, 0x234, 0x238].iter().any(|&off| c.mem.rd32(sp + off) == i32::MIN as u32)
    { return; }
    let length = c.g(6) as u32;
    let origins = [0x230u32, 0x234, 0x238].map(|off| c.mem.rd32(sp + off));
    for off in [0x120, 0x124, 0x128] { c.mem.wr32(sp + off, 0); }
    for reg in [2, 3, 6, 7] { c.s(reg, 0); }
    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SEEN.fetch_or(1 << level, std::sync::atomic::Ordering::Relaxed) & (1 << level) == 0 {
        eprintln!("grid: L{level:02} invalid bounds {dims:?} at {site:08x}, origins={origins:?}, length={length}, using empty grid");
        // the cell coordinates before cvt.w.s (f1 f2 f5 low corner, f3 f4 f6 high, f0 1/cell, f7..f9 grid origin): finds the input
        let fl: Vec<String> = (0..10).map(|i| format!("f{i}={:e}({:08x})", f32::from_bits(c.f[i]), c.f[i])).collect();
        eprintln!("grid: L{level:02} inputs {}", fl.join(" "));
    }
}

fn stub_k(c: &mut Cpu, k: &mut Kernel, pc: u32) -> bool {
    if (0x4f0000..0x560000).contains(&pc) { guard_grid(c, pc); }
    if pc >= 0x8000_0000 {
        if k.hooks_only {
            return false;
        }
        if pc == 0x8000_0200 {
            // The vector's first word is a nop in the zeroed kernel RAM: it counts as one instruction (as the run 5 driver did).
            c.pc = 0x8000_0204;
            c.npc = 0x8000_0208;
            c.icount += 1;
            c.mem.now = c.icount;
        } else if pc == 0x8000_0204 {
            dispatch(c, k);
        } else if pc == TRAMP {
            next_handler(c, k);
        } else {
            return false;
        }
        return true;
    }
    if k.hooked[(pc >> 2) as usize & 0x7f_ffff] {
        let tr_from: u64 = {
            static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            *F.get_or_init(|| std::env::var("COLD_TR_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
        };
        if let Some(ms) = k.memat.get_mut(&pc) {
            for m in ms.iter_mut() {
                if m.3 > 0 && c.icount >= tr_from {
                    m.3 -= 1;
                    let base = (c.g(m.0) as u32).wrapping_add(m.1);
                    let ws: Vec<String> = (0..m.2).map(|i| format!("{:08x}", c.mem.rd32(base.wrapping_add(4 * i)))).collect();
                    eprintln!("memat {pc:08x} @{} [r{}+{:x}={base:08x}] {}", c.icount, m.0, m.1, ws.join(" "));
                }
            }
        }
        if let Some(n) = k.trace.get_mut(&pc) {
            if *n > 0 {
                *n -= 1;
                eprintln!(
                    "trace {pc:08x} a0 {:08x} a1 {:08x} a2 {:08x} a3 {:08x} v0 {:08x} ra {:08x} sp {:08x} @{}",
                    c.g(4) as u32, c.g(5) as u32, c.g(6) as u32, c.g(7) as u32, c.g(2) as u32, c.g(31) as u32, c.g(29) as u32, c.icount
                );
            }
        }
        if let Some(n) = k.tracer.get_mut(&pc) {
            if *n > 0 && c.icount >= tr_from {
                *n -= 1;
                eprintln!("tracer {pc:08x} @{} {}", c.icount, (0..32).map(|i| format!("{i}={:x}", c.g(i) as u32)).collect::<Vec<_>>().join(" "));
                // DL_TRACE_VF=1: also the VU0 float registers (as f32) and, once, VU0 micro / data memory to vu0m.bin / vu0d.bin
                if std::env::var_os("DL_TRACE_VF").is_some() {
                    let vf = (1..32).map(|i| format!("vf{i}=({})", c.vf[i].iter().map(|&b| format!("{}", f32::from_bits(b))).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join(" ");
                    eprintln!("tracervf {pc:08x} @{} {vf}", c.icount);
                    if !std::path::Path::new("vu0m.bin").exists() {
                        let _ = std::fs::write("vu0m.bin", &c.mem.vu0m);
                        let _ = std::fs::write("vu0d.bin", &c.mem.vu0d);
                    }
                }
                if let Some(dir) = std::env::var_os("DL_EE_PROBE_CAPTURE") {
                    let dir = std::path::PathBuf::from(dir);
                    if !dir.join("regs.bin").exists() {
                        capture_probe(c, &dir).expect("capture EE instruction probe");
                    }
                }
            }
        }
        let hit = k.stops.contains(&pc) || k.stopif.get(&pc).is_some_and(|v| v.iter().all(|&(r, x)| c.g(r) as u32 == x));
        if hit {
            c.stop = Some(format!("hook stop at {pc:08x}"));
            if k.fault_info.is_none() {
                k.fault_info = Some(fault_info(c, pc));
            }
            return true;
        }
        if let Some(&(a, l, x)) = k.guards.get(&pc) {
            let (a, l) = (a as usize, l as usize);
            let mut hsh = 0x811c_9dc5u32;
            for &b in c.mem.ram.get(a..a + l).unwrap_or(&[]) {
                hsh = (hsh ^ b as u32).wrapping_mul(0x0100_0193);
            }
            if hsh != x {
                return false; // other code at this address (a level overlay): the rules do not apply
            }
        }
        horplus_resync(c, k, pc);
        if k.rules_titledemo.contains(&pc) && c.g(4) == 0 && c.mem.rd32(0x23a900) == 3 && c.mem.rd8(0x171e6b) != 0 && std::env::var_os("DL_TITLE_DEMO").is_none_or(|v| v != "0") {
            c.s(4, 1);
            c.mem.wr32(0x21db58, 0);
            c.mem.wr32(0x221f10, 1);
        }
        if let Some(&(lui, addiu)) = k.rules_scenetick.get(&pc) {
            let (hi, lo) = (c.mem.fetch(pc + lui), c.mem.fetch(pc + addiu));
            if hi >> 26 == 0x0f && lo >> 26 == 0x09 {
                let base = (hi << 16).wrapping_add(lo as u16 as i16 as i32 as u32);
                // running scene only: not finished (+0x90), length loaded (+0x80)
                if c.mem.rd8(base + 0x90) == 0 && c.mem.rd16(base + 0x80) != 0 {
                    let hold = scene_tick_hold(&mut k.scene_acc, crate::ver::field_hz());
                    if hold {
                        let n = c.mem.rd32(base + 0x74) as i32;
                        if n >= 2 {
                            c.mem.wr32(base + 0x74, (n - 1) as u32);
                        }
                    }
                    // Animation pages (+0x78 = frame in page): the PAL data holds 0x50 frames per page, but with the NTSC
                    // video mode (0x171db8 == 0) the game turns the page at 0x60 and frames 0x50..0x5f index garbage
                    // (broken camera, no 3D). Hold +0x78 like +0x74 and turn the page after frame 0x4f.
                    // Gladiator PAL is Disc::Gladiator (tag "gl"); Disc::Pal is R&C1 and never has this code.
                    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let old = *OLD.get_or_init(|| std::env::var_os("DL_SCENE_PAGE_OLD").is_some_and(|v| v == "1"));
                    if !old
                        && crate::ver::disc() == crate::ver::Disc::Gladiator
                        && c.mem.rd32(0x171db8) == 0
                        && c.mem.fetch(pc + 0x2c0) == 0x2403_0060
                        && c.mem.fetch(pc + 0x2c4) == 0x2404_0050
                    {
                        let p0 = c.mem.rd32(base + 0x78) as i32;
                        let mut p = p0;
                        if hold && p >= 1 {
                            p -= 1;
                        }
                        if (0x4f..0x60).contains(&p) {
                            p = 0x60;
                            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                eprintln!("scenepage: {pc:08x} base {base:08x} +78 {p0:#x}->0x60 +7c {:#x} vmode {}", c.mem.rd32(base + 0x7c), c.mem.rd32(0x171db8));
                            }
                        }
                        if p != p0 {
                            c.mem.wr32(base + 0x78, p as u32);
                        }
                    }
                }
            }
        }
        if let Some(&ad) = k.rules_hudmesh.get(&pc) {
            // the view struct: width at ad - 4, height at ad
            let (w, h) = (c.mem.rd32(ad.wrapping_sub(4)) as i32, c.mem.rd32(ad) as i32);
            if let Some((s, x, y)) = hudmesh_adjust(w, h, c.g(5) as i32 as i64, c.g(6) as i32 as i64) {
                c.f[13] = (f32::from_bits(c.f[13]) * s).to_bits();
                c.s(5, x as u64);
                c.s(6, y as u64);
            }
        }
        if let Some(ws) = k.rules_w32r.get(&pc) {
            for &(r, off, v) in ws.clone().iter() {
                let base = c.g(r) as u32;
                c.mem.wr32(base.wrapping_add(off), v);
            }
        }
        if k.rules_movie.contains(&pc) {
            // the title text and the subtitles were collected in `stub`
            if let (Some(hook), Some(iso)) = (crate::MOVIE_HOOK.get(), c.iso.as_ref().and_then(|f| f.try_clone().ok())) {
                let track = match c.mem.rd8(0x171e75) {
                    id @ (2..=5) => id,
                    // The English and Russian modes use the English audio stream.
                    _ => 0,
                };
                // 1 = skipped with Start: the front end then drops the title screen and the attract demo.
                let skipped = hook(iso, c.g(4) as u32, c.g(5) as u32, track);
                if let Ok(mut g) = crate::TITLE_TEXT.lock() {
                    *g = None;
                }
                if let Ok(mut g) = crate::MOVIE_SUBS.lock() {
                    *g = None;
                }
                ret(c, skipped as u64);
                return true;
            }
            // No movie sink (headless): answer "skipped" as before, so recorded pads keep their menu timing.
            ret(c, 1);
            return true;
        }
        if let Some(&v) = k.rules_ret.get(&pc) {
            ret(c, v);
            return true;
        }
        if let Some(ws) = k.rules_w32.get(&pc) {
            for &(ad, v) in ws.clone().iter() {
                c.mem.wr32(ad, v);
            }
        }
        if let Some(&t) = k.rules_jmp.get(&pc) {
            c.pc = t;
            c.npc = t + 4;
            return true;
        }
    }
    false
}

/// The field timer expired (`Cpu::step` / `poll_slow`): the same vblank, raised while the game computes.
pub fn tick(c: &mut Cpu) {
    c.mem.rearm_tick(c.icount);
    c.vsync_armed = true;
    if !c.vblank_hook() {
        c.vblank();
    }
}

/// `syscall` instruction at `pc` (hle.rs `Cpu::syscall`, post-fetch: the PC is already past it). True: handled here.
pub fn syscall_hook(c: &mut Cpu, pc: u32) -> bool {
    if c.pc != pc.wrapping_add(4) {
        return false; // in a delay slot: left to hle.rs, as before
    }
    let Some(mut k) = c.cold.take() else { return false };
    let r = !k.hooks_only && syscall(c, &mut k, pc);
    c.cold = Some(k);
    // Debug (env COLD_SYSFREE=1, interpreter only): a syscall handled here costs no instruction, as in the run 5 driver (equivalence test).
    static FREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if r && *FREE.get_or_init(|| std::env::var("COLD_SYSFREE").is_ok()) {
        c.icount -= 1;
        c.mem.now = c.icount;
    }
    r
}

/// Writes the EE and VU state for a bounded instruction probe.
fn capture_probe(c: &Cpu, dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut regs = Vec::new();
    for r in c.r.into_iter().chain([c.hi, c.lo]) {
        regs.extend(r.to_le_bytes());
    }
    let words = c.cp0.into_iter()
        .chain([c.sa, c.pc, (c.npc != c.pc.wrapping_add(4)) as u32])
        .chain(c.f)
        .chain([c.fcr31, c.facc])
        .chain(c.vf.into_iter().flatten())
        .chain(c.vacc)
        .chain(c.vi);
    for word in words {
        regs.extend(word.to_le_bytes());
    }
    for (name, bytes) in [
        ("eeMemory.bin", &c.mem.ram),
        ("Scratchpad.bin", &c.mem.spr),
        ("vu0Memory.bin", &c.mem.vu0d),
        ("vu0MicroMem.bin", &c.mem.vu0m),
        ("vu1Memory.bin", &c.mem.vu1d),
        ("vu1MicroMem.bin", &c.mem.vu1m),
        ("eeHwRegs.bin", &c.mem.hw),
    ] {
        std::fs::write(dir.join(name), bytes)?;
    }
    std::fs::write(dir.join("regs.bin"), regs)
}

/// Marks the pcs `stub` must see in `stub_bits` and (full cold boot) starts the field timer. Call after the kernel is in `c.cold`.
pub fn install(c: &mut Cpu, full: bool) {
    let mut idx: Vec<usize> = Vec::new();
    {
        let k = c.cold.as_ref().expect("install: no kernel");
        idx.extend(k.hooked.iter().enumerate().filter(|(_, &b)| b).map(|(i, _)| i));
    }
    if full {
        // POLL_HEAD: the interpreter's idle skip of sceGsSyncV's poll (`Cpu::poll_ff`, level loads after the 60 Hz switch).
        idx.extend([0x8000_0200u32, 0x8000_0204, TRAMP, crate::POLL_HEAD].iter().map(|&p| ((p & 0x01ff_ffff) >> 2) as usize));
        if crate::ver::disc() == crate::ver::Disc::Gladiator {
            idx.extend(GRID.iter().map(|&(_, _, fill, _)| (fill >> 2) as usize));
        }
        c.mem.rearm_tick(0);
    }
    if crate::pc_menu_host::enabled() {
        idx.extend(crate::pc_menu_host::hook_pcs().iter().map(|&p| ((p & 0x01ff_ffff) >> 2) as usize));
    }
    if crate::skin_menu::enabled() {
        idx.extend(crate::skin_menu::hook_pcs().iter().map(|&p| ((p & 0x01ff_ffff) >> 2) as usize));
    }
    for i in idx {
        c.stub_bits[i >> 6] |= 1 << (i & 63);
    }
}

/// Where a bus fault happened: the instruction `pc` just executed (or the DMA engine if the pc did not touch memory),
/// the registers and the DMA channel registers.
fn fault_info(c: &mut Cpu, pc: u32) -> String {
    let mut s = format!("fault-time pc {pc:08x} op {:08x} icount {}
", c.mem.fetch(pc), c.icount);
    s += &format!("gpr: {}
", (0..32).map(|i| format!("{i}={:x}", c.g(i) as u64)).collect::<Vec<_>>().join(" "));
    s += &format!("fpr: {}
", (0..32).map(|i| format!("{i}={:x}", c.f[i])).collect::<Vec<_>>().join(" "));
    s += &format!("vu0_stats {:?} vu0m_gen {}
", c.vu0_stats, c.mem.vu0m_gen);
    for l in c.mem.watch_log.iter() {
        s += &format!("  watch: {l}
");
    }
    s += &format!("last pcs: {}
", (0..32).map(|i| format!("{:x}", c.ring[(c.ri + 32 + i) & 63])).collect::<Vec<_>>().join(" "));
    for (n, b) in [("VIF0", 0x1000_8000u32), ("VIF1", 0x1000_9000), ("GIF", 0x1000_a000), ("SPR_FROM", 0x1000_d000), ("SPR_TO", 0x1000_d400)] {
        s += &format!(
            "{n}: chcr {:08x} madr {:08x} qwc {:08x} tadr {:08x} asr0 {:08x} asr1 {:08x} sadr {:08x}
",
            c.mem.hw32(b), c.mem.hw32(b + 0x10), c.mem.hw32(b + 0x20), c.mem.hw32(b + 0x30), c.mem.hw32(b + 0x40), c.mem.hw32(b + 0x50), c.mem.hw32(b + 0x80)
        );
    }
    s
}

impl Kernel {
    /// Hook rules only, for a savestate machine (the BIOS in RAM stays in charge): `text` is a rule file's content.
    pub fn hooks_only(text: &str) -> Kernel {
        let mut k = Kernel { hooks_only: true, ..Default::default() };
        let mut hk = vec![false; 1 << 23];
        read_hooks(text, &mut k, &mut hk);
        k.hooked = hk;
        k
    }

    /// Text of the counters a run collects (syscalls seen, interrupts delivered, handler lists).
    pub fn report(&self) -> String {
        let mut s: Vec<_> = self.sys_seen.iter().collect();
        s.sort();
        let mut u: Vec<_> = self.unhandled.iter().collect();
        u.sort();
        let mut q: Vec<_> = self.irq_cnt.iter().collect();
        q.sort();
        format!(
            "{}syscalls seen: {}\nleft to hle.rs (return 0): {}\nirqs (dmac?, cause): {:?}\nintc handlers: {:?}\ndmac handlers: {:?}",
            self.fault_info.clone().unwrap_or_default(),
            s.iter().map(|(n, v)| format!("{:#x}:{v}", n.unsigned_abs())).collect::<Vec<_>>().join(" "),
            u.iter().map(|(n, v)| format!("{:#x}:{v}", n.unsigned_abs())).collect::<Vec<_>>().join(" "),
            q,
            self.intc.iter().map(|h| (h.cause, format!("{:x}", h.func))).collect::<Vec<_>>(),
            self.dmac.iter().map(|h| (h.cause, format!("{:x}", h.func))).collect::<Vec<_>>()
        )
    }
}

/// The window's aspect for the wide view: DL_WINDOW_ASPECT (as for the HUD edges), else the window's (`WINDOW_ASPECT`), else 16:9.
fn view_aspect() -> f32 {
    static FORCED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| {
        let v = std::env::var("DL_WINDOW_ASPECT").ok()?;
        match v.split_once(':') {
            Some((a, b)) => Some(a.trim().parse::<f32>().ok()? / b.trim().parse::<f32>().ok()?),
            None => v.trim().parse().ok(),
        }
        .filter(|a: &f32| *a > 0.0)
    });
    let a = forced.unwrap_or_else(|| f32::from_bits(crate::WINDOW_ASPECT.load(std::sync::atomic::Ordering::Relaxed)));
    if a > 0.0 { a } else { 16.0 / 9.0 }
}

/// A camera function call widened by `horplus_begin`: +0xb0's address, the game's value, the factor W, wide view on.
pub struct Horplus {
    a: u32,
    game: u32,
    w: f32,
    keep: bool,
}

/// `horplus` at `pc` (guard passed, widescreen on, not nested): widens +0xb0 by W = window aspect / (4/3) (DL_WIDEVIEW=0:
/// by 4/3, the old Hor+ for 16:9 only). W ~ 1 (a 4:3 window) still runs: +0xb0 stays the game's, and `horplus_end` undoes the
/// game's widescreen Vert- on the y outputs, so the game's 16:9 mode in a 4:3 window shows the 4:3 view, not a stretched one.
fn horplus_begin(c: &mut Cpu, k: &mut Kernel, pc: u32) -> Option<Horplus> {
    let &(lui, addiu) = k.rules_horplus.get(&pc)?;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if k.horplus_busy || !*ON.get_or_init(|| std::env::var_os("DL_HORPLUS").is_none_or(|v| v != "0")) || c.mem.rd8(0x171e6b) == 0 {
        return None;
    }
    if let Some(&(ga, gl, gx)) = k.guards.get(&pc) {
        let mut hsh = 0x811c_9dc5u32;
        for &b in c.mem.ram.get(ga as usize..(ga + gl) as usize).unwrap_or(&[]) {
            hsh = (hsh ^ b as u32).wrapping_mul(0x0100_0193);
        }
        if hsh != gx {
            return None;
        }
    }
    let (hi, lo) = (c.mem.fetch(pc + lui), c.mem.fetch(pc + addiu));
    if hi >> 26 != 0x0f || lo >> 26 != 0x09 {
        return None;
    }
    static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *WIDE.get_or_init(|| std::env::var_os("DL_WIDEVIEW").is_none_or(|v| v != "0"));
    let w = if keep { view_aspect() * 0.75 } else { 4.0 / 3.0 };
    let a = (hi << 16).wrapping_add(lo as u16 as i16 as i32 as u32) + 0xb0;
    let cur = c.mem.rd32(a);
    // A wide value still in place (ours, or one the game saved and put back, as the zoom save/restore around the model
    // previews does) stands for its game value; anything else the game wrote is a new game value.
    let game = if keep { k.horplus_pairs.iter().find(|p| p.1 == cur && p.1 != 0).map_or(cur, |p| p.0) } else { cur };
    let wide = (f32::from_bits(game) * w).to_bits();
    if keep && !k.horplus_pairs.iter().any(|p| p.1 == wide) {
        k.horplus_pairs[k.horplus_next] = (game, wide);
        k.horplus_next = (k.horplus_next + 1) % k.horplus_pairs.len();
    }
    c.mem.wr32(a, wide);
    k.horplus_calls = k.horplus_calls.wrapping_add(1);
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if k.horplus_calls % 600 == 1 && *LOG.get_or_init(|| std::env::var_os("DL_WIDEVIEW_LOG").is_some_and(|v| v != "0")) {
        eprintln!(
            "wideview: call {} pc {pc:#x} +0xb0 cur {:.5} game {:.5} wide {:.5} W {w:.4}",
            k.horplus_calls,
            f32::from_bits(cur),
            f32::from_bits(game),
            f32::from_bits(wide)
        );
    }
    Some(Horplus { a, game, w, keep })
}

/// After the camera function (main func_004481E8, the same code in every level). It derives the vertical tangent from +0xb0
/// (x 0.775, / 4/3 in the game's widescreen mode), so with +0xb0 = W * game it is right only for W = 4/3. For the vertical
/// field of a 4:3 picture at any W, scale everything it derived from the vertical tangent by r = 4 / (3W): the tangent
/// (+0xb4) and secant (+0xbc, +0x1f4), the LOD term mixing both (+0x1f8), the y scale of the projection (+0xd4) and of its
/// copies (+0x114, +0x154; +0x1b4 holds its inverse), and the copies of these at +0x2c4/+0x2cc/+0x2e4/+0x2e8.
/// DL_WIDEVIEW=0: +0xb0 gets the game's value back. Otherwise it stays wide for what reads it later (culls).
fn horplus_end(c: &mut Cpu, h: Horplus) {
    if !h.keep {
        c.mem.wr32(h.a, h.game);
        return;
    }
    let r = 4.0 / (3.0 * h.w);
    if (r - 1.0).abs() < 1e-6 {
        return;
    }
    let v = h.a - 0xb0;
    let f = |c: &mut Cpu, o: u32| f32::from_bits(c.mem.rd32(v + o));
    let sec = |t: f32| (1.0 + t * t).sqrt();
    let (tx, ty0, sx, sy0, a8, ac, lod) = (f(c, 0xb0), f(c, 0xb4), f(c, 0xb8), f(c, 0xbc), f(c, 0xa8), f(c, 0xac), f(c, 0x1f8));
    let (ty, sy) = (ty0 * r, sec(ty0 * r));
    let x = sec(tx * a8) / sx;
    let (y0, y) = (sec(ty0 * ac) / sy0, sec(ty * ac) / sy);
    let lod = if x + y0 != 0.0 { lod * (x + y) / (x + y0) } else { lod };
    static CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !CHECKED.swap(true, std::sync::atomic::Ordering::Relaxed) && ((sec(ty0) - sy0).abs() > 1e-3 * sy0 || (sec(tx) - sx).abs() > 1e-3 * sx) {
        eprintln!("wideview: secant check failed: tan {tx} {ty0} sec {sx} {sy0}");
    }
    for (o, val) in [(0xb4, ty), (0x2c4, ty), (0xbc, sy), (0x1f4, sy), (0x2cc, sy), (0x2e4, sy), (0x1f8, lod), (0x2e8, lod)] {
        c.mem.wr32(v + o, val.to_bits());
    }
    for o in [0xd4, 0x114, 0x154] {
        let p = f(c, o) / r;
        c.mem.wr32(v + o, p.to_bits());
    }
    let p = f(c, 0x1b4) * r;
    c.mem.wr32(v + 0x1b4, p.to_bits());
}

/// `UpdateOcclusion` (at the camera function - 0x270 in every level), the last step before a view is drawn. Scene and flyover
/// cameras write their own FOV back to +0xb0 after the camera function: the same number for the game, but a narrow tangent
/// next to our wide secants, so the culls dropped the ground and walls at both sides. Puts the wide value back.
/// DL_VIEW_RESYNC=0 turns it off.
fn horplus_resync(c: &mut Cpu, k: &Kernel, pc: u32) {
    let cam = pc.wrapping_add(0x270);
    let Some(&(lui, addiu)) = k.rules_horplus.get(&cam) else { return };
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if c.mem.rd8(0x171e6b) == 0 || !*ON.get_or_init(|| std::env::var_os("DL_VIEW_RESYNC").is_none_or(|v| v != "0")) {
        return;
    }
    if !guard_ok(c, k, cam) {
        return; // another level's code is loaded here
    }
    let (hi, lo) = (c.mem.fetch(cam + lui), c.mem.fetch(cam + addiu));
    if hi >> 26 != 0x0f || lo >> 26 != 0x09 {
        return;
    }
    let v = (hi << 16).wrapping_add(lo as u16 as i16 as i32 as u32);
    let (cur, sx) = (c.mem.rd32(v + 0xb0), f32::from_bits(c.mem.rd32(v + 0xb8)));
    // Only when the secant in place is the one of the wide value paired with this game value.
    let wide = k.horplus_pairs.iter().find(|p| {
        let t = f32::from_bits(p.1);
        p.1 != 0 && p.0 == cur && p.1 != cur && ((1.0 + t * t).sqrt() - sx).abs() < 1e-3 * sx
    });
    if let Some(&(_, wide)) = wide {
        c.mem.wr32(v + 0xb0, wide);
    }
}

/// The title's "Press START" (`crate::TitleText`): only where the game itself draws it over a movie (0x489550: the
/// front end's movie queue 0x23a900 active, 0x449d20: mode 0x21db58 = 1). DL_TITLE_TEXT=0 turns it off.
fn title_text(c: &mut Cpu) -> Option<crate::TitleText> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("DL_TITLE_TEXT").is_none_or(|v| v != "0")) {
        return None;
    }
    let (mode, queue) = (c.mem.rd32(0x21db58), c.mem.rd32(0x23a900));
    eprintln!("title text: mode {mode:#x} queue {queue:#x}");
    // the PAL drawer (addiu sp,-0x30 ... jal 0x45e850 / li a0,0x244), else another build or overlay: nothing
    if mode != 1 || queue == 0 || c.mem.rd32(0x449d20) != 0x27bd_ffd0 || c.mem.rd32(0x449e1c) != 0x2404_0244 {
        return None;
    }
    let words = drawer_list(c, 0x449d20, 0x221f20, 0x8000, 0x2000);
    // Sprites from the list: TEX0, PRIM, CLAMP, RGBAQ, UV, XYZ2, UV, XYZ2 per glyph.
    let sprites: Vec<(u64, u32, [(f32, f32); 2], [(f32, f32); 2])> = gif_prims(&words)
        .into_iter()
        .filter_map(|p| match p {
            Prim::Sprite { tex0, rgba, uv, xy } => Some((tex0, rgba, uv, xy)),
            Prim::Tri { .. } => None,
        })
        .collect();
    let tex0 = sprites.first()?.0;
    let font = Font::find(c, tex0, false)?;
    let texel = |u: u32, v: u32| font.texel(u, v);
    let (ox, oy) = (c.mem.rd32(0x1d3fd0) as f32 / 16.0, c.mem.rd32(0x1d3fd4) as f32 / 16.0);
    let sh = c.mem.rd32(0x1d3fc4);
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for s in &sprites {
        x0 = x0.min((s.3[0].0 - ox).ceil() as i32);
        y0 = y0.min((s.3[0].1 - oy).ceil() as i32);
        x1 = x1.max((s.3[1].0 - ox).ceil() as i32);
        y1 = y1.max((s.3[1].1 - oy).ceil() as i32);
    }
    if x1 <= x0 || y1 <= y0 || x1 - x0 > 1024 || y1 - y0 > 256 {
        return None;
    }
    let (bw, bh) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let (mut shadow_cov, mut main_cov) = (vec![0u8; (bw * bh) as usize], vec![0u8; (bw * bh) as usize]);
    let shadow = sprites.iter().find(|s| s.1 & 0xff_ffff == 0).map_or(0x8000_0000, |s| s.1);
    for s in &sprites {
        let cov = if s.1 & 0xff_ffff == 0 { &mut shadow_cov } else { &mut main_cov };
        let ([(u0, v0), (u1, v1)], [(sx0, sy0), (sx1, sy1)]) = (s.2, s.3);
        for py in (sy0 - oy).ceil() as i32..(sy1 - oy).ceil() as i32 {
            for px in (sx0 - ox).ceil() as i32..(sx1 - ox).ceil() as i32 {
                let u = u0 + (px as f32 + ox - sx0) * (u1 - u0) / (sx1 - sx0);
                let v = v0 + (py as f32 + oy - sy0) * (v1 - v0) / (sy1 - sy0);
                let a = (texel(u.max(0.0) as u32, v.max(0.0) as u32) as u32 * 128 + 7) / 15;
                let k = ((py - y0) as u32 * bw + (px - x0) as u32) as usize;
                cov[k] = cov[k].max(a as u8);
            }
        }
    }
    eprintln!("title text: {} sprites, box {x0},{y0} {bw}x{bh} on {}x{sh}", sprites.len(), 512);
    Some(crate::TitleText { w: 512, h: sh, x0, y0, bw, bh, shadow_cov, main_cov, shadow, colors: [0x7fe0_e0e0, 0x5f66_ccff], count0: c.mem.rd32(0x237174) })
}

/// Run the game's 2D drawer `fun` with its GIF list pointer `[lp]` aimed at a scratch list `below` bytes under the
/// stack (`size` bytes; the drawer's own frames stay above it), then put the list memory and registers back.
fn drawer_list(c: &mut Cpu, fun: u32, lp: u32, below: u32, size: u32) -> Vec<u32> {
    let regs: Vec<u64> = (0..32).map(|r| c.g(r)).collect();
    let list = ((c.g(29) as u32).wrapping_sub(below)) & !0xf;
    let saved: Vec<u32> = (0..size / 4).map(|i| c.mem.rd32(list + i * 4)).collect();
    let old = c.mem.rd32(lp);
    c.mem.wr32(lp, list);
    let ra = c.g(31) as u32;
    // no interrupt handler inside the drawer (its memory and registers are put back below): held until it is done
    let eie = c.cp0[12] & 0x1_0000;
    c.cp0[12] &= !0x1_0000;
    let t0 = c.icount;
    let back = crate::hs::call(c, fun, ra);
    c.cp0[12] |= eie;
    c.mem.unpark();
    let end = c.mem.rd32(lp);
    if *crate::SLOW_ON {
        eprintln!("drawer {fun:x}: back {back} pc {:x} ra {ra:x} insns {} list {}", c.pc, c.icount - t0, end.wrapping_sub(list));
    }
    let words: Vec<u32> = if back && end > list && end <= list + size { (0..(end - list) / 4).map(|i| c.mem.rd32(list + i * 4)).collect() } else { Vec::new() };
    c.mem.wr32(lp, old);
    for (i, &w) in saved.iter().enumerate() {
        c.mem.wr32(list + i as u32 * 4, w);
    }
    for (r, &v) in regs.iter().enumerate() {
        c.s(r, v);
    }
    words
}

/// A primitive of a drawer's GIF list, in GS units (1/16 pixel, before the screen offset).
enum Prim {
    Sprite { tex0: u64, rgba: u32, uv: [(f32, f32); 2], xy: [(f32, f32); 2] },
    Tri { rgba: u32, xy: [(f32, f32); 3] },
}

/// The sprites and triangles of a GIF list: DMA CNT + VIF DIRECT qwords skipped, REGLIST tags walked with the GS
/// registers latched across tags (PRIM, RGBAQ, UV, TEX0; XYZF2/XYZ2 kick: sprites, triangles, triangle strips).
fn gif_prims(words: &[u32]) -> Vec<Prim> {
    let q = |i: usize| -> [u32; 4] { [words[i * 4], words[i * 4 + 1], words[i * 4 + 2], words[i * 4 + 3]] };
    let nq = words.len() / 4;
    let (mut prim, mut tex0, mut rgba, mut uv) = (6u64, 0u64, 0u32, (0f32, 0f32));
    let mut verts: Vec<((f32, f32), (f32, f32))> = Vec::new();
    let mut out = Vec::new();
    let mut i = 0;
    while i < nq {
        let w = q(i);
        if w[0] >> 28 != 0 && matches!(w[3] >> 24, 0x50 | 0x51) {
            i += 1;
            continue;
        }
        let tag = w[0] as u64 | (w[1] as u64) << 32;
        let (nloop, nreg, flg) = ((tag & 0x7fff) as usize, match (tag >> 60) as usize { 0 => 16, n => n }, (tag >> 58) & 3);
        let regs = w[2] as u64 | (w[3] as u64) << 32;
        i += 1;
        if flg == 0 {
            i += nloop * nreg;
            continue;
        }
        if flg != 1 {
            break;
        }
        let n = nloop * nreg;
        if i + n.div_ceil(2) > nq {
            break;
        }
        let d64 = |k: usize| -> u64 { let x = q(i + k / 2); if k % 2 == 0 { x[0] as u64 | (x[1] as u64) << 32 } else { x[2] as u64 | (x[3] as u64) << 32 } };
        for k in 0..n {
            let v = d64(k);
            match (regs >> (4 * (k % nreg))) & 15 {
                0 => {
                    prim = v;
                    verts.clear();
                }
                6 => tex0 = v,
                1 => rgba = v as u32,
                3 => uv = ((v & 0x3fff) as f32 / 16.0, ((v >> 16) & 0x3fff) as f32 / 16.0),
                // XYZF2 (the flat plate behind subtitles, 0x44a540) and XYZ2: X and Y sit in the same bits
                4 | 5 => {
                    verts.push((uv, ((v & 0xffff) as f32 / 16.0, ((v >> 16) & 0xffff) as f32 / 16.0)));
                    match prim & 7 {
                        6 if verts.len() == 2 => {
                            out.push(Prim::Sprite { tex0, rgba, uv: [verts[0].0, verts[1].0], xy: [verts[0].1, verts[1].1] });
                            verts.clear();
                        }
                        3 | 4 if verts.len() == 3 => {
                            out.push(Prim::Tri { rgba, xy: [verts[0].1, verts[1].1, verts[2].1] });
                            if prim & 7 == 4 { verts.remove(0); } else { verts.clear(); }
                        }
                        3 | 4 | 6 => {}
                        _ => verts.clear(),
                    }
                }
                _ => {}
            }
        }
        i += n.div_ceil(2);
    }
    out
}

/// A T4 font image from one of the game's font containers (Tools/lab/font/fontdump.py: 16-entry alpha ramp CLUT at
/// +0x110, image psm at +0x40, log2 sizes at +0x50, image offsets at +0xd0; the T4 image stored as PSMCT16 of half the
/// width and height), swizzled into a scratch VRAM at block 0.
struct Font {
    vram: Vec<u8>,
    tbw: u32,
    tw: u32,
    th: u32,
}

impl Font {
    /// The font that `tex0` samples: the title's containers (image 0), or with `scan` any container in RAM (any image)
    /// of the same size.
    fn find(c: &mut Cpu, tex0: u64, scan: bool) -> Option<Font> {
        if (tex0 >> 20) & 63 != 0x14 {
            return None;
        }
        let (tw, th) = (1u32 << ((tex0 >> 26) & 15), 1u32 << ((tex0 >> 30) & 15));
        const RAMP: [u32; 4] = [0x0080_8080, 0x0880_8080, 0x1180_8080, 0x1980_8080];
        let fits = |c: &mut Cpu, a: u32, k: u32| -> Option<(u32, u32, u32)> {
            if (0..4).any(|j| c.mem.rd32(a + 0x110 + 4 * j) != RAMP[j as usize]) || c.mem.rd8(a + 0x40 + k) != 0x14 {
                return None;
            }
            let hw = c.mem.rd32(a + 0x50 + 4 * k);
            let (wc, hc) = (1u32 << ((hw & 0xffff).saturating_sub(1)).min(12), 1u32 << ((hw >> 16).saturating_sub(1)).min(12));
            (wc * 2 == tw && hc * 2 == th).then(|| (a.wrapping_add(c.mem.rd32(a + 0xd0 + 4 * k)), wc, hc))
        };
        const KNOWN: [u32; 3] = [0x17_4480, 0x17_cfc0, 0x3e_5980];
        // Russian (language 6): the game samples the translation's own copies of these fonts, same sizes, with the Cyrillic cells
        let mut found = crate::ru_font::containers(&c.mem.ram).into_iter().find_map(|a| fits(&mut *c, a, 0));
        if found.is_none() {
            found = KNOWN.into_iter().find_map(|a| fits(&mut *c, a, 0));
        }
        if found.is_none() && scan {
            let ram = &c.mem.ram;
            let ramp: Vec<u8> = RAMP.iter().flat_map(|w| w.to_le_bytes()).collect();
            let cands: Vec<u32> = (0..ram.len().saturating_sub(0x120)).step_by(16).filter(|&a| ram[a + 0x110..a + 0x120] == ramp[..]).map(|a| a as u32).collect();
            found = cands.into_iter().find_map(|a| {
                let n = (c.mem.rd8(a + 1) as u32).min(16);
                (0..n).find_map(|k| fits(&mut *c, a, k))
            });
        }
        let (img, wc, hc) = found?;
        if img as u64 + (wc * hc * 2) as u64 > c.mem.ram.len() as u64 {
            return None;
        }
        let mut vram = vec![0u8; 0x40_0000];
        for y in 0..hc {
            for x in 0..wc {
                let a = crate::gs::Gs::a16(0, (wc / 64).max(1), x, y);
                let v = c.mem.rd16(img + (y * wc + x) * 2);
                vram[a..a + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        Some(Font { vram, tbw: (((tex0 >> 14) & 63) as u32).max(1), tw, th })
    }

    fn texel(&self, u: u32, v: u32) -> u8 {
        let n = crate::gs::Gs::a4(0, self.tbw, u % self.tw, v % self.th);
        (self.vram[n >> 1] >> ((n & 1) * 4)) & 15
    }
}

/// The layers of one drawer call, in the game's order: runs of primitives of one kind (textured / flat) and one
/// colour, each rasterized to a coverage box (0..=128: texel alpha for text, full for flat shapes) at the screen offset.
fn sub_layers(c: &mut Cpu, prims: &[Prim], ox: f32, oy: f32, fonts: &mut Vec<(u64, Option<Font>)>) -> Vec<crate::SubLayer> {
    let key = |p: &Prim| match p { Prim::Sprite { rgba, .. } => (true, *rgba), Prim::Tri { rgba, .. } => (false, *rgba) };
    let mut out = Vec::new();
    let mut a = 0;
    while a < prims.len() {
        let k = key(&prims[a]);
        let mut b = a + 1;
        while b < prims.len() && key(&prims[b]) == k {
            b += 1;
        }
        let run = &prims[a..b];
        a = b;
        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for p in run {
            let pts: &[(f32, f32)] = match p { Prim::Sprite { xy, .. } => xy, Prim::Tri { xy, .. } => xy };
            for &(x, y) in pts {
                x0 = x0.min((x - ox).floor() as i32);
                y0 = y0.min((y - oy).floor() as i32);
                x1 = x1.max((x - ox).ceil() as i32 + 1);
                y1 = y1.max((y - oy).ceil() as i32 + 1);
            }
        }
        if x1 <= x0 || y1 <= y0 || x0 < -64 || y0 < -64 || x1 - x0 > 1024 || y1 - y0 > 512 {
            continue;
        }
        let (bw, bh) = ((x1 - x0) as u32, (y1 - y0) as u32);
        let mut cov = vec![0u8; (bw * bh) as usize];
        for p in run {
            match p {
                Prim::Sprite { tex0, uv, xy, .. } => {
                    if !fonts.iter().any(|f| f.0 == *tex0) {
                        let f = Font::find(c, *tex0, true);
                        if f.is_none() {
                            eprintln!("movie subs: no font for TEX0 {tex0:#x}");
                        }
                        fonts.push((*tex0, f));
                    }
                    let Some(Some(font)) = fonts.iter().find(|f| f.0 == *tex0).map(|f| f.1.as_ref()) else { continue };
                    let ([(u0, v0), (u1, v1)], [(sx0, sy0), (sx1, sy1)]) = (*uv, *xy);
                    if sx1 <= sx0 || sy1 <= sy0 {
                        continue;
                    }
                    for py in (sy0 - oy).ceil() as i32..(sy1 - oy).ceil() as i32 {
                        for px in (sx0 - ox).ceil() as i32..(sx1 - ox).ceil() as i32 {
                            let u = u0 + (px as f32 + ox - sx0) * (u1 - u0) / (sx1 - sx0);
                            let v = v0 + (py as f32 + oy - sy0) * (v1 - v0) / (sy1 - sy0);
                            let t = (font.texel(u.max(0.0) as u32, v.max(0.0) as u32) as u32 * 128 + 7) / 15;
                            let k = ((py - y0) as u32 * bw + (px - x0) as u32) as usize;
                            cov[k] = cov[k].max(t as u8);
                        }
                    }
                }
                Prim::Tri { xy, .. } => {
                    let v: [(f32, f32); 3] = xy.map(|(x, y)| (x - ox, y - oy));
                    let e = |a: (f32, f32), b: (f32, f32), x: f32, y: f32| (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0);
                    for py in y0..y1 {
                        for px in x0..x1 {
                            let (x, y) = (px as f32, py as f32);
                            let w = [e(v[0], v[1], x, y), e(v[1], v[2], x, y), e(v[2], v[0], x, y)];
                            if w.iter().all(|&w| w >= 0.0) || w.iter().all(|&w| w <= 0.0) {
                                cov[((py - y0) as u32 * bw + (px - x0) as u32) as usize] = 128;
                            }
                        }
                    }
                }
            }
        }
        if cov.iter().any(|&v| v != 0) {
            out.push(crate::SubLayer { x0, y0, bw, bh, cov, rgba: k.1 });
        }
    }
    out
}

/// Subtitles over a movie (`crate::MovieSubs`), where the game draws them itself: the player's per-picture handler
/// (jal at the hook + 0x1524) calls the subtitle drawer (jal at its + 0xec, 0x449e80 in main.elf) when no title queue is
/// set. Each table line is drawn alone at the middle of its showing (counter at +0x74 of the drawer's base, other lines
/// moved out of time), its layers kept; the host fades them by the drawer's formula. All addresses come from the code,
/// so every level works. DL_MOVIE_SUBS=0 turns it off.
fn movie_subs(c: &mut Cpu, pc: u32) -> Option<crate::MovieSubs> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("DL_MOVIE_SUBS").is_none_or(|v| v != "0")) {
        return None;
    }
    let jal = |c: &mut Cpu, a: u32| -> Option<u32> {
        let w = c.mem.rd32(a);
        (w >> 26 == 3).then_some((a & 0xf000_0000) | (w & 0x3ff_ffff) << 2)
    };
    // lui hi / (addiu, lw, sw) lo: the address they form
    let hilo = |c: &mut Cpu, hi: u32, lo: u32| -> Option<u32> {
        let (h, l) = (c.mem.rd32(hi), c.mem.rd32(lo));
        (h >> 26 == 0xf).then_some((h << 16).wrapping_add(l as u16 as i16 as i32 as u32))
    };
    let disp = jal(c, pc.wrapping_add(0x1524))?;
    let sub = jal(c, disp + 0xec)?;
    if c.mem.rd32(sub) != 0x27bd_ff70 || c.mem.rd32(sub + 0x34) != 0x8ca4_00b8 {
        return None;
    }
    let lp = hilo(c, disp + 8, disp + 0xc)?;
    let queue = hilo(c, disp + 0x70, disp + 0xc4)?;
    let g = hilo(c, sub + 4, sub + 0xc)?;
    let set = hilo(c, sub + 0x40, sub + 0x48)?;
    let scr = hilo(c, sub + 0x134, sub + 0x234)?;
    let ram = c.mem.ram.len() as u64;
    let inside = |a: u32, n: u64| (a as u64) + n <= ram;
    if !inside(lp, 4) || !inside(queue, 4) || !inside(g, 0xbc) || !inside(set, 0xc0) || !inside(scr, 0x18) || c.mem.rd32(queue) != 0 {
        return None;
    }
    let table = c.mem.rd32(g + 0xb8);
    if table == 0 || !inside(table, 6) {
        return None;
    }
    // the lines end where the first line's first string starts
    let first = c.mem.rd16(table + 4) as i16 as i32;
    let n = (first.max(0) as u32 / 0x12).min(128);
    if n == 0 || !inside(table, first as u64) {
        eprintln!("movie subs: table {table:#x} looks broken (first string at +{first:#x})");
        return None;
    }
    let lang = c.mem.rd8(set + 0xbd) as u32;
    let idx = if (2..=5).contains(&lang) { lang - 1 } else { 5 };
    let (ox, oy, sh) = (c.mem.rd32(scr + 0x10) as f32 / 16.0, c.mem.rd32(scr + 0x14) as f32 / 16.0, c.mem.rd32(scr + 4));
    let count0 = c.mem.rd32(g + 0x74);
    let starts: Vec<u16> = (0..n).map(|i| c.mem.rd16(table + i * 0x12)).collect();
    let mut fonts = Vec::new();
    let mut lines = Vec::new();
    for i in 0..n {
        let e = table + i * 0x12;
        let (s, t) = ((starts[i as usize] as i16 as i32 * 5 + 2) / 6, (c.mem.rd16(e + 2) as i16 as i32 * 5 + 2) / 6);
        if t < s {
            continue;
        }
        let so = c.mem.rd16(e + 4 + 2 * idx) as i16 as i32;
        let star = so >= 0 && inside(table, so as u64 + 1) && c.mem.rd8(table + so as u32) == b'*';
        let mid = s + (t - s) / 2;
        for j in (0..n).filter(|&j| j != i) {
            c.mem.wr16(table + j * 0x12, 0x7fff);
        }
        c.mem.wr32(g + 0x74, mid as u32);
        let words = drawer_list(c, sub, lp, 0x4_0000, 0x2_0000);
        for j in 0..n {
            c.mem.wr16(table + j * 0x12, starts[j as usize]);
        }
        let layers = sub_layers(c, &gif_prims(&words), ox, oy, &mut fonts);
        if !layers.is_empty() {
            lines.push(crate::SubLine { start: s, end: t, star, cap: crate::SubLine::level(star, s, t, mid), layers });
        }
    }
    c.mem.wr32(g + 0x74, count0);
    let nl: usize = lines.iter().map(|l| l.layers.len()).sum();
    eprintln!("movie subs: table {table:#x}, {n} entries, {} lines, {nl} layers", lines.len());
    (!lines.is_empty()).then_some(crate::MovieSubs { w: 512, h: sh, lines })
}

/// Scene time authored in 50 Hz frames at a game tick of `hz`: true = hold the scene counters this frame.
pub fn scene_tick_hold(acc: &mut f64, hz: f64) -> bool {
    *acc += 50.0 / hz;
    if *acc >= 1.0 - 1e-9 {
        *acc -= 1.0;
        false
    } else {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_language, scene_tick_hold};

    #[test]
    fn scene_ticks_follow_50_per_tick() {
        for (hz, frames, steps) in [(50.0, 500, 500), (60.0, 600, 500), (120.0, 1200, 500), (60000.0 / 1001.0, 5994, 5000)] {
            let mut acc = 0.0;
            let n = (0..frames).filter(|_| !scene_tick_hold(&mut acc, hz)).count();
            assert!((n as i64 - steps).abs() <= 1, "{hz} Hz: {n} steps in {frames} frames");
        }
    }

    #[test]
    fn language_names_and_numbers() {
        for (s, osd) in [("en", 1), ("English", 1), ("fr", 2), (" FRENCH ", 2), ("es", 3), ("de", 4), ("Deutsch", 4), ("it", 5), ("italiano", 5)] {
            assert_eq!(parse_language(s), Some(osd), "{s}");
        }
        for n in 0..32u32 {
            assert_eq!(parse_language(&n.to_string()), Some(n));
        }
        for s in ["", "xx", "32", "-1", "1.5", "english2"] {
            assert_eq!(parse_language(s), None, "{s}");
        }
    }
}

/// `hudmesh` (see `rules_hudmesh`): for a view `w` x `h` and the mesh origin `x`, `y` (px), the y scale factor and the
/// new origin; None: nothing to change (the 448-line PAL screen).
/// Split screen (DL_HUDMESH_SPLIT=0: off): each view reports its own height (208, half of 416), but the origins passed in
/// follow the whole screen (the radar bezel's y is the single-player 2988 in both halves), so the full height is used.
/// The 2-player views are widened from the game's 352 px to 512 (play.rs coop_wide_split); the game scales a far x origin
/// (the radar bezel: x >= 2048, relying on the 4096 px GS wrap) with the view width, wrap included (5189 instead of
/// 3328 at 512 px), so the wrap is brought back to 4096.
fn hudmesh_adjust(w: i32, h: i32, x: i64, y: i64) -> Option<(f32, i64, i64)> {
    static SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let split = h > 0 && h <= 224 && *SPLIT.get_or_init(|| std::env::var_os("DL_HUDMESH_SPLIT").is_none_or(|v| v != "0"));
    let h = if split { h * 2 } else { h };
    if h <= 0 || h == 448 {
        return None;
    }
    let far = |v: i64, bias: i64| if v >= 2048 { v + bias } else if v <= -2048 { v - bias } else { v };
    let s = h as f32 / 448.0;
    let y = far(y, (4096.0 * (1.0 - s)).round() as i64);
    let x = if split && w > 352 { far(x, -(4096.0 * (w as f32 / 352.0 - 1.0)).round() as i64) } else { x };
    Some((s, x, y))
}

#[cfg(test)]
mod hudrect_tests {
    use super::hudrect_shift;

    #[test]
    fn lower_view_offset_follows_the_hud_height() {
        // co-op 28, field 2500: the lower view (fraction 0.5) got 224 (0.5 * 448); its view starts at 208 on the NTSC path
        assert_eq!(hudrect_shift(224, 416.0), 16);
        // the top view and the single player: no offset, nothing moves
        assert_eq!(hudrect_shift(0, 416.0), 0);
        // PAL: the game's own height
        assert_eq!(hudrect_shift(224, 448.0), 0);
    }
}

#[cfg(test)]
mod hudmesh_tests {
    use super::hudmesh_adjust;

    #[test]
    fn single_player_radar_bezel_as_before() {
        // NTSC path, 512 x 416: y scale 416/448 and the y wrap kept unscaled (+293); x untouched
        let (s, x, y) = hudmesh_adjust(512, 416, 3328, 2988).unwrap();
        assert!((s - 416.0 / 448.0).abs() < 1e-6);
        assert_eq!((x, y), (3328, 3281));
        assert_eq!(hudmesh_adjust(512, 416, 40, 100).map(|r| (r.1, r.2)), Some((40, 100)));
        assert!(hudmesh_adjust(512, 448, 3328, 3218).is_none());
    }

    #[test]
    fn split_view_uses_the_whole_screen() {
        // co-op 28, field 2500: both views 208 lines, widened to 512 px; the bezel lands where the single player's does
        let (s, x, y) = hudmesh_adjust(512, 208, 5189, 2988).unwrap();
        assert!((s - 416.0 / 448.0).abs() < 1e-6);
        assert_eq!((x, y), (3327, 3281));
        // the game's own 352 px views (DL_COOP_WIDE=0): x as the game passes it
        assert_eq!(hudmesh_adjust(352, 208, 3567, 2988).map(|r| (r.1, r.2)), Some((3567, 3281)));
        // near origins are not moved
        assert_eq!(hudmesh_adjust(512, 208, 65, 201).map(|r| (r.1, r.2)), Some((65, 201)));
        // PAL split (224 lines): no change
        assert!(hudmesh_adjust(352, 224, 3567, 3218).is_none());
    }
}
