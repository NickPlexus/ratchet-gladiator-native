//! Deadlocked: runs the recompiled game from an oracle state and draws every field with rac-rs's software GS pipeline
//! (VIF1 + VU1 interpreter + GS rasteriser, `gsfull`), writing every Nth picture as a PPM.
//!
//!   dl-shot STATE_DIR OUT_DIR FRAMES [EVERY]
use dlcore::gsfull;
use dlhw as hw;
mod prof;

use ee_oracle::cpu::Cpu;
use gsfull::crtc::{present, Crtc};
use gsfull::gs::Gs;
use gsfull::pipe::{raster, Pipe};

mod hero_skin;
fn main() {
    std::thread::Builder::new().stack_size(256 << 20).spawn(run).unwrap().join().unwrap();
}

fn write_ppm(path: &str, w: u32, h: u32, rgba: &[u8]) {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    for p in rgba.chunks_exact(4) {
        out.extend_from_slice(&p[..3]);
    }
    std::fs::write(path, out).unwrap();
}

fn run() {
    let a: Vec<String> = std::env::args().collect();
    let (state, out, frames) = (a[1].clone(), a[2].clone(), a[3].parse::<u64>().unwrap());
    let every = a.get(4).and_then(|v| v.parse::<u64>().ok()).unwrap_or(30);
    std::fs::create_dir_all(&out).unwrap();
    ee_game::register();
    // STATE = a disc image (.iso): cold boot from the disc (no savestate, no BIOS; oracle cold.rs), else a savestate folder
    let cold = state.to_ascii_lowercase().ends_with(".iso");
    let mut cpu: Cpu = if cold {
        let (mut c, k) = ee_oracle::cold::boot(&state, "stubs.txt", std::env::var("COLD_HOOKS").ok().as_deref()).expect("cold boot");
        c.cold = Some(Box::new(k));
        ee_oracle::cold::install(&mut c, true);
        // DL_SHOT_CARDS=<data dir>: the memory cards of a dl-play session (a copy: the run writes to it), so a recorded
        // dl-play.pad that loads a save replays the same way
        if let Some(d) = std::env::var_os("DL_SHOT_CARDS") {
            std::env::set_var("DL_DATA_DIR", d);
            ee_oracle::mc::enable_persistence();
        }
        c.mc.blank_default = true;
        c
    } else {
        let mut c = ee_oracle::load(&state);
        ee_oracle::load_stubs(&mut c, "stubs.txt");
        c
    };
    // DL_PAD=buttons,rx,ry,lx,ly (hex): a constant pad for headless tests (none: the game reads no new report).
    if let Ok(v) = std::env::var("DL_PAD") {
        let f: Vec<u32> = v.split(',').map(|x| u32::from_str_radix(x, 16).unwrap()).collect();
        let (b, st) = (f[0] as u16, [f[1] as u8, f[2] as u8, f[3] as u8, f[4] as u8]);
        let nb = !b;
        let mut r = [0u8; 18];
        r[0] = (nb >> 8) as u8;
        r[1] = nb as u8;
        r[2..6].copy_from_slice(&st);
        cpu.pad = Some(r);
    }
    if !cold {
        let level = cpu.mem.ram[0x21de98] as u32;
        cpu.rec = Some(Box::new(ee_oracle::rec::Table::build(&cpu.mem, level)));
        // Saved inside WaitVSync: re-arm the vsync flag (flag at sp, CSR at sp|8), as the gate does.
        let sp = cpu.g(29) as u32;
        cpu.vsync = Some((sp, sp | 8));
        cpu.vsync_armed = true;
    } else if std::env::var("COLD_REC").map_or(true, |v| v != "0") {
        // cold boot: the compiled functions start to count as soon as the code they were made from is in RAM (the table
        // rebuilds after FlushCache and, below, when the level byte or the loader changes); COLD_REC=0 = interpreter only
        cpu.rec = Some(Box::new(ee_oracle::rec::Table::build(&cpu.mem, 0)));
    }

    let (tx, rx) = std::sync::mpsc::channel();
    cpu.mem.gsq = Some(tx);
    let mut pipe = Pipe::new(if cold { "" } else { &state }).expect("vu1 state");
    let trace_packet = std::env::var("DL_VU1_PACKET").ok().map(|spec| {
        let (field, file) = spec.split_once(',').expect("DL_VU1_PACKET=field,file");
        let bytes = std::fs::read(file).expect("VU1 packet prefix");
        let packet: Vec<u128> = bytes.chunks_exact(16).map(|q| u128::from_le_bytes(q.try_into().unwrap())).collect();
        assert!(packet.len() >= 2 && bytes.len() % 16 == 0, "expected a GIF packet prefix");
        (field.parse::<u64>().expect("VU1 packet field"), packet)
    });
    let trace_without_raster = trace_packet.is_some() && std::env::var_os("DL_VU1_PACKET_SKIP_RASTER").is_some();
    let log_vu_errors = std::env::var_os("DL_VU1_ERRORS").is_some_and(|value| value != "0");
    let vu_error_dump = std::env::var("DL_VU1_ERROR_DUMP").ok().and_then(|value| value.parse::<u64>().ok());
    let vram = if cold { vec![0u8; gsfull::gs_mem::VRAM_SIZE] } else { Gs::load_vram(&format!("{state}/GS.bin")).expect("GS.bin") };
    let mut gs = Gs::new(vram, if std::env::var("DL_HWONLY").is_ok() || std::env::var("DL_HW_PURE").is_ok() { 0 } else { gsfull::pipe::threads() });
    let mut n = 0u64;
    // DL_SAMPLE_FROM=a DL_SAMPLE_TO=b: profile only fields a..b of the main thread, report and exit at b; DL_FIELDMS=a,b prints per-field ms + insns + interpreter steps
    let sfrom: Option<u64> = std::env::var("DL_SAMPLE_FROM").ok().and_then(|v| v.parse().ok());
    let sto: u64 = std::env::var("DL_SAMPLE_TO").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX);
    let fms: Option<(u64, u64)> = std::env::var("DL_FIELDMS").ok().and_then(|v| v.split_once(',').map(|(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(0))));
    // Diagnostic build only: count guest execution between the two vblank boundaries.
    #[cfg(feature = "ee-trace")]
    let ee_window = std::env::var("DL_EE_TRACE").ok().map(|value| {
        let (from, to) = value.split_once(',').expect("DL_EE_TRACE=from,to");
        let from = from.parse::<u64>().expect("DL_EE_TRACE start field");
        let to = to.parse::<u64>().expect("DL_EE_TRACE end field");
        assert!(from < to && to <= frames, "DL_EE_TRACE requires from < to <= FRAMES");
        if from == 0 {
            ee_oracle::ee_trace::start();
        }
        (from, to)
    });
    let mut win_sampler: Option<prof::Sampler> = None;
    let (mut fld_t, mut fld_i, mut fld_s) = (std::time::Instant::now(), 0u64, 0u64);
    // DL_HW_FROM=N: from field N on, every field is drawn by the GPU renderer (one persistent `Hw`, as dl-play's thread);
    // DL_HW_SAVE=k saves every k-th picture to DL_HW_DIR (default hwseq/), DL_HW_SEQSCALE (default 3) is the scale.
    let hw_from: Option<u64> = std::env::var("DL_HW_FROM").ok().and_then(|v| v.parse().ok());
    let hw_save: u64 = std::env::var("DL_HW_SAVE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let hw_dir = std::env::var("DL_HW_DIR").unwrap_or_else(|_| "hwseq".into());
    let hw_seqscale: u32 = std::env::var("DL_HW_SEQSCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let mut hwseq: Option<hw::Hw> = None;
    let mut hwseq_first = true;
    if hw_from.is_some() {
        let _ = std::fs::create_dir_all(&hw_dir);
    }
    let padrec = std::env::var("DL_PADLOG").ok().map(|f| std::fs::read(f).expect("pad log"));
    struct Quit;
    static mut VU_NS: u64 = 0;
    static mut GS_NS: u64 = 0;
    // 16:9: the game's own widescreen option (byte 0x171E6B in Gladiator PAL = Deadlocked NTSC-U 0x171DEB, Horizon deadlocked-patch config.c), locked on
    cpu.mem.ram[0x171e6b] = 1;
    let sampler = std::env::var("DL_SAMPLE").is_ok().then(prof::Sampler::start);
    // DL_SAMPLE_SECS=N: report the profile after N seconds and exit (where a hang spins)
    if let Some(secs) = std::env::var("DL_SAMPLE_SECS").ok().and_then(|v| v.parse::<u64>().ok()) {
        let s = prof::Sampler::start();
        // DL_HANGDUMP=addr,len;...: hex dump of RAM at exit (racy read of the running EE's memory, debugging only)
        let ram = cpu.mem.ram.as_ptr() as usize;
        let regs = cpu.r.as_ptr() as usize;
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            s.report(30);
            if let Ok(v) = std::env::var("DL_HANGDUMP") {
                let g = |i: usize| unsafe { ((regs + 16 * i) as *const u32).read_volatile() };
                let sp = g(29) as usize & 0x1ff_fff0;
                eprintln!("hang regs: ra {:08x} sp {:08x} gp {:08x} s0 {:08x} s1 {:08x} v0 {:08x}", g(31), g(29), g(28), g(16), g(17), g(2));
                let v = format!("{v};{sp:x},200");
                for e in v.split(';') {
                    let (a, l) = e.split_once(',').unwrap();
                    let (a, l) = (usize::from_str_radix(a, 16).unwrap(), usize::from_str_radix(l, 16).unwrap());
                    for r in (0..l).step_by(16) {
                        let w: Vec<String> = (0..4.min((l - r) / 4)).map(|k| format!("{:08x}", unsafe { ((ram + a + r + 4 * k) as *const u32).read_unaligned() })).collect();
                        eprintln!("{:08x}: {}", a + r, w.join(" "));
                    }
                }
            }
            std::process::exit(3);
        });
    }
    // DL_HERO_SKIN=<asset dir>: the replacement hero model (hero_skin.rs, drawn by hw hero_pass.rs)
    let hero_asset = std::env::var("DL_HERO_SKIN").ok().map(|d| hero_skin::Asset::load(std::path::Path::new(&d)).expect("hero skin asset"));
    let mut hero_textures_set = false;
    cpu.vblank_cb = Some(Box::new(move |cpu: &mut Cpu| {
        cpu.mem.ram[0x171e6b] = 1;
        if cold && cpu.rec.is_some() {
            let lvl = cpu.mem.ram[0x21de98] as u32;
            // (not the R&C1 loader word `rec::LOADER`: it means nothing in Gladiator)
            if cpu.rec.as_ref().is_some_and(|t| t.level != lvl) {
                cpu.rec = Some(Box::new(ee_oracle::rec::Table::build(&cpu.mem, lvl)));
            }
        }
        // DL_RAMDUMP=a,b,...: EE RAM + scratchpad at the vblank of those fields (dl-ramdump-<field>.ram / .spr)
        if let Ok(list) = std::env::var("DL_RAMDUMP") {
            if list.split(',').filter_map(|v| v.trim().parse::<u64>().ok()).any(|f| f == n) {
                let _ = std::fs::write(format!("dl-ramdump-{n}.ram"), &cpu.mem.ram);
                let _ = std::fs::write(format!("dl-ramdump-{n}.spr"), &cpu.mem.spr);
            }
        }
        // DL_STACK=N: every N fields, the host stack depth at this vblank and the EE pc / sp / ra (a nesting leak grows it)
        if let Some(k) = std::env::var("DL_STACK").ok().and_then(|v| v.parse::<u64>().ok()) {
            let here = 0u8;
            static BASE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let at = &here as *const u8 as usize;
            let base = *BASE.get_or_init(|| at);
            if n % k == 0 {
                eprintln!("stack field {n}: depth {} KB, ee pc {:08x} sp {:08x} ra {:08x}", base.wrapping_sub(at) / 1024, cpu.pc, cpu.g(29) as u32, cpu.g(31) as u32);
                // DL_STACK_BT=field: the host backtrace at that field, frames counted by function (what nests)
                if std::env::var("DL_STACK_BT").ok().and_then(|v| v.parse::<u64>().ok()) == Some(n) {
                    let bt = format!("{}", std::backtrace::Backtrace::force_capture());
                    let mut cnt: std::collections::HashMap<String, u32> = Default::default();
                    let mut total = 0;
                    for l in bt.lines().filter(|l| l.trim_start().chars().next().is_some_and(|c| c.is_ascii_digit())) {
                        let name = l.split_once(": ").map_or(l, |x| x.1).trim().to_string();
                        *cnt.entry(name).or_default() += 1;
                        total += 1;
                    }
                    let mut v: Vec<_> = cnt.into_iter().collect();
                    v.sort_by(|a, b| b.1.cmp(&a.1));
                    eprintln!("backtrace: {total} frames");
                    for (k, c) in v.iter().take(25) {
                        eprintln!("  {c:6} {k}");
                    }
                    std::fs::write("stack_bt.txt", &bt).ok();
                }
            }
        }
        // DL_POKE1=addr=val,... (hex): RAM bytes written at the first field only
        if n == 0 {
            if let Ok(v) = std::env::var("DL_POKE1") {
                for e in v.split(',') {
                    if let Some((a, b)) = e.split_once('=') {
                        cpu.mem.ram[usize::from_str_radix(a, 16).unwrap()] = u8::from_str_radix(b, 16).unwrap();
                    }
                }
            }
        }
        // DL_POKE=addr=val,addr=val (hex): RAM bytes written every field (finding settings flags)
        // DL_POKE_FROM=N: start DL_POKE at field N
        let poke_from: u64 = std::env::var("DL_POKE_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if let Some(v) = std::env::var("DL_POKE").ok().filter(|_| n >= poke_from) {
            for e in v.split(',') {
                if let Some((a, b)) = e.split_once('=') {
                    cpu.mem.ram[usize::from_str_radix(a, 16).unwrap()] = u8::from_str_radix(b, 16).unwrap();
                }
            }
        }
        let jobs: Vec<_> = rx.try_iter().collect();
        let crtc = Crtc::from_regs(&cpu.mem.gs);
        let nj = jobs.len();
        let t = std::time::Instant::now();
        if let Some((_, packet)) = trace_packet.as_ref().filter(|(field, _)| *field == n + 1) {
            pipe.out.trace_packet = Some(packet.clone());
        } else if vu_error_dump == Some(n + 1) {
            pipe.out.trace_packet = Some(Vec::new());
        }
        let previous_errors = pipe.vu.st.errors;
        let f = pipe.process(jobs, crtc, gsfull::video_main_fbp());
        if log_vu_errors && f.vu_errors > previous_errors {
            eprintln!(
                "VU1 field {}: {} failed runs, last error: {}",
                n + 1, f.vu_errors - previous_errors, pipe.vu.last_err.as_deref().unwrap_or("unknown")
            );
        }
        pipe.out.trace_packet = None;
        let t1 = t.elapsed();
        if std::env::var("DL_CAPTURE").is_ok() {
            gs.capture = Some(Default::default());
        }
        // DL_HW=N: draw field N's main target with the hardware renderer (hw.rs) too and compare with the software GS
        let hw_field = std::env::var("DL_HW").ok().and_then(|v| v.parse::<u64>().ok()) == Some(n + 1);
        if hw_field {
            gs.capture = Some(Default::default());
        }
        // DL_HW_PURE=1: the software GS draws nothing from the start (as dl-play's GPU mode)
        if std::env::var("DL_HW_PURE").is_ok() {
            gs.hw_only = true;
        }
        let (hfbp, hfbw, hw_w, hw_h) = (f.main_fbp, gsfull::MAIN_FBW, gsfull::MAIN_W, gsfull::main_height(f.main_fbp));
        let hw_init = if hw_field { gs.read_px(0, hfbp * 32, hfbw, hw_w, hw_h) } else { Vec::new() };
        // DL_HWONLY=1: every field captured, nothing rasterized (timing of the GPU path's CPU side)
        if std::env::var("DL_HWONLY").is_ok() {
            gs.hw_only = true;
            if std::env::var("DL_HWONLY").as_deref() != Ok("2") {
                gs.capture = Some(Default::default());
            }
        }
        let seq_on = hw_from.is_some_and(|a| n + 1 >= a);
        if seq_on && !hw_field {
            if !gs.hw_only {
                gs.hw_only = true;
            }
            gs.capture = Some(Default::default());
        }
        let seq_init = if seq_on && hwseq_first { gs.read_px(0, hfbp * 32, hfbw, hw_w, hw_h) } else { Vec::new() };
        let tr = std::time::Instant::now();
        // DL_PCSX2DUMP=N: field N's start state (local memory, GS regs, privileged regs) and GIF qwords + segments into
        // pcsx2dump/ for tools/mk_gsdump.py (a PCSX2 .gs dump: the reference GS draws exactly our GIF stream)
        if std::env::var("DL_PCSX2DUMP").ok().and_then(|v| v.parse::<u64>().ok()) == Some(n + 1) {
            let _ = std::fs::create_dir_all("pcsx2dump");
            std::fs::write("pcsx2dump/vram.bin", gs.vram_effective()).unwrap();
            let regs: Vec<u8> = gs.r.iter().flat_map(|r| r.to_le_bytes()).collect();
            std::fs::write("pcsx2dump/regs.bin", regs).unwrap();
            let pr = &cpu.mem.gs;
            std::fs::write("pcsx2dump/priv.bin", &pr[..pr.len().min(0x2000)]).unwrap();
            let b: Vec<u8> = f.qs.iter().flat_map(|q| q.to_le_bytes()).collect();
            std::fs::write("pcsx2dump/qs.bin", b).unwrap();
            let sg: String = f.segs.iter().map(|(s, p, g)| format!("{s} {p} {g}\n")).collect();
            std::fs::write("pcsx2dump/segs.txt", sg).unwrap();
        }
        if !trace_without_raster {
            raster(&mut gs, &f);
        }
        if seq_on && !hw_field {
            let cap = gs.capture.take().unwrap_or_default();
            // DL_PRIMDUMP=N: field N's triangles as text (state, TBP0, three vertices x y z in GS 12.4 / z) for offline fits
            // DL_PRIMDUMP=N[,M,...]
            if std::env::var("DL_PRIMDUMP").ok().is_some_and(|v| v.split(',').any(|x| x.trim().parse::<u64>().ok() == Some(n + 1))) {
                use std::fmt::Write as _;
                let mut o = String::new();
                for (ty, vs, si) in &cap.prims {
                    if *ty < 3 {
                        continue;
                    }
                    let st = &cap.states[*si as usize];
                    let c = ((st[0] >> 9) & 1) as usize;
                    let tbp = hw::reg(st, 0x06 + c) & 0x3fff;
                    let xyo = hw::reg(st, 0x18 + c);
                    let _ = write!(o, "{si} {tbp:#x} {} {}", xyo & 0xffff, (xyo >> 32) & 0xffff);
                    for v in vs {
                        let _ = write!(o, " {} {} {}", v.x, v.y, v.z);
                    }
                    o.push('\n');
                }
                let _ = std::fs::write(format!("dl-primdump-{}.txt", n + 1), o);
                // dl-primtex-N.txt: per GS state used by triangles: screen area, texture index, size, content hash; the biggest
                // textures as dl-primtex-N-<rank>.ppm (which texture a draw really samples)
                let mut area: std::collections::HashMap<u32, f64> = Default::default();
                let mut bbox: std::collections::HashMap<u32, [f32; 4]> = Default::default();
                for (ty, vs, si) in &cap.prims {
                    if *ty >= 3 && vs.len() >= 3 {
                        let (a, b, c) = (&vs[0], &vs[1], &vs[2]);
                        let ar = (((b.x - a.x) as f64) * ((c.y - a.y) as f64) - ((c.x - a.x) as f64) * ((b.y - a.y) as f64)).abs() / 512.0;
                        *area.entry(*si).or_default() += ar;
                        let bb = bbox.entry(*si).or_insert([f32::MAX, f32::MAX, f32::MIN, f32::MIN]);
                        for v in &vs[..3] {
                            let (x, y) = ((v.x as f32 - 28672.0) / 16.0, (v.y as f32 - 29184.0) / 16.0);
                            bb[0] = bb[0].min(x);
                            bb[1] = bb[1].min(y);
                            bb[2] = bb[2].max(x);
                            bb[3] = bb[3].max(y);
                        }
                    }
                }
                let mut rows: Vec<_> = area.into_iter().collect();
                rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let mut t = String::new();
                for (rank, (si, ar)) in rows.iter().take(60).enumerate() {
                    let ti = cap.state_tex.get(*si as usize).copied().unwrap_or(-1);
                    if ti >= 0 && (ti as usize) < cap.textures.len() {
                        let (w, h, px) = &cap.textures[ti as usize].levels[0];
                        let mut hsh = 0xcbf29ce484222325u64;
                        for b in px.iter() {
                            hsh = (hsh ^ *b as u64).wrapping_mul(0x100000001b3);
                        }
                        let st = &cap.states[*si as usize];
                        let c = ((st[0] >> 9) & 1) as usize;
                        let tbp = hw::reg(st, 0x06 + c) & 0x3fff;
                        let bb = bbox[si];
                        let _ = writeln!(t, "{rank} si {si} area {ar:.0} bbox {:.0},{:.0}-{:.0},{:.0} tbp {tbp:#x} tex {ti} {w}x{h} hash {hsh:016x}", bb[0], bb[1], bb[2], bb[3]);
                        if rank < 8 {
                            let mut f = format!("P6
{w} {h}
255
").into_bytes();
                            for q in px.chunks(4) {
                                f.extend_from_slice(&q[..3]);
                            }
                            let _ = std::fs::write(format!("dl-primtex-{}-{rank}.ppm", n + 1), f);
                        }
                    } else {
                        let _ = writeln!(t, "{rank} si {si} area {ar:.0} no texture");
                    }
                }
                let _ = std::fs::write(format!("dl-primtex-{}.txt", n + 1), t);
            }
            if hwseq.is_none() {
                hwseq = hw::Hw::new();
            }
            let save = hw_save > 0 && (n + 1) % hw_save == 0;
            let hr = hwseq.as_mut().unwrap();
            if let Some(asset) = hero_asset.as_ref() {
                if !hero_textures_set {
                    let tx: Vec<(u32, u32, Vec<u8>)> = asset.textures.iter().map(|t| (t.w, t.h, t.rgba.clone())).collect();
                    hr.set_hero_textures(&tx);
                    hero_textures_set = true;
                }
                // the EE state at this vblank is the picture this callback rasterizes (field n + 1)
                hr.hero = hero_skin::snapshot(&cpu.mem.ram).map(|pose| hw::hero_pass::HeroFrame {
                    subs: asset
                        .subs
                        .iter()
                        .map(|sub| {
                            let vs = hero_skin::project(sub, &pose).iter().map(|v| [v.x, v.y, v.z, v.w, v.uv[0], v.uv[1], v.shade]).collect();
                            (sub.tex, vs, sub.idx.clone())
                        })
                        .collect(),
                    ofx: 1792.0,
                    ofy: 1824.0,
                });
            }
            let tg = hw::Target { fbp: hfbp, fbw: hfbw, w: hw_w, h: hw_h };
            let init = if hwseq_first { Some(&seq_init[..]) } else { None };
            let th = std::time::Instant::now();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = hr.downloads(&cap, tg);
                hr.render(&cap, tg, init, hw_seqscale, save)
            }));
            hwseq_first = false;
            match r {
                Err(e) => {
                    let m = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                    eprintln!("hwseq field {}: RENDER PANIC: {m}", n + 1);
                    hwseq = None;
                    hwseq_first = true;
                }
                Ok(img) => {
                    eprintln!("hwseq field {}: {:.1} ms, {} prims {} | {}", n + 1, th.elapsed().as_secs_f32() * 1e3, cap.prims.len(), cap.textures.len(), hr.diag());
                    if let Some(img) = img {
                        let (w, h) = (hw_w * hw_seqscale, hw_h * hw_seqscale);
                        let mut ppm = format!("P6
{w} {h}
255
").into_bytes();
                        ppm.extend(img.iter().flat_map(|p| [p[0], p[1], p[2]]));
                        let _ = std::fs::write(format!("{hw_dir}/f{:06}.ppm", n + 1), ppm);
                    }
                }
            }
        }
        // GS -> memory downloads of this field (the pause menu grabs the frame): their bytes land in EE RAM now.
        for (madr, b) in std::mem::take(&mut gs.downloads) {
            let a = (madr & 0x01ff_fff0) as usize;
            cpu.mem.ram[a..a + b.len()].copy_from_slice(&b);
        }
        if gs.hw_only && !hw_field {
            let cap = gs.capture.take().unwrap_or_default();
            let tn = gsfull::gs::TEX_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 1e6;
            let tc = gsfull::gs::TEX_N.swap(0, std::sync::atomic::Ordering::Relaxed);
            eprintln!("hwonly field {}: gs+capture {:.1} ms, {} prims {} states {} textures; texture() {tc} calls {tn:.1} ms, misses {} cache {} evictions {}", n + 1, tr.elapsed().as_secs_f32() * 1e3, cap.prims.len(), cap.states.len(), cap.textures.len(), std::mem::take(&mut gs.tex_misses), gs.tex_cache_len(), gs.tex_evictions);
            let decode_ns = gsfull::gs::TEX_DECODE_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
            if decode_ns != 0 {
                eprintln!("texture decode field {}: {:.2} ms including VRAM synchronization", n + 1, decode_ns as f64 / 1e6);
            }
        }
        if hw_field {
            let cap = gs.capture.take().unwrap();
            let soft = gs.read_px(0, hfbp * 32, hfbw, hw_w, hw_h);
            let scale: u32 = std::env::var("DL_HW_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            let mut fbs = std::collections::HashMap::new();
            for p in &cap.prims {
                let st = &cap.states[p.2 as usize];
                let c = ((st[0] >> 9) & 1) as usize;
                *fbs.entry(st[29 + c] & 0x1ff).or_insert(0u32) += 1;
            }
            eprintln!("hw: prims per FBP {:x?}", fbs);
            eprintln!("hw: uploads into the main target {}: {:x?}", cap.uploads.len(), cap.uploads.iter().take(3).map(|u| (u.0, u.1, u.2, u.3.len())).collect::<Vec<_>>());
            {
                let mut zb = std::collections::HashMap::new();
                for st in &cap.states {
                    let c = ((st[0] >> 9) & 1) as usize;
                    let z = if c == 0 { st[31] } else { st[32] };
                    *zb.entry((z & 0x1ff, (z >> 24) & 0xf)).or_insert(0u32) += 1;
                }
                eprintln!("hw: ZBUF (zbp, psm) per state {:x?}", zb);
                let mut seen = std::collections::HashSet::new();
                for st in &cap.states {
                    let c = ((st[0] >> 9) & 1) as usize;
                    if st[0] & 0x10 == 0 { continue; }
                    let t0 = st[1 + c];
                    let (tbp, psm) = (t0 & 0x3fff, (t0 >> 20) & 0x3f);
                    if fbs.iter().any(|(&f, _)| f != 0 && tbp >= f * 32 && tbp < f * 32 + 0x200) && seen.insert(t0) {
                        eprintln!("hw: texture in a target: tex0 {t0:#x} tbp {tbp:#x} psm {psm:#x} draws into fbp {:#x} alpha {:#x}", st[29 + c] & 0x1ff, st[20 + c]);
                    }
                }
            }
            for t in &cap.textures {
                if t.tex0 & 0x3fff == 0x3424 {
                    let (w, h, px) = &t.levels[0];
                    let o = ((66 % h) * w + 129 % w) as usize * 4;
                    eprintln!("probe tex0 {:#x} texa {:#x} key {:x} levels {:?} texel(1,66) {:?}", t.tex0, t.texa, t.key, t.levels.iter().map(|l| (l.0, l.1)).collect::<Vec<_>>(), &px[o..o + 4]);
                }
            }
            // textured states whose TBP falls inside a target drawn this field (render-to-texture / feedback)
            for (i, st) in cap.states.iter().enumerate() {
                let c = ((st[0] >> 9) & 1) as usize;
                if st[0] & 0x10 == 0 { continue; }
                let tbp = (st[1 + c] & 0x3fff) as u64;
                for (&fbp, _) in &fbs {
                    if tbp >= fbp * 32 && tbp < fbp * 32 + 0x400 {
                        let np = cap.prims.iter().filter(|p| p.2 as usize == i).count();
                        eprintln!("hw: state {i} samples target fbp {fbp:#x}: tbp {tbp:#x} psm {:#x} draws into fbp {:#x}, {np} prims, alpha {:#x}", (st[1 + c] >> 20) & 0x3f, st[29 + c] & 0x1ff, st[20 + c]);
                    }
                }
            }
            // DL_TEXPPM=i,j,..: textures i, j of the field as tex_<i>.ppm (level 0, RGB)
            if let Ok(v) = std::env::var("DL_TEXPPM") {
                for i in v.split(',').filter_map(|x| x.trim().parse::<usize>().ok()) {
                    if let Some(t) = cap.textures.get(i) {
                        let (w, h, px) = &t.levels[0];
                        let mut f = format!("P6
{w} {h}
255
").into_bytes();
                        for q in px.chunks(4) {
                            f.extend_from_slice(&q[..3]);
                        }
                        let _ = std::fs::write(format!("tex_{i}.ppm"), f);
                    }
                }
            }
            // DL_PRIMRANGE=a-b: prims a..b of the field: type, state, sampled texture (index, size, hash), tbp, screen box
            if let Some((a, b)) = std::env::var("DL_PRIMRANGE").ok().and_then(|v| v.split_once('-').map(|(x, y)| (x.parse::<usize>().unwrap_or(0), y.parse::<usize>().unwrap_or(0)))) {
                let mut hashes: std::collections::HashMap<i32, u64> = Default::default();
                for (i, (ty, vs, si)) in cap.prims.iter().enumerate() {
                    if i < a || i >= b {
                        continue;
                    }
                    let ti = cap.state_tex.get(*si as usize).copied().unwrap_or(-1);
                    let hsh = if ti >= 0 && (ti as usize) < cap.textures.len() {
                        *hashes.entry(ti).or_insert_with(|| {
                            let mut h = 0xcbf29ce484222325u64;
                            for byte in cap.textures[ti as usize].levels[0].2.iter() {
                                h = (h ^ *byte as u64).wrapping_mul(0x100000001b3);
                            }
                            h
                        })
                    } else {
                        0
                    };
                    let st = &cap.states[*si as usize];
                    let c = ((st[0] >> 9) & 1) as usize;
                    let tbp = hw::reg(st, 0x06 + c) & 0x3fff;
                    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
                    for v in vs.iter() {
                        let (x, y) = ((v.x as f32 - 28672.0) / 16.0, (v.y as f32 - 29440.0) / 16.0);
                        x0 = x0.min(x);
                        y0 = y0.min(y);
                        x1 = x1.max(x);
                        y1 = y1.max(y);
                    }
                    let dims = if ti >= 0 && (ti as usize) < cap.textures.len() { let l = &cap.textures[ti as usize].levels[0]; format!("{}x{}", l.0, l.1) } else { "-".into() };
                    eprintln!("primrange {i} ty {ty} nv {} si {si} tex {ti} {dims} hash {hsh:016x} tbp {tbp:#x} box {x0:.0},{y0:.0}-{x1:.0},{y1:.0}", vs.len());
                }
            }
            let mut hwr = hw::Hw::new().expect("no GPU");
            let t = std::time::Instant::now();
            let img = hwr.render(&cap, hw::Target { fbp: hfbp, fbw: hfbw, w: hw_w, h: hw_h }, Some(&hw_init), scale, true).unwrap();
            eprintln!("hw: {:?} in {:?}", hwr.stats, t.elapsed());
            for _ in 0..2 {
                let t = std::time::Instant::now();
                hwr.render(&cap, hw::Target { fbp: hfbp, fbw: hfbw, w: hw_w, h: hw_h }, Some(&hw_init), scale, true);
                eprintln!("hw again: build {:.1} tex {:.1} gpu {:.1} total {:?}", hwr.stats.ms_build, hwr.stats.ms_tex, hwr.stats.ms_gpu, t.elapsed());
            }
            // DL_HW_LIMITS=n1,n2,..: the field drawn again with only its first n prims each (hw_lim_<n>.ppm; with DL_HW_LIMIT)
            if let Ok(v) = std::env::var("DL_HW_LIMITS") {
                for n in v.split(',').filter_map(|x| x.trim().parse::<usize>().ok()) {
                    std::env::set_var("DL_HW_LIMIT", n.to_string());
                    let im = hwr.render(&cap, hw::Target { fbp: hfbp, fbw: hfbw, w: hw_w, h: hw_h }, Some(&hw_init), scale, true).unwrap();
                    let mut p = format!("P6\n{} {}\n255\n", hw_w * scale, hw_h * scale).into_bytes();
                    p.extend(im.iter().flat_map(|q| [q[0], q[1], q[2]]));
                    std::fs::write(format!("hw_lim_{n}.ppm"), p).unwrap();
                    // DL_HW_DUMPT=1bc,1dc: also the content of these other targets after the first n prims (hw_t<fbp>_<n>.ppm)
                    if let Ok(l) = std::env::var("DL_HW_DUMPT") {
                        for f in l.split(',').filter_map(|x| u32::from_str_radix(x.trim(), 16).ok()) {
                            if let Some((tw, th)) = hwr.target_dims(f) {
                                if let Some(px) = hwr.read_target(f, tw, th) {
                                    eprintln!("hw: target {f:#x} is {tw} x {th}");
                                    let mut p = format!("P6\n{tw} {th}\n255\n").into_bytes();
                                    p.extend(px.iter().flat_map(|q| [*q as u8, (q >> 8) as u8, (q >> 16) as u8]));
                                    std::fs::write(format!("hw_t{f:x}_{n}.ppm"), p).unwrap();
                                }
                            }
                        }
                    }
                }
                std::env::remove_var("DL_HW_LIMIT");
            }
            let (w, h) = (hw_w * scale, hw_h * scale);
            let mut ppm = format!("P6
{w} {h}
255
").into_bytes();
            ppm.extend(img.iter().flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write("hw_gpu.ppm", ppm).unwrap();
            if scale == 1 {
                let mut ppm = format!("P6
{w} {h}
255
").into_bytes();
                ppm.extend(soft.iter().flat_map(|p| [*p as u8, (p >> 8) as u8, (p >> 16) as u8]));
                std::fs::write("hw_soft.ppm", ppm).unwrap();
                let mut diff = format!("P6
{w} {h}
255
").into_bytes();
                let (mut same, mut near) = (0u32, 0u32);
                for (g, s) in img.iter().zip(&soft) {
                    let d = (0..3).map(|k| (g[k] as i32 - ((s >> (8 * k)) & 0xff) as i32).abs()).max().unwrap();
                    same += (d == 0) as u32;
                    near += (d <= 4) as u32;
                    let v = (d * 4).min(255) as u8;
                    diff.extend([v, v, v]);
                }
                std::fs::write("hw_diff.ppm", diff).unwrap();
                // alpha of both pictures as grey (GS alpha 0..255 shown x2, clamped): hw_alpha_gpu.ppm / hw_alpha_soft.ppm
                let mut ag = format!("P6\n{w} {h}\n255\n").into_bytes();
                let mut asf = ag.clone();
                for (g, s) in img.iter().zip(&soft) {
                    let a = (g[3] as u32 * 2).min(255) as u8;
                    ag.extend([a, a, a]);
                    let b = ((s >> 24) * 2).min(255) as u8;
                    asf.extend([b, b, b]);
                }
                std::fs::write("hw_alpha_gpu.ppm", ag).unwrap();
                std::fs::write("hw_alpha_soft.ppm", asf).unwrap();
                let tot = (w * h) as f32;
                eprintln!("hw diff: exact {:.1}%, within 4 {:.1}%", same as f32 * 100.0 / tot, near as f32 * 100.0 / tot);
            }
        }
        if let Some(cap) = gs.capture.take() {
            let mut kinds = [0u32; 8];
            for p in &cap.prims {
                kinds[p.0 as usize] += 1;
            }
            eprintln!("capture field {}: {} prims {:?}, {} states", n + 1, cap.prims.len(), kinds, cap.states.len());
            // DL_TEXDUMP=N: every distinct texture of field N on one contact sheet (tex_sheet.ppm, 128 px cells)
            if std::env::var("DL_TEXDUMP").ok().and_then(|v| v.parse::<u64>().ok()) == Some(n + 1) {
                let cells: Vec<usize> = (0..cap.textures.len()).collect();
                let cols = 16usize;
                let rows = cells.len().div_ceil(cols);
                let (sw, sh) = (cols * 128, rows * 128);
                let mut sheet = vec![40u8; sw * sh * 3];
                // DL_TEXLV=1: show mip level 1 (MIPTBP1 of the state that used the texture) instead of level 0
                let lvn: usize = std::env::var("DL_TEXLV").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                let lv1 = lvn > 0;
                let lv_px: Vec<(u32, u32, Vec<u8>)> = cap.textures.iter().map(|t| t.levels.get(lvn).cloned().unwrap_or((0, 0, Vec::new()))).collect();
                for (i, &ti) in cells.iter().enumerate() {
                    let (tw, th, px) = if lv1 && lv_px[ti].0 > 0 { (lv_px[ti].0, lv_px[ti].1, &lv_px[ti].2) } else { (cap.textures[ti].levels[0].0, cap.textures[ti].levels[0].1, &cap.textures[ti].levels[0].2) };
                    let (cx, cy) = ((i % cols) * 128, (i / cols) * 128);
                    for y in 0..128usize {
                        for x in 0..128usize {
                            let (sx, sy) = (x * tw as usize / 128, y * th as usize / 128);
                            let p = &px[(sy * tw as usize + sx) * 4..][..4];
                            let o = ((cy + y) * sw + cx + x) * 3;
                            sheet[o..o + 3].copy_from_slice(&p[..3]);
                        }
                    }
                }
                let mut f = format!("P6
{sw} {sh}
255
").into_bytes();
                f.extend_from_slice(&sheet);
                std::fs::write("tex_sheet.ppm", f).unwrap();
                eprintln!("texdump: {} decoded textures -> tex_sheet.ppm", cells.len());
                for ti in 0..60.min(cap.textures.len()) {
                    let t0 = cap.textures[ti].tex0;
                    let si = cap.state_tex.iter().position(|&t| t == ti as i32).unwrap();
                    let st = cap.states[si];
                    let np = cap.prims.iter().filter(|p| cap.state_tex[p.2 as usize] == ti as i32).count();
                    eprintln!("tex {ti}: tbp {:#x} tbw {} psm {:#x} tw {} th {} cbp {:#x} cpsm {} csm {} csa {} | st {:x?} prims {np}", t0 & 0x3fff, (t0 >> 14) & 0x3f, (t0 >> 20) & 0x3f, 1 << ((t0 >> 26) & 15), 1 << ((t0 >> 30) & 15), (t0 >> 37) & 0x3fff, (t0 >> 51) & 15, (t0 >> 55) & 1, (t0 >> 56) & 31, &st[..12]);
                }
            }
        }
        // DL_GSDUMP=N: write field N's GS qwords (u128 LE) + segment table (start, path, prog) for offline analysis
        if std::env::var("DL_GSDUMP").ok().and_then(|v| v.parse::<u64>().ok()) == Some(n + 1) {
            let b: Vec<u8> = f.qs.iter().flat_map(|q| q.to_le_bytes()).collect();
            std::fs::write("gs_field.bin", b).unwrap();
            let sg: String = f.segs.iter().map(|(s, p, g)| format!("{s} {p} {g}
")).collect();
            std::fs::write("gs_field_segs.txt", sg).unwrap();
        }
        let t2 = t.elapsed() - t1;
        unsafe { VU_NS += t1.as_nanos() as u64; GS_NS += t2.as_nanos() as u64; }
        n += 1;
        #[cfg(feature = "ee-trace")]
        if let Some((from, to)) = ee_window {
            if n == from {
                ee_oracle::ee_trace::start();
            }
            if n == to {
                eprintln!("ee trace fields {from}..{to}");
                ee_oracle::ee_trace::report();
            }
        }
        gsfull::gs::WFIELD.store(n, std::sync::atomic::Ordering::Relaxed);
        if let Some((a, b)) = fms {
            if n >= a && n <= b {
                let st = ee_oracle::INTERP_STEPS.load(std::sync::atomic::Ordering::Relaxed);
                eprintln!("fieldms {n}: {:.1} ms, {} k insns, {} k interp steps", fld_t.elapsed().as_secs_f64() * 1000.0, (cpu.icount - fld_i) / 1000, (st - fld_s) / 1000);
                fld_s = st;
            }
            fld_t = std::time::Instant::now();
            fld_i = cpu.icount;
        }
        if sfrom == Some(n) {
            win_sampler = Some(prof::Sampler::start());
        }
        if n == sto {
            if let Some(s) = win_sampler.take() {
                s.report(45);
            }
            std::process::exit(0);
        }
        // DL_PADLOG=file: replay a dl-play input record (18 bytes per field)
        if let Some(rec) = &padrec {
            let o = (n as usize - 1) * 18;
            if o + 18 <= rec.len() {
                let mut r = [0u8; 18];
                r.copy_from_slice(&rec[o..o + 18]);
                cpu.pad = Some(r);
            }
        }
        // DL_WATCH=addr: log that float every 10 frames (debugging)
        if let Ok(v) = std::env::var("DL_WATCH") {
            if n % 10 == 0 {
                let a = u32::from_str_radix(&v, 16).unwrap();
                eprintln!("watch frame {n}: {:#x} = {:.4}", a, f32::from_bits(cpu.mem.rd32(a)));
            }
        }
        // DL_PAD_AT=frame:buttons,rx,ry,lx,ly;frame:... switches the constant pad at those frames (debugging)
        if let Ok(v) = std::env::var("DL_PAD_AT") {
            for e in v.split(';') {
                let (fr, pad) = e.split_once(':').unwrap();
                if fr.parse::<u64>().unwrap() == n {
                    let f: Vec<u32> = pad.split(',').map(|x| u32::from_str_radix(x, 16).unwrap()).collect();
                    let nb = !(f[0] as u16);
                    let mut r = [0u8; 18];
                    r[0] = (nb >> 8) as u8;
                    r[1] = nb as u8;
                    r[2..6].copy_from_slice(&[f[1] as u8, f[2] as u8, f[3] as u8, f[4] as u8]);
                    cpu.pad = Some(r);
                    eprintln!("frame {n}: pad -> {pad}");
                }
            }
        }
        if n % every == 0 || n == frames {
            let pic = present(&mut gs, &f.crtc);
            let path = format!("{out}/f{n:04}.ppm");
            write_ppm(&path, pic.w, pic.h, &pic.rgba);
            eprintln!("frame {n}: {nj} jobs, {} qw, vu errors {}, picture {}x{} -> {path}", f.qs.len(), f.vu_errors, pic.w, pic.h);
        }
        if n >= frames {
            // DL_DUMP=addr,len,file: EE RAM bytes at the end (debugging)
            if let Ok(v) = std::env::var("DL_DUMP") {
                let p: Vec<&str> = v.split(',').collect();
                let (a, l) = (usize::from_str_radix(p[0], 16).unwrap(), usize::from_str_radix(p[1], 16).unwrap());
                std::fs::write(p[2], &cpu.mem.ram[a..a + l]).unwrap();
            }
            let a = &pipe.vu.aot;
            eprintln!("vu1 aot: native {} bails {} interp {}", a.native, a.bails, a.interp);
            if pipe.vu.aot_mode == gsfull::vu1::AotMode::Diff {
                eprintln!("vu1 aot diff: compared {} mismatches {}", a.compared, a.differed);
                for message in &pipe.vu.diff_log {
                    eprintln!("{message}");
                }
            }
            for ((id, pc), c) in a.bail_at.iter() {
                eprintln!("  prog {id} {} {:#x} x{c}", if pc & 0x8000_0000 != 0 { "entry" } else { "bail" }, pc & 0x7fff_ffff);
            }
            std::panic::resume_unwind(Box::new(Quit));
        }
        cpu.vblank();
    }));
    let t0 = std::time::Instant::now();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
        cpu.run_rec(4096);
        if let Some(s) = &cpu.stop {
            eprintln!("STOP: {s} at pc {:08x}", cpu.pc);
            break;
        }
    }));
    unsafe { eprintln!("vif+vu1 {:.1}s, gs raster {:.1}s", VU_NS as f64 / 1e9, GS_NS as f64 / 1e9); }
    eprintln!("vu0 interp {:.1}s in {} runs", ee_oracle::VU0_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9, ee_oracle::VU0_RUNS.load(std::sync::atomic::Ordering::Relaxed));
    { use std::sync::atomic::Ordering::Relaxed as R; eprintln!("rec: {} calls, {:.1}s, {}M insns inside | interpreter steps {}M", ee_oracle::REC_CALLS.load(R), ee_oracle::REC_NS.load(R) as f64 / 1e9, ee_oracle::REC_INSNS.load(R) / 1_000_000, ee_oracle::INTERP_STEPS.load(R) / 1_000_000); }
    {
        let r = ee_oracle::RUN_HIST.lock().unwrap();
        let mut v: Vec<_> = r.iter().map(|(k, n)| (*k, *n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        std::fs::write("run_hist.txt", v.iter().map(|(pc, n)| format!("{pc:08x} {n}
")).collect::<String>()).unwrap();
        let h = ee_oracle::SLOW_HIST.lock().unwrap();
        let mut v: Vec<_> = h.iter().map(|(k, n)| (*k, *n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        std::fs::write("slow_hist.txt", v.iter().map(|((pc, last, why), n)| format!("{pc:08x} {last:08x} {why} {n}
")).collect::<String>()).unwrap();
    }
    { let h = ee_oracle::INTERP_HIST.lock().unwrap(); let mut v: Vec<_> = h.iter().map(|(a, n)| (*a, *n)).collect(); v.sort_by(|a, b| b.1.cmp(&a.1)); std::fs::write("interp_hist.txt", v.iter().map(|(a, n)| format!("{a:08x} {n}
")).collect::<String>()).unwrap(); }
    { let h = ee_oracle::VU0_ENTRY_HIST.lock().unwrap(); let mut v: Vec<_> = h.iter().map(|(a, n)| (*a, *n)).collect(); v.sort(); std::fs::write("vu0_entries.txt", v.iter().map(|(a, n)| format!("{a:04x} {n}
")).collect::<String>()).unwrap(); }
    { let a = &cpu.vu0_aot; eprintln!("vu0 aot: native {} fallback {} noop {} | diff runs {} bad {} {:?}", a.n_native, a.n_fallback, a.n_noop, a.diff_runs, a.diff_bad, a.diff_msgs.iter().take(3).collect::<Vec<_>>()); }
    { let h = ee_oracle::VU0_IMG_HIST.lock().unwrap(); let mut v: Vec<_> = h.iter().map(|(k, n)| (*k, *n)).collect(); v.sort_by(|a, b| b.1.cmp(&a.1)); std::fs::write("vu0_img_hist.txt", v.iter().map(|((h, pc), n)| format!("{h:016x} {pc:04x} {n}
")).collect::<String>()).unwrap(); }
    eprintln!("done in {:.1}s, {} M insns", t0.elapsed().as_secs_f64(), cpu.icount / 1_000_000);
    if let Some(s) = sampler {
        s.report(45);
    }
}
