//! Sampling profiler (dl-shot DL_SAMPLE=1): a thread suspends the main thread every millisecond, records its RIP,
//! resumes it; at the end the addresses are named through dbghelp and the top functions printed.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use windows_sys::Win32::Foundation::{DuplicateHandle, DUPLICATE_SAME_ACCESS, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, SymFromAddr, SymInitialize, CONTEXT, SYMBOL_INFO};
use windows_sys::Win32::System::Diagnostics::Debug::{SymGetLineFromAddr64, SymGetOptions, SymSetOptions, IMAGEHLP_LINE64, SYMOPT_LOAD_LINES};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, ResumeThread, SuspendThread};

pub struct Sampler {
    stop: Arc<AtomicBool>,
    rips: Arc<Mutex<Vec<u64>>>,
    stacks: Arc<Mutex<Vec<(u64, Vec<u8>)>>>,
    join: Option<std::thread::JoinHandle<()>>,
}

#[repr(C, align(16))]
struct Ctx(CONTEXT);

impl Sampler {
    pub fn start() -> Sampler {
        let mut th: HANDLE = std::ptr::null_mut();
        unsafe { DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &mut th, 0, 0, DUPLICATE_SAME_ACCESS) };
        Self::start_handle(th as usize)
    }

    /// Samples the thread of this process whose name (std::thread::Builder::name) is `name`.
    pub fn start_named(name: &str) -> Option<Sampler> {
        use windows_sys::Win32::System::Diagnostics::ToolHelp::*;
        use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetThreadDescription, OpenThread};
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            let mut e: THREADENTRY32 = std::mem::zeroed();
            e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
            let pid = GetCurrentProcessId();
            let mut ok = Thread32First(snap, &mut e) != 0;
            while ok {
                if e.th32OwnerProcessID == pid {
                    // THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION
                    let h = OpenThread(0x0002 | 0x0008 | 0x0800, 0, e.th32ThreadID);
                    if !h.is_null() {
                        let mut d: *mut u16 = std::ptr::null_mut();
                        if GetThreadDescription(h, &mut d) >= 0 && !d.is_null() {
                            let mut n = 0;
                            while *d.add(n) != 0 {
                                n += 1;
                            }
                            let got = String::from_utf16_lossy(std::slice::from_raw_parts(d, n));
                            if got == name {
                                return Some(Self::start_handle(h as usize));
                            }
                        }
                    }
                }
                ok = Thread32Next(snap, &mut e) != 0;
            }
        }
        None
    }

    fn start_handle(th: usize) -> Sampler {
        let stop = Arc::new(AtomicBool::new(false));
        let rips = Arc::new(Mutex::new(Vec::new()));
        let stacks: Arc<Mutex<Vec<(u64, Vec<u8>)>>> = Arc::new(Mutex::new(Vec::new()));
        let (s, r, st) = (stop.clone(), rips.clone(), stacks.clone());
        let join = std::thread::spawn(move || {
            let th = th as HANDLE;
            while !s.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(1));
                unsafe {
                    if SuspendThread(th) == u32::MAX {
                        continue;
                    }
                    let mut c: Ctx = std::mem::zeroed();
                    c.0.ContextFlags = 0x0010_0001; // CONTEXT_AMD64 | CONTEXT_CONTROL
                    if GetThreadContext(th, &mut c.0) != 0 {
                        r.lock().unwrap().push(c.0.Rip);
                        // the top of the stack of every sample: where a wait was entered from is found in it (report)
                        let sp = c.0.Rsp as *const u8;
                        let mut buf = vec![0u8; 1536];
                        std::ptr::copy_nonoverlapping(sp, buf.as_mut_ptr(), buf.len());
                        st.lock().unwrap().push((c.0.Rip, buf));
                    }
                    ResumeThread(th);
                }
            }
        });
        Sampler { stop, rips, stacks, join: Some(join) }
    }

    pub fn report(mut self, top: usize) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        let rips = std::mem::take(&mut *self.rips.lock().unwrap());
        let proc = unsafe { GetCurrentProcess() };
        let dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned())).unwrap_or_default();
        let dirz = std::ffi::CString::new(dir).unwrap();
        let detail = std::env::var_os("DL_SAMPLE_DETAIL").is_some_and(|value| value == "1");
        if detail {
            unsafe { SymSetOptions(SymGetOptions() | SYMOPT_LOAD_LINES) };
        }
        unsafe { SymInitialize(proc, dirz.as_ptr() as *const u8, 1) };
        let mut by: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
        let mut cache: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
        for &rip in &rips {
            let name = cache
                .entry(rip)
                .or_insert_with(|| unsafe {
                    let mut buf = vec![0u8; std::mem::size_of::<SYMBOL_INFO>() + 512];
                    let si = buf.as_mut_ptr() as *mut SYMBOL_INFO;
                    (*si).SizeOfStruct = std::mem::size_of::<SYMBOL_INFO>() as u32;
                    (*si).MaxNameLen = 500;
                    let mut disp = 0u64;
                    if SymFromAddr(proc, rip, &mut disp, si) != 0 {
                        let n = std::slice::from_raw_parts((*si).Name.as_ptr() as *const u8, (*si).NameLen as usize);
                        let name = String::from_utf8_lossy(n);
                        if !detail {
                            return name.into_owned();
                        }
                        let mut line: IMAGEHLP_LINE64 = std::mem::zeroed();
                        line.SizeOfStruct = std::mem::size_of::<IMAGEHLP_LINE64>() as u32;
                        let mut line_disp = 0;
                        if SymGetLineFromAddr64(proc, rip, &mut line_disp, &mut line) != 0 && !line.FileName.is_null() {
                            let file = std::ffi::CStr::from_ptr(line.FileName.cast()).to_string_lossy();
                            let short = file.rsplit(['\\', '/']).next().unwrap_or(&file);
                            format!("{name} {short}:{}", line.LineNumber)
                        } else {
                            format!("{name}+{disp:#x}")
                        }
                    } else {
                        format!("?{rip:#x}")
                    }
                })
                .clone();
            *by.entry(name).or_insert(0) += 1;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        let tot = rips.len().max(1) as f64;
        eprintln!("profile: {} samples", rips.len());
        for (n, c) in v.iter().take(top) {
            eprintln!("{:5.1}% {:6} {}", *c as f64 * 100.0 / tot, c, n);
        }
        // who sits in the waits: the first return address of our own code found on the stack of each sample in a Zw*/Nt*/Wait*
        let stacks = std::mem::take(&mut *self.stacks.lock().unwrap());
        let mut by_wait: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
        let mut ncache: std::collections::HashMap<u64, Option<String>> = std::collections::HashMap::new();
        let resolve = |addr: u64| -> Option<String> {
            unsafe {
                let mut buf = vec![0u8; std::mem::size_of::<SYMBOL_INFO>() + 512];
                let si = buf.as_mut_ptr() as *mut SYMBOL_INFO;
                (*si).SizeOfStruct = std::mem::size_of::<SYMBOL_INFO>() as u32;
                (*si).MaxNameLen = 500;
                let mut disp = 0u64;
                if SymFromAddr(proc, addr, &mut disp, si) != 0 {
                    let n = std::slice::from_raw_parts((*si).Name.as_ptr() as *const u8, (*si).NameLen as usize);
                    Some(String::from_utf8_lossy(n).into_owned())
                } else {
                    None
                }
            }
        };
        for (rip, bytes) in &stacks {
            let here = resolve(*rip).unwrap_or_default();
            if !(here.starts_with("Zw") || here.starts_with("Nt") || here.contains("Wait") || here.contains("Sleep")) {
                continue;
            }
            for w in bytes.chunks_exact(8) {
                let a = u64::from_le_bytes(w.try_into().unwrap());
                if a < 0x1_0000 {
                    continue;
                }
                let n = ncache.entry(a).or_insert_with(|| resolve(a)).clone();
                if let Some(n) = n {
                    if n.contains("ee_oracle") || n.contains("dlcore") || n.contains("dl_shot") || n.contains("dl_play") || n.contains("rec_") || n.contains("iop989") {
                        *by_wait.entry(n).or_insert(0) += 1;
                        break;
                    }
                }
            }
        }
        let mut w: Vec<_> = by_wait.into_iter().collect();
        w.sort_by(|a, b| b.1.cmp(&a.1));
        eprintln!("waits entered from:");
        for (n, c) in w.iter().take(12) {
            eprintln!("{:6} {}", c, n);
        }
    }
}
