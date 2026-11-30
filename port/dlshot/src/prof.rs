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
    join: Option<std::thread::JoinHandle<()>>,
}

#[repr(C, align(16))]
struct Ctx(CONTEXT);

impl Sampler {
    pub fn start() -> Sampler {
        let mut th: HANDLE = std::ptr::null_mut();
        unsafe { DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &mut th, 0, 0, DUPLICATE_SAME_ACCESS) };
        let th = th as usize;
        let stop = Arc::new(AtomicBool::new(false));
        let rips = Arc::new(Mutex::new(Vec::new()));
        let (s, r) = (stop.clone(), rips.clone());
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
                    }
                    ResumeThread(th);
                }
            }
        });
        Sampler { stop, rips, join: Some(join) }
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
    }
}
