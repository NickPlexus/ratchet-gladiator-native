//! PORT CHANGE (dl-shot DRAW-6): compiled shader bytecode kept on disk, so a second run never calls FXC/DXC for a
//! shader it compiled before. Off unless DL_SHADER_CACHE=1. Folder: DL_SHADER_CACHE_DIR, else %APPDATA%\Gladiator\shaders.
//! Size cap DL_SHADER_CACHE_MB (default 256): past it the oldest files go first.
//!
//! One file per shader, named by two 64-bit hashes of the key: format version, compiler identity (FXC or DXC and its DLL's
//! size and date, or DXC's version), compile settings, stage/shader model, entry point and the whole HLSL source (naga
//! writes it after pipeline overrides are applied, so the override constants are in it). The file repeats the key hashes
//! and length and carries a checksum of the bytecode: a file that does not match (cut short, damaged, another key) is
//! ignored and written again. Writes go to a temporary file renamed over the target.

use alloc::{format, string::String, vec::Vec};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const MAGIC: &[u8; 8] = b"DLSHADER";
/// Bump when the file layout or the key changes.
const VERSION: u32 = 1;
const HEADER: usize = 8 + 4 + 8 * 5;

pub(super) static HITS: AtomicU32 = AtomicU32::new(0);
pub(super) static MISSES: AtomicU32 = AtomicU32::new(0);
pub(super) static COMPILE_US: AtomicU64 = AtomicU64::new(0);
static TMP_SEQ: AtomicU32 = AtomicU32::new(0);

pub(super) struct DiskCache {
    dir: PathBuf,
    compiler: String,
    max_bytes: u64,
    total: parking_lot::Mutex<u64>,
    log: bool,
}

pub(super) struct Entry {
    path: PathBuf,
    h: (u64, u64),
    len: u64,
}

fn fnv1a(seed: u64, parts: &[&[u8]]) -> u64 {
    let mut h = seed;
    for p in parts {
        for &b in *p {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        // part separator, so ("ab", "c") and ("a", "bc") differ
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn sip(parts: &[&[u8]]) -> u64 {
    use core::hash::Hasher;
    #[allow(deprecated)]
    let mut s = core::hash::SipHasher::new_with_keys(0x646c_7368_6164_6572, 0x6472_6177_362d_3132);
    for p in parts {
        s.write(p);
        s.write_u8(0xff);
    }
    s.finish()
}

/// Size and modification time of the first of these files that exists ("?" when none does).
pub(super) fn file_id(paths: &[PathBuf]) -> String {
    for p in paths {
        if let Ok(m) = std::fs::metadata(p) {
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
            return format!("{} {} {}", p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), m.len(), t);
        }
    }
    String::from("?")
}

/// Where Windows' LoadLibrary("name") would most likely find the DLL, in its order: beside the exe, System32, then PATH.
pub(super) fn dll_candidates(name: &str) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) {
        v.push(d.join(name));
    }
    if let Some(root) = std::env::var_os("SystemRoot") {
        v.push(PathBuf::from(root).join("System32").join(name));
    }
    if let Some(path) = std::env::var_os("PATH") {
        v.extend(std::env::split_paths(&path).map(|d| d.join(name)));
    }
    v
}

impl DiskCache {
    pub(super) fn open(compiler: String) -> Option<DiskCache> {
        if !std::env::var_os("DL_SHADER_CACHE").is_some_and(|v| v == "1") {
            return None;
        }
        let dir = match std::env::var_os("DL_SHADER_CACHE_DIR") {
            Some(d) => PathBuf::from(d),
            None => PathBuf::from(std::env::var_os("APPDATA")?).join("Gladiator").join("shaders"),
        };
        std::fs::create_dir_all(&dir).ok()?;
        let max_bytes = std::env::var("DL_SHADER_CACHE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(256).max(1) << 20;
        let log = std::env::var_os("DL_SHADER_CACHE_LOG").is_some_and(|v| v != "0");
        let c = DiskCache { dir, compiler, max_bytes, total: parking_lot::Mutex::new(0), log };
        let total = c.trim(true);
        *c.total.lock() = total;
        eprintln!("shader cache: {} ({} KB, compiler {})", c.dir.display(), total >> 10, c.compiler);
        Some(c)
    }

    /// Sums the cache's files; over the cap, removes the oldest down to 3/4 of it. `stale_tmp`: also removes temporary files
    /// an earlier run left (older than an hour). Returns the bytes kept.
    fn trim(&self, stale_tmp: bool) -> u64 {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return 0 };
        let mut files = Vec::new();
        for e in rd.flatten() {
            let p = e.path();
            let Ok(m) = e.metadata() else { continue };
            let t = m.modified().unwrap_or(std::time::UNIX_EPOCH);
            match p.extension().and_then(|x| x.to_str()) {
                Some("bin") => files.push((t, m.len(), p)),
                Some("tmp") if stale_tmp && t.elapsed().is_ok_and(|a| a.as_secs() > 3600) => {
                    let _ = std::fs::remove_file(&p);
                }
                _ => {}
            }
        }
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        if total > self.max_bytes {
            files.sort_by_key(|f| f.0);
            for (_, len, p) in &files {
                if total <= self.max_bytes / 4 * 3 {
                    break;
                }
                if std::fs::remove_file(p).is_ok() {
                    total -= len;
                }
            }
        }
        total
    }

    pub(super) fn entry(&self, settings: &str, full_stage: &str, entry_point: &str, source: &str) -> Entry {
        let ver = VERSION.to_le_bytes();
        let parts: [&[u8]; 6] = [&ver, self.compiler.as_bytes(), settings.as_bytes(), full_stage.as_bytes(), entry_point.as_bytes(), source.as_bytes()];
        let h = (fnv1a(0xcbf2_9ce4_8422_2325, &parts), sip(&parts));
        let len = parts.iter().map(|p| p.len() as u64).sum();
        Entry { path: self.dir.join(format!("{:016x}{:016x}.bin", h.0, h.1)), h, len }
    }

    pub(super) fn get(&self, e: &Entry) -> Option<Vec<u8>> {
        let data = std::fs::read(&e.path).ok()?;
        let ok = (|| {
            let u64_at = |o: usize| -> Option<u64> { Some(u64::from_le_bytes(data.get(o..o + 8)?.try_into().ok()?)) };
            if data.get(..8)? != MAGIC || u32::from_le_bytes(data.get(8..12)?.try_into().ok()?) != VERSION {
                return None;
            }
            let [h0, h1, len, n, sum]: [Option<u64>; 5] = core::array::from_fn(|i| u64_at(12 + 8 * i));
            let body = data.get(HEADER..)?;
            (h0? == e.h.0 && h1? == e.h.1 && len? == e.len && n? == body.len() as u64 && !body.is_empty() && sum? == fnv1a(7, &[body])).then_some(())
        })();
        if ok.is_none() {
            if self.log {
                eprintln!("shader cache: {} does not match its key, compiling again", e.path.display());
            }
            return None;
        }
        HITS.fetch_add(1, Ordering::Relaxed);
        Some(data[HEADER..].to_vec())
    }

    pub(super) fn put(&self, e: &Entry, body: &[u8], compile_ms: f64) {
        let misses = MISSES.fetch_add(1, Ordering::Relaxed) + 1;
        COMPILE_US.fetch_add((compile_ms * 1000.0) as u64, Ordering::Relaxed);
        eprintln!("shader cache: compiled in {compile_ms:.1} ms ({misses} compiled, {} from disk this run)", HITS.load(Ordering::Relaxed));
        if body.is_empty() {
            return;
        }
        let mut data = Vec::with_capacity(HEADER + body.len());
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&VERSION.to_le_bytes());
        for v in [e.h.0, e.h.1, e.len, body.len() as u64, fnv1a(7, &[body])] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        data.extend_from_slice(body);
        let tmp = e.path.with_extension(format!("{}.{}.tmp", std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed)));
        let written = std::fs::write(&tmp, &data).and_then(|_| std::fs::rename(&tmp, &e.path));
        if let Err(err) = written {
            let _ = std::fs::remove_file(&tmp);
            if self.log {
                eprintln!("shader cache: {}: {err}", e.path.display());
            }
            return;
        }
        let over = {
            let mut t = self.total.lock();
            *t += data.len() as u64;
            *t > self.max_bytes
        };
        if over {
            let kept = self.trim(false);
            *self.total.lock() = kept;
        }
    }
}
