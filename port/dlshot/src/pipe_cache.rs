//! GPU pipeline warm-up (DL_PIPE_CACHE=0 turns it off; windowed play only, dl-shot never): the fixed-function states (`Key`)
//! met in play are kept in a list on disk and compiled again on a background thread when the renderer opens, so a state met
//! before no longer stalls a field while its pipeline compiles (TASK.md ЗАДАЧА 4).
//!
//! On DX12 wgpu-hal 30.0.1 has no real pipeline cache (`create_pipeline_cache` makes an empty object), so the list is the
//! whole cache there. On Vulkan a `wgpu::PipelineCache` (the driver's compiled pipelines) is kept besides it, after
//! Tools/ratchet3-pc-remaster port/uya/src/pipelines.rs (GPL-3.0-or-later): one file per adapter key, written through .part.
//!
//! The list file (`keys.txt`) holds no adapter details, so a list made on one PC (an installer's) works on any other: a
//! header line with the format version, then one `Key` per line. A file that does not parse is ignored whole.

use super::Key;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

const HEADER: &str = "dl-pipes 1";
/// More lines than this = not our file.
const MAX_KEYS: usize = 4096;

pub(crate) fn enabled() -> bool {
    !std::env::var_os("DL_PIPE_CACHE").is_some_and(|v| v == "0")
}

/// DL_PIPE_CACHE_DIR, else %APPDATA%\Gladiator\pipelines.
fn dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("DL_PIPE_CACHE_DIR") {
        return Some(d.into());
    }
    std::env::var_os("APPDATA").map(|d| PathBuf::from(d).join("Gladiator").join("pipelines"))
}

fn key_line(k: &Key) -> String {
    let blend = match k.blend {
        Some((a, b, c, d)) => format!("{a}.{b}.{c}.{d}"),
        None => "-".into(),
    };
    format!("{blend} {} {} {} {} {} {}", k.shadow_count as u8, k.ztst, k.zw as u8, k.mask, k.date, k.samples)
}

fn parse_line(line: &str) -> Option<Key> {
    let f: Vec<&str> = line.split_whitespace().collect();
    let [blend, sc, ztst, zw, mask, date, samples] = f[..] else { return None };
    let blend = if blend == "-" {
        None
    } else {
        let v: Vec<u8> = blend.split('.').map(|s| s.parse().ok()).collect::<Option<_>>()?;
        let [a, b, c, d] = v[..] else { return None };
        (a <= 3 && b <= 3 && c <= 3 && d <= 3).then_some(Some((a, b, c, d)))?
    };
    let flag = |s: &str| match s {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    };
    let (ztst, mask, date, samples) = (ztst.parse::<u8>().ok()?, mask.parse::<u8>().ok()?, date.parse::<u8>().ok()?, samples.parse::<u32>().ok()?);
    (ztst <= 3 && mask <= 15 && date <= 2 && matches!(samples, 1 | 2 | 4 | 8 | 16))
        .then_some(Key { blend, shadow_count: flag(sc)?, ztst, zw: flag(zw)?, mask, date, samples })
}

/// The list in `text`; None when the header or any line is wrong.
pub(crate) fn parse(text: &str) -> Option<Vec<Key>> {
    let mut lines = text.lines();
    if lines.next()?.trim() != HEADER {
        return None;
    }
    let keys: Vec<Key> = lines.filter(|l| !l.trim().is_empty()).map(parse_line).collect::<Option<_>>()?;
    (keys.len() <= MAX_KEYS).then_some(keys)
}

pub(crate) fn format(keys: &[Key]) -> String {
    let mut lines: Vec<String> = keys.iter().map(key_line).collect();
    lines.sort();
    let mut s = String::from(HEADER);
    s.push('\n');
    for l in lines {
        s.push_str(&l);
        s.push('\n');
    }
    s
}

/// Written beside the file and moved over it: a cut-short write never leaves half a file.
fn write_atomic(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = path.with_extension("part");
    std::fs::write(&part, data)?;
    std::fs::rename(&part, path)
}

/// Whether the device should be asked for `Features::PIPELINE_CACHE` (Vulkan with the feature only).
pub(crate) fn wants_driver_cache(ad: &wgpu::Adapter) -> bool {
    enabled() && ad.get_info().backend == wgpu::Backend::Vulkan && ad.features().contains(wgpu::Features::PIPELINE_CACHE)
}

/// What the renderer needs to compile a `Key` (on any thread: wgpu's handles are shared).
#[derive(Clone)]
pub(crate) struct Builder {
    pub dev: wgpu::Device,
    pub layout: wgpu::PipelineLayout,
    pub module: wgpu::ShaderModule,
    pub anisotropy: f64,
    pub cache: Option<wgpu::PipelineCache>,
}

pub(crate) struct Warm {
    /// Every state met or listed (written back with the new ones).
    keys: HashSet<Key>,
    dirty: bool,
    last_save: Instant,
    path: Option<PathBuf>,
    /// Vulkan's driver cache and its file.
    driver: Option<(wgpu::PipelineCache, PathBuf)>,
    rx: Option<Receiver<(Key, wgpu::RenderPipeline, f64)>>,
    started: Instant,
    warmed: u32,
    warm_ms: f64,
    warm_max: f64,
    /// Fields drawn while the warm-up ran and the longest wait between two of them: whether the compiles held up the frames.
    polls: u32,
    last_poll: Option<Instant>,
    poll_gap: f64,
}

impl Warm {
    pub(crate) fn cache(&self) -> Option<&wgpu::PipelineCache> {
        self.driver.as_ref().map(|d| &d.0)
    }

    /// Reads the list (and on Vulkan the driver cache) and starts compiling the listed states of this run's sample count on a
    /// background thread. `build` compiles one state.
    pub(crate) fn start(dev: &wgpu::Device, ad: &wgpu::Adapter, samples: u32, mut b: Builder, build: fn(&Builder, Key) -> wgpu::RenderPipeline) -> Warm {
        let dir = dir();
        let path = dir.as_ref().map(|d| d.join("keys.txt"));
        let listed = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok());
        let keys: Vec<Key> = match listed.as_deref().map(parse) {
            Some(Some(k)) => k,
            Some(None) => {
                eprintln!("hw pipelines: {} is not a pipeline list; ignored", path.as_ref().unwrap().display());
                Vec::new()
            }
            None => Vec::new(),
        };
        let driver = (dir.is_some() && dev.features().contains(wgpu::Features::PIPELINE_CACHE)).then(|| {
            let info = ad.get_info();
            let name = wgpu::util::pipeline_cache_key(&info)?;
            let file = dir.as_ref()?.join(format!("{name}.bin"));
            let data = std::fs::read(&file).unwrap_or_default();
            // SAFETY: the data is what `get_data` wrote for an adapter of the same key (or nothing); wgpu checks its header
            // against the device and driver and starts the cache empty when it does not match (`fallback`).
            let cache = unsafe { dev.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("hw pipelines"), data: (!data.is_empty()).then_some(&data[..]), fallback: true }) };
            eprintln!("hw pipelines: driver cache {} ({} bytes)", file.display(), data.len());
            Some((cache, file))
        }).flatten();
        b.cache = driver.as_ref().map(|d| d.0.clone());
        // the window's targets use the run's sample count, off-screen targets 1
        let todo: Vec<Key> = keys.iter().copied().filter(|k| k.samples == samples || k.samples == 1).collect();
        eprintln!("hw pipelines: {} listed, {} to warm ({}x MSAA) in the background", keys.len(), todo.len(), samples);
        let (tx, rx) = std::sync::mpsc::channel();
        let spawned = !todo.is_empty() && std::thread::Builder::new().name("pipe-warm".into()).spawn(move || {
            for k in todo {
                let t = Instant::now();
                let p = build(&b, k);
                if tx.send((k, p, t.elapsed().as_secs_f64() * 1000.0)).is_err() {
                    return;
                }
            }
        }).is_ok();
        Warm { keys: keys.into_iter().collect(), dirty: false, last_save: Instant::now(), path, driver, rx: spawned.then_some(rx), started: Instant::now(), warmed: 0, warm_ms: 0.0, warm_max: 0.0, polls: 0, last_poll: None, poll_gap: 0.0 }
    }

    /// Once per field on the render thread: takes the pipelines compiled meanwhile (`insert` keeps a state the field
    /// compiled itself), and every few seconds writes the list (and the driver cache) back when it grew.
    pub(crate) fn poll(&mut self, mut insert: impl FnMut(Key, wgpu::RenderPipeline)) {
        if let Some(rx) = &self.rx {
            let now = Instant::now();
            if let Some(last) = self.last_poll.replace(now) {
                self.poll_gap = self.poll_gap.max((now - last).as_secs_f64() * 1000.0);
            }
            self.polls += 1;
            loop {
                match rx.try_recv() {
                    Ok((k, p, ms)) => {
                        insert(k, p);
                        self.warmed += 1;
                        self.warm_ms += ms;
                        self.warm_max = self.warm_max.max(ms);
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        eprintln!("hw pipelines: warmed {} in {:.0} ms wall, {:.0} ms compiling (slowest {:.1} ms); {} fields drawn meanwhile, longest gap {:.1} ms",
                            self.warmed, self.started.elapsed().as_secs_f64() * 1000.0, self.warm_ms, self.warm_max, self.polls, self.poll_gap);
                        self.rx = None;
                        self.dirty |= self.driver.is_some();
                        break;
                    }
                }
            }
        }
        if self.dirty && self.last_save.elapsed().as_secs() >= 5 {
            self.dirty = false;
            self.last_save = Instant::now();
            let list = self.path.clone().map(|p| (p, format(&self.keys.iter().copied().collect::<Vec<_>>())));
            let driver = self.driver.clone();
            let _ = std::thread::Builder::new().name("pipe-save".into()).spawn(move || {
                if let Some((p, text)) = list {
                    if let Err(e) = write_atomic(&p, text.as_bytes()) {
                        eprintln!("hw pipelines: {}: {e}", p.display());
                    }
                }
                if let Some((cache, file)) = driver {
                    if let Some(data) = cache.get_data() {
                        if let Err(e) = write_atomic(&file, &data) {
                            eprintln!("hw pipelines: {}: {e}", file.display());
                        }
                    }
                }
            });
        }
    }

    /// A state compiled during play: listed for the next start.
    pub(crate) fn met(&mut self, k: Key) {
        self.dirty |= self.keys.insert(k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_round_trip_and_rejects() {
        let keys = vec![
            Key { blend: None, shadow_count: false, ztst: 1, zw: true, mask: 15, date: 0, samples: 8 },
            Key { blend: Some((0, 1, 0, 1)), shadow_count: true, ztst: 2, zw: false, mask: 7, date: 2, samples: 1 },
        ];
        let text = format(&keys);
        let mut back = parse(&text).unwrap();
        back.sort_by_key(key_line);
        let mut want = keys.clone();
        want.sort_by_key(key_line);
        assert_eq!(back, want);
        assert!(parse("dl-pipes 2\n- 0 1 1 15 0 8\n").is_none());
        assert!(parse(&(text.clone() + "- 0 1 1 15 0 3\n")).is_none());
        assert!(parse(&(text + "garbage\n")).is_none());
        assert_eq!(parse("dl-pipes 1\n").unwrap().len(), 0);
    }

    /// Whether compiling pipelines on the warm-up thread holds up the render thread's device work (a clear pass, submit and
    /// wait, as a field does). Needs a GPU: cargo test -p dlhw --lib pipe_cache -- --ignored --nocapture
    #[test]
    #[ignore]
    fn warm_up_leaves_the_render_thread_running() {
        let hw = crate::Hw::new().expect("a GPU");
        let b = Builder { dev: hw.dev.clone(), layout: hw.layout.clone(), module: hw.module.clone(), anisotropy: hw.anisotropy, cache: None };
        let mut keys = Vec::new();
        for blend in [None, Some((0, 1, 0, 1)), Some((0, 2, 0, 1)), Some((1, 0, 0, 0))] {
            for ztst in 0..4 {
                for zw in [false, true] {
                    for mask in [15, 7] {
                        keys.push(Key { blend, shadow_count: false, ztst, zw, mask, date: 0, samples: hw.samples });
                    }
                }
            }
        }
        let tex = hw.dev.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 256, height: 256, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] });
        let view = tex.create_view(&Default::default());
        let frame = || {
            let t = Instant::now();
            let mut enc = hw.dev.create_command_encoder(&Default::default());
            drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], ..Default::default() }));
            hw.q.submit([enc.finish()]);
            hw.dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            t.elapsed().as_secs_f64() * 1000.0
        };
        let quiet = (0..200).map(|_| frame()).fold(0.0, f64::max);
        let started = Instant::now();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut slowest = 0.0f64;
            for k in keys {
                let t = Instant::now();
                std::hint::black_box(super::super::build_pipeline(&b, k));
                slowest = slowest.max(t.elapsed().as_secs_f64() * 1000.0);
            }
            tx.send(slowest).unwrap();
        });
        let (mut frames, mut worst) = (0u32, 0.0f64);
        let slowest = loop {
            if let Ok(s) = rx.try_recv() {
                break s;
            }
            worst = worst.max(frame());
            frames += 1;
        };
        worker.join().unwrap();
        let total = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!("warm-up test: 64 pipelines in {total:.0} ms (slowest {slowest:.1} ms); {frames} frames meanwhile, worst {worst:.2} ms (alone {quiet:.2} ms)");
        assert!(frames > 0 && worst < slowest.max(20.0), "the render thread waited for the compiles");
    }
}
