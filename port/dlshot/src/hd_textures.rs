use dlcore::gsfull::gs::Tex;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(crate) type Levels = Vec<(u32, u32, Vec<u8>)>;

struct Job {
    key: u64,
    path: PathBuf,
    original: Levels,
    max_dimension: u32,
    rect: Option<[u32; 4]>,
}

pub(crate) enum AsyncResult {
    Pending,
    Failed,
    Ready(Levels),
}

/// A bounded worker keeps file I/O, PNG decoding and composition off the render thread.
pub(crate) struct AsyncLoader {
    jobs: std::sync::mpsc::SyncSender<Job>,
    results: std::sync::mpsc::Receiver<(u64, Option<Levels>)>,
    pending: HashMap<u64, u64>,
    ready: HashMap<u64, Levels>,
    failed: HashSet<u64>,
    frame: u64,
    uploaded: usize,
}

impl AsyncLoader {
    pub(crate) fn new() -> Self {
        let (jobs, rx) = std::sync::mpsc::sync_channel::<Job>(4);
        let (tx, results) = std::sync::mpsc::channel();
        std::thread::Builder::new().name("hd-textures".into()).spawn(move || {
            let mut cache = PngCache::new();
            while let Ok(job) = rx.recv() {
                let result = cache.load(&job.path, &job.original, job.max_dimension, job.rect);
                if tx.send((job.key, result)).is_err() { break; }
            }
        }).expect("start HD texture worker");
        Self { jobs, results, pending: HashMap::new(), ready: HashMap::new(), failed: HashSet::new(), frame: 0, uploaded: 0 }
    }

    pub(crate) fn begin_frame(&mut self, frame: u64) {
        self.frame = frame;
        self.uploaded = 0;
        while let Ok((key, result)) = self.results.try_recv() {
            if !self.pending.contains_key(&key) { continue; }
            if let Some(levels) = result { self.ready.insert(key, levels); }
            else { self.pending.remove(&key); self.failed.insert(key); }
        }
        self.ready.retain(|key, _| {
            let keep = self.pending.get(key).is_some_and(|last| frame.saturating_sub(*last) <= 1);
            if !keep { self.pending.remove(key); }
            keep
        });
    }

    pub(crate) fn load(&mut self, key: u64, path: &Path, original: &Levels,
        max_dimension: u32, rect: Option<[u32; 4]>) -> AsyncResult {
        if self.failed.contains(&key) { return AsyncResult::Failed; }
        if let Some(levels) = self.ready.get(&key) {
            let size: usize = levels.iter().map(|(_, _, bytes)| bytes.len()).sum();
            if self.uploaded != 0 && self.uploaded.saturating_add(size) > 16 * 1024 * 1024 {
                if let Some(last) = self.pending.get_mut(&key) { *last = self.frame; }
                return AsyncResult::Pending;
            }
            self.uploaded = self.uploaded.saturating_add(size);
            self.pending.remove(&key);
            return AsyncResult::Ready(self.ready.remove(&key).unwrap());
        }
        if let Some(last) = self.pending.get_mut(&key) {
            *last = self.frame;
        } else if self.pending.len() < 4 {
            let job = Job { key, path: path.to_owned(), original: original.clone(), max_dimension, rect };
            if self.jobs.try_send(job).is_ok() { self.pending.insert(key, self.frame); }
        }
        AsyncResult::Pending
    }
}

#[cfg(test)]
mod async_tests {
    use super::*;

    fn loader() -> (AsyncLoader, std::sync::mpsc::Receiver<Job>, std::sync::mpsc::Sender<(u64, Option<Levels>)>) {
        let (jobs, rx) = std::sync::mpsc::sync_channel(4);
        let (tx, results) = std::sync::mpsc::channel();
        (AsyncLoader { jobs, results, pending: HashMap::new(), ready: HashMap::new(), failed: HashSet::new(), frame: 0, uploaded: 0 }, rx, tx)
    }

    #[test]
    fn invisible_result_frees_slot_and_can_be_requested_again() {
        let (mut loader, jobs, tx) = loader();
        loader.frame = 1;
        let original = vec![(1, 1, vec![0; 4])];
        assert!(matches!(loader.load(1, Path::new("x"), &original, 4096, None), AsyncResult::Pending));
        assert_eq!(jobs.try_recv().unwrap().key, 1);
        tx.send((1, Some(original.clone()))).unwrap();
        loader.begin_frame(3);
        assert!(loader.pending.is_empty() && loader.ready.is_empty());
        assert!(matches!(loader.load(1, Path::new("x"), &original, 4096, None), AsyncResult::Pending));
        assert_eq!(jobs.try_recv().unwrap().key, 1);
    }

    #[test]
    fn upload_budget_defers_visible_result_without_losing_it() {
        let (mut loader, _, _) = loader();
        let levels = vec![(1, 1, vec![1; 4])];
        loader.frame = 3;
        loader.pending.insert(1, 3);
        loader.ready.insert(1, levels.clone());
        loader.uploaded = 16 * 1024 * 1024 - 1;
        assert!(matches!(loader.load(1, Path::new("x"), &levels, 4096, None), AsyncResult::Pending));
        loader.begin_frame(4);
        assert!(matches!(loader.load(1, Path::new("x"), &levels, 4096, None), AsyncResult::Ready(_)));
    }

    #[test]
    fn failed_job_is_not_requeued() {
        let (mut loader, jobs, tx) = loader();
        let levels = vec![(1, 1, vec![0; 4])];
        loader.frame = 1;
        loader.load(1, Path::new("x"), &levels, 4096, None);
        jobs.try_recv().unwrap();
        tx.send((1, None)).unwrap();
        loader.begin_frame(2);
        assert!(matches!(loader.load(1, Path::new("x"), &levels, 4096, None), AsyncResult::Failed));
        assert!(jobs.try_recv().is_err());
    }

    #[test]
    fn worker_decodes_and_composes_replacement() {
        let path = std::env::temp_dir().join(format!("dl-hd-test-{}.png", std::process::id()));
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut encoder = png::Encoder::new(file, 2, 2);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.write_header().unwrap().write_image_data(&[200, 30, 40].repeat(4)).unwrap();
        }
        let original = vec![(2, 2, vec![0; 16])];
        let mut loader = AsyncLoader::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let mut frame = 0;
        loop {
            frame += 1;
            loader.begin_frame(frame);
            match loader.load(42, &path, &original, 4096, Some([0, 0, 2, 2])) {
                AsyncResult::Ready(levels) => { assert_eq!(&levels[0].2[..3], &[200, 30, 40]); break; }
                AsyncResult::Failed => panic!("replacement failed"),
                AsyncResult::Pending => assert!(std::time::Instant::now() < deadline),
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        std::fs::remove_file(path).unwrap();
    }
}

pub(crate) struct Pack(HashMap<String, PathBuf>);

impl Pack {
    pub(crate) fn from_env() -> Option<Self> {
        let dir = PathBuf::from(std::env::var_os("DL_HD_DIR")?);
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) => {
                eprintln!("HD textures: {}: {err}", dir.display());
                return None;
            }
        };
        let paths: HashMap<_, _> = entries
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                let stem = path.file_stem()?.to_str()?;
                (path.extension()?.to_str()? == "png"
                    && stem.len() == 64
                    && stem.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| (stem.to_ascii_lowercase(), path.clone()))
            })
            .collect();
        (!paths.is_empty()).then_some(Self(paths))
    }

    pub(crate) fn find(&self, original: &Tex) -> Option<(&str, &Path)> {
        if !matches!((original.tex0 >> 20) & 63, 0x13 | 0x14) || !original.clut.is_empty() {
            return None;
        }
        self.0
            .get_key_value(&content_key(&original.levels))
            .map(|(key, path)| (key.as_str(), path.as_path()))
    }
}

pub(crate) fn content_key(levels: &[(u32, u32, Vec<u8>)]) -> String {
    let mut digest = Sha256::new();
    digest.update(b"gladiator-indexed-rgba-v1\0");
    for (w, h, rgba) in levels {
        digest.update(w.to_le_bytes());
        digest.update(h.to_le_bytes());
        digest.update((rgba.len() as u32).to_le_bytes());
        digest.update(rgba);
    }
    format!("{:x}", digest.finalize())
}

const PNG_CACHE_BYTES: usize = 64 * 1024 * 1024;
const PNG_CACHE_ENTRIES: usize = 64;

struct DecodedPng {
    width: u32,
    height: u32,
    channels: usize,
    pixels: Vec<u8>,
}

/// Keep the decoded art across GS texture keys. The GS still supplies the alpha
/// and the pixels outside each replacement rectangle for every upload.
pub(crate) struct PngCache {
    entries: HashMap<PathBuf, (Arc<DecodedPng>, u64)>,
    bytes: usize,
    clock: u64,
    enabled: bool,
    trace: bool,
}

impl PngCache {
    pub(crate) fn new() -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            clock: 0,
            enabled: std::env::var_os("DL_HD_PNG_CACHE").is_none_or(|value| value != "0"),
            trace: std::env::var_os("DL_TRACE_SLOW_PRESENT").is_some_and(|value| value != "0"),
        }
    }

    fn get(&mut self, path: &Path) -> Result<Arc<DecodedPng>, Box<dyn std::error::Error>> {
        self.clock += 1;
        if let Some((png, last_used)) = self.entries.get_mut(path) {
            *last_used = self.clock;
            return Ok(Arc::clone(png));
        }

        let png = Arc::new(decode_png(path)?);
        if self.trace {
            eprintln!("HD textures: decoded {}", path.display());
        }
        let size = png.pixels.capacity();
        if self.enabled && size <= PNG_CACHE_BYTES {
            while self.bytes + size > PNG_CACHE_BYTES || self.entries.len() >= PNG_CACHE_ENTRIES {
                let oldest = self.entries.iter().min_by_key(|(_, (_, last_used))| *last_used)
                    .map(|(path, _)| path.clone()).expect("PNG cache is nonempty when over budget");
                let (removed, _) = self.entries.remove(&oldest).expect("oldest PNG still in cache");
                self.bytes -= removed.pixels.capacity();
            }
            self.entries.insert(path.to_owned(), (Arc::clone(&png), self.clock));
            self.bytes += size;
        }
        Ok(png)
    }

    pub(crate) fn load(
        &mut self,
        path: &Path,
        original: &[(u32, u32, Vec<u8>)],
        max_dimension: u32,
        rect: Option<[u32; 4]>,
    ) -> Option<Levels> {
        let loaded = self.get(path).and_then(|png| compose(&png, original, max_dimension, rect));
        match loaded {
            Ok(levels) => {
                eprintln!(
                    "HD textures: loaded {} ({}x{})",
                    path.display(),
                    levels[0].0,
                    levels[0].1
                );
                Some(levels)
            }
            Err(err) => {
                eprintln!("HD textures: {}: {err}", path.display());
                None
            }
        }
    }
}

fn decode_png(path: &Path) -> Result<DecodedPng, Box<dyn std::error::Error>> {
    let mut decoder = png::Decoder::new(BufReader::new(File::open(path)?));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info()?;
    let (width, height) = (reader.info().width, reader.info().height);
    if width > 4096 || height > 4096 {
        return Err("replacement PNG exceeds 4096 pixels on one axis".into());
    }
    if reader.info().animation_control.is_some() {
        return Err("animated PNGs are unsupported".into());
    }
    let mut pixels = vec![0; reader.output_buffer_size().ok_or("invalid PNG size")?];
    let info = reader.next_frame(&mut pixels)?;
    let channels = match info.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::Rgb => 3,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Grayscale => 1,
        png::ColorType::Indexed => return Err("PNG palette did not expand".into()),
    };
    Ok(DecodedPng { width, height, channels, pixels })
}

fn compose(
    png: &DecodedPng,
    original: &[(u32, u32, Vec<u8>)],
    max_dimension: u32,
    rect: Option<[u32; 4]>,
) -> Result<Levels, Box<dyn std::error::Error>> {
    let (native_w, native_h, _) = original[0];
    let (png_w, png_h) = (png.width, png.height);
    let [rx, ry, rw, rh] = rect.unwrap_or([0, 0, native_w, native_h]);
    let factor = if rect.is_some() {
        // Keep the original UV grid and bound VRAM use for oversized art.
        let desired = png_w.div_ceil(rw).max(png_h.div_ceil(rh));
        desired.min(4).min(max_dimension / native_w.max(native_h))
    } else {
        [2, 4]
            .into_iter()
            .find(|&k| {
                png_w <= max_dimension
                    && png_h <= max_dimension
                    && (png_w, png_h) == (native_w * k, native_h * k)
            })
            .ok_or("expected a PNG at 2x or 4x the native dimensions within the GPU limit")?
    };
    if factor == 0 {
        return Err("replacement texture exceeds the GPU limit".into());
    }
    let (mut w, mut h) = (native_w * factor, native_h * factor);
    let channels = png.channels;
    let decoded = &png.pixels;
    let pixel = |x, y| {
        let p = ((y * png_w + x) as usize) * channels;
        if channels >= 3 {
            [decoded[p], decoded[p + 1], decoded[p + 2]]
        } else {
            [decoded[p]; 3]
        }
    };
    let (left, top, width, height) = (rx * factor, ry * factor, rw * factor, rh * factor);
    let mut levels = Vec::with_capacity(original.len());
    // Hand-authored mip levels (fades, detail textures) differ from a box filter of the level above. Regenerating
    // them from the replacement would brighten distant surfaces, so from the first such level on the original
    // mip RGB is kept (nearest-upscaled to the replacement's grid).
    let mut authored_from = original.len();
    for n in 1..original.len() {
        let (pw, ph, prev) = &original[n - 1];
        let (nw, nh, cur) = &original[n];
        let mut diff = 0u64;
        for y in 0..*nh {
            for x in 0..*nw {
                for c in 0..3 {
                    let at = |a: u32, b: u32| prev[((b.min(*ph - 1) * *pw + a.min(*pw - 1)) * 4 + c) as usize] as u32;
                    let avg = (at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1) + 2) / 4;
                    diff += u64::from(avg.abs_diff(u32::from(cur[((y * *nw + x) * 4 + c) as usize])));
                }
            }
        }
        if diff > u64::from(*nw) * u64::from(*nh) * 3 * 6 {
            authored_from = n;
            break;
        }
    }
    for (n, (nw, nh, source)) in original.iter().enumerate() {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                if n == 0 {
                    if x < left || y < top || x >= left + width || y >= top + height {
                        let p = ((y / factor * *nw + x / factor) * 4) as usize;
                        rgba.extend_from_slice(&source[p..p + 3]);
                    } else if (width, height) == (png_w, png_h) {
                        rgba.extend(pixel(x - left, y - top));
                    } else {
                        let (dx, dy) = (x - left, y - top);
                        let (sx, sy) = (dx * png_w / width, dy * png_h / height);
                        let ex = ((dx + 1) * png_w / width).max(sx + 1);
                        let ey = ((dy + 1) * png_h / height).max(sy + 1);
                        let mut sum = [0u32; 3];
                        for py in sy..ey {
                            for px in sx..ex {
                                for (total, value) in sum.iter_mut().zip(pixel(px, py)) {
                                    *total += u32::from(value);
                                }
                            }
                        }
                        let count = (ex - sx) * (ey - sy);
                        rgba.extend(sum.map(|total| ((total + count / 2) / count) as u8));
                    }
                } else if n >= authored_from {
                    let p = (((y * *nh / h) * *nw + x * *nw / w) * 4) as usize;
                    rgba.extend_from_slice(&source[p..p + 3]);
                } else {
                    let (pw, ph, prev): &(u32, u32, Vec<u8>) = &levels[n - 1];
                    let coords = [
                        (2 * x, 2 * y),
                        (2 * x + 1, 2 * y),
                        (2 * x, 2 * y + 1),
                        (2 * x + 1, 2 * y + 1),
                    ];
                    for c in 0..3 {
                        let sum: u16 = coords
                            .iter()
                            .map(|&(a, b)| {
                                prev[((b.min(*ph - 1) * *pw + a.min(*pw - 1)) * 4 + c) as usize]
                                    as u16
                            })
                            .sum();
                        rgba.push(((sum + 2) / 4) as u8);
                    }
                }
                // Keep the native alpha at every GS texel, including at the generated mip levels.
                let native = (y * *nh / h) * *nw + x * *nw / w;
                rgba.push(source[(native * 4 + 3) as usize]);
            }
        }
        levels.push((w, h, rgba));
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
    }
    Ok(levels)
}
