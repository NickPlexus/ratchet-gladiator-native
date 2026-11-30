use dlcore::gsfull::gs::Tex;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
};

pub(crate) type Levels = Vec<(u32, u32, Vec<u8>)>;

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
        let mut digest = Sha256::new();
        digest.update(b"gladiator-indexed-rgba-v1\0");
        for (w, h, rgba) in &original.levels {
            digest.update(w.to_le_bytes());
            digest.update(h.to_le_bytes());
            digest.update((rgba.len() as u32).to_le_bytes());
            digest.update(rgba);
        }
        self.0
            .get_key_value(&format!("{:x}", digest.finalize()))
            .map(|(key, path)| (key.as_str(), path.as_path()))
    }
}

pub(crate) fn load(path: &Path, original: &Tex, max_dimension: u32) -> Option<Levels> {
    match load_png(path, original, max_dimension) {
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

fn load_png(
    path: &Path,
    original: &Tex,
    max_dimension: u32,
) -> Result<Levels, Box<dyn std::error::Error>> {
    let (native_w, native_h, _) = original.levels[0];
    let mut decoder = png::Decoder::new(BufReader::new(File::open(path)?));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info()?;
    let (mut w, mut h) = (reader.info().width, reader.info().height);
    if w > max_dimension
        || h > max_dimension
        || ![2, 4]
            .into_iter()
            .any(|k| (w, h) == (native_w * k, native_h * k))
    {
        return Err("expected a PNG at 2x or 4x the native dimensions within the GPU limit".into());
    }
    if reader.info().animation_control.is_some() {
        return Err("animated PNGs are unsupported".into());
    }
    let mut decoded = vec![0; reader.output_buffer_size().ok_or("invalid PNG size")?];
    let info = reader.next_frame(&mut decoded)?;
    let channels = match info.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::Rgb => 3,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Grayscale => 1,
        png::ColorType::Indexed => return Err("PNG palette did not expand".into()),
    };
    let mut levels = Vec::with_capacity(original.levels.len());
    for (n, (nw, nh, source)) in original.levels.iter().enumerate() {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                if n == 0 {
                    let p = ((y * w + x) as usize) * channels;
                    let rgb = if channels >= 3 {
                        [decoded[p], decoded[p + 1], decoded[p + 2]]
                    } else {
                        [decoded[p]; 3]
                    };
                    rgba.extend(rgb);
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
