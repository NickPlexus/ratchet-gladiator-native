//! RELIGHT-1 (27.12): soft shadows, screen-space ambient occlusion over the GS depth (TASK REMASTER-1, stage 2, points 1-2).
//!
//! The algorithm is fs_ao of the RC3 remaster (Tools/ratchet3-pc-remaster, port/uya/src/ao.rs, GPL-3.0), moved to what this
//! renderer has: GS triangles already projected, the depth buffer = GS Z / 2^24 (bigger = nearer). Distance along the view
//! axis w = 2^24 / (Z + 480) on every level checked (TASK.md "Находки для этапа 2"), the focal length in pixels from the
//! field's world -> clip matrix (hero_skin::camera_snapshot), the centre from the scene's XYOFFSET. Normal from the nearer
//! depth neighbour on each axis. AO at half size (one value per 2 x 2 block, made at its first pixel, with its w beside it),
//! 8 / 16 points of the hemisphere, radius 60 units held to 120 px of an 832-line frame, a point closer than PLANE units
//! to the pixel's plane is not an occluder (floor seams on L13), then a 5 x 5 box over the values of about the pixel's
//! own depth (5 % of w) multiplies the colour (alpha kept: the glow pass reads it). Faded out from w 6000 to 10000 (a
//! step of Z is w^2 / 2^24 units there: false shade on far flat ground), so the sky and the far city drop out too.
//! Drawn after the last depth-writing world draw (hw.rs hero_at), before effects and the HUD.

use super::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// DL_RELIGHT=0/1/2: off / 8 points / 16 points; the F7 menu changes it on the fly (u32::MAX = not read yet).
static MODE: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn mode() -> u32 {
    let m = MODE.load(Relaxed);
    if m != u32::MAX {
        return m;
    }
    let m = std::env::var("DL_RELIGHT").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(2);
    MODE.store(m, Relaxed);
    m
}

pub fn set_mode(m: u32) {
    MODE.store(m.min(2), Relaxed);
}

const RADIUS: f32 = 60.0;
/// Reach held to this many pixels of an 832-line frame (close-ups in cutscenes).
const MAX_PX_832: f32 = 120.0;
/// Nikita's choice (23.12): between "medium" 1.0 and "strong" 1.9.
const STRENGTH: f32 = 1.45;
const FADE: [f32; 2] = [6000.0, 10000.0];
const PLANE: f32 = 2.5;

/// One field's camera: focal length in GS pixels (x, y) per unit of w.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub focal: [f32; 2],
}

/// From the field's world -> clip matrix (row vectors, hero_pass.rs): GS X = 2048 + 1024 x / w, Y = 2048 + 832 y / w.
pub fn frame(vp: &[[f32; 4]; 4]) -> Option<Frame> {
    let col = |c: usize| (vp[0][c] * vp[0][c] + vp[1][c] * vp[1][c] + vp[2][c] * vp[2][c]).sqrt();
    let w = col(3);
    let focal = [1024.0 * col(0) / w, 832.0 * col(1) / w];
    focal.iter().all(|f| f.is_finite() && (20.0..20000.0).contains(f)).then_some(Frame { focal })
}

/// The field's camera from the level's own addresses (dlshot dbg_menu::hero_addrs: menu flag = matrix - 0x690, Doc 27.12;
/// hero_skin::camera_snapshot checks the station's flag, which is not 0 on L6 / L15): None while a menu is up or the
/// matrix is not a perspective world -> clip (a big w translation).
pub fn camera(ram: &[u8], menu_flag: usize, view_proj: usize) -> Option<Frame> {
    let rd = |a: usize| ram.get(a..a + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    if rd(menu_flag)? != 0 {
        return None;
    }
    let m: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| rd(view_proj + 16 * r + 4 * c).map_or(f32::NAN, f32::from_bits)));
    (m.iter().flatten().all(|v| v.is_finite()) && m[3][3].abs() >= 100.0).then(|| frame(&m)).flatten()
}

/// DL_RELIGHT_VIEW=depth|normal|ao: the pass's inputs instead of the picture.
fn view() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DL_RELIGHT_VIEW").as_deref() {
        Ok("depth") => 1,
        Ok("normal") => 2,
        Ok("ao") => 3,
        _ => 0,
    })
}

/// DL_RELIGHT_DEPTH=near: the nearest of the MSAA samples instead of sample 0.
fn depth_near() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DL_RELIGHT_DEPTH").is_ok_and(|v| v == "near"))
}

const SHADER: &str = include_str!("relight.wgsl");

pub struct RelightPass {
    ao_pipe: wgpu::RenderPipeline,
    apply_pipe: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    /// half-size target (w, h, view)
    half: Option<(u32, u32, wgpu::TextureView)>,
    /// 1x1 stand-in for the half texture while it is the target
    blank: wgpu::TextureView,
    /// a copy of the picture so far when no resolved snapshot holds it (w, h, texture, view)
    copy: Option<(u32, u32, wgpu::Texture, wgpu::TextureView)>,
}

impl RelightPass {
    pub fn new(dev: &wgpu::Device, samples: u32) -> RelightPass {
        let ms = samples > 1;
        let near = if ms && depth_near() {
            "for (var i = 1; i < i32(textureNumSamples(zt)); i = i + 1) { d = max(d, textureLoad(zt, c, i)); }"
        } else {
            ""
        };
        // DL_RELIGHT_WGSL=<file>: the shader from that file instead of the built-in one (tuning without a rebuild)
        let text = std::env::var("DL_RELIGHT_WGSL").ok().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_else(|| SHADER.to_string());
        let src = text.replace("DEPTH_TYPE", if ms { "texture_depth_multisampled_2d" } else { "texture_depth_2d" }).replace("NEAREST", near);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("relight"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("relight"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: ms }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("relight"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipe = |entry: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>, mask: wgpu::ColorWrites, count: u32| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relight"),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: mask })] }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState { count, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        let ao_pipe = pipe("fs_ao", wgpu::TextureFormat::Rg16Float, None, wgpu::ColorWrites::ALL, 1);
        // colour = picture * shade; alpha untouched
        let multiply = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let apply_pipe = pipe("fs_apply", wgpu::TextureFormat::Rgba16Float, (view() == 0).then_some(multiply), wgpu::ColorWrites::COLOR, samples);
        let blank = Self::half_tex(dev, 1, 1);
        RelightPass { ao_pipe, apply_pipe, bgl, half: None, blank, copy: None }
    }

    fn half_tex(dev: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
        dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("relight half"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
    }

    /// Records the occlusion into target tg (scale pscale; ofs = the scene's XYOFFSET in GS pixels): two passes. snapshot:
    /// the resolved picture so far when hw.rs left it in a resolve snapshot (else it is in tg.color and is copied).
    pub(crate) fn draw(&mut self, dev: &wgpu::Device, enc: &mut wgpu::CommandEncoder, tg: &Tg, pscale: u32, frame: &Frame, ofs: (f32, f32), snapshot: Option<&wgpu::TextureView>) {
        let (hw_, hh) = (tg.w.div_ceil(2), tg.h.div_ceil(2));
        if self.half.as_ref().is_none_or(|h| (h.0, h.1) != (hw_, hh)) {
            self.half = Some((hw_, hh, Self::half_tex(dev, hw_, hh)));
        }
        if snapshot.is_none() {
            if self.copy.as_ref().is_none_or(|c| (c.0, c.1) != (tg.w, tg.h)) {
                let t = dev.create_texture(&wgpu::TextureDescriptor {
                    label: Some("relight picture"),
                    size: wgpu::Extent3d { width: tg.w, height: tg.h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let v = t.create_view(&Default::default());
                self.copy = Some((tg.w, tg.h, t, v));
            }
            let c = self.copy.as_ref().unwrap();
            enc.copy_texture_to_texture(tg.color.as_image_copy(), c.2.as_image_copy(), wgpu::Extent3d { width: tg.w, height: tg.h, depth_or_array_layers: 1 });
        }
        let cur = snapshot.unwrap_or_else(|| &self.copy.as_ref().unwrap().3);
        let half = &self.half.as_ref().unwrap().2;
        let s = pscale as f32;
        let points = if mode() >= 2 { 16.0 } else { 8.0 };
        let u: [[f32; 4]; 5] = [
            [frame.focal[0] * s, frame.focal[1] * s, (2048.0 - ofs.0) * s + 0.5, (2048.0 - ofs.1) * s + 0.5],
            [tg.w as f32, tg.h as f32, hw_ as f32, hh as f32],
            [RADIUS, MAX_PX_832 * tg.h as f32 / 832.0, STRENGTH, points],
            [FADE[0], FADE[1], PLANE, depth_near() as u32 as f32],
            [view() as f32, 0.0, 0.0, 0.0],
        ];
        use wgpu::util::DeviceExt;
        let ub = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("relight"), contents: bytemuck::cast_slice(&u), usage: wgpu::BufferUsages::UNIFORM });
        let bg = |aot: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("relight"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tg.depth_only_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(aot) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(cur) },
                ],
            })
        };
        let (bg_ao, bg_apply) = (bg(&self.blank), bg(half));
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("relight ao"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: half, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ao_pipe);
            pass.set_bind_group(0, &bg_ao, &[]);
            pass.draw(0..3, 0..1);
        }
        let (view, resolve) = match &tg.ms_color_view {
            Some(ms) => (ms, Some(&tg.color_view)),
            None => (&tg.color_view, None),
        };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relight apply"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: resolve, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.apply_pipe);
        pass.set_bind_group(0, &bg_apply, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl Hw {
    /// The soft shadows into target fbp (hw.rs render, right after the scene's last depth-writing draw and the hero).
    /// flush submits what was recorded so far (DL_RELIGHT_TIME). False: no such target.
    pub(crate) fn relight_draw(&mut self, enc: &mut wgpu::CommandEncoder, flush: &mut dyn FnMut(&wgpu::Queue, wgpu::CommandEncoder), fbp: u32, pscale: u32, rl: &Frame, ofs: (f32, f32), snapshot: Option<usize>) -> bool {
        let Some(tg) = self.targets.get(&fbp) else { return false };
        let timed = timing_file().is_some();
        if timed {
            let e = std::mem::replace(enc, self.dev.create_command_encoder(&Default::default()));
            flush(&self.q, e);
            let _ = self.dev.poll(wgpu::PollType::wait_indefinitely());
        }
        let t0 = std::time::Instant::now();
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Relaxed) % 1800 == 0 {
            eprintln!("relight: focal {:?} xyoffset {ofs:?} target {}x{} scale {pscale} msaa {}", rl.focal, tg.w, tg.h, self.samples);
        }
        let rp = self.relight_pass.get_or_insert_with(|| RelightPass::new(&self.dev, self.samples));
        let snap = snapshot.and_then(|s| tg.resolve_snapshots.as_ref().map(|r| &r[s].0));
        rp.draw(&self.dev, enc, tg, pscale, rl, ofs, snap);
        if timed {
            let e = std::mem::replace(enc, self.dev.create_command_encoder(&Default::default()));
            flush(&self.q, e);
            let _ = self.dev.poll(wgpu::PollType::wait_indefinitely());
            note_ms(t0.elapsed().as_secs_f32() * 1e3, tg.w, tg.h, self.samples);
        }
        self.stats.passes += 2;
        true
    }
}

/// DL_RELIGHT_TIME=<file>: the pass's GPU time (the queue drained before and after it), averaged per 120 fields into the file.
pub fn timing_file() -> Option<&'static str> {
    static F: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("DL_RELIGHT_TIME").ok().filter(|v| !v.is_empty())).as_deref()
}

pub fn note_ms(ms: f32, w: u32, h: u32, samples: u32) {
    static ACC: std::sync::Mutex<(f64, u32, f32)> = std::sync::Mutex::new((0.0, 0, 0.0));
    let Some(path) = timing_file() else { return };
    let Ok(mut a) = ACC.lock() else { return };
    a.0 += ms as f64;
    a.1 += 1;
    a.2 = a.2.max(ms);
    if a.1 == 120 {
        use std::io::Write as _;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "relight mode {} ({} points) {}x{} msaa {}: avg {:.3} ms, max {:.3} ms over {} fields", mode(), if mode() >= 2 { 16 } else { 8 }, w, h, samples, a.0 / a.1 as f64, a.2, a.1);
        }
        *a = (0.0, 0, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Focal length from a camera looking down +y with a 0.44 x-scale (hub-like): 1024 * 0.44 GS pixels.
    #[test]
    fn focal_from_matrix() {
        let vp = [[0.44, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.55, 0.0, 0.0], [0.0, 0.0, -2.0, 500.0]];
        let f = frame(&vp).unwrap().focal;
        assert!((f[0] - 450.56).abs() < 0.01 && (f[1] - 457.6).abs() < 0.01, "{f:?}");
        assert!(frame(&[[0.0; 4]; 4]).is_none());
    }

    /// The shader and both pipelines build (no MSAA and MSAA) on this machine's GPU; skipped without one.
    #[test]
    fn relight_pass_builds() {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(ad) = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: None, force_fallback_adapter: false, apply_limit_buckets: false })) else {
            eprintln!("relight test: no adapter, skipped");
            return;
        };
        let (dev, _q) = pollster::block_on(ad.request_device(&Default::default())).expect("device");
        for samples in [1, 4] {
            let scopes = gpu_scopes(&dev);
            let _pass = RelightPass::new(&dev, samples);
            assert_eq!(finish_gpu_scopes(scopes), None, "samples {samples}");
        }
    }
}
