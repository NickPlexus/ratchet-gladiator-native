//! Hero skin pass (path B): draws the replacement hero model (dlshot hero_skin.rs projects it into GS window
//! coordinates) into the main target after the field's draws, depth-tested against the scene's GS depth.
//!
//! Colour is written in GS units like every draw (rgb 0..255 in the Rgba16Float target, alpha 1.0 = 0x80), depth as
//! the GS Z / 2^24 with GREATER_EQUAL (the game's reverse depth). Textures are uploaded once with a box-filtered mip
//! chain; the vertex buffer is rebuilt every field.

use super::*;

/// One field's hero geometry: per submesh (texture index, vertices [x, y, z, w, u, v, shade], triangle indices).
/// x / y are GS window pixels (before XYOFFSET), z is 24-bit GS depth and w is clip-space W.
pub struct HeroFrame {
    pub subs: Vec<(u32, Vec<[f32; 7]>, std::sync::Arc<Vec<u32>>)>,
    /// XYOFFSET of the main context in pixels (1792 / 1824 in this game).
    pub ofx: f32,
    pub ofy: f32,
}

pub struct HeroPass {
    pipe: wgpu::RenderPipeline,
    groups: Vec<wgpu::BindGroup>,
    samples: u32,
}

const SHADER: &str = r#"
struct VIn { @location(0) pos: vec4<f32>, @location(1) uv: vec2<f32>, @location(2) shade: f32 };
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) shade: f32 };
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@vertex fn vs(v: VIn) -> VOut {
    var o: VOut;
    o.pos = vec4<f32>(v.pos.x, -v.pos.y, v.pos.z, v.pos.w);
    o.uv = v.uv;
    o.shade = v.shade;
    return o;
}
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    let c = textureSample(t, s, v.uv);
    // texture alpha 0 = emissive (no lighting)
    return vec4<f32>(c.rgb * 255.0 * mix(1.0, v.shade, c.a), 1.0);
}
"#;

impl HeroPass {
    /// `textures`: (width, height, RGBA8) per texture index.
    pub fn new(dev: &wgpu::Device, q: &wgpu::Queue, samples: u32, textures: &[(u32, u32, Vec<u8>)]) -> HeroPass {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hero skin"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero skin"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero skin"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipe = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hero skin"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 28,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x2, 2 => Float32],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24PlusStencil8,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            multiview_mask: None,
            cache: None,
        });
        let sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hero skin"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let groups = textures
            .iter()
            .map(|(w, h, rgba)| {
                let levels = 32 - (*w.max(h)).leading_zeros();
                let tex = dev.create_texture(&wgpu::TextureDescriptor {
                    label: Some("hero skin texture"),
                    size: wgpu::Extent3d { width: *w, height: *h, depth_or_array_layers: 1 },
                    mip_level_count: levels,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm, // GS units are gamma space: no sRGB decode
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let (mut lw, mut lh, mut level) = (*w, *h, rgba.clone());
                for m in 0..levels {
                    q.write_texture(
                        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: m, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        &level,
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lw * 4), rows_per_image: Some(lh) },
                        wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
                    );
                    if lw == 1 && lh == 1 {
                        break;
                    }
                    let (nw, nh) = ((lw / 2).max(1), (lh / 2).max(1));
                    let mut next = vec![0u8; (nw * nh * 4) as usize];
                    for y in 0..nh {
                        for x in 0..nw {
                            for c in 0..4 {
                                let at = |xx: u32, yy: u32| level[((yy.min(lh - 1) * lw + xx.min(lw - 1)) * 4 + c) as usize] as u32;
                                next[((y * nw + x) * 4 + c) as usize] = ((at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1) + 2) / 4) as u8;
                            }
                        }
                    }
                    (lw, lh, level) = (nw, nh, next);
                }
                let view = tex.create_view(&Default::default());
                dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hero skin"),
                    layout: &bgl,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) }],
                })
            })
            .collect();
        HeroPass { pipe, groups, samples }
    }

    /// Records the hero into target `tg` (scale `pscale`, `gw` x `gh` pixels).
    pub(crate) fn draw(&self, dev: &wgpu::Device, enc: &mut wgpu::CommandEncoder, tg: &Tg, pscale: u32, frame: &HeroFrame) {
        let (gw, gh) = (tg.w as f32, tg.h as f32);
        // DL_HERO_ZBIAS: GS Z units added to the hero's depth (bigger = nearer), a diagnostic for depth fights
        static ZBIAS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let zbias = *ZBIAS.get_or_init(|| std::env::var("DL_HERO_ZBIAS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0));
        let ps = pscale as f32;
        let mut verts: Vec<f32> = Vec::new();
        let mut idx: Vec<u32> = Vec::new();
        let mut ranges = Vec::new();
        for (tex, vs, ix) in &frame.subs {
            let base = (verts.len() / 7) as u32;
            let mut valid = Vec::with_capacity(vs.len());
            for v in vs {
                let px = (v[0] - frame.ofx) * ps + 0.5;
                let py = (v[1] - frame.ofy) * ps + 0.5;
                let w = v[3];
                let z = (v[2] + zbias) / 16_777_216.0;
                let vertex = [(px * 2.0 / gw - 1.0) * w, (py * 2.0 / gh - 1.0) * w, z * w, w, v[4], v[5], v[6]];
                valid.push(w != 0.0 && vertex.iter().all(|component| component.is_finite()));
                verts.extend_from_slice(&vertex);
            }
            let first = idx.len() as u32;
            for triangle in ix.chunks_exact(3) {
                if triangle.iter().all(|&i| valid.get(i as usize) == Some(&true)) {
                    idx.extend(triangle.iter().map(|i| i + base));
                }
            }
            ranges.push((*tex as usize, first, idx.len() as u32));
        }
        if idx.is_empty() {
            return;
        }
        use wgpu::util::DeviceExt;
        let vb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hero skin vertices"), contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::VERTEX });
        let ib = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hero skin indices"), contents: bytemuck::cast_slice(&idx), usage: wgpu::BufferUsages::INDEX });
        let (view, resolve) = match (&tg.ms_color_view, self.samples > 1) {
            (Some(ms), true) => (ms, Some(&tg.color_view)),
            _ => (&tg.color_view, None),
        };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hero skin"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: resolve, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &tg.depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipe);
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        for (tex, a, b) in ranges {
            if let Some(g) = self.groups.get(tex) {
                pass.set_bind_group(0, g, &[]);
                pass.draw_indexed(a..b, 0, 0..1);
            }
        }
    }
}
