//! Hero skin pass (path B): draws the replacement hero model (dlshot hero_skin.rs skins it into world space) into the main
//! target after the field's draws, depth-tested against the scene's GS depth.
//!
//! The vertex shader projects like the moby VU1 program: clip = [world, 1] . VP (row vectors), GS X = 2048 + 1024 x/w,
//! Y = 2048 + 832 y/w, Z = 8388112.5 - 8388079.5 z/w (bigger = nearer), then the target's XYOFFSET and scale. Depth is the
//! GS Z / 2^24 with GREATER_EQUAL (the game's reverse depth). Colour is written in GS units (rgb 0..255 in the Rgba16Float
//! target). SKIN-RA-1 material (run_watch/hero_b/skinrender.py): the mat map (normal x / y, gloss, metal) with tangents from
//! screen derivatives, the level's main light, emissive = 1 - texture alpha (not shaded), skin / eye / hair lighting, shell
//! fur (one draw per layer). Textures come with their mip chains (hero_skin::mip_chain).

use super::*;

/// One submesh this field: texture index, material kind (hero_skin KIND_*), world vertices (13 floats: position, normal,
/// uv, fur comb, fur length, fur ao), triangle indices, and for an eye its centre, gaze and the head's up (world).
pub struct HeroSub {
    pub tex: u32,
    pub kind: u32,
    pub verts: Vec<[f32; 13]>,
    pub idx: std::sync::Arc<Vec<u32>>,
    pub eye: Option<[[f32; 3]; 3]>,
}

/// One field's hero.
pub struct HeroFrame {
    /// which uploaded asset (set_hero_textures) the textures come from
    pub asset: usize,
    pub subs: Vec<HeroSub>,
    /// world -> clip (row vectors) and the camera position
    pub vp: [[f32; 4]; 4],
    pub eye: [f32; 3],
    /// direction to the main light and its colour (1.0 = full)
    pub light_dir: [f32; 3],
    pub light_col: [f32; 3],
    /// fur shell layers this field (0: the fur is drawn as skin only)
    pub fur_layers: u32,
    /// XYOFFSET of the main context in pixels (1792 / 1824 in this game).
    pub ofx: f32,
    pub ofy: f32,
}

/// A texture and its mip chain (RGBA8, level 0 first).
pub type MipTex = (u32, u32, Vec<Vec<u8>>);

pub struct HeroPass {
    pipe: wgpu::RenderPipeline,
    groups: Vec<wgpu::BindGroup>,
    has_mat: Vec<bool>,
    ubgl: wgpu::BindGroupLayout,
    samples: u32,
}

const SLOT: u64 = 256;

const SHADER: &str = r#"
struct P {
    vp0: vec4<f32>, vp1: vec4<f32>, vp2: vec4<f32>, vp3: vec4<f32>,
    eye: vec4<f32>,
    ldir: vec4<f32>,
    lcol: vec4<f32>,
    view: vec4<f32>,   // ofx, ofy, pixel scale, z bias
    size: vec4<f32>,   // target w, h, fur layer h (0 = surface), kind
    ectr: vec4<f32>,   // eye centre, has mat map
    efwd: vec4<f32>,
    eup: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: P;
@group(1) @binding(0) var t: texture_2d<f32>;
@group(1) @binding(1) var mt: texture_2d<f32>;
@group(1) @binding(2) var s: sampler;

struct VIn { @location(0) pos: vec3<f32>, @location(1) n: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) comb: vec3<f32>, @location(4) fur: vec2<f32> };
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) wp: vec3<f32>,
    @location(2) n: vec3<f32>,
    @location(3) comb: vec3<f32>,
    @location(4) fur: vec2<f32>,
};

@vertex fn vs(v: VIn) -> VOut {
    var p = v.pos;
    let h = u.size.z;
    if (h > 0.0) {
        let lay = v.comb * 0.95 * pow(h, 1.5) + vec3<f32>(0.0, 0.0, -0.12) * h * h;
        p = p + (v.n * h * (1.0 - 0.3 * h) + lay) * v.fur.x;
    }
    let c = p.x * u.vp0 + p.y * u.vp1 + p.z * u.vp2 + u.vp3;
    let gx = 2048.0 + 1024.0 * c.x / c.w;
    let gy = 2048.0 + 832.0 * c.y / c.w;
    let gz = 8388112.5 - 8388079.5 * c.z / c.w;
    let px = (gx - u.view.x) * u.view.z + 0.5;
    let py = (gy - u.view.y) * u.view.z + 0.5;
    var o: VOut;
    o.pos = vec4<f32>((px * 2.0 / u.size.x - 1.0) * c.w, -(py * 2.0 / u.size.y - 1.0) * c.w, (gz + u.view.w) / 16777216.0 * c.w, c.w);
    o.uv = v.uv;
    o.wp = p;
    o.n = v.n;
    o.comb = v.comb;
    o.fur = v.fur;
    return o;
}

fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn hash(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453); }

// armour / cap: GGX highlight, sky reflection, metal (skinrender.py light)
fn light_pbr(base: vec3<f32>, n: vec3<f32>, e: vec3<f32>, l: vec3<f32>, lc: vec3<f32>, up: vec3<f32>, gloss: f32, metal: f32, ao: f32) -> vec3<f32> {
    let nl = sat(dot(n, l));
    let nv = clamp(dot(n, e), 0.02, 1.0);
    let hv = normalize(l + e);
    let a = max((1.0 - gloss) * (1.0 - gloss), 0.02);
    let nh = sat(dot(n, hv));
    let dd = nh * nh * (a * a - 1.0) + 1.0;
    let D = a * a / (3.14159265 * dd * dd);
    let k = (2.0 - gloss) * (2.0 - gloss) / 8.0;
    let G = 1.0 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k)) / 4.0;
    let f0 = vec3<f32>(0.04 * (1.0 - metal)) + base * metal;
    let F = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - sat(dot(e, hv)), 5.0);
    let r = 2.0 * dot(n, e) * n - e;
    let sky = sat(0.5 + 0.5 * dot(r, up));
    let env = (0.10 + 0.75 * pow(sky, 1.0 + 5.0 * gloss)) * ao;
    let Fe = f0 + (max(vec3<f32>(gloss), f0) - f0) * pow(1.0 - nv, 5.0);
    let amb = (0.38 + 0.22 * dot(n, up)) * ao;
    let soft = mix(vec3<f32>(1.0), lc, 0.5);
    return base * (1.0 - metal) * (amb * soft + nl * 0.95 * lc) + D * G * F * nl * 2.6 * lc + env * Fe * 1.1 * soft + base * metal * 0.12;
}

// skin: soft wrap, red reaches further into the shadow
fn light_skin(c: vec3<f32>, n: vec3<f32>, e: vec3<f32>, l: vec3<f32>, lc: vec3<f32>, up: vec3<f32>, ao: f32) -> vec3<f32> {
    let d = dot(n, l);
    let w = vec3<f32>(0.55, 0.28, 0.18);
    let dif = pow(clamp((vec3<f32>(d) + w) / (vec3<f32>(1.0) + w), vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.3));
    let amb = (0.42 + 0.20 * dot(n, up)) * vec3<f32>(1.0, 0.98, 1.02) * mix(vec3<f32>(1.0), lc, 0.5);
    let hv = normalize(l + e);
    let nh = sat(dot(n, hv));
    let f = 0.04 + 0.96 * pow(1.0 - sat(dot(n, e)), 5.0);
    return c * (amb * ao + 1.05 * dif * lc) + 0.30 * pow(nh, 38.0) * lc + vec3<f32>(0.10 * f);
}

// Kajiya-Kay strands
fn lobe(t: vec3<f32>, n: vec3<f32>, sh: f32, hv: vec3<f32>, ex: f32) -> f32 {
    let q = dot(normalize(t + n * sh), hv);
    return pow(sqrt(sat(1.0 - q * q)), ex);
}
fn light_hair(c: vec3<f32>, n: vec3<f32>, tt: vec3<f32>, e: vec3<f32>, l: vec3<f32>, lc: vec3<f32>, back: vec3<f32>, up: vec3<f32>, h: f32, ao: f32, rnd: f32) -> vec3<f32> {
    let sh = pow(sat(dot(n, l) * 0.5 + 0.5), 1.5);
    let tl = dot(tt, l);
    let dif = sqrt(sat(1.0 - tl * tl));
    let hv = normalize(l + e);
    let occ = (0.48 + 0.52 * pow(h, 0.8)) * ao;
    let amb = (0.46 + 0.22 * dot(n, up)) * occ;
    let rim = pow(1.0 - sat(abs(dot(n, e))), 2.5) * sat(dot(n, back) * 0.5 + 0.6);
    let spec = (lobe(tt, n, -0.10 + 0.15 * (rnd - 0.5), hv, 70.0) * 0.10 + lobe(tt, n, 0.18, hv, 18.0) * 0.30 * pow(c, vec3<f32>(0.6))) * sh * h;
    return c * (amb * mix(vec3<f32>(1.0), lc, 0.5) + 1.15 * dif * sh * occ * lc) + spec * lc + rim * h * 0.40 * pow(c, vec3<f32>(0.55));
}

// wet eyeball: lids shade, darker rim, a sharp window of the key light
fn light_eye(c0: vec3<f32>, p: vec3<f32>, n: vec3<f32>, e: vec3<f32>, l: vec3<f32>, up: vec3<f32>, ctr: vec3<f32>, fwd: vec3<f32>) -> vec3<f32> {
    let d = normalize(p - ctr);
    let side = degrees(acos(clamp(dot(d, fwd), -1.0, 1.0)));
    let lid = 1.0 - 0.62 * smoothstep(0.10, 0.62, dot(d, up));
    let edge = 1.0 - 0.55 * smoothstep(24.0, 62.0, side);
    let nl = sat(dot(n, l) * 0.6 + 0.4);
    var c = c0 * vec3<f32>(0.97, 0.93, 0.90);
    if (side < 26.0) { c = c0 * 1.75; }
    let col = c * (0.42 + 0.72 * nl) * lid * edge;
    let r = 2.0 * dot(n, e) * n - e;
    let key = smoothstep(0.972, 0.982, dot(r, normalize(e * 1.9 + l)));
    let fr = 0.03 + 0.97 * pow(1.0 - sat(dot(n, e)), 5.0);
    return col + vec3<f32>(1.5 * key + 0.22 * fr * lid);
}

@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    let kind = u32(u.size.w + 0.5);
    let h = u.size.z;
    let c = textureSample(t, s, v.uv);
    let m = textureSample(mt, s, v.uv);
    let dp1 = dpdx(v.wp);
    let dp2 = dpdy(v.wp);
    let du1 = dpdx(v.uv);
    let du2 = dpdy(v.uv);
    let grade = vec3<f32>(1.24, 0.97, 1.45);
    var n = normalize(v.n);
    let e = normalize(u.eye.xyz - v.wp);
    let l = normalize(u.ldir.xyz);
    let lc = u.lcol.rgb;
    let up = vec3<f32>(0.0, 0.0, 1.0);
    let base = pow(c.rgb, vec3<f32>(2.2));
    // tangents from the screen derivatives (the solve skinrender.py tangents() does per triangle)
    let det = du1.x * du2.y - du2.x * du1.y;
    var tg = vec3<f32>(0.0);
    var bt = vec3<f32>(0.0);
    let mapped = u.ectr.w > 0.5 && abs(det) > 1e-14;
    if (mapped) {
        tg = (dp1 * du2.y - dp2 * du1.y) / det;
        bt = (dp2 * du1.x - dp1 * du2.x) / det;
        tg = tg - n * dot(n, tg);
        bt = bt - n * dot(n, bt);
        tg = tg * inverseSqrt(max(dot(tg, tg), 1e-20));
        bt = bt * inverseSqrt(max(dot(bt, bt), 1e-20));
    }
    let nm = (m.xy * 255.0 - vec2<f32>(128.0)) / 127.0;
    var rgb = vec3<f32>(0.0);
    if (h > 0.0) {
        // fur shell: strands in cells of the uv, thinning towards the tips (skinrender.py)
        let g = v.uv * 460.0;
        let ce = floor(g);
        let r1 = hash(ce);
        let r2 = hash(ce + vec2<f32>(0.0, 91.0));
        let r3 = hash(ce + vec2<f32>(37.0, 0.0));
        let clump = hash(floor(ce / 7.0) + vec2<f32>(200.0, 0.0));
        let dist = length(g - ce - vec2<f32>(0.3) - 0.4 * vec2<f32>(r2, r3));
        if (dist >= 0.60 * (1.0 - pow(h, 1.4) * 0.85) || r1 * 0.8 + clump * 0.2 <= h * 0.80 || v.fur.x < 1e-4) {
            discard;
        }
        let hc = base * grade * (0.72 + 0.45 * h) * (0.80 + 0.28 * r1 + 0.16 * clump) * 1.25;
        let tt = normalize(n * (1.05 - 0.6 * h) + v.comb * (0.5 + h));
        let right = normalize(cross(up, e) + vec3<f32>(1e-6, 0.0, 0.0));
        let back = normalize(-e * 0.8 + up * 0.5 - right * 0.5);
        rgb = light_hair(hc, n, tt, e, l, lc, back, up, h, 0.45 + 0.55 * v.fur.y, r1);
    } else {
        if (kind == 0u || kind == 3u || kind == 4u) {
            if (dot(n, e) < 0.0) { n = -n; }
        }
        if (kind == 0u) {
            var gloss = 0.35;
            var metal = 0.0;
            if (mapped) {
                n = normalize(n * sqrt(sat(1.0 - dot(nm, nm))) + tg * nm.x + bt * nm.y);
                gloss = sqrt(m.z) * 0.95;
                metal = m.w;
            }
            rgb = light_pbr(base, n, e, l, lc, up, gloss, metal, 1.0);
        } else {
            if (mapped) {
                n = normalize(n + 1.6 * (tg * nm.x + bt * nm.y));
            }
            if (kind == 1u) {
                rgb = light_skin(base * grade, n, e, l, lc, up, 1.0);
            } else if (kind == 2u) {
                rgb = light_skin(base * grade * 0.85, n, e, l, lc, up, 0.8);
            } else if (kind == 3u) {
                rgb = light_skin(base * 0.8, n, e, l, lc, up, 0.5);
            } else {
                rgb = light_eye(base, v.wp, n, e, l, normalize(u.eup.xyz), u.ectr.xyz, normalize(u.efwd.xyz));
            }
        }
        // texture alpha 0 = emissive (not shaded)
        let em = 1.0 - c.a;
        rgb = rgb * (1.0 - em) + vec3<f32>(1.9, 0.50, 0.03) * em;
    }
    rgb = max(rgb, vec3<f32>(0.0));
    rgb = (rgb * (vec3<f32>(1.0) + rgb / 9.0)) / (vec3<f32>(1.0) + rgb * 0.55);
    return vec4<f32>(pow(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)) * 255.0, 1.0);
}
"#;

impl HeroPass {
    /// `textures`: per texture index the colour map and its mat map (normal / gloss / metal), both with mip chains.
    pub fn new(dev: &wgpu::Device, q: &wgpu::Queue, samples: u32, textures: &[(MipTex, Option<MipTex>)]) -> HeroPass {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hero skin"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let ubgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero skin params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(192) },
                count: None,
            }],
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero skin"),
            entries: &[tex_entry(0), tex_entry(1), wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero skin"), bind_group_layouts: &[Some(&ubgl), Some(&bgl)], immediate_size: 0 });
        let pipe = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hero skin"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 52,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x3, 4 => Float32x2],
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
        let upload = |(w, h, levels): &MipTex, label: &str| {
            let tex = dev.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: *w, height: *h, depth_or_array_layers: 1 },
                mip_level_count: levels.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm, // gamma-space data: decoded in the shader
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let (mut lw, mut lh) = (*w, *h);
            for (m, level) in levels.iter().enumerate() {
                q.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: m as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    level,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lw * 4), rows_per_image: Some(lh) },
                    wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
                );
                (lw, lh) = ((lw / 2).max(1), (lh / 2).max(1));
            }
            tex.create_view(&Default::default())
        };
        let flat = upload(&(1, 1, vec![vec![128, 128, 90, 0]]), "hero skin flat mat");
        let mut has_mat = Vec::new();
        let groups = textures
            .iter()
            .map(|(colour, mat)| {
                let view = upload(colour, "hero skin texture");
                let mview = mat.as_ref().map(|m| upload(m, "hero skin mat"));
                has_mat.push(mview.is_some());
                dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hero skin"),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(mview.as_ref().unwrap_or(&flat)) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                    ],
                })
            })
            .collect();
        HeroPass { pipe, groups, has_mat, ubgl, samples }
    }

    /// Records the hero into target `tg` (scale `pscale`, `gw` x `gh` pixels).
    pub(crate) fn draw(&self, dev: &wgpu::Device, enc: &mut wgpu::CommandEncoder, tg: &Tg, pscale: u32, frame: &HeroFrame) {
        // DL_HERO_ZBIAS: GS Z units added to the hero's depth (bigger = nearer), a diagnostic for depth fights
        static ZBIAS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let zbias = *ZBIAS.get_or_init(|| std::env::var("DL_HERO_ZBIAS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0));
        let mut verts: Vec<f32> = Vec::new();
        let mut idx: Vec<u32> = Vec::new();
        // (texture, first index, end, kind, eye, fur sub)
        let mut ranges = Vec::new();
        for sub in &frame.subs {
            let base = (verts.len() / 13) as u32;
            for v in &sub.verts {
                verts.extend_from_slice(v);
            }
            let first = idx.len() as u32;
            let n = sub.verts.len() as u32;
            for tri in sub.idx.chunks_exact(3) {
                if tri.iter().all(|&i| i < n) {
                    idx.extend(tri.iter().map(|i| i + base));
                }
            }
            ranges.push((sub.tex as usize, first, idx.len() as u32, sub.kind, sub.eye, sub.verts.iter().any(|v| v[11] > 0.0)));
        }
        if idx.is_empty() || verts.iter().any(|v| !v.is_finite()) {
            return;
        }
        // one parameter slot per draw: every submesh, then the fur shells
        let layers = frame.fur_layers.min(32);
        let mut draws: Vec<(usize, u32, u32, f32)> = ranges.iter().enumerate().map(|(k, r)| (k, r.1, r.2, 0.0)).collect();
        for s in 1..=layers {
            for (k, r) in ranges.iter().enumerate().filter(|(_, r)| r.5) {
                draws.push((k, r.1, r.2, s as f32 / layers as f32));
            }
        }
        let mut params = vec![0u8; draws.len() * SLOT as usize];
        for (d, &(k, _, _, h)) in draws.iter().enumerate() {
            let r = &ranges[k];
            let e = r.4.unwrap_or([[0.0; 3]; 3]);
            let has_mat = self.has_mat.get(r.0).copied().unwrap_or(false);
            let vp = &frame.vp;
            let p: [[f32; 4]; 12] = [
                vp[0], vp[1], vp[2], vp[3],
                [frame.eye[0], frame.eye[1], frame.eye[2], 0.0],
                [frame.light_dir[0], frame.light_dir[1], frame.light_dir[2], 0.0],
                [frame.light_col[0], frame.light_col[1], frame.light_col[2], 0.0],
                [frame.ofx, frame.ofy, pscale as f32, zbias],
                [tg.w as f32, tg.h as f32, h, r.3 as f32],
                [e[0][0], e[0][1], e[0][2], has_mat as u32 as f32],
                [e[1][0], e[1][1], e[1][2], 0.0],
                [e[2][0], e[2][1], e[2][2], 0.0],
            ];
            let at = d * SLOT as usize;
            params[at..at + 192].copy_from_slice(bytemuck::cast_slice(&p));
        }
        use wgpu::util::DeviceExt;
        let vb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hero skin vertices"), contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::VERTEX });
        let ib = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hero skin indices"), contents: bytemuck::cast_slice(&idx), usage: wgpu::BufferUsages::INDEX });
        let ub = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hero skin params"), contents: &params, usage: wgpu::BufferUsages::UNIFORM });
        let ug = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero skin params"),
            layout: &self.ubgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ub, offset: 0, size: wgpu::BufferSize::new(192) }) }],
        });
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
        for (d, &(k, a, b, _)) in draws.iter().enumerate() {
            if let Some(g) = self.groups.get(ranges[k].0) {
                if a < b {
                    pass.set_bind_group(0, &ug, &[(d as u64 * SLOT) as u32]);
                    pass.set_bind_group(1, g, &[]);
                    pass.draw_indexed(a..b, 0, 0..1);
                }
            }
        }
    }
}
