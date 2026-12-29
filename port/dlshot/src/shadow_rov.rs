use super::{Draw, Tg, V};
use std::borrow::Cow;
use wgpu::util::DeviceExt;
use wgpu::*;

fn shadow_bounds(draws: &[Draw], size: [u32; 2], scale: u32) -> Option<[u32; 4]> {
    let mut union = [size[0], size[1], 0, 0];
    for draw in draws {
        let [x, y, right, bottom] = draw.sc;
        let mut bounds = [
            x * scale,
            y * scale,
            (right + 1) * scale,
            (bottom + 1) * scale,
        ];
        if draw.bb.iter().all(|v| v.is_finite()) {
            // Leave a full native pixel around the projected triangle bounds.
            // The ROV pass still uses the GS scissor and per-sample coverage.
            let [x0, y0, x1, y1] = draw.bb;
            let sc = scale as f32;
            bounds[0] = bounds[0].max(((x0 - 1.0) * sc).floor() as u32);
            bounds[1] = bounds[1].max(((y0 - 1.0) * sc).floor() as u32);
            bounds[2] = bounds[2].min(((x1 + 1.0) * sc).ceil() as u32);
            bounds[3] = bounds[3].min(((y1 + 1.0) * sc).ceil() as u32);
        }
        bounds[2] = bounds[2].min(size[0]);
        bounds[3] = bounds[3].min(size[1]);
        if bounds[0] < bounds[2] && bounds[1] < bounds[3] {
            union[0] = union[0].min(bounds[0]);
            union[1] = union[1].min(bounds[1]);
            union[2] = union[2].max(bounds[2]);
            union[3] = union[3].max(bounds[3]);
        }
    }
    (union[0] < union[2] && union[1] < union[3]).then_some(union)
}

pub(super) struct ShadowRov {
    packed_format: TextureFormat,
    seed: ComputePipeline,
    volume: RenderPipeline,
    writeback: RenderPipeline,
    soft: Option<Soft>,
    /// DL_SOFT_SHADOW_RADIUS in native pixels; `soft` is rebuilt when the render scale changes its radius.
    soft_native: Option<u32>,
    wgsl_format: &'static str,
    samples: u32,
    scratch: Option<ShadowScratch>,
    /// DL_TWEEN (hw.rs Tween): the volume shader's uniform (shadow_rov.hlsl Tween), off and for the tween draw (hw.rs
    /// writes its matrix before that draw)
    pub(super) tw: [Buffer; 2],
    /// DL_SHADOW_ROV_LITE=1 (DRAW-5): the volume pass has the scene depth as a read-only attachment and the shader forces
    /// the early depth test (a looser test than the shader's own, which still decides), so pixels that every face misses
    /// never start the ordered part of the shader.
    early_z: bool,
}

/// DL_SOFT_SHADOWS=1: blurred shadow edges (shadow_soft.wgsl). `radius` is in render pixels.
struct Soft {
    radius: u32,
    seed: ComputePipeline,
    factor: ComputePipeline,
    blur: ComputePipeline,
    writeback: RenderPipeline,
}

struct ShadowScratch {
    size: [u32; 2],
    view: TextureView,
    touched: TextureView,
    depth: TextureView,
    volume: BindGroup,
    /// DL_TWEEN: `volume` with the tween uniform
    volume_tw: BindGroup,
    writeback: BindGroup,
    /// Soft mode: alpha before the volumes, attenuation, blurred attenuation, final writeback bindings.
    soft: Option<(TextureView, TextureView, TextureView, BindGroup)>,
}

impl ShadowRov {
    /// Words (four 8-bit samples each) of a packed alpha format.
    pub(super) fn format_words(format: TextureFormat) -> u32 {
        match format {
            TextureFormat::R32Uint => 1,
            TextureFormat::Rg32Uint => 2,
            _ => 4,
        }
    }

    pub(super) fn new(dev: &Device, packed_format: TextureFormat, samples: u32) -> Option<Self> {
        let words = Self::format_words(packed_format);
        if samples > 16 || samples.div_ceil(4) > words {
            return None;
        }
        let wgsl_format = match words { 1 => "r32uint", 2 => "rg32uint", _ => "rgba32uint" };
        // DL_SHADOW_ROV_WGSL / DL_SHADOW_ROV_HLSL=<file>: the sources read from these files (offline probes without a rebuild)
        let src = |var: &str, built_in: &'static str| std::env::var(var).map_or(built_in.to_owned(), |p| std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{var} {p}: {e}")));
        let transfer_source: Cow<str> = Cow::Owned(src("DL_SHADOW_ROV_WGSL", include_str!("shadow_rov.wgsl"))
            .replace("texture_storage_2d<rgba32uint", &format!("texture_storage_2d<{wgsl_format}"))
            .replace("const SAMPLES: u32 = 4u;", &format!("const SAMPLES: u32 = {samples}u;")));
        let early_z = std::env::var_os("DL_SHADOW_ROV_LITE").is_some_and(|v| v == "1");
        let volume_source: Cow<str> = Cow::Owned(format!(
            "{}#define SAMPLES {samples}\n#define ALPHA_WORDS {words}\n{}", if early_z { "#define EARLY_Z 1\n" } else { "" }, src("DL_SHADOW_ROV_HLSL", include_str!("shadow_rov.hlsl"))));
        let oom_scope = dev.push_error_scope(ErrorFilter::OutOfMemory);
        let internal_scope = dev.push_error_scope(ErrorFilter::Internal);
        let scope = dev.push_error_scope(ErrorFilter::Validation);
        let transfer = dev.create_shader_module(ShaderModuleDescriptor {
            label: Some("GS shadow alpha transfer"),
            source: ShaderSource::Wgsl(transfer_source),
        });
        let seed = dev.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GS shadow alpha seed"),
            layout: None,
            module: &transfer,
            entry_point: Some("seed"),
            compilation_options: Default::default(),
            cache: None,
        });
        // DX12 HLSL is required for ordered access to the packed alpha texture.
        // The draw uses the existing V layout and only the bindings below.
        let shader = unsafe {
            dev.create_shader_module_passthrough(ShaderModuleDescriptorPassthrough {
                hlsl: Some(volume_source),
                entry_points: Cow::Owned(
                    ["VS", "PS"]
                        .map(|name| PassthroughShaderEntryPoint {
                            name: Cow::Borrowed(name),
                            workgroup_size: (1, 1, 1),
                        })
                        .into(),
                ),
                ..Default::default()
            })
        };
        let volume_layout = dev.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("GS shadow ordered resources"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    count: None,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::ReadWrite,
                        format: packed_format,
                        view_dimension: TextureViewDimension::D2,
                    },
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    count: None,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: true,
                    },
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    count: None,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::ReadWrite,
                        format: TextureFormat::R32Uint,
                        view_dimension: TextureViewDimension::D2,
                    },
                },
                // DL_TWEEN: register(b0)
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::VERTEX,
                    count: None,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                },
            ],
        });
        let layout = dev.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&volume_layout)],
            immediate_size: 0,
        });
        let volume_vertices = [Some(VertexBufferLayout {
            array_stride: std::mem::size_of::<V>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &[
                VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: std::mem::offset_of!(V, pos) as u64,
                    shader_location: 0,
                },
                VertexAttribute {
                    format: VertexFormat::Float32,
                    offset: std::mem::offset_of!(V, z) as u64,
                    shader_location: 1,
                },
                VertexAttribute {
                    format: VertexFormat::Uint8x4,
                    offset: std::mem::offset_of!(V, rgba) as u64,
                    shader_location: 2,
                },
            ],
        })];
        let soft_native = soft_radius();
        let pipeline = |label, layout, module, vs, fs, buffers, write_mask, depth_stencil| {
            dev.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(label),
                layout,
                vertex: VertexState {
                    module,
                    entry_point: Some(vs),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(ColorTargetState {
                        format: TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil,
                multisample: MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let volume = pipeline(
            "GS ordered shadow volume",
            Some(&layout),
            &shader,
            "VS",
            "PS",
            &volume_vertices,
            ColorWrites::empty(),
            // the hardware test only drops what the shader's test would drop too: the face moved nearer by 16 depth
            // units (the shader compares the unrounded depth at each sample against the stored depth)
            early_z.then(|| DepthStencilState {
                format: TextureFormat::Depth24PlusStencil8,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: DepthBiasState { constant: 16, slope_scale: 0.0, clamp: 0.0 },
            }),
        );
        let writeback = pipeline(
            "GS shadow writeback",
            None,
            &transfer,
            "fullscreen",
            "write_alpha",
            &[],
            ColorWrites::ALPHA,
            None,
        );
        // built for scale 2 here (as before DRAW-3); render() rebuilds it for other scales
        let soft = soft_native.map(|native| Soft::new(dev, wgsl_format, samples, native * 2));
        let validation_error = pollster::block_on(scope.pop());
        let internal_error = pollster::block_on(internal_scope.pop());
        let oom_error = pollster::block_on(oom_scope.pop());
        if let Some(error) = internal_error.or(oom_error).or(validation_error) {
            eprintln!("hw: ROV shadow {packed_format:?} unavailable: {error}");
            return None;
        }
        let tw = [false, true].map(|on| dev.create_buffer_init(&util::BufferInitDescriptor {
            label: Some(if on { "GS shadow tween" } else { "GS shadow tween off" }),
            contents: &[0u8; 80],
            usage: BufferUsages::UNIFORM | if on { BufferUsages::COPY_DST } else { BufferUsages::empty() },
        }));
        Some(Self {
            tw,
            packed_format,
            seed,
            volume,
            writeback,
            soft,
            soft_native,
            wgsl_format,
            samples,
            scratch: None,
            early_z,
        })
    }

    pub(super) fn render(
        &mut self,
        dev: &Device,
        encoder: &mut CommandEncoder,
        target: &Tg,
        vertices: &Buffer,
        draws: &[Draw],
        scale: u32,
        tween_margin: Option<u32>,
    ) {
        let size = [target.w, target.h];
        if let Some(native) = self.soft_native {
            if self.soft.as_ref().is_none_or(|soft| soft.radius != native * scale) {
                self.soft = Some(Soft::new(dev, self.wgsl_format, self.samples, native * scale));
                // the soft writeback bind group belongs to the old pipeline's layout
                self.scratch = None;
            }
        }
        let Some([mut left, mut top, mut right, mut bottom]) = shadow_bounds(draws, size, scale) else {
            return;
        };
        // DL_TWEEN: the volumes are drawn moved; the bounds above are where they were (`margin`: render pixels)
        if let Some(m) = tween_margin {
            left = left.saturating_sub(m);
            top = top.saturating_sub(m);
            right = (right + m).min(size[0]);
            bottom = (bottom + m).min(size[1]);
        }
        // Soft mode spreads the attenuation by `radius`, so the seeded area grows by as much.
        if let Some(soft) = &self.soft {
            let pad = soft.radius + 1;
            left = left.saturating_sub(pad);
            top = top.saturating_sub(pad);
            right = (right + pad).min(size[0]);
            bottom = (bottom + pad).min(size[1]);
        }
        let (width, height) = (right - left, bottom - top);
        if self
            .scratch
            .as_ref()
            .is_none_or(|scratch| scratch.size != size || scratch.depth != target.depth_only_view)
        {
            let view = dev
                .create_texture(&TextureDescriptor {
                    label: Some("GS shadow packed alpha and coverage"),
                    size: Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: self.packed_format,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let touched = dev
                .create_texture(&TextureDescriptor {
                    label: Some("GS shadow touched samples"),
                    size: Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::R32Uint,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let volume_for = |tw: &Buffer| dev.create_bind_group(&BindGroupDescriptor {
                label: Some("GS shadow volume bindings"),
                layout: &self.volume.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(&target.depth_only_view),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(&touched),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: tw.as_entire_binding(),
                    },
                ],
            });
            let (volume, volume_tw) = (volume_for(&self.tw[0]), volume_for(&self.tw[1]));
            let writeback = dev.create_bind_group(&BindGroupDescriptor {
                label: Some("GS shadow writeback bindings"),
                layout: &self.writeback.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(&touched),
                    },
                ],
            });
            let soft = self.soft.as_ref().map(|soft| {
                let mk = |label, format| dev
                    .create_texture(&TextureDescriptor {
                        label: Some(label),
                        size: Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format,
                        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default());
                let before = mk("GS soft shadow alpha before", self.packed_format);
                let factor = mk("GS soft shadow attenuation", TextureFormat::R32Uint);
                let blurred = mk("GS soft shadow blurred attenuation", TextureFormat::R32Uint);
                let writeback = dev.create_bind_group(&BindGroupDescriptor {
                    label: Some("GS soft shadow writeback bindings"),
                    layout: &soft.writeback.get_bind_group_layout(0),
                    entries: &[
                        BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&blurred) },
                        BindGroupEntry { binding: 1, resource: BindingResource::TextureView(&before) },
                    ],
                });
                (before, factor, blurred, writeback)
            });
            self.scratch = Some(ShadowScratch {
                soft,
                size,
                view,
                touched,
                depth: target.depth_only_view.clone(),
                volume,
                volume_tw,
                writeback,
            });
        }
        let scratch = self.scratch.as_ref().unwrap();
        let color = target.ms_color_view.as_ref().expect("ROV requires MSAA");
        let bounds = dev.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("GS shadow seed rectangle"),
            contents: bytemuck::cast_slice(&[left, top, right, bottom]),
            usage: BufferUsages::UNIFORM,
        });
        let soft = self.soft.as_ref().zip(scratch.soft.as_ref());
        let seed_pipeline = soft.map_or(&self.seed, |(soft, _)| &soft.seed);
        let mut seed_entries = vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(color),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&scratch.view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: bounds.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&scratch.touched),
                },
            ];
        if let Some((_, (before, ..))) = soft {
            seed_entries.push(BindGroupEntry { binding: 4, resource: BindingResource::TextureView(before) });
        }
        let seed = dev.create_bind_group(&BindGroupDescriptor {
            label: Some("GS shadow seed bindings"),
            layout: &seed_pipeline.get_bind_group_layout(0),
            entries: &seed_entries,
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(seed_pipeline);
            pass.set_bind_group(0, &seed, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("GS shadow ordered volume"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: color,
                    resolve_target: None,
                    depth_slice: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: self.early_z.then(|| RenderPassDepthStencilAttachment { view: &target.depth_view, depth_ops: None, stencil_ops: None }),
                ..Default::default()
            });
            pass.set_pipeline(&self.volume);
            pass.set_bind_group(0, if tween_margin.is_some() { &scratch.volume_tw } else { &scratch.volume }, &[]);
            pass.set_vertex_buffer(0, vertices.slice(..));
            let mut remaining = draws;
            while let Some((draw, rest)) = remaining.split_first() {
                let [x, y, right, bottom] = draw.sc;
                let draw_left = (x * scale).max(left);
                let draw_top = (y * scale).max(top);
                let draw_right = ((right + 1) * scale).min(left + width);
                let draw_bottom = ((bottom + 1) * scale).min(top + height);
                let mut end = draw.first + draw.n;
                remaining = rest;
                while let Some((next, tail)) = remaining.split_first() {
                    if next.sc != draw.sc || next.first != end {
                        break;
                    }
                    end += next.n;
                    remaining = tail;
                }
                if draw_left < draw_right && draw_top < draw_bottom {
                    pass.set_scissor_rect(
                        draw_left,
                        draw_top,
                        draw_right - draw_left,
                        draw_bottom - draw_top,
                    );
                    pass.draw(draw.first..end, 0..1);
                }
            }
        }
        if let Some((soft, (before, factor, blurred, _))) = soft {
            let factor_bg = dev.create_bind_group(&BindGroupDescriptor {
                label: Some("GS soft shadow attenuation bindings"),
                layout: &soft.factor.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(&scratch.view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(before) },
                    BindGroupEntry { binding: 2, resource: bounds.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: BindingResource::TextureView(&scratch.touched) },
                    BindGroupEntry { binding: 4, resource: BindingResource::TextureView(factor) },
                ],
            });
            let blur_bg = dev.create_bind_group(&BindGroupDescriptor {
                label: Some("GS soft shadow blur bindings"),
                layout: &soft.blur.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(factor) },
                    BindGroupEntry { binding: 2, resource: bounds.as_entire_binding() },
                    BindGroupEntry { binding: 4, resource: BindingResource::TextureView(blurred) },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&soft.factor);
            pass.set_bind_group(0, &factor_bg, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            pass.set_pipeline(&soft.blur);
            pass.set_bind_group(0, &blur_bg, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("GS shadow alpha writeback"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: color,
                    resolve_target: Some(&target.color_view),
                    depth_slice: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            match soft {
                Some((soft, (.., writeback))) => {
                    pass.set_pipeline(&soft.writeback);
                    pass.set_bind_group(0, writeback, &[]);
                }
                None => {
                    pass.set_pipeline(&self.writeback);
                    pass.set_bind_group(0, &scratch.writeback, &[]);
                }
            }
            pass.set_scissor_rect(left, top, width, height);
            pass.draw(0..3, 0..1);
        }
    }
}

/// DL_SOFT_SHADOWS=1 turns on blurred shadow edges; DL_SOFT_SHADOW_RADIUS (native pixels, 1..8, default 2) sets the
/// penumbra width. The radius in render pixels is that times the render scale.
fn soft_radius() -> Option<u32> {
    std::env::var("DL_SOFT_SHADOWS").ok().filter(|v| v == "1")?;
    Some(std::env::var("DL_SOFT_SHADOW_RADIUS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(2).clamp(1, 8))
}

impl Soft {
    /// `radius` in render pixels.
    fn new(dev: &Device, wgsl_format: &str, samples: u32, radius: u32) -> Self {
        let module = dev.create_shader_module(ShaderModuleDescriptor {
            label: Some("GS soft shadow"),
            source: ShaderSource::Wgsl(Cow::Owned(include_str!("shadow_soft.wgsl")
                .replace("texture_storage_2d<rgba32uint", &format!("texture_storage_2d<{wgsl_format}"))
                .replace("const SAMPLES: u32 = 4u;", &format!("const SAMPLES: u32 = {samples}u;"))
                .replace("const RADIUS: i32 = 4;", &format!("const RADIUS: i32 = {radius};")))),
        });
        let compute = |entry| dev.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GS soft shadow"),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let writeback = dev.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("GS soft shadow writeback"),
            layout: None,
            vertex: VertexState { module: &module, entry_point: Some("fullscreen"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("write_alpha"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState { format: TextureFormat::Rgba16Float, blend: None, write_mask: ColorWrites::ALPHA })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: MultisampleState { count: samples, ..Default::default() },
            multiview_mask: None,
            cache: None,
        });
        Soft { radius, seed: compute("seed"), factor: compute("factor"), blur: compute("blur"), writeback }
    }
}
