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
    scratch: Option<ShadowScratch>,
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
        let transfer_source: Cow<str> = Cow::Owned(include_str!("shadow_rov.wgsl")
            .replace("texture_storage_2d<rgba32uint", &format!("texture_storage_2d<{wgsl_format}"))
            .replace("const SAMPLES: u32 = 4u;", &format!("const SAMPLES: u32 = {samples}u;")));
        let volume_source: Cow<str> = Cow::Owned(format!(
            "#define SAMPLES {samples}\n#define ALPHA_WORDS {words}\n{}", include_str!("shadow_rov.hlsl")));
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
        let soft_module = soft_radius().map(|radius| (radius, dev.create_shader_module(ShaderModuleDescriptor {
            label: Some("GS soft shadow"),
            source: ShaderSource::Wgsl(Cow::Owned(include_str!("shadow_soft.wgsl")
                .replace("texture_storage_2d<rgba32uint", &format!("texture_storage_2d<{wgsl_format}"))
                .replace("const SAMPLES: u32 = 4u;", &format!("const SAMPLES: u32 = {samples}u;"))
                .replace("const RADIUS: i32 = 4;", &format!("const RADIUS: i32 = {radius};")))),
        })));
        let pipeline = |label, layout, module, vs, fs, buffers, write_mask| {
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
                depth_stencil: None,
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
        );
        let writeback = pipeline(
            "GS shadow writeback",
            None,
            &transfer,
            "fullscreen",
            "write_alpha",
            &[],
            ColorWrites::ALPHA,
        );
        let soft = soft_module.as_ref().map(|&(radius, ref module)| {
            let compute = |entry| dev.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("GS soft shadow"),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            Soft {
                radius,
                seed: compute("seed"),
                factor: compute("factor"),
                blur: compute("blur"),
                writeback: pipeline("GS soft shadow writeback", None, module, "fullscreen", "write_alpha", &[], ColorWrites::ALPHA),
            }
        });
        let validation_error = pollster::block_on(scope.pop());
        let internal_error = pollster::block_on(internal_scope.pop());
        let oom_error = pollster::block_on(oom_scope.pop());
        if let Some(error) = internal_error.or(oom_error).or(validation_error) {
            eprintln!("hw: ROV shadow {packed_format:?} unavailable: {error}");
            return None;
        }
        Some(Self {
            packed_format,
            seed,
            volume,
            writeback,
            soft,
            scratch: None,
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
    ) {
        let size = [target.w, target.h];
        let Some([mut left, mut top, mut right, mut bottom]) = shadow_bounds(draws, size, scale) else {
            return;
        };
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
            let volume = dev.create_bind_group(&BindGroupDescriptor {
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
                ],
            });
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
                ..Default::default()
            });
            pass.set_pipeline(&self.volume);
            pass.set_bind_group(0, &scratch.volume, &[]);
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
/// penumbra width. The ROV path renders at internal scale 2, so the radius in render pixels is twice that.
fn soft_radius() -> Option<u32> {
    std::env::var("DL_SOFT_SHADOWS").ok().filter(|v| v == "1")?;
    let native = std::env::var("DL_SOFT_SHADOW_RADIUS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(2).clamp(1, 8);
    Some(native * 2)
}
