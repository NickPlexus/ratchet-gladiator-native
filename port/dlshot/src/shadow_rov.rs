use super::{Draw, Tg, V};
use std::borrow::Cow;
use wgpu::*;

pub(super) struct ShadowRov {
    seed: ComputePipeline,
    volume: RenderPipeline,
    writeback: RenderPipeline,
    scratch: Option<([u32; 2], TextureView)>,
}

impl ShadowRov {
    pub(super) fn new(dev: &Device) -> Option<Self> {
        let scope = dev.push_error_scope(ErrorFilter::Validation);
        let transfer = dev.create_shader_module(ShaderModuleDescriptor {
            label: Some("GS shadow alpha transfer"),
            source: ShaderSource::Wgsl(include_str!("shadow_rov.wgsl").into()),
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
                hlsl: Some(Cow::Borrowed(include_str!("shadow_rov.hlsl"))),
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
                        format: TextureFormat::Rgba32Uint,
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
                    count: 4,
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
        if let Some(error) = pollster::block_on(scope.pop()) {
            eprintln!("hw: ROV shadow unavailable: {error}");
            return None;
        }
        Some(Self {
            seed,
            volume,
            writeback,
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
        let old = self.scratch.take().filter(|(old, _)| *old == size);
        let (_, scratch) = self.scratch.insert(old.unwrap_or_else(|| {
            let texture = dev.create_texture(&TextureDescriptor {
                label: Some("GS shadow packed alpha and coverage"),
                size: Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba32Uint,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            (size, texture.create_view(&Default::default()))
        }));
        let color = target.ms_color_view.as_ref().expect("ROV requires MSAA");
        let bind = |layout: &BindGroupLayout, views: &[&TextureView]| {
            let entries: Vec<_> = views
                .iter()
                .enumerate()
                .map(|(binding, view)| BindGroupEntry {
                    binding: binding as u32,
                    resource: BindingResource::TextureView(view),
                })
                .collect();
            dev.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout,
                entries: &entries,
            })
        };
        let seed = bind(&self.seed.get_bind_group_layout(0), &[color, scratch]);
        let volume = bind(
            &self.volume.get_bind_group_layout(0),
            &[scratch, &target.depth_only_view],
        );
        let writeback = bind(&self.writeback.get_bind_group_layout(0), &[scratch]);
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.seed);
            pass.set_bind_group(0, &seed, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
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
            pass.set_bind_group(0, &volume, &[]);
            pass.set_vertex_buffer(0, vertices.slice(..));
            let mut remaining = draws;
            while let Some((draw, rest)) = remaining.split_first() {
                let [x, y, right, bottom] = draw.sc;
                let left = (x * scale).min(size[0]);
                let top = (y * scale).min(size[1]);
                let right = ((right + 1) * scale).min(size[0]);
                let bottom = ((bottom + 1) * scale).min(size[1]);
                let mut end = draw.first + draw.n;
                remaining = rest;
                while let Some((next, tail)) = remaining.split_first() {
                    if next.sc != draw.sc || next.first != end {
                        break;
                    }
                    end += next.n;
                    remaining = tail;
                }
                if left < right && top < bottom {
                    pass.set_scissor_rect(left, top, right - left, bottom - top);
                    pass.draw(draw.first..end, 0..1);
                }
            }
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
            pass.set_pipeline(&self.writeback);
            pass.set_bind_group(0, &writeback, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
