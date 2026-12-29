//! Native ties (DL_NATIVE_TIES; dlcore gsfull/ties.rs): the GPU side of the tie pass. The static meshes (registry) are
//! uploaded once per level as they appear; each field writes only its instance records, colours and draw parameters
//! into reused buffers. Pipelines: hw.wgsl vs_tie / fs_tie (the fragment path is hw.wgsl's own), group 3 = this data.
use super::{pipe_cache, Key};
use dlcore::gsfull::ties;
use std::collections::HashMap;

/// Uniform stride of one draw's parameters (hw.wgsl TieP, 48 bytes) under a dynamic offset.
pub(crate) const PARAM_STRIDE: u64 = 256;

/// One tie draw: a batch of the capture and its parameters: state index (2 si + AFAIL), zmax, -, -, XYOFFSET x / y
/// (12.4 units), target scale, 1 / Z range, 2 / target width, 2 / target height (f32 bits), -, -.
pub(crate) struct TieDraw {
    pub batch: ties::Batch,
    pub params: [u32; 12],
}

pub(crate) struct TieGpu {
    bgl: wgpu::BindGroupLayout,
    pub layout: wgpu::PipelineLayout,
    pub pipes: HashMap<Key, wgpu::RenderPipeline>,
    gen: u64,
    nverts: usize,
    ntris: usize,
    verts: wgpu::Buffer,
    tris: wgpu::Buffer,
    inst: wgpu::Buffer,
    colors: wgpu::Buffer,
    params: wgpu::Buffer,
    pub bg: Option<wgpu::BindGroup>,
    /// bumped whenever `bg` is rebuilt (its buffers were replaced)
    bg_gen: u64,
    /// DL_DRAW_MERGE (draw_merge.rs): group 3 without a dynamic offset
    pub m: Option<TieMerged>,
}

/// Group 3 for DL_DRAW_MERGE: the meshes, instances and colours as above, the draws' parameters in a storage array and an
/// instance table (instance slot -> (instance record, draw)): one bind per pass instead of one per tie draw.
pub(crate) struct TieMerged {
    bgl: wgpu::BindGroupLayout,
    pub layout: wgpu::PipelineLayout,
    pub pipes: super::draw_merge::FxMap<Key, wgpu::RenderPipeline>,
    params: wgpu::Buffer,
    remap: wgpu::Buffer,
    pub bg: Option<wgpu::BindGroup>,
    bg_of: u64,
}

fn buf(dev: &wgpu::Device, label: &str, size: u64, uniform: bool) -> wgpu::Buffer {
    let usage = if uniform { wgpu::BufferUsages::UNIFORM } else { wgpu::BufferUsages::STORAGE } | wgpu::BufferUsages::COPY_DST;
    dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

/// A buffer at least `need` bytes (grown to the next power of two): true when it was replaced.
fn fit(dev: &wgpu::Device, b: &mut wgpu::Buffer, label: &str, need: u64, uniform: bool) -> bool {
    if need <= b.size() {
        return false;
    }
    *b = buf(dev, label, need.next_power_of_two().max(1 << 16), uniform);
    true
}

impl TieGpu {
    pub fn new(dev: &wgpu::Device, bgl0: &wgpu::BindGroupLayout, bgl1: &wgpu::BindGroupLayout) -> TieGpu {
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hw ties"),
            entries: &[
                storage(0),
                storage(1),
                storage(2),
                storage(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(48) },
                    count: None,
                },
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hw ties"),
            bind_group_layouts: &[Some(bgl0), Some(bgl1), Some(bgl1), Some(&bgl)],
            immediate_size: 0,
        });
        TieGpu {
            layout,
            pipes: HashMap::new(),
            gen: u64::MAX,
            nverts: 0,
            ntris: 0,
            verts: buf(dev, "tie verts", 1 << 16, false),
            tris: buf(dev, "tie tris", 1 << 16, false),
            inst: buf(dev, "tie instances", 1 << 16, false),
            colors: buf(dev, "tie colours", 1 << 16, false),
            params: buf(dev, "tie draws", 1 << 16, true),
            bg: None,
            bg_gen: 0,
            m: None,
            bgl,
        }
    }

    /// DL_DRAW_MERGE: the merged group 3 layout over the texture-array layout (`arr_bgl` = group 1).
    pub fn enable_merge(&mut self, dev: &wgpu::Device, bgl0: &wgpu::BindGroupLayout, arr_bgl: &wgpu::BindGroupLayout, bgl1: &wgpu::BindGroupLayout) {
        if self.m.is_some() {
            return;
        }
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hw ties merged"),
            entries: &[storage(0), storage(1), storage(2), storage(3), storage(4), storage(5)],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hw ties merged"),
            bind_group_layouts: &[Some(bgl0), Some(arr_bgl), Some(bgl1), Some(&bgl)],
            immediate_size: 0,
        });
        self.m = Some(TieMerged {
            bgl, layout, pipes: Default::default(),
            params: buf(dev, "tie draws merged", 1 << 16, false),
            remap: buf(dev, "tie instance table", 1 << 16, false),
            bg: None, bg_of: u64::MAX,
        });
    }

    pub fn ensure_pipeline_merged(&mut self, b: &pipe_cache::Builder, k: Key) {
        let m = self.m.as_mut().unwrap();
        if !m.pipes.contains_key(&k) {
            let p = super::build_pipeline_for(b, k, &m.layout, "vs_tie_m", "fs_tie", false);
            m.pipes.insert(k, p);
        }
    }

    /// DL_DRAW_MERGE, after `upload`: this field's draw parameters and instance table; returns each draw's first slot in
    /// the table (its instance range is `slot..slot + inst_n`).
    pub fn upload_merged(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, draws: &[TieDraw]) -> Vec<u32> {
        let Some(m) = self.m.as_mut() else { return Vec::new() };
        let mut first = Vec::with_capacity(draws.len());
        let mut table: Vec<[u32; 2]> = Vec::new();
        for (k, d) in draws.iter().enumerate() {
            first.push(table.len() as u32);
            table.extend((0..d.batch.inst_n).map(|j| [d.batch.inst_first + j, k as u32]));
        }
        let mut rebind = m.bg.is_none() || m.bg_of != self.bg_gen;
        rebind |= fit(dev, &mut m.params, "tie draws merged", (draws.len().max(1) * 48) as u64, false);
        rebind |= fit(dev, &mut m.remap, "tie instance table", (table.len().max(1) * 8) as u64, false);
        let p: Vec<u32> = draws.iter().flat_map(|d| d.params).collect();
        if !p.is_empty() {
            q.write_buffer(&m.params, 0, bytemuck::cast_slice(&p));
        }
        if !table.is_empty() {
            q.write_buffer(&m.remap, 0, bytemuck::cast_slice(&table));
        }
        if rebind {
            m.bg = Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hw ties merged"),
                layout: &m.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.verts.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.tris.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.inst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.colors.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: m.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: m.remap.as_entire_binding() },
                ],
            }));
            m.bg_of = self.bg_gen;
        }
        first
    }

    pub fn ensure_pipeline(&mut self, b: &pipe_cache::Builder, k: Key) {
        if !self.pipes.contains_key(&k) {
            let p = super::build_pipeline_for(b, k, &self.layout, "vs_tie", "fs_tie", false);
            self.pipes.insert(k, p);
        }
    }

    /// The batch's meshes are on the GPU (same registry generation, triangles uploaded).
    pub fn drawable(&self, b: &ties::Batch) -> bool {
        b.gen == self.gen && (b.tri_first + b.tri_n) as usize <= self.ntris
    }

    /// New meshes of the registry, then this capture's instances, colours and draw parameters.
    /// `per_draw`: write the dynamic-offset parameters (false when every tie draw goes through DL_DRAW_MERGE's table).
    pub fn upload(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, field: &ties::TieField, draws: &[TieDraw], per_draw: bool) {
        let mut rebind = self.bg.is_none();
        {
            let reg = ties::REG.lock().unwrap();
            if reg.gen != self.gen {
                (self.gen, self.nverts, self.ntris) = (reg.gen, 0, 0);
            }
            if reg.verts.len() > self.nverts {
                if fit(dev, &mut self.verts, "tie verts", (reg.verts.len() * 48) as u64, false) {
                    (self.nverts, rebind) = (0, true);
                }
                q.write_buffer(&self.verts, (self.nverts * 48) as u64, bytemuck::cast_slice(&reg.verts[self.nverts..]));
                self.nverts = reg.verts.len();
            }
            if reg.tris.len() > self.ntris {
                if fit(dev, &mut self.tris, "tie tris", (reg.tris.len() * 16) as u64, false) {
                    (self.ntris, rebind) = (0, true);
                }
                q.write_buffer(&self.tris, (self.ntris * 16) as u64, bytemuck::cast_slice(&reg.tris[self.ntris..]));
                self.ntris = reg.tris.len();
            }
        }
        rebind |= fit(dev, &mut self.inst, "tie instances", (field.inst.len() * 112) as u64, false);
        rebind |= fit(dev, &mut self.colors, "tie colours", (field.colors.len() * 4) as u64, false);
        rebind |= fit(dev, &mut self.params, "tie draws", draws.len() as u64 * PARAM_STRIDE, true);
        if !field.inst.is_empty() {
            q.write_buffer(&self.inst, 0, bytemuck::cast_slice(&field.inst));
        }
        if !field.colors.is_empty() {
            q.write_buffer(&self.colors, 0, bytemuck::cast_slice(&field.colors));
        }
        if per_draw && !draws.is_empty() {
            let mut p = vec![0u32; draws.len() * (PARAM_STRIDE as usize / 4)];
            for (k, d) in draws.iter().enumerate() {
                p[k * (PARAM_STRIDE as usize / 4)..][..12].copy_from_slice(&d.params);
            }
            q.write_buffer(&self.params, 0, bytemuck::cast_slice(&p));
        }
        if rebind {
            self.bg_gen += 1;
            self.bg = Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hw ties"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.verts.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.tris.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.inst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.colors.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.params, offset: 0, size: wgpu::BufferSize::new(48) }),
                    },
                ],
            }));
        }
    }
}
