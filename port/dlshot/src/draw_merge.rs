//! DRAW-1 (DL_DRAW_MERGE=1, off by default): fewer commands in the `hw field` pass. Every texture of the field sits in
//! one binding array (group 1 with a state -> slot table), so a pass binds group 1 once instead of at every texture change;
//! neighbouring draws that differ only in their texture become one draw (`merge_draws`); native ties read their draw
//! parameters from a per-instance table (tie_pass `upload_merged`), so group 3 is bound once, without a dynamic offset.
//! Measured (DL_DRAW_STATS, recorded field 3500): wgpu records the commands at `finish`, and its cost follows the number of
//! commands; the draws themselves cannot merge much (a draw and its AFAIL pass alternate pipelines), the binds can go.
use super::{pipe_cache, Draw, Key};
use std::collections::HashMap;
use std::sync::Arc;

/// Size of the texture array (slot 0: the dummy texture). Full: a texture of the field takes the slot of the texture
/// unused the longest (DRAW-2); only a field with more textures than this keeps the rest on the old path.
pub(crate) const SLOTS: u32 = 4096;

/// DL_DRAW_EVICT=0: slots stay with their texture while it lives (DRAW-1; the comparison for DRAW-2). Read when created.
fn evict_on() -> bool {
    !std::env::var_os("DL_DRAW_EVICT").is_some_and(|v| v == "0")
}
/// `Draw::tex`-shaped marker of "group 1 is the array" in the pass's bound-state cache.
pub(crate) const ARRAY_BOUND: i32 = i32::MIN;

/// Read when a device is created.
pub(crate) fn requested() -> bool {
    std::env::var_os("DL_DRAW_MERGE").is_some_and(|v| v == "1")
}

pub(crate) fn features() -> wgpu::Features {
    wgpu::Features::TEXTURE_BINDING_ARRAY | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
}

/// Optional: the bind group then holds only the slots up to the highest one in use (wgpu walks every element of a bound
/// array at each bind: 4096 elements x 270 passes cost more than the binds saved on a field with many passes).
pub(crate) fn partial(ad: &wgpu::Adapter) -> wgpu::Features {
    ad.features() & wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY
}

/// FxHash: the pipeline maps are looked up at every pipeline change (SipHash of a `Key` was 9 % of the pass on field 3500).
#[derive(Default, Clone, Copy)]
pub(crate) struct Fx(u64);

impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

pub(crate) type FxMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

/// The adapter can index a texture array per pixel with `SLOTS` elements.
pub(crate) fn supported(ad: &wgpu::Adapter) -> bool {
    ad.features().contains(features()) && ad.limits().max_binding_array_elements_per_shader_stage >= SLOTS
}

/// hw.wgsl with group 1 a texture array: `tex` becomes the array element of the pixel's state (`fs_body` loads the slot).
pub(crate) fn wgsl(src: &str) -> Option<String> {
    let decl = "@group(1) @binding(0) var tex: texture_2d<f32>;";
    let body = "fn fs_body(i: VOut) -> vec4<f32> {";
    if src.matches(decl).count() != 1 || src.matches(body).count() != 1 {
        return None;
    }
    let s = format!("enable wgpu_binding_array;\n{src}")
        .replace(decl, "@group(1) @binding(0) var texs: binding_array<texture_2d<f32>>;\n@group(1) @binding(1) var<storage, read> tslots: array<u32>;\nvar<private> tslot: u32;")
        .replace("(tex,", "(texs[tslot],")
        .replace("(tex)", "(texs[tslot])")
        .replace(body, "fn fs_body(i: VOut) -> vec4<f32> {\n    tslot = tslots[i.st];");
    // every use of the single texture went through one of the two call shapes
    let left = s.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|w| *w == "tex").count();
    (left == 0).then_some(s)
}

pub(crate) struct Merge {
    pub bgl: wgpu::BindGroupLayout,
    pub layout: wgpu::PipelineLayout,
    pub module: wgpu::ShaderModule,
    pub pipes: FxMap<Key, wgpu::RenderPipeline>,
    /// the device binds a partly filled array (PARTIALLY_BOUND_BINDING_ARRAY)
    partial: bool,
    /// slots the current bind group holds (1 + the highest slot given out when it was built)
    pub bound: u32,
    /// textures by their bind group's address (the Arc held here keeps the address unique): view, slot
    texs: HashMap<usize, (Arc<wgpu::BindGroup>, wgpu::TextureView, u32)>,
    views: Vec<Option<wgpu::TextureView>>,
    free: Vec<u32>,
    /// per slot: the texture holding it (key of `texs`) and the field it was last used in
    owner: Vec<usize>,
    used: Vec<u64>,
    /// fields seen (one `prune` per field)
    field: u64,
    /// eviction candidates, the slot unused the longest last; `evict_none`: none left this field
    evict: Vec<u32>,
    evict_none: bool,
    evict_ok: bool,
    /// this field: textures left without a slot, slots taken from other textures
    pub misses: u32,
    pub evictions: u32,
    dummy: wgpu::TextureView,
    slots: wgpu::Buffer,
    dirty: bool,
    pub bg: Option<wgpu::BindGroup>,
}

impl Merge {
    pub fn new(dev: &wgpu::Device, src: &str, bgl0: &wgpu::BindGroupLayout, bgl1: &wgpu::BindGroupLayout, dummy: wgpu::TextureView, partial: bool) -> Option<Merge> {
        let code = wgsl(src)?;
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hw.wgsl texture array"), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hw texture array"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: std::num::NonZeroU32::new(SLOTS),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hw texture array"), bind_group_layouts: &[Some(bgl0), Some(&bgl), Some(bgl1)], immediate_size: 0 });
        Some(Merge {
            bgl, layout, module, pipes: FxMap::default(), partial, bound: 0, texs: HashMap::new(),
            views: vec![None; SLOTS as usize], free: (1..SLOTS).rev().collect(),
            owner: vec![0; SLOTS as usize], used: vec![0; SLOTS as usize], field: 0, evict: Vec::new(), evict_none: false, evict_ok: evict_on(), misses: 0, evictions: 0, dummy,
            slots: slot_buffer(dev, 1 << 16), dirty: true, bg: None,
        })
    }

    pub fn builder(&self, b: &pipe_cache::Builder) -> pipe_cache::Builder {
        pipe_cache::Builder { dev: b.dev.clone(), layout: self.layout.clone(), module: self.module.clone(), anisotropy: b.anisotropy, cache: b.cache.clone() }
    }

    /// A texture created this run: its view, for the array.
    pub fn add(&mut self, bg: &Arc<wgpu::BindGroup>, view: wgpu::TextureView) {
        self.texs.insert(Arc::as_ptr(bg) as usize, (bg.clone(), view, 0));
    }

    /// The array slot of a texture (given out on first use); None: the array is full or the view is unknown.
    pub fn slot(&mut self, bg: &Arc<wgpu::BindGroup>) -> Option<u32> {
        let key = Arc::as_ptr(bg) as usize;
        let cur = self.texs.get(&key)?.2;
        if cur != 0 {
            self.used[cur as usize] = self.field;
            return Some(cur);
        }
        let Some(s) = self.free.pop().or_else(|| self.victim()) else {
            self.misses += 1;
            return None;
        };
        let e = self.texs.get_mut(&key).unwrap();
        e.2 = s;
        self.views[s as usize] = Some(e.1.clone());
        self.owner[s as usize] = key;
        self.used[s as usize] = self.field;
        self.dirty = true;
        Some(s)
    }

    /// The slot of the texture unused the longest, taken from it (it gets a slot again when a field uses it); None: every
    /// slot is used by this field.
    fn victim(&mut self) -> Option<u32> {
        if !self.evict_ok || self.evict_none {
            return None;
        }
        loop {
            if self.evict.is_empty() {
                let (used, views, field) = (&self.used, &self.views, self.field);
                self.evict = (1..SLOTS).filter(|&s| used[s as usize] < field && views[s as usize].is_some()).collect();
                if self.evict.is_empty() {
                    self.evict_none = true;
                    return None;
                }
                self.evict.sort_unstable_by_key(|&s| std::cmp::Reverse(used[s as usize]));
            }
            let s = self.evict.pop()?;
            if self.used[s as usize] >= self.field || self.views[s as usize].is_none() {
                continue;
            }
            if let Some(o) = self.texs.get_mut(&self.owner[s as usize]) {
                if o.2 == s {
                    o.2 = 0;
                }
            }
            self.views[s as usize] = None;
            self.evictions += 1;
            return Some(s);
        }
    }

    /// Forget textures the renderer dropped (only this table still holds them); their slots are free again.
    pub fn prune(&mut self) {
        self.field += 1;
        self.evict.clear();
        self.evict_none = false;
        self.misses = 0;
        self.evictions = 0;
        let (views, free, dirty) = (&mut self.views, &mut self.free, &mut self.dirty);
        self.texs.retain(|_, e| {
            let keep = Arc::strong_count(&e.0) > 1;
            if !keep && e.2 != 0 {
                views[e.2 as usize] = None;
                free.push(e.2);
                *dirty = true;
            }
            keep
        });
    }

    /// This field's state -> slot table; the bind group is rebuilt only when a slot changed or the table grew.
    pub fn write_slots(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, table: &[u32]) {
        let need = (table.len().max(4) * 4) as u64;
        if need > self.slots.size() {
            self.slots = slot_buffer(dev, need.next_power_of_two());
            self.dirty = true;
        }
        q.write_buffer(&self.slots, 0, bytemuck::cast_slice(table));
        if self.dirty || self.bg.is_none() {
            // partly bound: up to the highest slot in use, rounded up to 64 (fewer rebuilds as textures come and go)
            let used = self.views.iter().rposition(Option::is_some).map_or(1, |s| s + 1);
            self.bound = if self.partial { (used.div_ceil(64) * 64).min(SLOTS as usize) as u32 } else { SLOTS };
            let views: Vec<&wgpu::TextureView> = self.views[..self.bound as usize].iter().map(|v| v.as_ref().unwrap_or(&self.dummy)).collect();
            self.bg = Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hw texture array"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&views) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.slots.as_entire_binding() },
                ],
            }));
            self.dirty = false;
        }
    }
}

impl Merge {
    /// Test: `n` live textures (held by the returned Arcs) that already own a slot, as a level's earlier fields leave them.
    #[cfg(test)]
    pub fn fill(&mut self, dev: &wgpu::Device, bgl1: &wgpu::BindGroupLayout, n: usize) -> Vec<Arc<wgpu::BindGroup>> {
        let tx = dev.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        (0..n).map(|_| {
            let view = tx.create_view(&Default::default());
            let bg = Arc::new(dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: bgl1, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }] }));
            self.add(&bg, view);
            self.slot(&bg);
            bg
        }).collect()
    }
}

fn slot_buffer(dev: &wgpu::Device, size: u64) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hw texture slots"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

/// Joins neighbouring ordinary draws that `ok` allows (both drawn through the array) and `draws_joinable` with any texture:
/// never across an upload barrier, never reordered. Barrier indices follow. Returns the draws merged away.
pub(crate) fn merge_draws(draws: &mut Vec<Draw>, barriers: &mut [(usize, usize)], ok: impl Fn(&Draw) -> bool) -> u32 {
    let before = draws.len();
    let mut out: Vec<Draw> = Vec::with_capacity(before);
    let mut bi = 0;
    for (k, d) in draws.drain(..).enumerate() {
        let mut cut = false;
        while bi < barriers.len() && barriers[bi].0 == k {
            barriers[bi].0 = out.len();
            bi += 1;
            cut = true;
        }
        match out.last_mut() {
            Some(p) if !cut && p.tie == 0 && super::draws_joinable(p, &d, true) && ok(p) && ok(&d) => {
                p.multi_tex |= p.tex != d.tex;
                (p.st_lo, p.st_hi) = (p.st_lo.min(d.st_lo), p.st_hi.max(d.st_hi));
                p.n += d.n;
                p.bb = [p.bb[0].min(d.bb[0]), p.bb[1].min(d.bb[1]), p.bb[2].max(d.bb[2]), p.bb[3].max(d.bb[3])];
                p.reorder_under &= d.reorder_under;
            }
            _ => out.push(d),
        }
    }
    let n = out.len();
    for b in &mut barriers[bi..] {
        b.0 = n;
    }
    *draws = out;
    (before - n) as u32
}
