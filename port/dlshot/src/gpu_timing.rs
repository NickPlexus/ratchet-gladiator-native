//! DRAW-2 (DL_GPU_TIMING=1, off by default): GPU timestamps at the start and end of every `hw field`, DATE setup and
//! zcopy pass of a field. A pass's end stamp comes after its MSAA resolve (wgpu dx12 `end_render_pass`), so a pass's time
//! includes the resolve; the gap before a pass holds what ran outside passes (frame copies, uploads, ROV shadows, the hero
//! and relight passes). The readback waits for the GPU at the end of the field: a diagnostic, not for play.

pub(crate) const FIELD: u8 = 0;
pub(crate) const DATE: u8 = 1;
pub(crate) const ZCOPY: u8 = 2;
pub(crate) const PART_RESOLVE: u8 = 3;
/// `between` bits: what was recorded since the previous timed pass
pub(crate) const COPY: u8 = 1;
pub(crate) const UPLOAD: u8 = 2;
pub(crate) const ROV: u8 = 4;
pub(crate) const EXTRA: u8 = 8;

const MAX: u32 = 4096;

pub(crate) fn requested() -> bool {
    std::env::var_os("DL_GPU_TIMING").is_some_and(|v| v == "1")
}

#[derive(Clone, Copy)]
struct Meta {
    kind: u8,
    draws: u32,
    resolve: bool,
    between: u8,
}

/// One field's numbers (ms).
#[derive(Default, Debug, Clone)]
pub struct Summary {
    pub total: f32,
    pub field: f32,
    pub field_passes: u32,
    pub resolving: u32,
    /// median time of a field pass with at most 2 draws (its fixed cost: load, store, resolve) and that times the passes
    pub fixed: f32,
    pub fixed_all: f32,
    pub date: f32,
    pub zcopy: f32,
    /// DL_PASS_MERGE: resolves of a frame read's rectangle
    pub part: f32,
    pub parts: u32,
    /// gaps before passes by what ran there: copies, uploads, ROV shadows, hero / relight, nothing recorded
    pub gap_copy: f32,
    pub gap_upload: f32,
    pub gap_rov: f32,
    pub gap_extra: f32,
    pub gap_none: f32,
    /// the slowest field passes: (ms, draws)
    pub top: Vec<(f32, u32)>,
}

impl std::fmt::Display for Summary {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "gpu-ts total {:.2} | field {:.2} in {} passes ({} resolve), fixed ~{:.3}/pass = {:.2} | date {:.2} zcopy {:.2} part-resolve {:.2} in {} | gaps copy {:.2} upload {:.2} rov {:.2} hero/relight {:.2} other {:.2} | slowest",
            self.total, self.field, self.field_passes, self.resolving, self.fixed, self.fixed_all, self.date, self.zcopy, self.part, self.parts,
            self.gap_copy, self.gap_upload, self.gap_rov, self.gap_extra, self.gap_none)?;
        for (ms, n) in &self.top {
            write!(f, " {ms:.2}/{n}")?;
        }
        Ok(())
    }
}

pub(crate) struct GpuTiming {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period: f32,
    meta: Vec<Meta>,
    pub between: u8,
    pub last: Summary,
}

impl GpuTiming {
    pub fn new(dev: &wgpu::Device, q: &wgpu::Queue) -> Option<GpuTiming> {
        if !dev.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let qs = dev.create_query_set(&wgpu::QuerySetDescriptor { label: Some("hw timing"), ty: wgpu::QueryType::Timestamp, count: MAX });
        let size = MAX as u64 * 8;
        let resolve = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hw timing resolve"), size, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hw timing read"), size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        Some(GpuTiming { qs, resolve, read, period: q.get_timestamp_period(), meta: Vec::new(), between: 0, last: Summary::default() })
    }

    /// The stamps of the next pass (None past the query set: that pass is not timed).
    pub fn writes(&mut self, kind: u8, resolve: bool) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let k = self.meta.len() as u32;
        if 2 * k + 2 > MAX {
            return None;
        }
        self.meta.push(Meta { kind, draws: 0, resolve, between: std::mem::take(&mut self.between) });
        Some(wgpu::RenderPassTimestampWrites { query_set: &self.qs, beginning_of_pass_write_index: Some(2 * k), end_of_pass_write_index: Some(2 * k + 1) })
    }

    pub fn set_draws(&mut self, n: u32) {
        if let Some(m) = self.meta.last_mut() {
            m.draws = n;
        }
    }

    /// Before the field's last submit.
    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        let n = 2 * self.meta.len() as u32;
        if n > 0 {
            enc.resolve_query_set(&self.qs, 0..n, &self.resolve, 0);
            enc.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, n as u64 * 8);
        }
    }

    /// After the field's last submit: waits for the GPU and sums the field.
    pub fn collect(&mut self, dev: &wgpu::Device) {
        let n = self.meta.len();
        if n == 0 {
            return;
        }
        let slice = self.read.slice(..n as u64 * 16);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        let t: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        self.read.unmap();
        let ms = |a: u64, b: u64| b.saturating_sub(a) as f32 * self.period * 1e-6;
        let mut s = Summary { total: ms(t[0], t[2 * n - 1]), ..Default::default() };
        let mut small = Vec::new();
        let mut field = Vec::new();
        for (k, m) in self.meta.iter().enumerate() {
            let d = ms(t[2 * k], t[2 * k + 1]);
            match m.kind {
                FIELD => {
                    s.field += d;
                    s.field_passes += 1;
                    s.resolving += m.resolve as u32;
                    field.push((d, m.draws));
                    if m.draws <= 2 {
                        small.push(d);
                    }
                }
                DATE => s.date += d,
                PART_RESOLVE => {
                    s.part += d;
                    s.parts += 1;
                }
                _ => s.zcopy += d,
            }
            if k > 0 {
                let g = ms(t[2 * k - 1], t[2 * k]);
                match m.between {
                    b if b & UPLOAD != 0 => s.gap_upload += g,
                    b if b & ROV != 0 => s.gap_rov += g,
                    b if b & EXTRA != 0 => s.gap_extra += g,
                    b if b & COPY != 0 => s.gap_copy += g,
                    _ => s.gap_none += g,
                }
            }
        }
        small.sort_by(f32::total_cmp);
        s.fixed = small.get(small.len() / 2).copied().unwrap_or(0.0);
        s.fixed_all = s.fixed * s.field_passes as f32;
        field.sort_by(|a, b| b.0.total_cmp(&a.0));
        s.top = field.into_iter().take(5).collect();
        self.last = s;
        self.meta.clear();
    }
}
