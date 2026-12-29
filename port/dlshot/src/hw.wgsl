// Hardware GS renderer (hw.rs): one field's captured prims drawn with the GPU rasterizer.
// Target: Rgba16Float in GS units (rgb 0..255, alpha a / 128), so the GS blend (A - B) * C / 128 + D maps onto
// fixed-function blending with C = source alpha, destination alpha or the blend constant (FIX / 128).

override gs_anisotropy: f32 = 1.0;
// 1: anisotropic filtering by the GPU's sampler where the wrap modes allow it; 0 (DL_ANISO_HW=0): the shader loop only.
override gs_aniso_hw: f32 = 1.0;
// DL_DRAW_EARLYZ (hw.rs Key::nd): 1 = the pipeline's draws cannot fail the alpha test, no discard compiled in (early depth)
override gs_no_atst: f32 = 0.0;
// DL_DRAW_FSCLASS (hw.rs Key::cls, fs_class): 0 every path; 1 no texture; 2 game textures only; 3 game textures and HD
// replacements. A class leaves out the code its draws never reach.
override gs_cls: f32 = 0.0;
// Mip level choice: 0 from the real screen footprint (default), 1 the game's Q/K choice (DL_MIP_GAME=1),
// 2 / 3 = 1 / 0 tinted by level (DL_MIP_VIEW=game / DL_MIP_VIEW=1).
override gs_mip_mode: f32 = 1.0; // TODO SETTINGS-2: 0 once hw.rs passes the constant and frames are checked

struct St {
    // w0 flags: 0 tme, 1 fst, 2 fge, 3 tcc, 4-5 tfx, 6 ate, 7-9 atst, 10-17 aref, 18 invert alpha test (fail ok),
    // 19 lcm, 20-21 L, 22-24 mxl, 25-27 mmin, 28 mmag, 29 fba, 30 texture = the target, 31 (with 30) PSMT8H through a palette
    a: vec4<u32>, // flags, K (i16 x 16) low 16 bits + blend FIX bits 16-23, tw, th
    b: vec4<u32>, // wms, wmt, minu, maxu
    c: vec4<u32>, // minv, maxv, fogcol rgb, aux flags
    // c.w low 16: palette index or 16-bit target TA0/TA1. Bits 23/24 for a target read: 16-bit format / AEM.
};

@group(0) @binding(0) var<storage, read> sts: array<St>;
@group(0) @binding(1) var<uniform> view: vec4<f32>; // 2 / (w * scale), 2 / (h * scale), scale, 0
@group(0) @binding(2) var<storage, read> cluts: array<u32>; // PSMT8H palettes, 256 RGBA8 words each (St c.w = palette number)
// Anisotropic linear samplers (anisotropy_clamp = DL_ANISO) by wrap mode, u then v: r repeat, c clamp.
@group(0) @binding(3) var smp_rr: sampler;
@group(0) @binding(4) var smp_rc: sampler;
@group(0) @binding(5) var smp_cr: sampler;
@group(0) @binding(6) var smp_cc: sampler;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(2) @binding(0) var blend_dst: texture_2d<f32>;
// DL_TWEEN (TWEEN-1, hw.rs Tween): the field drawn again for another camera. f maps a vertex of this target (NDC x, y down,
// depth 0..1, w 1) to its clip position for that camera; on.x 1: this draw moves, on.y 1: its texture coordinates follow
// the screen too (a draw sampling its own target under itself); on.zw: the target's size in pixels. on.x 0: as before.
struct Tw { f: mat4x4<f32>, on: vec4<f32> };
@group(0) @binding(7) var<uniform> tw: Tw;

struct VIn {
    @location(0) pos: vec2<f32>,
    @location(1) z: f32,
    @location(2) fog: f32,
    @location(3) rgba: vec4<u32>,
    @location(4) stq: vec3<f32>,
    @location(5) st: u32,
};

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) rgba: vec4<f32>,
    @location(1) stq: vec3<f32>,
    @location(2) fog: f32,
    @location(3) @interpolate(flat) st: u32,
};

@vertex
fn vs(v: VIn, @builtin(instance_index) inst: u32) -> VOut {
    var o: VOut;
    let p = v.pos;
    o.pos = vec4<f32>(p.x, -p.y, v.z, 1.0);
    o.rgba = vec4<f32>(v.rgba);
    o.stq = v.stq;
    o.fog = v.fog;
    o.st = v.st + inst;
    if tw.on.x != 0.0 {
        // Kept homogeneous: the GPU then interpolates colour, STQ and UV with 1 / w', which is linear on the field's own
        // screen (what the GS drew), and clips w' <= 0. Depth stays inside 0..w' so a far surface is not cut away.
        let h = tw.f * vec4<f32>(p.x, p.y, v.z, 1.0);
        o.pos = vec4<f32>(h.x, -h.y, select(h.z, clamp(h.z, 0.0, h.w), h.w > 0.0), h.w);
        let s = sts[o.st];
        if tw.on.y != 0.0 && h.w > 1e-6 && (s.a.x & 2u) == 0u && abs(v.stq.z) > 1e-20 {
            // the texel this vertex reads, moved as far as the vertex moved on the screen (native pixels); Q = w' makes
            // S/Q, T/Q linear on the new screen
            let half = tw.on.zw * 0.5;
            let tsz = vec2<f32>(f32(s.a.z), f32(s.a.w));
            let moved = ((h.xy / h.w - p) * half) / view.z;
            let uv = v.stq.xy / v.stq.z * tsz + moved;
            o.stq = vec3<f32>(uv / tsz * h.w, h.w);
        }
    }
    return o;
}

fn wrap(m: u32, c: i32, size: u32, lo: u32, hi: u32) -> u32 {
    switch m {
        case 0u: { return u32(c) & (size - 1u); }
        case 1u: { return u32(clamp(c, 0, i32(size) - 1)); }
        case 2u: { return u32(max(min(max(c, i32(lo)), i32(hi)), 0)); }
        default: { return (u32(c) & lo) | hi; }
    }
}

// Scale of the target a state samples (St c.w bits 20-21, set by hw.rs; 0 = the pass's own scale).
fn src_scale(s: St) -> u32 {
    let k = (s.c.w >> 20u) & 3u;
    return select(u32(view.z), k, k != 0u);
}

// TEX0 still defines UV and repeat. A replacement region outside TEX0 has
// a larger backing texture, with the storage exponents in c.w bits 24..31.
fn hd_storage_size(s: St, lv: u32, nominal: vec2<u32>) -> vec2<u32> {
    if (s.c.w & (1u << 23u)) == 0u {
        return nominal;
    }
    let exponents = vec2<u32>((s.c.w >> 24u) & 15u, s.c.w >> 28u);
    return max((vec2<u32>(1u) << exponents) >> vec2<u32>(lv), vec2<u32>(1u));
}

fn texel(s: St, x: i32, y: i32, lv: u32) -> vec4<f32> {
    let tw = max(s.a.z >> lv, 1u);
    let th = max(s.a.w >> lv, 1u);
    let xx = wrap(s.b.x, x, tw, s.b.z >> lv, s.b.w >> lv);
    let yy = wrap(s.b.y, y, th, s.c.x >> lv, s.c.y >> lv);
    if gs_cls == 0.0 && (s.a.x & (1u << 30u)) != 0u {
        // the target itself (snapshot in GS units: rgb 0..255, alpha a / 128), at the centre of the scaled texel
        let sc = src_scale(s);
        let d = textureDimensions(tex);
        let p = vec2<u32>(min(xx * sc + sc / 2u, d.x - 1u), min(yy * sc + sc / 2u, d.y - 1u));
        let v = textureLoad(tex, p, 0);
        let g = floor(vec4<f32>(v.rgb, v.a * 128.0) + 0.001);
        if (s.a.x & (1u << 31u)) != 0u {
            // PSMT8H: the target's alpha byte is the palette index
            let e = cluts[(s.c.w & 65535u) * 256u + (u32(g.a) & 255u)];
            return vec4<f32>(f32(e & 255u), f32((e >> 8u) & 255u), f32((e >> 16u) & 255u), f32(e >> 24u));
        }
        if (s.c.w & (1u << 23u)) != 0u {
            let rgb = vec3<u32>(clamp(g.rgb, vec3<f32>(0.0), vec3<f32>(255.0))) & vec3<u32>(248u);
            let ta0 = s.c.w & 255u;
            let ta1 = (s.c.w >> 8u) & 255u;
            let zero_alpha = (s.c.w & (1u << 24u)) != 0u && all(rgb == vec3<u32>(0u));
            let alpha = select(select(ta0, 0u, zero_alpha), ta1, g.a >= 128.0);
            return vec4<f32>(vec3<f32>(rgb), f32(alpha));
        }
        return g;
    }
    var coord = vec2<u32>(min(xx, tw - 1u), min(yy, th - 1u));
    if (gs_cls == 0.0 || gs_cls == 3.0) && (s.c.w & (1u << 22u)) != 0u {
        let storage = hd_storage_size(s, lv, vec2<u32>(tw, th));
        let ratio = textureDimensions(tex, i32(lv)) / storage;
        coord = min(vec2<u32>(xx, yy), storage - vec2<u32>(1u));
        coord = coord * ratio + ratio / 2u;
    }
    return floor(textureLoad(tex, coord, i32(lv)) * 255.0 + 0.5);
}

// One pixel of a target texture at its own (scaled) resolution, in GS units, clamped to [lo, hi].
fn target_px(x: i32, y: i32, lo: vec2<i32>, hi: vec2<i32>) -> vec4<f32> {
    let q = clamp(vec2<i32>(x, y), lo, hi);
    let v = textureLoad(tex, vec2<u32>(q), 0);
    return vec4<f32>(v.rgb, v.a * 128.0);
}

// A target read as a texture at scale > 1: sampled on the target's own pixel grid (the GS texel grid times the scale),
// so a pass that redraws through the frame (Ratchet's model, full-screen copies) keeps the upscaled, antialiased
// picture instead of one sample per GS pixel. CLAMP / REGION_CLAMP only (repeat modes use `texel`).
fn sample_target_hi(s: St, pu: f32, pv: f32, bil: bool) -> vec4<f32> {
    let sc = i32(src_scale(s));
    let d = vec2<i32>(textureDimensions(tex)) - vec2<i32>(1);
    var lo = vec2<i32>(0);
    var hi = vec2<i32>(min(d.x, i32(s.a.z) * sc - 1), min(d.y, i32(s.a.w) * sc - 1));
    if s.b.x == 2u {
        lo.x = i32(s.b.z) * sc;
        hi.x = min(d.x, (i32(s.b.w) + 1) * sc - 1);
    }
    if s.b.y == 2u {
        lo.y = i32(s.c.x) * sc;
        hi.y = min(d.y, (i32(s.c.y) + 1) * sc - 1);
    }
    let u = pu * f32(sc);
    let v = pv * f32(sc);
    if !bil {
        return floor(target_px(i32(floor(u)), i32(floor(v)), lo, hi) + 0.001);
    }
    let uu = u - 0.5;
    let vv = v - 0.5;
    let x0 = i32(floor(uu));
    let y0 = i32(floor(vv));
    let fx = uu - floor(uu);
    let fy = vv - floor(vv);
    let a = mix(target_px(x0, y0, lo, hi), target_px(x0 + 1, y0, lo, hi), fx);
    let b = mix(target_px(x0, y0 + 1, lo, hi), target_px(x0 + 1, y0 + 1, lo, hi), fx);
    return floor(mix(a, b, fy) + 0.001);
}

fn sample_native(s: St, u: f32, v: f32, lv: u32, bil: bool) -> vec4<f32> {
    if bil {
        let uu = u - 0.5;
        let vv = v - 0.5;
        let x0 = floor(uu);
        let y0 = floor(vv);
        let fx = floor((uu - x0) * 16.0);
        let fy = floor((vv - y0) * 16.0);
        let a = texel(s, i32(x0), i32(y0), lv) * (16.0 - fx) + texel(s, i32(x0) + 1, i32(y0), lv) * fx;
        let b = texel(s, i32(x0), i32(y0) + 1, lv) * (16.0 - fx) + texel(s, i32(x0) + 1, i32(y0) + 1, lv) * fx;
        return floor((a * (16.0 - fy) + b * fy) / 256.0);
    }
    return texel(s, i32(floor(u)), i32(floor(v)), lv);
}

fn hd_axis(mode: u32, p: i32, size: u32, storage: u32, ratio: i32, lo: u32, hi: u32) -> u32 {
    if mode == 1u || mode == 2u {
        let start = i32(select(0u, min(lo, hi), mode == 2u)) * ratio;
        let end = i32(select(size, min(hi + 1u, storage), mode == 2u)) * ratio - 1;
        return u32(clamp(p, min(start, end), end));
    }
    let native = i32(floor(f32(p) / f32(ratio)));
    return min(wrap(mode, native, size, lo, hi), storage - 1u) * u32(ratio) + u32(p - native * ratio);
}

fn hd_texel(s: St, p: vec2<i32>, size: vec2<u32>, storage: vec2<u32>, ratio: vec2<i32>, lv: u32) -> vec3<f32> {
    let x = hd_axis(s.b.x, p.x, size.x, storage.x, ratio.x, s.b.z >> lv, s.b.w >> lv);
    let y = hd_axis(s.b.y, p.y, size.y, storage.y, ratio.y, s.c.x >> lv, s.c.y >> lv);
    return textureLoad(tex, vec2<u32>(x, y), i32(lv)).rgb * 255.0;
}

fn sample_hd_rgb(s: St, uv: vec2<f32>, lv: u32, bil: bool) -> vec3<f32> {
    let size = max(s.a.zw >> vec2<u32>(lv), vec2<u32>(1u));
    let storage = hd_storage_size(s, lv, size);
    let ratio = vec2<i32>(textureDimensions(tex, i32(lv)) / storage);
    let scaled = uv * vec2<f32>(ratio);
    if !bil {
        return floor(hd_texel(s, vec2<i32>(floor(scaled)), size, storage, ratio, lv) + 0.5);
    }
    let centered = scaled - vec2<f32>(0.5);
    let base = vec2<i32>(floor(centered));
    let fraction = fract(centered);
    let top = mix(hd_texel(s, base, size, storage, ratio, lv), hd_texel(s, base + vec2<i32>(1, 0), size, storage, ratio, lv), fraction.x);
    let bottom = mix(hd_texel(s, base + vec2<i32>(0, 1), size, storage, ratio, lv), hd_texel(s, base + vec2<i32>(1, 1), size, storage, ratio, lv), fraction.x);
    return floor(mix(top, bottom, fraction.y) + 0.001);
}

fn sample_lv(s: St, pu: f32, pv: f32, lv: u32, bil: bool) -> vec4<f32> {
    // A scaled target with clamped wrap modes is sampled at its own resolution.
    if gs_cls == 0.0 && (s.a.x & (3u << 30u)) == (1u << 30u) && (s.c.w & (1u << 23u)) == 0u && src_scale(s) > 1u && (s.b.x == 1u || s.b.x == 2u) && (s.b.y == 1u || s.b.y == 2u) {
        return sample_target_hi(s, pu, pv, bil);
    }
    let uv = vec2<f32>(pu, pv) * (1.0 / f32(1u << lv));
    let native = sample_native(s, uv.x, uv.y, lv, bil);
    if (gs_cls == 0.0 || gs_cls == 3.0) && (s.c.w & (1u << 22u)) != 0u && (s.a.x & (1u << 30u)) == 0u {
        return vec4<f32>(sample_hd_rgb(s, uv, lv, bil), native.a);
    }
    return native;
}

// Filter the elongated footprint of an ordinary mipmapped texture.
// The console path still supplies alpha and handles sprites and framebuffer reads.
fn sample_aniso(s: St, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, mxl: u32, mmin: u32, gs_lod: f32, fallback: vec4<f32>) -> vec4<f32> {
    let xx = dot(dx, dx);
    let yy = dot(dy, dy);
    let major_axis = select(dy, dx, xx >= yy);
    let major = sqrt(max(xx, yy));
    if !(major > 1.25 && major < 65536.0) {
        return fallback;
    }
    let minor = max(abs(dx.x * dy.y - dx.y * dy.x) / major, 1.0);
    if !(major > 1.5 * minor) {
        return fallback;
    }
    if gs_aniso_hw != 0.0 && s.b.x <= 1u && s.b.y <= 1u && (s.c.w & (1u << 23u)) == 0u {
        let size = s.a.zw;
        let dims = textureDimensions(tex, 0);
        if all(size > vec2<u32>(0u)) && all(dims >= size) && all(dims % size == vec2<u32>(0u)) {
            // Footprint in texels of the bound texture (an HD replacement has ratio x more than the native one).
            let ratio = vec2<f32>(dims / size);
            let hx = dx * ratio;
            let hy = dy * ratio;
            let hxx = dot(hx, hx);
            let hyy = dot(hy, hy);
            let h_major = sqrt(max(hxx, hyy));
            let dir = select(hy, hx, hxx >= hyy) / h_major;
            let h_minor = abs(hx.x * hy.y - hx.y * hy.x) / h_major;
            // Never finer than the game's level (gs_lod), never coarser than MXL.
            let top = exp2(f32(mxl));
            let minor_len = clamp(max(h_minor, exp2(gs_lod)), 1.0, top);
            let major_len = clamp(h_major, minor_len, top * gs_anisotropy);
            let fd = vec2<f32>(dims);
            let gx = dir * major_len / fd;
            let gy = vec2<f32>(-dir.y, dir.x) * minor_len / fd;
            let coord = uv / vec2<f32>(size);
            var hw_t: vec4<f32>;
            if s.b.x == 0u {
                if s.b.y == 0u {
                    hw_t = textureSampleGrad(tex, smp_rr, coord, gx, gy);
                } else {
                    hw_t = textureSampleGrad(tex, smp_rc, coord, gx, gy);
                }
            } else {
                if s.b.y == 0u {
                    hw_t = textureSampleGrad(tex, smp_cr, coord, gx, gy);
                } else {
                    hw_t = textureSampleGrad(tex, smp_cc, coord, gx, gy);
                }
            }
            return vec4<f32>(floor(hw_t.rgb * 255.0 + 0.001), fallback.a);
        }
    }
    let taps = u32(min(gs_anisotropy, ceil(major / minor)));
    // Honor the game's Q/K mip choice even when the anisotropic footprint is narrower.
    let lod = clamp(max(gs_lod, log2(max(minor, major / f32(taps)))), 0.0, f32(mxl));
    let l0 = u32(select(floor(lod + 0.5), floor(lod), mmin == 5u));
    let fraction = select(0.0, fract(lod), mmin == 5u && l0 < mxl);
    var rgb = vec3<f32>(0.0);
    for (var j = 0u; j < taps; j++) {
        let position = uv + major_axis * ((f32(j) + 0.5) / f32(taps) - 0.5);
        let a = sample_lv(s, position.x, position.y, l0, true).rgb;
        if fraction > 0.0 {
            let b = sample_lv(s, position.x, position.y, l0 + 1u, true).rgb;
            rgb += mix(a, b, fraction);
        } else {
            rgb += a;
        }
    }
    return vec4<f32>(floor(rgb / f32(taps)), fallback.a);
}

@fragment
fn fs_shadow_count(i: VOut) -> @location(0) vec4<f32> {
    let step = select(-1.0, 1.0, i.rgba.a > 128.0);
    return vec4<f32>(0.0, 0.0, 0.0, step / 128.0);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    return fs_body(i);
}

fn fs_body(i: VOut) -> vec4<f32> {
    var stq_dx = vec3<f32>(0.0);
    var stq_dy = vec3<f32>(0.0);
    if gs_anisotropy > 1.0 || gs_mip_mode == 0.0 || gs_mip_mode == 3.0 {
        stq_dx = dpdx(i.stq);
        stq_dy = dpdy(i.stq);
    }
    let s = sts[i.st];
    let fl = s.a.x;
    var c = clamp(floor(i.rgba), vec4<f32>(0.0), vec4<f32>(255.0));
    if gs_cls != 1.0 && (fl & 1u) != 0u {
        var pu: f32;
        var pv: f32;
        if (fl & 2u) != 0u {
            pu = i.stq.x;
            pv = i.stq.y;
        } else {
            pu = i.stq.x / i.stq.z * f32(s.a.z);
            pv = i.stq.y / i.stq.z * f32(s.a.w);
        }
        let mmag = (fl >> 28u) & 1u;
        let mmin = (fl >> 25u) & 7u;
        let mxl = (fl >> 22u) & 7u;
        let k = f32((bitcast<i32>(s.a.y) << 16u) >> 16u) / 16.0;
        var lod = k;
        if ((fl >> 19u) & 1u) == 0u {
            lod = -log2(abs(i.stq.z)) * f32(1u << ((fl >> 20u) & 3u)) + k;
        }
        // The game's Q/K level is tuned for 512x448: at a higher render scale it picks blurry copies right in front of
        // the camera. Take the level from the texels per rendered pixel instead (never coarser than the game's) and
        // blend neighbouring levels so no edge shows. Only perspective-mapped, Q-based (LCM 0) textures of the game.
        var mm = mmin;
        if (gs_mip_mode == 0.0 || gs_mip_mode == 3.0) && ((fl >> 19u) & 1u) == 0u && (fl & ((1u << 30u) | 2u)) == 0u &&
                mxl > 0u && mmin >= 2u && mmin <= 5u && abs(i.stq.z) > 0.000001 {
            let texsize = vec2<f32>(f32(s.a.z), f32(s.a.w));
            let nuv = i.stq.xy / i.stq.z;
            let ddx = (stq_dx.xy - nuv * stq_dx.z) * texsize / i.stq.z;
            let ddy = (stq_dy.xy - nuv * stq_dy.z) * texsize / i.stq.z;
            let footprint = sqrt(max(dot(ddx, ddx), dot(ddy, ddy)));
            lod = min(lod, log2(max(footprint, 0.000001)));
            mm = select(select(mmin, 5u, mmin == 4u), 3u, mmin == 2u);
        }
        var t: vec4<f32>;
        let native_pixel = (i.pos.xy - vec2<f32>(0.5)) / view.z + vec2<f32>(0.5);
        if gs_cls == 0.0 && (s.c.w & (1u << 19u)) != 0u && all(abs(vec2<f32>(pu, pv) - native_pixel) <= vec2<f32>(0.125)) {
            // The console samples the current pixel. Resolve to the corresponding high-resolution
            // pixel so adjacent native texels don't carry alpha across the shadow edge.
            let alpha = textureLoad(tex, vec2<i32>(i.pos.xy), 0).a;
            t = vec4<f32>(0.0, 0.0, 0.0, floor(alpha * 128.0 + 0.001));
        } else if !(lod > 0.0) {
            t = sample_lv(s, pu, pv, 0u, mmag == 1u);
        } else {
            let lin = mm == 1u || mm == 4u || mm == 5u;
            let ld = min(lod, 16.0);
            if mm == 2u || mm == 4u {
                t = sample_lv(s, pu, pv, min(u32(ld + 0.5), mxl), lin);
            } else if mm == 3u || mm == 5u {
                let l0 = min(u32(ld), mxl);
                var fr = 0.0;
                if l0 < mxl {
                    fr = min(floor((ld - floor(ld)) * 256.0), 255.0);
                }
                let t0 = sample_lv(s, pu, pv, l0, lin);
                if fr == 0.0 {
                    t = t0;
                } else {
                    let t1 = sample_lv(s, pu, pv, min(l0 + 1u, mxl), lin);
                    t = floor((t0 * (256.0 - fr) + t1 * fr) / 256.0);
                }
            } else {
                t = sample_lv(s, pu, pv, 0u, lin);
            }
        }
        if gs_anisotropy > 1.0 && (fl & ((1u << 30u) | (1u << 19u) | 2u)) == 0u &&
                mxl > 0u && (mm == 4u || mm == 5u) && abs(i.stq.z) > 0.000001 {
            let texsize = vec2<f32>(f32(s.a.z), f32(s.a.w));
            let normalized_uv = i.stq.xy / i.stq.z;
            let dx = (stq_dx.xy - normalized_uv * stq_dx.z) * texsize / i.stq.z;
            let dy = (stq_dy.xy - normalized_uv * stq_dy.z) * texsize / i.stq.z;
            t = sample_aniso(s, vec2<f32>(pu, pv), dx, dy, mxl, mm, lod, t);
        }
        if gs_mip_mode >= 2.0 && mxl > 0u && (fl & ((1u << 30u) | 2u)) == 0u {
            // diagnostic: red 0, green 1, blue 2, yellow 3, magenta 4, cyan 5, white 6
            let tint = array<vec3<f32>, 7>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0),
                vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(1.0, 1.0, 1.0));
            let lv = min(u32(clamp(lod, 0.0, f32(mxl)) + select(0.5, 0.0, mm == 3u || mm == 5u)), 6u);
            t = vec4<f32>(mix(t.rgb, tint[lv] * 128.0, 0.6), t.a);
        }
        let tfx = (fl >> 4u) & 3u;
        let tcc = (fl & 8u) != 0u;
        if tfx == 0u {
            c = vec4<f32>(min(floor(t.rgb * c.rgb / 128.0), vec3<f32>(255.0)), select(c.a, min(floor(t.a * c.a / 128.0), 255.0), tcc));
        } else if tfx == 1u {
            c = vec4<f32>(t.rgb, select(c.a, t.a, tcc));
        } else {
            let a = c.a;
            c = vec4<f32>(min(floor(t.rgb * c.rgb / 128.0) + a, vec3<f32>(255.0)), a);
            if tcc {
                c.a = select(t.a, min(t.a + a, 255.0), tfx == 2u);
            }
        }
    }
    if (fl & 4u) != 0u {
        let f = floor(i.fog);
        let fc = vec3<f32>(f32(s.c.z & 255u), f32((s.c.z >> 8u) & 255u), f32((s.c.z >> 16u) & 255u));
        c = vec4<f32>(floor((c.rgb * f + fc * (255.0 - f)) / 256.0), c.a);
    }
    if (fl & 64u) != 0u && gs_no_atst == 0.0 {
        let aref = f32((fl >> 10u) & 255u);
        var ok = true;
        switch (fl >> 7u) & 7u {
            case 0u: { ok = false; }
            case 1u: { ok = true; }
            case 2u: { ok = c.a < aref; }
            case 3u: { ok = c.a <= aref; }
            case 4u: { ok = c.a == aref; }
            case 5u: { ok = c.a >= aref; }
            case 6u: { ok = c.a > aref; }
            default: { ok = c.a != aref; }
        }
        if ok == ((fl & (1u << 18u)) != 0u) {
            discard;
        }
    }
    if gs_cls == 0.0 && (s.c.w & (1u << 16u)) != 0u && ((s.c.w & (1u << 18u)) == 0u || c.a >= 128.0) {
        // (A - B) * C / 128 + D with the codes in c.z bits 24-31 (A, B, D: 0 Cs, 1 Cd, 2 zero; C: 0 As, 1 Ad, 2 FIX)
        let dpx = textureLoad(blend_dst, vec2<i32>(i.pos.xy), 0);
        let dst = vec3<i32>(floor(clamp(dpx.rgb, vec3<f32>(0.0), vec3<f32>(255.0))));
        let cs = vec3<i32>(c.rgb);
        let code = s.c.z >> 24u;
        let ca = select(vec3<i32>(0), select(cs, dst, (code & 3u) == 1u), (code & 3u) < 2u);
        let cb = select(vec3<i32>(0), select(cs, dst, ((code >> 2u) & 3u) == 1u), ((code >> 2u) & 3u) < 2u);
        let cd = select(vec3<i32>(0), select(cs, dst, ((code >> 6u) & 3u) == 1u), ((code >> 6u) & 3u) < 2u);
        let csel = (code >> 4u) & 3u;
        let cc = select(select(i32(c.a), i32(floor(dpx.a * 128.0 + 0.5)), csel == 1u), i32((s.a.y >> 16u) & 255u), csel == 2u);
        let rgb = cd + (((ca - cb) * cc) >> vec3<u32>(7u));
        c = vec4<f32>(vec3<f32>(select(rgb & vec3<i32>(255), clamp(rgb, vec3<i32>(0), vec3<i32>(255)), (s.c.w & (1u << 17u)) != 0u)), c.a);
    }
    var a = c.a;
    if (fl & (1u << 29u)) != 0u {
        a = max(a, 128.0);
    }
    return vec4<f32>(c.rgb, a / 128.0);
}


// ---- Native ties (ties.rs, DL_NATIVE_TIES): the tie program's vertices computed here instead of by VU1 ----
struct TieV { d: vec4<f32>, p: vec4<f32>, stq: vec4<f32> }; // d.w: colour index (bits)
struct TieI { r: array<vec4<f32>, 6>, cbase: u32, cull: u32, pad0: u32, pad1: u32 };
struct TieP {
    st: u32, zmax: u32, pad0: u32, pad1: u32,
    ofs: vec2<f32>, pscale: f32, inv_z: f32,
    ndc: vec2<f32>, pad2: vec2<f32>,
};
@group(3) @binding(0) var<storage, read> tie_v: array<TieV>;
@group(3) @binding(1) var<storage, read> tie_t: array<vec4<u32>>; // corners (strip order), meta
@group(3) @binding(2) var<storage, read> tie_i: array<TieI>;
@group(3) @binding(3) var<storage, read> tie_c: array<u32>;
@group(3) @binding(4) var<uniform> tie_p: TieP;
// DL_DRAW_MERGE (draw_merge.rs): the draws' parameters in an array and the instance table (instance slot -> record, draw)
@group(3) @binding(4) var<storage, read> tie_pm: array<TieP>;
@group(3) @binding(5) var<storage, read> tie_r: array<vec2<u32>>;

struct VOutTie {
    @builtin(position) pos: vec4<f32>,
    // the GS interpolates colour, STQ and fog linearly on the screen
    @location(0) @interpolate(linear) rgba: vec4<f32>,
    @location(1) @interpolate(linear) stq: vec3<f32>,
    @location(2) @interpolate(linear) fog: f32,
    @location(3) @interpolate(flat) st: u32,
};

// VU1: acc = row3, + row0 x, + row1 y, then + row2 z; P = d + p * row4.x (the LOD morph)
fn tie_clip(i: TieI, v: TieV) -> vec4<f32> {
    let p = v.d.xyz + v.p.xyz * i.r[4].x;
    return i.r[3] + i.r[0] * p.x + i.r[1] * p.y + i.r[2] * p.z;
}

// ftoi4 of the projected x, y as 12.4 integers (the back-face test runs on what the GS would get)
fn tie_xy(c: vec4<f32>) -> vec2<f32> {
    let q = 1.0 / c.w;
    return vec2<f32>(vec2<i32>(vec2<f32>(c.x * q, c.y * q) * 16.0)) / 16.0;
}

@vertex
fn vs_tie(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOutTie {
    return tie_vertex(vi, ii, tie_p);
}

@vertex
fn vs_tie_m(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOutTie {
    let r = tie_r[ii];
    return tie_vertex(vi, r.x, tie_pm[r.y]);
}

fn tie_vertex(vi: u32, ii: u32, tp: TieP) -> VOutTie {
    let t = tie_t[vi / 3u];
    let k = vi % 3u;
    let inst = tie_i[ii];
    let v = tie_v[select(select(t.z, t.y, k == 1u), t.x, k == 0u)];
    let c = tie_clip(inst, v);
    let q = 1.0 / c.w;
    var o: VOutTie;
    // GS 12.4 position (not truncated) -> the target's NDC as hw.rs maps a GS vertex
    let g = vec2<f32>(c.x * q, c.y * q) * 16.0;
    let n = ((g - tp.ofs) / 16.0 * tp.pscale + vec2<f32>(0.5)) * tp.ndc - vec2<f32>(1.0);
    // Z as the GS gets it: ftoi4(z / w) >> 4, 24 bits, clamped to the Z format
    let zi = u32((i32(c.z * q * 16.0) >> 4u) & 0xffffff);
    let z = f32(min(zi, tp.zmax)) * tp.inv_z;
    o.pos = vec4<f32>(n.x * c.w, -n.y * c.w, z * c.w, c.w);
    var sq = q;
    if tw.on.x != 0.0 {
        // DL_TWEEN: the same clip vector moved by f (w'' = c.w * w'); colour and STQ stay linear on the screen as the GS
        // does, so STQ / w' keeps S/Q, T/Q linear on the field's own screen
        let h = tw.f * (o.pos * vec4<f32>(1.0, -1.0, 1.0, 1.0));
        o.pos = vec4<f32>(h.x, -h.y, select(h.z, clamp(h.z, 0.0, h.w), h.w > 0.0), h.w);
        sq = select(q, 1.0 / h.w, abs(h.w) > 1e-20);
    }
    // back-face run (entry 2): the triangle's MAC sign / zero bits against the strip's winding XOR the instance's flags
    if (inst.cull & 0x80000000u) != 0u && (t.w & 2u) != 0u {
        let a = tie_xy(tie_clip(inst, tie_v[t.x]));
        let b = tie_xy(tie_clip(inst, tie_v[t.y]));
        let e = tie_xy(tie_clip(inst, tie_v[t.z]));
        let u = b - a;
        let w = e - b;
        let cz = select(u.x * w.y - u.y * w.x, w.x * u.y - w.y * u.x, (t.w & 1u) != 0u);
        let mac = select(select(0u, 0x20u, cz < 0.0), 0x02u, cz == 0.0);
        if mac == ((inst.cull ^ (t.w >> 16u)) & 0xffffu) {
            o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        }
    }
    o.stq = v.stq.xyz * sq;
    let col = tie_c[inst.cbase + bitcast<u32>(v.d.w)];
    o.rgba = vec4<f32>(f32(col & 0xffu), f32((col >> 8u) & 0xffu), f32((col >> 16u) & 0xffu), f32(col >> 24u));
    o.fog = f32((u32(i32(inst.r[5].w * 16.0)) >> 4u) & 0xffu);
    o.st = tp.st;
    return o;
}

@fragment
fn fs_tie(i: VOutTie) -> @location(0) vec4<f32> {
    var o: VOut;
    o.pos = i.pos;
    o.rgba = i.rgba;
    o.stq = i.stq;
    o.fog = i.fog;
    o.st = i.st;
    return fs_body(o);
}

// present: the target (GS units) stretched to the window, 0..255 -> 0..1
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;

struct BOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) i: u32) -> BOut {
    var o: BOut;
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}

override display_gain: f32 = 1.0;
@fragment
fn fs_blit(i: BOut) -> @location(0) vec4<f32> {
    let c = textureSample(src, smp, i.uv);
    let rgb = clamp(floor(c.rgb) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * display_gain / (1.0 + (display_gain - 1.0) * rgb), 1.0);
}

// DL_REPROJECT: the field's depth copied out (R32Float), then the last field drawn again for a camera moved on
@group(0) @binding(0) var rpz: texture_depth_2d;
@group(0) @binding(0) var rpz_ms: texture_depth_multisampled_2d;
@fragment
fn fs_rp_depth(i: BOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(rpz, vec2<i32>(i.pos.xy), 0), 0.0, 0.0, 1.0);
}
@fragment
fn fs_rp_depth_ms(i: BOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(rpz_ms, vec2<i32>(i.pos.xy), 0), 0.0, 0.0, 1.0);
}
struct RpU {
    // rows of F = inverse(field camera) . shown camera (row vectors: clip = (x, y, z, 1) F)
    f0: vec4<f32>,
    f1: vec4<f32>,
    f2: vec4<f32>,
    f3: vec4<f32>,
    // target width, height; target pixels per GS pixel x, y
    size: vec4<f32>,
    mask0: vec4<u32>,
    mask1: vec4<u32>,
};
@group(0) @binding(2) var rp_depth: texture_2d<f32>;
@group(0) @binding(3) var<uniform> rp: RpU;
fn rp_ndc(p: vec2<f32>, d: f32) -> vec4<f32> {
    let gs = p / rp.size.zw + vec2<f32>(1792.0, 1824.0);
    return vec4<f32>((gs.x - 2048.0) / 1024.0, (gs.y - 2048.0) / 832.0, (8388112.5 - d * 16777216.0) / 8388079.5, 1.0);
}
fn rp_px(h: vec4<f32>) -> vec2<f32> {
    let n = h.xy / h.w;
    return (vec2<f32>(2048.0 + 1024.0 * n.x, 2048.0 + 832.0 * n.y) - vec2<f32>(1792.0, 1824.0)) * rp.size.zw;
}
fn rp_protected(p: vec2<f32>) -> bool {
    let tile = vec2<u32>(clamp(floor(p / rp.size.xy * 16.0), vec2<f32>(0.0), vec2<f32>(15.0)));
    let bit = tile.y * 16u + tile.x;
    let word = bit / 32u;
    var bits = rp.mask0[word % 4u];
    if (word >= 4u) { bits = rp.mask1[word % 4u]; }
    return (bits & (1u << (bit % 32u))) != 0u;
}
fn rp_fade(p: vec2<f32>) -> f32 {
    let tile_size = rp.size.xy / 16.0;
    let cell = vec2<i32>(floor(p / tile_size));
    var distance = 1e9;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let neighbor = cell + vec2<i32>(x, y);
            if (all(neighbor >= vec2<i32>(0)) && all(neighbor < vec2<i32>(16))) {
                let lo = vec2<f32>(neighbor) * tile_size;
                if (rp_protected(lo + tile_size * 0.5)) {
                    let delta = max(max(lo - p, p - (lo + tile_size)), vec2<f32>(0.0));
                    distance = min(distance, length(delta));
                }
            }
        }
    }
    return smoothstep(0.0, min(tile_size.x, tile_size.y) * 0.5, distance);
}
@fragment
fn fs_reproject(i: BOut) -> @location(0) vec4<f32> {
    let size = rp.size.xy;
    let pout = i.uv * size;
    let dims = vec2<i32>(textureDimensions(rp_depth));
    if (rp_protected(pout)) {
        let c = textureSampleLevel(src, smp, i.uv, 0.0);
        let rgb = clamp(floor(c.rgb) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(rgb * display_gain / (1.0 + (display_gain - 1.0) * rgb), 1.0);
    }
    // backward warp: find the source pixel whose world point lands on this one (fixed-point steps)
    var ps = pout;
    for (var k: i32 = 0; k < 4; k = k + 1) {
        let d = textureLoad(rp_depth, clamp(vec2<i32>(ps), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        let v = rp_ndc(ps, d);
        let h = v.x * rp.f0 + v.y * rp.f1 + v.z * rp.f2 + v.w * rp.f3;
        if (h.w <= 1e-6) { break; }
        ps = ps + (pout - rp_px(h));
    }
    if (any(ps != ps)) { ps = pout; }
    let shift = ps - pout;
    let magnitude = length(shift);
    ps = pout + shift * (1.0 - smoothstep(24.0, 64.0, magnitude)) * rp_fade(pout);
    if (any(ps < vec2<f32>(0.0)) || any(ps >= size) || rp_protected(ps)) { ps = pout; }
    let d0 = textureLoad(rp_depth, clamp(vec2<i32>(pout), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
    let d1 = textureLoad(rp_depth, clamp(vec2<i32>(ps), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
    if (abs(d0 - d1) > 0.02) { ps = pout; }
    let c = textureSampleLevel(src, smp, ps / size, 0.0);
    let rgb = clamp(floor(c.rgb) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * display_gain / (1.0 + (display_gain - 1.0) * rgb), 1.0);
}

// movies: bilinear (0), Lanczos2 with the ringing clamped to the nearest 2x2 (1), that + contrast-adaptive sharpening (2)
override movie_mode: u32 = 0u;
override movie_sharp: f32 = 0.25;
fn lz2(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1e-4) { return 1.0; }
    if (ax >= 2.0) { return 0.0; }
    let px = 3.14159265 * ax;
    return 2.0 * sin(px) * sin(px * 0.5) / (px * px);
}
fn mload(p: vec2<i32>, d: vec2<i32>) -> vec3<f32> {
    return textureLoad(src, clamp(p, vec2<i32>(0), d - vec2<i32>(1)), 0).rgb / 255.0;
}
@fragment
fn fs_movie(i: BOut) -> @location(0) vec4<f32> {
    var c: vec3<f32>;
    if (movie_mode == 0u) {
        c = textureSample(src, smp, i.uv).rgb / 255.0;
    } else {
        let d = vec2<i32>(textureDimensions(src));
        let t = i.uv * vec2<f32>(d) - 0.5;
        let b = floor(t);
        let f = t - b;
        let bi = vec2<i32>(b);
        var acc = vec3<f32>(0.0);
        var ws = 0.0;
        var lo = vec3<f32>(1.0);
        var hi = vec3<f32>(0.0);
        for (var y: i32 = -1; y <= 2; y = y + 1) {
            let wy = lz2(f32(y) - f.y);
            for (var x: i32 = -1; x <= 2; x = x + 1) {
                let w = lz2(f32(x) - f.x) * wy;
                let s = mload(bi + vec2<i32>(x, y), d);
                acc = acc + s * w;
                ws = ws + w;
                if (x >= 0 && x <= 1 && y >= 0 && y <= 1) { lo = min(lo, s); hi = max(hi, s); }
            }
        }
        c = clamp(acc / ws, lo, hi);
        if (movie_mode == 2u) {
            // AMD CAS / RCAS-style: the neighbours one source pixel away, sharpening limited by the local contrast
            let o = 1.0 / vec2<f32>(d);
            let n = textureSample(src, smp, i.uv + vec2<f32>(0.0, -o.y)).rgb / 255.0;
            let s2 = textureSample(src, smp, i.uv + vec2<f32>(0.0, o.y)).rgb / 255.0;
            let e = textureSample(src, smp, i.uv + vec2<f32>(o.x, 0.0)).rgb / 255.0;
            let w2 = textureSample(src, smp, i.uv + vec2<f32>(-o.x, 0.0)).rgb / 255.0;
            let mn = min(c, min(min(n, s2), min(e, w2)));
            let mx = max(c, max(max(n, s2), max(e, w2)));
            let amp = sqrt(clamp(min(mn, vec3<f32>(1.0) - mx) / max(mx, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
            let wv = amp * (-1.0 / mix(8.0, 5.0, movie_sharp));
            c = (c + (n + s2 + e + w2) * wv) / (vec3<f32>(1.0) + 4.0 * wv);
        }
    }
    let rgb = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb * display_gain / (1.0 + (display_gain - 1.0) * rgb), 1.0);
}

// DATE set-up: stencil 1 (pipeline Replace) where the target snapshot's alpha bit (a >= 0x80) equals DATM
@group(0) @binding(0) var dsnap: texture_2d<f32>;

@fragment
fn fs_ms_seed(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(dsnap, vec2<i32>(p.xy), 0);
}

@fragment
fn fs_date0(@builtin(position) p: vec4<f32>) {
    if textureLoad(dsnap, vec2<i32>(p.xy), 0).a >= 1.0 {
        discard;
    }
}

@fragment
fn fs_date1(@builtin(position) p: vec4<f32>) {
    if textureLoad(dsnap, vec2<i32>(p.xy), 0).a < 1.0 {
        discard;
    }
}

@group(0) @binding(0) var date_ms: texture_multisampled_2d<f32>;

@fragment
fn fs_date_ms0(@builtin(position) p: vec4<f32>, @builtin(sample_index) sample: u32) {
    if textureLoad(date_ms, vec2<i32>(p.xy), i32(sample)).a >= 1.0 {
        discard;
    }
}

@fragment
fn fs_date_ms1(@builtin(position) p: vec4<f32>, @builtin(sample_index) sample: u32) {
    if textureLoad(date_ms, vec2<i32>(p.xy), i32(sample)).a < 1.0 {
        discard;
    }
}

// DL_DRAW_DATE_MASK=1 (DRAW-4): the same set-up once per pixel, the samples to mark as the output coverage mask
// (fs_date_ms* run once per sample: 8 invocations a pixel at MSAA 8 over the whole target). Same tests as there, NaN included.
@fragment
fn fs_date_mask0(@builtin(position) p: vec4<f32>) -> @builtin(sample_mask) u32 {
    let c = vec2<i32>(p.xy);
    var m = 0u;
    for (var k = 0u; k < textureNumSamples(date_ms); k++) {
        if !(textureLoad(date_ms, c, i32(k)).a >= 1.0) {
            m |= 1u << k;
        }
    }
    return m;
}

@fragment
fn fs_date_mask1(@builtin(position) p: vec4<f32>) -> @builtin(sample_mask) u32 {
    let c = vec2<i32>(p.xy);
    var m = 0u;
    for (var k = 0u; k < textureNumSamples(date_ms); k++) {
        if !(textureLoad(date_ms, c, i32(k)).a < 1.0) {
            m |= 1u << k;
        }
    }
    return m;
}

// DL_PASS_MERGE (DRAW-2): the MSAA target resolved (the average of its samples) only inside the scissor, for a frame read
@fragment
fn fs_ms_resolve(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let c = vec2<i32>(p.xy);
    let n = textureNumSamples(date_ms);
    var s = vec4<f32>(0.0);
    for (var k = 0u; k < n; k++) {
        s += textureLoad(date_ms, c, i32(k));
    }
    return s / f32(n);
}

// Z re-layout (hw.rs zcopy): this target's depth = the main scene's Z buffer read with this target's FBW (GS pages are 64 x 32)
@group(0) @binding(0) var zsrc: texture_depth_2d;
@group(0) @binding(0) var zsrc_ms: texture_depth_multisampled_2d;
@group(0) @binding(1) var<uniform> zpar: vec4<u32>; // main FBW, this FBW, main scale, this target's scale (0: the main's)

fn zcopy_coords(p: vec4<f32>) -> vec2<u32> {
    let sc = zpar.z;
    let dc = select(sc, zpar.w, zpar.w != 0u);
    let X = u32(p.x);
    let Y = u32(p.y);
    let x = X / dc;
    let y = Y / dc;
    let pg = (y >> 5u) * zpar.y + (x >> 6u);
    let sx = (pg % zpar.x) * 64u + (x & 63u);
    let sy = (pg / zpar.x) * 32u + (y & 31u);
    // the same sub-pixel of the main's scaled pixel (the top-left one when this target is coarser)
    let qx = sx * sc + min(X % dc, sc - 1u);
    let qy = sy * sc + min(Y % dc, sc - 1u);
    return vec2<u32>(qx, qy);
}

@fragment
fn fs_zcopy(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
    let q = zcopy_coords(p);
    if any(q >= textureDimensions(zsrc)) {
        return 0.0;
    }
    return textureLoad(zsrc, vec2<i32>(q), 0);
}

@fragment
fn fs_zcopy_ms(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
    let q = zcopy_coords(p);
    if any(q >= textureDimensions(zsrc_ms)) {
        return 0.0;
    }
    // Larger GS depth is closer. Preserve the nearest occluder on the single-sample effect target.
    var z = 0.0;
    for (var i = 0u; i < textureNumSamples(zsrc_ms); i++) {
        z = max(z, textureLoad(zsrc_ms, vec2<i32>(q), i32(i)));
    }
    return z;
}
