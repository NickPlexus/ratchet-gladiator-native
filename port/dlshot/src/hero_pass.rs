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
    /// gradual shell reach from the first far-distance layer to the full close-up coat
    pub fur_extent: f32,
    /// XYOFFSET of the main context in pixels (1792 / 1824 in this game).
    pub ofx: f32,
    pub ofy: f32,
    /// emissive colour multiplier this field, r g b (hero_skin: the game's glow colour / 128, or the pulse)
    pub glow: [f32; 3],
    /// scissor in screen pixels (x0, y0, x1, y1; the game's Moby2d window in the menus), None = the whole target
    pub clip: Option<[f32; 4]>,
}

/// A texture and its mip chain (RGBA8, level 0 first).
pub type MipTex = (u32, u32, Vec<Vec<u8>>);

pub struct HeroPass {
    pipe: wgpu::RenderPipeline,
    groups: Vec<wgpu::BindGroup>,
    has_mat: Vec<bool>,
    ubgl: wgpu::BindGroupLayout,
    samples: u32,
    /// The asset's triangles (they never change): built on the first draw, rebuilt only if the submeshes change.
    indices: std::sync::Mutex<Option<HeroIndices>>,
}

struct HeroIndices {
    /// per submesh: its index list (Arc address) and vertex count
    key: Vec<(usize, u32)>,
    /// None: no triangle at all
    buf: Option<wgpu::Buffer>,
    /// per submesh: first and end index (indices are local to the submesh: drawn with its base vertex)
    spans: Vec<(u32, u32)>,
}

const SLOT: u64 = 256;

const SHADER: &str = r#"
struct P {
    vp0: vec4<f32>, vp1: vec4<f32>, vp2: vec4<f32>, vp3: vec4<f32>,
    eye: vec4<f32>,   // camera position, emissive r multiplier
    ldir: vec4<f32>,  // direction to the light, emissive g multiplier
    lcol: vec4<f32>,  // light colour, emissive b multiplier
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
    // Keep the projection in homogeneous coordinates: close camera cuts may cross c.w = 0.
    let pxw = ((2048.0 - u.view.x) * u.view.z + 0.5) * c.w + 1024.0 * u.view.z * c.x;
    let pyw = ((2048.0 - u.view.y) * u.view.z + 0.5) * c.w + 832.0 * u.view.z * c.y;
    var o: VOut;
    o.pos = vec4<f32>(pxw * 2.0 / u.size.x - c.w, c.w - pyw * 2.0 / u.size.y,
        ((8388112.5 + u.view.w) * c.w - 8388079.5 * c.z) / 16777216.0, c.w);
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
    // RA-LIGHT (skinrender_light.py light2, LMODE=2): a weaker, darker sky so the paint keeps its colour, ao.bin occlusion
    let env = (0.03 + 0.50 * pow(sky, 1.5 + 6.0 * gloss)) * ao * ao;
    let Fe = f0 + (max(vec3<f32>(gloss * 0.45), f0) - f0) * pow(1.0 - nv, 5.0);
    let amb = (0.26 + 0.22 * dot(n, up)) * ao;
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

// RA-EYES (docs/TASK_RA_CUTSCENE_2026-12-27.md): the eye with depth, all per pixel. The iris (26 degrees of the ball, uv radius
// 0.15 about the texture's middle, pupil 0.072) lies on a plane sunk 0.3 of its radius behind a refracting cornea (1 / 1.336):
// the texture is read where the bent view ray meets that plane. The cornea bulges (its own, tighter normal for the
// reflections); the iris is lit brighter opposite the light (caustic) and shaded under the lid; a dark ring at its edge; a
// soft window reflection tied to the camera and the light (always somewhere on the ball) and a faint second one below,
// fading under the upper lid; the white darker to its edges and under the lid, warmer in the corners.
fn light_eye2(p: vec3<f32>, n: vec3<f32>, e: vec3<f32>, l: vec3<f32>, lc: vec3<f32>, up: vec3<f32>, ctr: vec3<f32>, fwd: vec3<f32>,
              uv: vec2<f32>, du1: vec2<f32>, du2: vec2<f32>, dp1: vec3<f32>, dp2: vec3<f32>) -> vec3<f32> {
    let iris = radians(26.0);
    let si = sin(iris);
    let rad = length(p - ctr);
    let d = (p - ctr) / max(rad, 1e-9);
    let ca = dot(d, fwd);
    let side = degrees(acos(clamp(ca, -1.0, 1.0)));
    let wi = 1.0 - smoothstep(23.0, 28.0, side);
    // the cornea: a smaller sphere further forward
    let nc = normalize(d - fwd * 0.45);
    // 1. the view ray bent at the cornea onto the sunk iris plane; the shift (eye radii, in the plane) is held to 0.35 of
    // the iris radius so the pupil stays inside from the side
    let ri = refract(-e, nc, 1.0 / 1.336);
    let rd = dot(ri, fwd);
    let plane = cos(iris) - 0.3 * si;
    let tt = select(0.0, (ca - plane) / max(-rd, 1e-3), rd < -1e-3);
    let hit = d + ri * tt;
    let q2 = d - fwd * ca;
    var shift = (hit - fwd * dot(hit, fwd)) - q2;
    shift = shift * min(1.0, 0.35 * si / max(length(shift), 1e-6)) * wi;
    // into uv by the screen derivatives (least squares on dp1, dp2)
    let sw = shift * rad;
    let g11 = dot(dp1, dp1);
    let g12 = dot(dp1, dp2);
    let g22 = dot(dp2, dp2);
    let gd = g11 * g22 - g12 * g12;
    let a1 = dot(dp1, sw);
    let a2 = dot(dp2, sw);
    var duv = select(vec2<f32>(0.0), du1 * ((g22 * a1 - g12 * a2) / gd) + du2 * ((g11 * a2 - g12 * a1) / gd), gd > 1e-30);
    duv = duv * min(1.0, 0.35 * 0.15 / max(length(duv), 1e-9));
    let c0 = pow(textureSampleGrad(t, s, uv + duv, du1, du2).rgb, vec3<f32>(2.2));
    // where in the iris (0 middle .. 1 edge) the ray lands, and its direction
    let h2 = q2 + shift;
    let rho = length(h2) / si;
    let hd = h2 / max(length(h2), 1e-6);
    let up2 = up - fwd * dot(up, fwd);
    let up2n = up2 / max(length(up2), 1e-6);
    let l2 = l - fwd * dot(l, fwd);
    let l2n = l2 / max(length(l2), 1e-6);
    // 3. the iris: caustic opposite the light, the lid's and the cornea rim's shadow from above, no step at its edge
    let caustic = 1.0 + 0.6 * sat(-dot(hd, l2n)) * smoothstep(0.1, 0.8, rho) * sat(dot(l, fwd) * 0.5 + 0.6);
    let shade = 1.0 - 0.4 * smoothstep(0.15, 0.95, dot(h2 / si, up2n));
    // 4. a soft dark ring at the iris edge (the pupil keeps the texture's black)
    let rr = (rho - 0.96) / 0.12;
    let ring = 1.0 - 0.55 * exp(-rr * rr);
    let nl = sat(dot(n, l) * 0.6 + 0.4);
    let iris_col = c0 * 1.6 * caustic * shade * ring * (0.38 + 0.62 * sat(dot(fwd, l) * 0.5 + 0.55));
    // 6. the white: darker to its edges and under the upper lid, warmer in the corners
    let du = dot(d, up);
    let lid = 1.0 - 0.62 * smoothstep(0.10, 0.62, du);
    let edge = 1.0 - 0.55 * smoothstep(24.0, 62.0, side);
    let corner = smoothstep(35.0, 65.0, side) * (1.0 - abs(dot(q2 / max(length(q2), 1e-6), up2n)));
    let white = c0 * vec3<f32>(0.97, 0.93, 0.90) * mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.86, 0.80), 0.55 * corner) * (0.42 + 0.72 * nl) * lid * edge;
    let col = mix(white, iris_col * mix(1.0, lid, 0.5), wi);
    // 5. reflections on the cornea (the ball's normal outside it)
    let ns = normalize(mix(n, nc, wi));
    let r = reflect(-e, ns);
    let w1 = normalize(e * 1.9 + l + up * 0.5);
    let w2 = normalize(e * 2.2 - up * 0.8 - l2n * 0.5);
    let fade = 1.0 - smoothstep(0.30, 0.72, du);
    let win = smoothstep(0.93, 0.985, dot(r, w1)) * 0.55 + smoothstep(0.984, 0.991, dot(r, w1)) * 1.3;
    let low = smoothstep(0.955, 0.99, dot(r, w2)) * 0.22;
    let fr = 0.01 + 0.9 * pow(1.0 - sat(dot(ns, e)), 5.0);
    let sky = mix(vec3<f32>(0.03), vec3<f32>(0.32), sat(r.z * 0.5 + 0.5));
    let lw = mix(vec3<f32>(1.0), lc, 0.5);
    return col + ((win + low) * fade) * lw + sky * fr * lid;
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
            rgb = light_pbr(base, n, e, l, lc, up, gloss, metal, v.fur.y);
        } else {
            if (mapped) {
                n = normalize(n + select(1.6, 0.35, kind == 2u) * (tg * nm.x + bt * nm.y));
            }
            if (kind == 1u) {
                rgb = light_skin(base * grade, n, e, l, lc, up, 1.0);
            } else if (kind == 2u) {
                let strand = normalize(n * 0.55 + v.comb);
                let right = normalize(cross(up, e) + vec3<f32>(1e-6, 0.0, 0.0));
                let back = normalize(-e * 0.8 + up * 0.5 - right * 0.5);
                let roots = light_skin(base * grade * 0.85, n, e, l, lc, up, 0.8);
                let hair = light_hair(base * grade, n, strand, e, l, lc, back, up, 0.35, 0.45 + 0.55 * v.fur.y, 0.5);
                rgb = mix(roots, hair, smoothstep(0.0, 0.12, v.fur.x));
            } else if (kind == 3u) {
                rgb = light_skin(base * 0.8, n, e, l, lc, up, 0.5);
            } else {
                if (u.eup.w > 0.5) {
                    rgb = light_eye2(v.wp, n, e, l, lc, normalize(u.eup.xyz), u.ectr.xyz, normalize(u.efwd.xyz), v.uv, du1, du2, dp1, dp2);
                } else {
                    rgb = light_eye(base, v.wp, n, e, l, normalize(u.eup.xyz), u.ectr.xyz, normalize(u.efwd.xyz));
                }
            }
        }
        // texture alpha 0 = emissive (not shaded)
        // the glow keeps the texture's pattern (its brightest channel as stored: flat patches = 1.0) and takes the game's
        // pulsing glow colour (eye.w, ldir.w, lcol.w)
        let em = 1.0 - c.a;
        let glow = vec3<f32>(u.eye.w, u.ldir.w, u.lcol.w);
        // red at 0.906 keeps R <= 212 after the tone curve, so DL_DISPLAY_GAIN 1.20 does not clip it to yellow: the colour
        // is sized for the pulse's peak (1 + GLOW_AMP = 1.25) and anything brighter is scaled down keeping the hue
        var ge = vec3<f32>(0.725, 0.19, 0.0115) * glow * (em * max(max(c.r, c.g), c.b));
        ge = ge * min(1.0, 0.906 / max(ge.r, 1e-6));
        rgb = rgb * (1.0 - em) + ge;
    }
    // DL_HERO_DEBUG (efwd.w, RA-CHIN): 1 the layer (shells red; surface armour grey, skin blue, fur base green, teeth
    // yellow, eye white; texture alpha < 1 magenta), 2 the skin / fur highlight term alone, 3 the texture unlit, 4 normal map
    // strength (r), mapped (g), fur length (b)
    let dbg = u32(u.efwd.w + 0.5);
    if (dbg > 0u) {
        var o = vec3<f32>(0.0);
        if (dbg == 1u) {
            var kc = array<vec3<f32>, 5>(vec3<f32>(0.5), vec3<f32>(0.0, 0.3, 1.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0));
            o = kc[min(kind, 4u)];
            if (h <= 0.0 && c.a < 0.99) { o = vec3<f32>(1.0, 0.0, 1.0); }
            if (h > 0.0) { o = vec3<f32>(1.0, 0.0, 0.0); }
        } else if (dbg == 2u) {
            o = vec3<f32>(0.30 * pow(sat(dot(n, normalize(l + e))), 38.0));
        } else if (dbg == 3u) {
            o = c.rgb;
        } else {
            o = vec3<f32>(0.5 * length(nm), select(0.0, 1.0, mapped), v.fur.x);
        }
        return vec4<f32>(clamp(o, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0, 1.0);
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
        HeroPass { pipe, groups, has_mat, ubgl, samples, indices: std::sync::Mutex::new(None) }
    }

    /// Records the hero into target `tg` (scale `pscale`, `gw` x `gh` pixels).
    pub(crate) fn draw(&self, dev: &wgpu::Device, enc: &mut wgpu::CommandEncoder, tg: &Tg, pscale: u32, frame: &HeroFrame, tween: Option<&[[f64; 4]; 4]>) {
        // DL_HERO_ZBIAS: GS Z units added to the hero's depth (bigger = nearer), a diagnostic for depth fights
        static ZBIAS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let zbias = *ZBIAS.get_or_init(|| std::env::var("DL_HERO_ZBIAS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0));
        // DL_HERO_DEBUG=1..4: false colours (the shader's fs, RA-CHIN)
        static DEBUG: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let debug = *DEBUG.get_or_init(|| std::env::var("DL_HERO_DEBUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0));
        // RA-EYES: the eye with depth (light_eye2); DL_RA_EYES=0 the old flat one
        static EYES: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let eyes = *EYES.get_or_init(|| std::env::var("DL_RA_EYES").map_or(1.0, |v| (v.trim() != "0") as u32 as f32));
        use wgpu::util::DeviceExt;
        let key: Vec<(usize, u32)> = frame.subs.iter().map(|s| (std::sync::Arc::as_ptr(&s.idx) as usize, s.verts.len() as u32)).collect();
        let mut indices = self.indices.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(&*indices, Some(c) if c.key == key) {
            // triangles with an index past the submesh's vertices are dropped once here
            let mut idx: Vec<u32> = Vec::new();
            let mut spans = Vec::with_capacity(key.len());
            for (sub, &(_, n)) in frame.subs.iter().zip(&key) {
                let first = idx.len() as u32;
                for tri in sub.idx.chunks_exact(3) {
                    if tri.iter().all(|&i| i < n) {
                        idx.extend_from_slice(tri);
                    }
                }
                spans.push((first, idx.len() as u32));
            }
            let buf = (!idx.is_empty()).then(|| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hero skin indices"), contents: bytemuck::cast_slice(&idx), usage: wgpu::BufferUsages::INDEX }));
            *indices = Some(HeroIndices { key, buf, spans });
        }
        let Some(HeroIndices { buf: Some(ib), spans, .. }) = &*indices else { return };
        if frame.subs.iter().any(|s| s.verts.as_flattened().iter().any(|v| !v.is_finite())) {
            return;
        }
        // DL_TWEEN (hw.rs Tween): the hero moved like the scene. The shader maps clip c to the target's NDC (y down) by A
        // below; the tween matrix f acts on that NDC, so the projection becomes VP (A^-1 f A)^T.
        let tw_vp = tween.and_then(|f| {
            let (s, w, h) = (pscale as f64, tg.w as f64, tg.h as f64);
            let a = [
                [2048.0 * s / w, 0.0, 0.0, ((2048.0 - frame.ofx as f64) * s + 0.5) * 2.0 / w - 1.0],
                [0.0, 1664.0 * s / h, 0.0, ((2048.0 - frame.ofy as f64) * s + 0.5) * 2.0 / h - 1.0],
                [0.0, 0.0, -8388079.5 / 16777216.0, (8388112.5 + zbias as f64) / 16777216.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let g = super::mat_mul64(&super::mat_inv64(&a)?, &super::mat_mul64(f, &a));
            Some(std::array::from_fn(|r| std::array::from_fn(|j| (0..4).map(|k| frame.vp[r][k] as f64 * g[j][k]).sum::<f64>() as f32)))
        }).unwrap_or(frame.vp);
        // (texture, first index, end, kind, eye, fur sub, base vertex)
        let mut ranges = Vec::with_capacity(frame.subs.len());
        let mut base = 0i32;
        for (sub, &(first, end)) in frame.subs.iter().zip(spans) {
            ranges.push((sub.tex as usize, first, end, sub.kind, sub.eye, sub.verts.iter().any(|v| v[11] > 0.0), base));
            base += sub.verts.len() as i32;
        }
        let vbytes = base as u64 * 52;
        if vbytes == 0 {
            return;
        }
        let vb = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("hero skin vertices"), size: vbytes, usage: wgpu::BufferUsages::VERTEX, mapped_at_creation: true });
        {
            let Ok(mut map) = vb.slice(..).get_mapped_range_mut() else { return };
            let mut at = 0usize;
            for sub in &frame.subs {
                let b: &[u8] = bytemuck::cast_slice(sub.verts.as_flattened());
                map.slice(at..at + b.len()).copy_from_slice(b);
                at += b.len();
            }
        }
        vb.unmap();
        // one parameter slot per draw: every submesh, then the fur shells
        let layers = frame.fur_layers.min(32);
        let mut draws: Vec<(usize, u32, u32, f32)> = ranges.iter().enumerate().map(|(k, r)| (k, r.1, r.2, 0.0)).collect();
        for s in 1..=layers {
            for (k, r) in ranges.iter().enumerate().filter(|(_, r)| r.5) {
                draws.push((k, r.1, r.2, (s as f32 / layers as f32) * frame.fur_extent));
            }
        }
        let mut params = vec![0u8; draws.len() * SLOT as usize];
        for (d, &(k, _, _, h)) in draws.iter().enumerate() {
            let r = &ranges[k];
            let e = r.4.unwrap_or([[0.0; 3]; 3]);
            let has_mat = self.has_mat.get(r.0).copied().unwrap_or(false);
            let vp = &tw_vp;
            let p: [[f32; 4]; 12] = [
                vp[0], vp[1], vp[2], vp[3],
                [frame.eye[0], frame.eye[1], frame.eye[2], frame.glow[0]],
                [frame.light_dir[0], frame.light_dir[1], frame.light_dir[2], frame.glow[1]],
                [frame.light_col[0], frame.light_col[1], frame.light_col[2], frame.glow[2]],
                [frame.ofx, frame.ofy, pscale as f32, zbias],
                [tg.w as f32, tg.h as f32, h, r.3 as f32],
                [e[0][0], e[0][1], e[0][2], has_mat as u32 as f32],
                [e[1][0], e[1][1], e[1][2], debug],
                [e[2][0], e[2][1], e[2][2], eyes],
            ];
            let at = d * SLOT as usize;
            params[at..at + 192].copy_from_slice(bytemuck::cast_slice(&p));
        }
        let ub = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hero skin params"), contents: &params, usage: wgpu::BufferUsages::UNIFORM });
        let ug = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero skin params"),
            layout: &self.ubgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ub, offset: 0, size: wgpu::BufferSize::new(192) }) }],
        });
        let clip = match frame.clip {
            Some([x0, y0, x1, y1]) => {
                let s = pscale as f32;
                let (cx0, cy0) = ((x0 * s).clamp(0.0, tg.w as f32) as u32, (y0 * s).clamp(0.0, tg.h as f32) as u32);
                let (cx1, cy1) = ((x1 * s).clamp(0.0, tg.w as f32) as u32, (y1 * s).clamp(0.0, tg.h as f32) as u32);
                if cx1 <= cx0 || cy1 <= cy0 {
                    return;
                }
                Some((cx0, cy0, cx1 - cx0, cy1 - cy0))
            }
            None => None,
        };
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
        if let Some((x, y, w, h)) = clip {
            pass.set_scissor_rect(x, y, w, h);
        }
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        for (d, &(k, a, b, _)) in draws.iter().enumerate() {
            if let Some(g) = self.groups.get(ranges[k].0) {
                if a < b {
                    pass.set_bind_group(0, &ug, &[(d as u64 * SLOT) as u32]);
                    pass.set_bind_group(1, g, &[]);
                    pass.draw_indexed(a..b, ranges[k].6, 0..1);
                }
            }
        }
    }
}
