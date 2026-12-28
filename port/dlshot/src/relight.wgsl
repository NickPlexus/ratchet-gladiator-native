// RELIGHT-1 soft shadows (relight.rs). After fs_ao of the RC3 remaster (Tools/ratchet3-pc-remaster, port/uya/src/ao.rs, GPL-3.0).
// DEPTH_TYPE and NEAREST are filled in by relight.rs (MSAA or not, sample 0 or the nearest sample).
struct U {
    cam: vec4<f32>,   // focal x, y (target pixels per unit of w), centre x, y (fragment coordinates)
    size: vec4<f32>,  // target w, h, half w, half h
    ao: vec4<f32>,    // radius, reach limit in pixels, strength, points
    fade: vec4<f32>,  // fade start, end (w), plane distance, depth mode (1 = nearest sample)
    mode: vec4<f32>,  // view (0 picture, 1 depth, 2 normal, 3 ao)
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var zt: DEPTH_TYPE;
@group(0) @binding(2) var aot: texture_2d<f32>;
@group(0) @binding(3) var cur: texture_2d<f32>;   // the picture so far (resolved), GS colour units

const ZB: f32 = 16777216.0;
const Z0: f32 = -480.0;

// GS Z (0 = nothing drawn)
fn depth_at(q: vec2<i32>) -> f32 {
    let c = clamp(q, vec2<i32>(0), vec2<i32>(u.size.xy) - vec2<i32>(1));
    var d = textureLoad(zt, c, 0);
    NEAREST
    return d * ZB;
}
fn dist(z: f32) -> f32 { return ZB / max(z - Z0, 1.0); }
fn view_pos(px: vec2<f32>, w: f32) -> vec3<f32> {
    return vec3<f32>((px.x - u.cam.z) / u.cam.x * w, (u.cam.w - px.y) / u.cam.y * w, w);
}
fn pos_at(q: vec2<i32>) -> vec3<f32> { return view_pos(vec2<f32>(q) + vec2<f32>(0.5), dist(depth_at(q))); }
// Neighbours about PLANE units apart (1..8 pixels), not the next pixel: a decal fighting the ground for depth (Shaar's
// snow trails) makes sub-unit steps between pixels, and one-pixel differences then tilt the normal and shade flat ground.
fn axis(q: vec2<i32>, p: vec3<f32>, dir: vec2<i32>, st: i32) -> vec3<f32> {
    let a = pos_at(q - dir * st);
    let b = pos_at(q + dir * st);
    // across the pixel (it may sit on a thin layer its neighbours do not), one-sided only across a real edge
    if (max(abs(a.z - p.z), abs(b.z - p.z)) <= u.fade.z) {
        return b - a;
    }
    return select(b - p, p - a, abs(a.z - p.z) < abs(b.z - p.z));
}

fn normal_at(q: vec2<i32>, p: vec3<f32>) -> vec3<f32> {
    let st = vec2<i32>(clamp(u.fade.z * u.cam.xy / p.z, vec2<f32>(1.0), vec2<f32>(8.0)));
    var n = normalize(cross(axis(q, p, vec2<i32>(1, 0), st.x), axis(q, p, vec2<i32>(0, 1), st.y)));
    if (dot(n, p) > 0.0) {
        n = -n;
    }
    return n;
}

// An occluder counts when it is a surface, not a thin line: at least 3 of the 4 pixels 4 away are of about its depth.
// (L13: an invisible line drawn with depth across the ground cast a black stroke.)
fn solid(q: vec2<i32>, w: f32) -> bool {
    let tol = max(2.0 * u.fade.z, 0.02 * w);
    var k = 0;
    k = k + select(0, 1, abs(dist(depth_at(q + vec2<i32>(4, 0))) - w) < tol);
    k = k + select(0, 1, abs(dist(depth_at(q - vec2<i32>(4, 0))) - w) < tol);
    k = k + select(0, 1, abs(dist(depth_at(q + vec2<i32>(0, 4))) - w) < tol);
    k = k + select(0, 1, abs(dist(depth_at(q - vec2<i32>(0, 4))) - w) < tol);
    return k >= 3;
}

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

// half size: (occlusion, w of the block's first pixel)
@fragment fn fs_ao(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let q = vec2<i32>(at.xy) * 2;
    let z = depth_at(q);
    let w = dist(z);
    if (z <= 0.0 || w >= u.fade.y) {
        return vec4<f32>(1.0, w, 0.0, 0.0);
    }
    let p = view_pos(vec2<f32>(q) + vec2<f32>(0.5), w);
    let n = normal_at(q, p);
    let a = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let t0 = normalize(a - n * dot(a, n));
    let t1 = cross(n, t0);
    let noise = fract(52.9829189 * fract(dot(at.xy, vec2<f32>(0.06711056, 0.00583715))));
    let r = min(u.ao.x, u.ao.y * w / u.cam.y);
    let count = u32(u.ao.w);
    var occ = 0.0;
    for (var k = 0u; k < count; k = k + 1u) {
        let fk = f32(k);
        let ang = noise * 6.2831853 + fk * 2.3999632;
        let rad = sqrt((fk + 0.5) / u.ao.w);
        let up = sqrt(1.0 - rad * rad);
        let reach = mix(0.15, 1.0, fract(fk * 0.618034 + noise));
        let s = p + (t0 * cos(ang) * rad + t1 * sin(ang) * rad + n * up) * r * reach * reach;
        if (s.z <= 1.0) {
            continue;
        }
        let sp = vec2<f32>(u.cam.z + s.x / s.z * u.cam.x, u.cam.w - s.y / s.z * u.cam.y);
        if (sp.x < 0.0 || sp.y < 0.0 || sp.x >= u.size.x || sp.y >= u.size.y) {
            continue;
        }
        let sq = vec2<i32>(sp);
        let sz = depth_at(sq);
        if (sz <= 0.0) {
            continue;
        }
        let sw = dist(sz);
        // the scene in front of the sample point closes it in, when it is within reach and off the pixel's own plane
        let o = view_pos(vec2<f32>(sq) + vec2<f32>(0.5), sw);
        // (rising from PLANE to 2 PLANE above it: low steps and floor seams, L13, give no line of shade)
        let hgt = dot(o - p, n);
        if (sw < s.z - 0.02 * r && hgt > u.fade.z && solid(sq, sw)) {
            occ = occ + smoothstep(0.0, 1.0, r / max(abs(p.z - sw), 0.0001)) * smoothstep(u.fade.z, 2.0 * u.fade.z, hgt);
        }
    }
    return vec4<f32>(1.0 - occ / u.ao.w, w, 0.0, 0.0);
}

fn shade_at(q: vec2<i32>, w: f32) -> f32 {
    let h = q / 2;
    let hs = vec2<i32>(u.size.zw);
    var s = 0.0;
    var c = 0.0;
    for (var j = -2; j <= 2; j = j + 1) {
        for (var i = -2; i <= 2; i = i + 1) {
            let t = h + vec2<i32>(i, j);
            if (any(t < vec2<i32>(0)) || any(t >= hs)) {
                continue;
            }
            let v = textureLoad(aot, t, 0).xy;
            if (abs(v.y - w) < 0.05 * w) {
                s = s + v.x;
                c = c + 1.0;
            }
        }
    }
    let ao = select(1.0, s / max(c, 1.0), c > 0.0);
    let far = clamp((u.fade.y - w) / (u.fade.y - u.fade.x), 0.0, 1.0);
    return max(1.0 - (1.0 - ao) * u.ao.z * far, 0.0);
}

// full size: multiplies the picture (blend dst * src), or shows an input (DL_RELIGHT_VIEW, GS colour units)
@fragment fn fs_apply(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let q = vec2<i32>(at.xy);
    let z = depth_at(q);
    let w = dist(z);
    let on = z > 0.0 && w < u.fade.y;
    let v = u32(u.mode.x);
    if (v == 1u) {
        let g = select(0.0, 1.0 - clamp(log2(max(w, 1.0)) / 15.0, 0.0, 1.0), z > 0.0);
        return vec4<f32>(vec3<f32>(g * 255.0), 1.0);
    }
    if (v == 2u) {
        let p = view_pos(vec2<f32>(q) + vec2<f32>(0.5), w);
        let n = select(vec3<f32>(-1.0), normal_at(q, p), on);
        return vec4<f32>((n * 0.5 + vec3<f32>(0.5)) * 255.0, 1.0);
    }
    // lamps and other near-white glowing pixels keep their light (station floor lamps: 255; snow, floors <= ~210)
    let c = textureLoad(cur, q, 0).rgb;
    let s = mix(select(1.0, shade_at(q, w), on), 1.0, smoothstep(230.0, 250.0, min(c.r, min(c.g, c.b))));
    if (v == 3u) {
        return vec4<f32>(vec3<f32>(s * 255.0), 1.0);
    }
    // nothing to darken: no blend write into the (MSAA) target
    if (s >= 0.996) {
        discard;
    }
    return vec4<f32>(vec3<f32>(s), 1.0);
}
