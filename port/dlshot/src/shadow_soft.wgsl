// Soft shadow mode (DL_SOFT_SHADOWS=1) for the ordered (ROV) GS shadow path.
// The game multiplies frame buffer alpha under its shadow volumes and later darkens by that alpha.
// Here the per pixel attenuation (alpha after / alpha before, averaged over samples) is blurred with a tent
// kernel and every sample's original alpha is scaled by the blurred attenuation: penumbrae instead of hard edges.
// SAMPLES, RADIUS and the packed alpha format are patched in by shadow_rov.rs.
const SAMPLES: u32 = 4u;
const RADIUS: i32 = 4;
const ONE: f32 = 16384.0; // fixed point 1.0; attenuation is kept in 0..4 (a multiplier above 128 brightens)

@group(0) @binding(0) var scene: texture_multisampled_2d<f32>;
@group(0) @binding(1) var packed_alpha: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(2) var<uniform> bounds: vec4<u32>;
@group(0) @binding(3) var touched_seed: texture_storage_2d<r32uint, write>;
@group(0) @binding(4) var seed_copy: texture_storage_2d<rgba32uint, write>;

fn alpha_of(entry: vec4<u32>, sample: u32) -> u32 {
    return (entry[sample >> 2u] >> (8u * (sample & 3u))) & 255u;
}

@compute @workgroup_size(8, 8)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = bounds.xy + id.xy;
    if any(pixel >= bounds.zw) {
        return;
    }
    let p = vec2<i32>(pixel);
    var packed = vec4(0u);
    for (var sample = 0u; sample < SAMPLES; sample++) {
        let a = clamp(textureLoad(scene, p, i32(sample)).a * 128.0, 0.0, 255.0);
        packed[sample >> 2u] |= u32(a) << (8u * (sample & 3u));
    }
    textureStore(packed_alpha, p, packed);
    textureStore(seed_copy, p, packed);
    textureStore(touched_seed, p, vec4(0u));
}

// Attenuation of one pixel in ONE fixed point (ONE = unchanged).
@group(0) @binding(0) var shadowed: texture_2d<u32>;
@group(0) @binding(1) var original: texture_2d<u32>;
@group(0) @binding(2) var<uniform> factor_bounds: vec4<u32>;
@group(0) @binding(3) var touched: texture_2d<u32>;
@group(0) @binding(4) var factor_out: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(8, 8)
fn factor(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = factor_bounds.xy + id.xy;
    if any(pixel >= factor_bounds.zw) {
        return;
    }
    let p = vec2<i32>(pixel);
    let hit = textureLoad(touched, p, 0).x;
    var sum = 0.0;
    if hit != 0u {
        let now = textureLoad(shadowed, p, 0);
        let was = textureLoad(original, p, 0);
        for (var sample = 0u; sample < SAMPLES; sample++) {
            let before = alpha_of(was, sample);
            if ((hit >> sample) & 1u) != 0u && before != 0u {
                sum += min(f32(alpha_of(now, sample)) / f32(before), 4.0);
            } else {
                sum += 1.0;
            }
        }
        sum /= f32(SAMPLES);
    } else {
        sum = 1.0;
    }
    textureStore(factor_out, p, vec4(u32(sum * ONE + 0.5)));
}

// Tent blur of the attenuation; texels outside the bounds count as unshadowed.
@group(0) @binding(0) var factor_in: texture_2d<u32>;
@group(0) @binding(2) var<uniform> blur_bounds: vec4<u32>;
@group(0) @binding(4) var blur_out: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = blur_bounds.xy + id.xy;
    if any(pixel >= blur_bounds.zw) {
        return;
    }
    let lo = vec2<i32>(blur_bounds.xy);
    let hi = vec2<i32>(blur_bounds.zw);
    let c = vec2<i32>(pixel);
    var sum = 0.0;
    var weight = 0.0;
    for (var dy = -RADIUS; dy <= RADIUS; dy++) {
        for (var dx = -RADIUS; dx <= RADIUS; dx++) {
            let w = f32((RADIUS + 1 - abs(dx)) * (RADIUS + 1 - abs(dy)));
            let q = c + vec2(dx, dy);
            var f = ONE;
            if all(q >= lo) && all(q < hi) {
                f = f32(textureLoad(factor_in, q, 0).x);
            }
            sum += w * f;
            weight += w;
        }
    }
    textureStore(blur_out, c, vec4(u32(sum / weight + 0.5)));
}

@group(0) @binding(0) var blurred: texture_2d<u32>;
@group(0) @binding(1) var before_alpha: texture_2d<u32>;

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let points = array(vec2(-1.0, 1.0), vec2(3.0, 1.0), vec2(-1.0, -3.0));
    return vec4(points[index], 0.0, 1.0);
}

@fragment
fn write_alpha(@builtin(position) pos: vec4<f32>, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    let f = textureLoad(blurred, p, 0).x;
    if f == u32(ONE) {
        discard;
    }
    let a = f32(alpha_of(textureLoad(before_alpha, p, 0), sample));
    return vec4(0.0, 0.0, 0.0, min(a * f32(f) / ONE, 255.0) / 128.0);
}
