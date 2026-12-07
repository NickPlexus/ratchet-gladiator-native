// SAMPLES and the packed alpha format (r32uint / rg32uint / rgba32uint) are patched in by shadow_rov.rs.
const SAMPLES: u32 = 4u;

@group(0) @binding(0) var scene: texture_multisampled_2d<f32>;
@group(0) @binding(1) var packed_alpha: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(2) var<uniform> seed_bounds: vec4<u32>;
@group(0) @binding(3) var touched_seed: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(8, 8)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = seed_bounds.xy + id.xy;
    if any(pixel >= seed_bounds.zw) {
        return;
    }
    let p = vec2<i32>(pixel);
    var packed = vec4(0u);
    for (var sample = 0u; sample < SAMPLES; sample++) {
        let a = clamp(textureLoad(scene, p, i32(sample)).a * 128.0, 0.0, 255.0);
        packed[sample >> 2u] |= u32(a) << (8u * (sample & 3u));
    }
    textureStore(packed_alpha, p, packed);
    textureStore(touched_seed, p, vec4(0u));
}

@group(0) @binding(0) var alpha_source: texture_2d<u32>;
@group(0) @binding(1) var touched_source: texture_2d<u32>;

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let points = array(vec2(-1.0, 1.0), vec2(3.0, 1.0), vec2(-1.0, -3.0));
    return vec4(points[index], 0.0, 1.0);
}

@fragment
fn write_alpha(@builtin(position) pos: vec4<f32>, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    if ((textureLoad(touched_source, p, 0).x >> sample) & 1u) == 0u {
        discard;
    }
    let entry = textureLoad(alpha_source, p, 0);
    let a = (entry[sample >> 2u] >> (8u * (sample & 3u))) & 255u;
    return vec4(0.0, 0.0, 0.0, f32(a) / 128.0);
}
