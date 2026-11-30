@group(0) @binding(0) var scene: texture_multisampled_2d<f32>;
@group(0) @binding(1) var packed_alpha: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(2) var<uniform> seed_bounds: vec4<u32>;

@compute @workgroup_size(8, 8)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = seed_bounds.xy + id.xy;
    if any(pixel >= seed_bounds.zw) {
        return;
    }
    let p = vec2<i32>(pixel);
    var packed = 0u;
    for (var sample = 0u; sample < 4u; sample++) {
        let a = clamp(textureLoad(scene, p, i32(sample)).a * 128.0, 0.0, 255.0);
        packed |= u32(a) << (8u * sample);
    }
    textureStore(packed_alpha, p, vec4(packed, 0u, 0u, 0u));
}

@group(0) @binding(0) var alpha_source: texture_2d<u32>;

@vertex
fn fullscreen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let points = array(vec2(-1.0, 1.0), vec2(3.0, 1.0), vec2(-1.0, -3.0));
    return vec4(points[index], 0.0, 1.0);
}

@fragment
fn write_alpha(@builtin(position) pos: vec4<f32>, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    let entry = textureLoad(alpha_source, vec2<i32>(pos.xy), 0);
    let shift = 8u * sample;
    if ((entry.y >> shift) & 255u) == 0u {
        discard;
    }
    let a = (entry.x >> shift) & 255u;
    return vec4(0.0, 0.0, 0.0, f32(a) / 128.0);
}

