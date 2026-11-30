struct Input {
    float2 pos : LOC0;
    float depth : LOC1;
    uint4 color : LOC2;
};

struct Vertex {
    float4 pos : SV_Position;
    noperspective float depth : DEPTH;
    nointerpolation uint multiplier : MULTIPLIER;
};

Vertex VS(Input v) {
    Vertex o;
    o.pos = float4(v.pos.x, -v.pos.y, v.depth, 1.0);
    o.depth = v.depth;
    o.multiplier = v.color.a;
    return o;
}

// The first word packs four alpha samples, and the second holds coverage.
#ifndef SHADOW_VALUE
#define SHADOW_VALUE uint4
#endif
RasterizerOrderedTexture2D<SHADOW_VALUE> shadow : register(u0);
Texture2DMS<float, 4> scene_depth : register(t0);

float4 PS(Vertex v, uint coverage : SV_Coverage) : SV_Target {
    uint2 p = uint2(v.pos.xy);
    uint mask = 0;
    [unroll] for (uint sample = 0; sample < 4; ++sample) {
        if ((coverage & (1u << sample)) &&
            EvaluateAttributeAtSample(v.depth, sample) >= scene_depth.Load(p, sample)) {
            mask |= 255u << (8 * sample);
        }
    }
    if (mask != 0) {
        SHADOW_VALUE entry = shadow[p];
        uint packed = entry.x;
        // Depth and DATE are per sample. Keep the feedback on the same sample
        // so a partially covered face cannot darken an adjacent sample.
        uint4 shifts = uint4(0, 8, 16, 24);
        uint4 alpha = min(255u, ((((packed >> shifts) & 255u) * v.multiplier) >> 7));
        uint4 updated = alpha << shifts;
        uint next = updated.x | updated.y | updated.z | updated.w;
        entry.x = (packed & ~mask) | (next & mask);
        entry.y |= mask;
        shadow[p] = entry;
    }
    return 0;
}
