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

// DL_TWEEN (hw.wgsl Tw): the volumes drawn for another camera; depth is interpolated on the screen, so it is z' / w'
cbuffer Tween : register(b0) {
    float4x4 tw_f;
    float4 tw_on;
};

Vertex VS(Input v) {
    Vertex o;
    o.pos = float4(v.pos.x, -v.pos.y, v.depth, 1.0);
    o.depth = v.depth;
    o.multiplier = v.color.a;
    if (tw_on.x != 0.0) {
        float4 h = mul(tw_f, float4(v.pos.x, v.pos.y, v.depth, 1.0));
        o.pos = float4(h.x, -h.y, h.w > 0.0 ? clamp(h.z, 0.0, h.w) : h.z, h.w);
        o.depth = h.w > 0.0 ? saturate(h.z / h.w) : v.depth;
    }
    return o;
}

// SAMPLES MSAA samples; alpha is packed 8 bits per sample, four samples per word (ALPHA_WORDS words: 1, 2 or 4).
// `touched` has one bit per sample that a face reached (only those samples are written back).
#ifndef SAMPLES
#define SAMPLES 4
#endif
#ifndef ALPHA_WORDS
#define ALPHA_WORDS 1
#endif
#if ALPHA_WORDS == 1
#define ALPHA_VALUE uint
#define LOAD_ALPHA(v, e) v.x = e
#define STORE_ALPHA(v) v.x
#elif ALPHA_WORDS == 2
#define ALPHA_VALUE uint2
#define LOAD_ALPHA(v, e) v.xy = e
#define STORE_ALPHA(v) v.xy
#else
#define ALPHA_VALUE uint4
#define LOAD_ALPHA(v, e) v = e
#define STORE_ALPHA(v) v
#endif
RasterizerOrderedTexture2D<ALPHA_VALUE> shadow : register(u0);
RasterizerOrderedTexture2D<uint> touched : register(u1);
Texture2DMS<float, SAMPLES> scene_depth : register(t0);

// EARLY_Z (DL_SHADOW_ROV_LITE): pixels the looser hardware depth test drops never run (the test below still decides)
#ifdef EARLY_Z
[earlydepthstencil]
#endif
float4 PS(Vertex v, uint coverage : SV_Coverage) : SV_Target {
    uint2 p = uint2(v.pos.xy);
    uint mask = 0;
    [unroll] for (uint s = 0; s < SAMPLES; ++s) {
        if ((coverage & (1u << s)) &&
            EvaluateAttributeAtSample(v.depth, s) >= scene_depth.Load(p, s)) {
            mask |= 1u << s;
        }
    }
    if (mask != 0) {
        // Depth and DATE are per sample. Keep the feedback on the same sample
        // so a partially covered face cannot darken an adjacent sample.
        uint4 w = 0;
        LOAD_ALPHA(w, shadow[p]);
        [unroll] for (uint s = 0; s < SAMPLES; ++s) {
            if (mask & (1u << s)) {
                uint shift = 8 * (s & 3);
                uint a = (w[s >> 2] >> shift) & 255u;
                uint next = min(255u, (a * v.multiplier) >> 7);
                w[s >> 2] = (w[s >> 2] & ~(255u << shift)) | (next << shift);
            }
        }
        shadow[p] = STORE_ALPHA(w);
        touched[p] = touched[p] | mask;
    }
    return 0;
}
