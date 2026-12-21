#include <metal_stdlib>
using namespace metal;

// Letterbox + scale BGRA8 texture into planar RGB float32 NCHW [1,3,H,W] normalized 0..1
kernel void bgraToPlanarRGB(
    texture2d<float, access::sample> src [[texture(0)]],
    device float *dst [[buffer(0)]],
    constant uint2 &outDims [[buffer(1)]],
    constant uint2 &inDims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint outW = outDims.x;
    uint outH = outDims.y;
    if (gid.x >= outW || gid.y >= outH) {
        return;
    }

    float inW = float(inDims.x);
    float inH = float(inDims.y);
    float outWf = float(outW);
    float outHf = float(outH);

    float scale = min(outWf / inW, outHf / inH);
    float scaledW = inW * scale;
    float scaledH = inH * scale;
    float offsetX = (outWf - scaledW) * 0.5f;
    float offsetY = (outHf - scaledH) * 0.5f;

    float x = (float(gid.x) + 0.5f - offsetX) / scale - 0.5f;
    float y = (float(gid.y) + 0.5f - offsetY) / scale - 0.5f;

    float3 rgb = float3(0.0f);
    if (x >= 0.0f && y >= 0.0f && x < inW && y < inH) {
        constexpr sampler s(address::clamp_to_edge, filter::linear);
        float2 uv = float2((x + 0.5f) / inW, (y + 0.5f) / inH);
        float4 bgra = src.sample(s, uv);
        // BGRA -> RGB
        rgb = bgra.zyx;
    }

    uint plane = outW * outH;
    uint idx = gid.y * outW + gid.x;
    dst[0 * plane + idx] = rgb.r;
    dst[1 * plane + idx] = rgb.g;
    dst[2 * plane + idx] = rgb.b;
}

// Planar RGB float32 NCHW -> BGRA8 texture, clamp 0..1
kernel void planarRGBToBGRA(
    device const float *src [[buffer(0)]],
    texture2d<float, access::write> dst [[texture(0)]],
    constant uint2 &dims [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint W = dims.x;
    uint H = dims.y;
    if (gid.x >= W || gid.y >= H) {
        return;
    }

    uint plane = W * H;
    uint idx = gid.y * W + gid.x;
    float r = clamp(src[0 * plane + idx], 0.0f, 1.0f);
    float g = clamp(src[1 * plane + idx], 0.0f, 1.0f);
    float b = clamp(src[2 * plane + idx], 0.0f, 1.0f);
    // Write BGRA
    dst.write(float4(b, g, r, 1.0f), gid);
}

// Fullscreen textured quad for MTKView presentation
struct RasterVertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex RasterVertexOut passthrough_vertex(uint vid [[vertex_id]]) {
    float2 positions[6] = {
        float2(-1.0f, -1.0f), float2( 1.0f, -1.0f), float2(-1.0f,  1.0f),
        float2(-1.0f,  1.0f), float2( 1.0f, -1.0f), float2( 1.0f,  1.0f)
    };
    float2 uvs[6] = {
        float2(0.0f, 1.0f), float2(1.0f, 1.0f), float2(0.0f, 0.0f),
        float2(0.0f, 0.0f), float2(1.0f, 1.0f), float2(1.0f, 0.0f)
    };
    RasterVertexOut out;
    out.position = float4(positions[vid], 0.0f, 1.0f);
    out.uv = uvs[vid];
    return out;
}

fragment float4 passthrough_fragment(
    RasterVertexOut in [[stage_in]],
    texture2d<float> tex [[texture(0)]],
    sampler samp [[sampler(0)]])
{
    return tex.sample(samp, in.uv);
}
