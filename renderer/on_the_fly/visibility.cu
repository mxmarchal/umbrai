// Hard-light visibility from camera-ray intervals, independent of the triangle
// projector doing the reference integration. Test the same code on CPU/g++.
#include <cmath>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define PROBE __device__ __forceinline__
#else
#define PROBE inline
#endif

struct alignas(16) Sample {
    float alpha, first, low, high;
};

enum Estimate {
    Mask, Front, Shell, Span, Top, TwoMasks, TwoSpans, Front16, FirstBoth,
    NEstimates
};

PROBE Sample read_at(const Sample* field, float u, float v, int n) {
    if (!(u >= 0 && v >= 0 && u < 1 && v < 1)) return {};
    int x = int(u * n), y = int(v * n);
    if (x >= n || y >= n) return {};
    return field[y * n + x];
}

PROBE int bit(bool hit, Estimate k) {
    return int(hit) << int(k);
}

// s and t are the fitted frame parameters from the front and vertical pass.
// The object is normalized, horizontal coordinates are measured after yaw.
// The source is a point at (-s[9],-s[10],1)/s[12] or infinitely distant.
PROBE int probe(float u, float v, const Sample* front, const Sample* top,
                const float* s, const float* t, int n, int levels) {
    float se = s[2], ce = s[3], z0 = s[4], q = s[5];
    float px = (u - s[7]) / s[6], py = (v - s[8]) / s[6];
    float denom = se + py * q * ce;
    if (denom <= 1.e-7f) return 0;
    float gy = (z0 * ce - py * (1 + q * se * z0)) / denom;
    float gx = px * (1 + q * (ce * gy + se * z0));
    float h = 2 * z0;
    float dz = h / levels;
    float tol = .55f * dz;
    int hits = 0;
    for (int k = 0; k < levels; ++k) {
        float z = (k + .5f) * dz;
        float x = gx - z * (s[9] + gx * s[12]);
        float y = gy - z * (s[10] + gy * s[12]);
        // In normalized object space every mesh is inside this cylinder.
        if (x * x + y * y > .50001f) continue;
        float d = 1 + q * (ce * y - se * (z - z0));
        if (d <= 0.f) continue;
        float a = s[6] / d;
        Sample p = read_at(front, s[7]+a*x, s[8]-a*(se*y+ce*(z-z0)), n);
        Sample r = read_at(top, t[7]+t[6]*x, t[8]-t[6]*y, n);
        bool has = p.alpha > .5f, above = r.alpha > .5f;
        if (!has && !above) continue;
        bool surface = has && fabsf(p.first - z) <= tol;
        bool ends = has && fminf(fabsf(p.low-z), fabsf(p.high-z)) <= tol;
        bool interval = has && p.low <= z+tol && z <= p.high+tol;
        bool sky = above && r.low <= z+tol && z <= r.high+tol;
        float quantized = floorf(16 * p.first / h + .5f) * h / 16;
        hits |= bit(has, Mask) | bit(surface, Front) | bit(ends, Shell) |
                bit(interval, Span) | bit(sky, Top) | bit(has && above, TwoMasks) |
                bit(interval && sky, TwoSpans) |
                bit(has && fabsf(quantized-z) <= tol, Front16) |
                bit(surface || (above && fabsf(r.first-z) <= tol), FirstBoth);
        if (hits == (1 << NEstimates)-1) break;
    }
    return hits;
}

PROBE void diagnose(int j, int i, int dim, int n, int levels, const Sample* front,
                    const Sample* top, const float* s, const float* t, float* out) {
    int x = i % dim, y = i / dim;
    int counts[NEstimates] = {};
    for (int sub = 0; sub < 4; ++sub) {
        float u = (2*x + (sub & 1) + .5f) / (2*dim);
        float v = (2*y + (sub >> 1) + .5f) / (2*dim);
        int seen = probe(u, v, front+j*n*n, top+j*n*n, s+16*j, t+16*j, n, levels);
        for (int k = 0; k < NEstimates; ++k)
            counts[k] += (seen >> k) & 1;
    }
    for (int k = 0; k < NEstimates; ++k)
        out[(j*NEstimates+k)*dim*dim+i] = .25f * counts[k];
}

#ifdef __CUDACC__
__global__ void evaluate(int dim, int n, int levels, const Sample* front, const Sample* top,
                         const float* s, const float* t, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim*dim) diagnose(blockIdx.y, i, dim, n, levels, front, top, s, t, out);
}
#endif

extern "C" __attribute__((visibility("default"))) int umbrai_visibility(int batch, int dim, int n, int levels,
                          const float* input, const float* overhead,
                          const float* s, const float* t, float* out, void* stream) {
    const Sample* front = reinterpret_cast<const Sample*>(input);
    const Sample* top = reinterpret_cast<const Sample*>(overhead);
    if (dim <= 0 || n <= 0 || levels <= 0 || batch <= 0) return -1;
#ifdef __CUDACC__
    dim3 grid((dim*dim+255)/256,batch);
    evaluate<<<grid,256,0,static_cast<cudaStream_t>(stream)>>>(dim,n,levels,front,top,s,t,out);
    return int(cudaGetLastError());
#else
    (void)stream;
    for (int b = 0; b < batch; ++b)
        for (int i = 0; i < dim*dim; ++i)
            diagnose(b,i,dim,n,levels,front,top,s,t,out);
    return 0;
#endif
}
