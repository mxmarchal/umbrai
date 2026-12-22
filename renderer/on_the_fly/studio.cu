// Direct-light maps and object G-buffers. All memory belongs to PyTorch.
// Axes are right, away from camera, up. Origin is the center of the support
// bounding box. Depth increases away from the eye. Pixels are center sampled.
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
using U = unsigned;
using Key = unsigned long long;
struct Vertex {
    float3 p, normal, color;
};
struct Scene {
    float c, s, sinEl, cosEl;        // yaw, elevation
    float center, invD, scale, u, v; // framing overwrites the last three
    float dx, dy, radius, invH;      // cast slope (= -light.xy / light.z)
    float jitterU, jitterV, ambient;
    float stretchX, stretchY, stretchZ, sampler;
};
static_assert(sizeof(Scene) == 80 && sizeof(Vertex) == 36);
struct Large {
    float2 a, b, c;
    int x, y, w, h;
    U base, light;
};
static_assert(sizeof(Large) <= 64);
constexpr int CAP = 1 << 20;
constexpr int C = 12;
#define D __device__ __forceinline__
D float3 yaw(float3 p, const Scene &s) { return {p.x * s.c - p.y * s.s, p.x * s.s + p.y * s.c, p.z}; }
D float3 rotate(float3 p, const Scene &s) {
    return yaw({p.x * (1.f + s.stretchX), p.y * (1.f + s.stretchY), p.z * (1.f + s.stretchZ)}, s);
}
D float depth(float3 p, const Scene &s) { return s.cosEl * p.y - s.sinEl * (p.z - s.center); }
D float2 raw(float3 p, const Scene &s) {
    float k = 1.f / (1.f + depth(p, s) * s.invD);
    return {k * p.x, -k * (p.y * s.sinEl + (p.z - s.center) * s.cosEl)};
}
D float2 screen(float2 p, const Scene &s, int n) {
    return {(p.x * s.scale + s.u) * n - .5f, (p.y * s.scale + s.v) * n - .5f};
}
D float edge(float2 a, float2 b, float2 p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}
D float2 min2(float2 a, float2 b) { return {fminf(a.x, b.x), fminf(a.y, b.y)}; }
D float2 max2(float2 a, float2 b) { return {fmaxf(a.x, b.x), fmaxf(a.y, b.y)}; }
D int4 box(float2 a, float2 b, float2 c, int n) {
    float2 lo = min2(a, min2(b, c)), hi = max2(a, max2(b, c));
    return {max(0, __float2int_ru(lo.x)), max(0, __float2int_ru(lo.y)), min(n - 1, __float2int_rd(hi.x)),
            min(n - 1, __float2int_rd(hi.y))};
}
__global__ void fit(const Vertex *vert, const int4 *ranges, Scene *scenes) {
    __shared__ float2 a[256], b[256];
    int j = blockIdx.x, k = threadIdx.x;
    Scene s = scenes[j];
    int4 r = ranges[j];
    float2 lo = {1.e8f, 1.e8f}, hi = {-1.e8f, -1.e8f};
    for (int i = k; i < r.y; i += 256) {
        float2 xy = raw(rotate(vert[r.x + i].p, s), s);
        lo = min2(lo, xy);
        hi = max2(hi, xy);
    }
    a[k] = lo;
    b[k] = hi;
    __syncthreads();
    for (int span = 128; span; span >>= 1) {
        if (k < span) {
            a[k] = min2(a[k], a[k + span]);
            b[k] = max2(b[k], b[k + span]);
        }
        __syncthreads();
    }
    if (k == 0) {
        s.scale /= fmaxf(.35f, fmaxf(b[0].x - a[0].x, b[0].y - a[0].y));
        s.u -= .5f * s.scale * (a[0].x + b[0].x);
        s.v -= .5f * s.scale * (a[0].y + b[0].y);
        scenes[j] = s;
    }
}
// Additive bias keeps depth positive and ordered as uint. Triangle index
// breaks exact depth ties to make the visible surface deterministic.
template <bool extra>
__global__ void object(const Vertex *vert, const int3 *faces, const int4 *ranges, const Scene *scenes,
                       Key *hit, U *foot, U *limits, int n) {
    int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    int4 r = ranges[j];
    if (i >= r.w)
        return;
    int idx = r.z + i;
    int3 tri = faces[idx];
    Scene s = scenes[j];
    float3 p = rotate(vert[tri.x].p, s), q = rotate(vert[tri.y].p, s), r3 = rotate(vert[tri.z].p, s);
    // Pass 0 is the subject. Pass 1 projects vertically to the floor and
    // stores the lowest surface, a proxy for geometric support.
    bool ground = blockIdx.z;
    float3 pa = p, pb = q, pc = r3;
    if (ground)
        pa.z = pb.z = pc.z = 0.f;
    float2 a = screen(raw(pa, s), s, n), b = screen(raw(pb, s), s, n), c = screen(raw(pc, s), s, n);
    float det = edge(a, b, c);
    if (fabsf(det) < 1.e-9f)
        return;
    int4 B = box(a, b, c, n);
    float da = depth(pa, s), db = depth(pb, s), dc = depth(pc, s);
    float ka = 1.f / (1.f + da * s.invD), kb = 1.f / (1.f + db * s.invD), kc = 1.f / (1.f + dc * s.invD);
    if (ground) {
        da = p.z;
        db = q.z;
        dc = r3.z;
    }
    for (int y = B.y; y <= B.w; y++)
        for (int x = B.x; x <= B.z; x++) {
            float2 at = {(float)x, (float)y};
            float u = edge(b, c, at) / det, v = edge(c, a, at) / det, w = edge(a, b, at) / det;
            if (u >= 0 && v >= 0 && w >= 0) {
                u *= ka;
                v *= kb;
                w *= kc;
                float d = (u * da + v * db + w * dc) / (u + v + w);
                int offset = (j * n + y) * n + x;
                if (ground)
                    atomicMin(foot + offset, __float_as_uint(fmaxf(0.f, d)));
                else {
                    atomicMin(hit + offset, (Key(__float_as_uint(4.f + d)) << 32) | U(idx));
                    if constexpr (extra) {
                        float height = fmaxf(0.f, (u * p.z + v * q.z + w * r3.z) / (u + v + w));
                        // Both slots start at zero. Encode minimum as complemented maximum.
                        atomicMax(limits + offset * 2, ~__float_as_uint(height));
                        atomicMax(limits + offset * 2 + 1, __float_as_uint(height));
                    }
                }
            }
        }
}
D float2 slope(const Scene &s, int k, int side) {
    if (s.ambient > .5f) {
        // Cosine-weighted hemisphere via a uniform disk. Rotate the spiral
        // independently from radial jitter to decorrelate training scenes.
        float t = fminf((k + s.jitterU) / (side * side), .999999f);
        float r = sqrtf(t / (1.f - t));
        float theta = 6.28318530718f * (k * .61803398875f + s.jitterV);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        return {r * cs, r * sn};
    }
    int i = k % side, j = k / side;
    float u = s.jitterU, v = s.jitterV;
    if (s.sampler > 1.5f) {
        // Cranley-Patterson shifts inside the grid cells.
        u += 0.754877666f * (k + 1);
        v += 0.569840291f * (k + 1);
        u -= floorf(u);
        v -= floorf(v);
    } else if (s.sampler > .5f) {
        // One sample in each 2D stratum and in each 1D marginal stratum.
        u = ((2 * i + side - 1 - j) % side + u) / side;
        v = ((i + 2 * j + 1) % side + v) / side;
    }
    return {s.dx + s.radius * ((i + u) * 2.f / side - 1.f),
            s.dy + s.radius * ((j + v) * 2.f / side - 1.f)};
}
// For a lamp at (-dx/H,-dy/H,1/H), projection onto the floor is
// (p.xy+p.z*d)/(1-H*p.z). H=0 is the directional limit.
D float3 shadowCoord(float3 p, const Scene &s, float2 d) {
    float z = 1.f - p.z * s.invH, y = p.y + p.z * d.y;
    return {p.x + p.z * d.x, s.cosEl * s.center * z - s.sinEl * y,
            z + s.invD * (s.cosEl * y + s.sinEl * s.center * z)};
}
D void cover(float2 a, float2 b, float2 c, int x, int y, int n, U *mask, int l) {
    float2 p = {(float)x, (float)y};
    if ((edge(a, b, p) >= 0) & (edge(b, c, p) >= 0) & (edge(c, a, p) >= 0))
        atomicOr(mask + 2 * (y * n + x) + (l >> 5), 1u << (l & 31));
}
D void emit(float2 a, float2 b, float2 c, int j, int n, int l, U *mask, Large *queue, U *count) {
    float det = edge(a, b, c);
    if (fabsf(det) < 1.e-9f)
        return;
    if (det < 0) {
        float2 tmp = b;
        b = c;
        c = tmp;
    }
    int4 bounds = box(a, b, c, n);
    int x = bounds.x, y = bounds.y, w = bounds.z - x + 1, h = bounds.w - y + 1;
    if (w <= 0 || h <= 0)
        return;
    U base = 2 * j * n * n;
    if (w * h > 192) {
        U pos = atomicAdd(count, 1u);
        if (pos < CAP) {
            queue[pos] = {a, b, c, x, y, w, h, base, U(l)};
            return;
        }
        // Preserve coverage even for the longest shadows in high-res batches.
        // Anything that did not fit in the queue is computed inline.
    }
    for (int t = y; t < y + h; t++)
        for (int u = x; u < x + w; u++)
            cover(a, b, c, u, t, n, mask + base, l);
}
D float2 divide(float3 p, const Scene &s, int n) { return screen({p.x / p.z, p.y / p.z}, s, n); }
// Clip homogeneous shadow triangles before dividing. A low source may project
// part of an object behind the camera when perspective is active.
__device__ __noinline__ void clipped(float3 a, float3 b, float3 c, const Scene &s, int j, int n, int l,
                                     U *mask, Large *queue, U *count) {
    constexpr float near = .015f;
    float3 p[4] = {a, b, c, a};
    float2 poly[4];
    int size = 0;
    for (int k = 0; k < 3; k++) {
        float3 v = p[k], w = p[k + 1];
        if (v.z >= near)
            poly[size++] = divide(v, s, n);
        if ((v.z >= near) != (w.z >= near)) {
            float t = (near - v.z) / (w.z - v.z);
            poly[size++] = divide({v.x + (w.x - v.x) * t, v.y + (w.y - v.y) * t, near}, s, n);
        }
    }
    for (int i = 2; i < size; i++)
        emit(poly[0], poly[i - 1], poly[i], j, n, l, mask, queue, count);
}
D void project(float3 u, float3 v, float3 w, float2 d, const Scene &s, int j, int n, int l,
               U *mask, Large *queue, U *count) {
    float3 a = shadowCoord(u, s, d);
    float3 b = shadowCoord(v, s, d);
    float3 c = shadowCoord(w, s, d);
    if (fminf(a.z, fminf(b.z, c.z)) < .015f)
        clipped(a, b, c, s, j, n, l, mask, queue, count);
    else
        emit(divide(a, s, n), divide(b, s, n), divide(c, s, n), j, n, l, mask, queue, count);
}
// For a ground ray of slope (-d.x, -d.y, 1), a blocker is within
// distance R exactly when z <= R / sqrt(1 + dot(d, d)). Clip in world
// coordinates before projection. This also handles slanted legs and
// triangles whose three vertices straddle the limiting height.
__device__ __noinline__ void localCover(float3 a, float3 b, float3 c, float2 d, const Scene &s,
                                        float maxZ, int j, int n, int l,
                                        U *mask, Large *queue, U *count) {
    if (fminf(a.z, fminf(b.z, c.z)) > maxZ)
        return;
    if (fmaxf(a.z, fmaxf(b.z, c.z)) <= maxZ) {
        project(a, b, c, d, s, j, n, l, mask, queue, count);
        return;
    }
    float3 p[4] = {a, b, c, a};
    float3 poly[4];
    int size = 0;
#pragma unroll
    for (int k = 0; k < 3; k++) {
        float3 v = p[k], w = p[k + 1];
        if (v.z <= maxZ)
            poly[size++] = v;
        if ((v.z <= maxZ) != (w.z <= maxZ)) {
            float t = (maxZ - v.z) / (w.z - v.z);
            poly[size++] = {v.x + t * (w.x - v.x), v.y + t * (w.y - v.y), maxZ};
        }
    }
    for (int k = 2; k < size; k++)
        project(poly[0], poly[k - 1], poly[k], d, s, j, n, l, mask, queue, count);
}
__global__ void shadows(const Vertex *vert, const int3 *faces, const int4 *ranges, const Scene *scenes,
                        U *mask, Large *queue, U *count, int n, int side) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, l = blockIdx.y, j = blockIdx.z;
    int4 r = ranges[j];
    if (i >= r.w)
        return;
    int3 tri = faces[r.z + i];
    Scene s = scenes[j];
    if (s.ambient > 2.5f && side > 4)
        return; // invalid packed request, guarded by the host
    float2 d = slope(s, l, side);
    float3 a = rotate(vert[tri.x].p, s);
    float3 b = rotate(vert[tri.y].p, s);
    float3 c = rotate(vert[tri.z].p, s);
    if (s.ambient < 1.5f || s.ambient > 2.5f)
        project(a, b, c, d, s, j, n, l, mask, queue, count);
    if (s.ambient > 1.5f) {
        float nz = rsqrtf(1.f + d.x * d.x + d.y * d.y);
        int offset = s.ambient > 2.5f ? 16 : 0;
        localCover(a, b, c, d, s, s.radius * nz, j, n, l + offset, mask, queue, count);
        if (s.ambient > 2.5f)
            localCover(a, b, c, d, s, s.dx * nz, j, n, l + 32, mask, queue, count);
    }
}
__global__ void complete(Large *queue, U *count, U *mask, int n) {
    for (U i = blockIdx.x; i < min(*count, U(CAP)); i += gridDim.x) {
        Large e = queue[i];
        for (int k = threadIdx.x; k < e.w * e.h; k += blockDim.x)
            cover(e.a, e.b, e.c, e.x + k % e.w, e.y + k / e.w, n, mask + e.base, e.light);
    }
}
D float visibility(uint2 bits, float2 pv, const Scene &s, int side) {
    if ((bits.x | bits.y) == 0)
        return 0.f;
    int kmax = side * side;
    if (s.ambient > .5f)
        return float(__popc(bits.x) + __popc(bits.y)) / kmax;
    if (__popc(bits.x) + __popc(bits.y) == kmax)
        return 1.f;
    // Inverse projection onto the ground. pv.y is positive downwards.
    float y = (s.center * s.cosEl - pv.y * (1.f + s.invD * s.sinEl * s.center)) /
              fmaxf(1.e-7f, s.sinEl + pv.y * s.invD * s.cosEl);
    float x = pv.x * (1.f + s.invD * (s.cosEl * y + s.sinEl * s.center));
    float sum = 0.f, tot = 0.f;
    // Constant lamp radiance, inverse squared distance and both cosines.
    for (int k = 0; k < kmax; k++) {
        float2 d = slope(s, k, side);
        float u = d.x + x * s.invH, v = d.y + y * s.invH;
        float r2 = 1.f + u * u + v * v, w = 1.f / (r2 * r2);
        tot += w;
        sum += w * (((k < 32 ? bits.x : bits.y) >> (k & 31)) & 1);
    }
    return sum / fmaxf(tot, 1.e-24f);
}
D float3 mix3(float3 a, float3 b, float3 c, float x, float y, float z) {
    return {a.x * x + b.x * y + c.x * z, a.y * x + b.y * y + c.y * z, a.z * x + b.z * y + c.z * z};
}
D void shade(const Vertex *vert, int3 tri, const Scene &s, float2 uv, float *buf) {
    Vertex a = vert[tri.x], b = vert[tri.y], c = vert[tri.z];
    float3 p = rotate(a.p, s), q = rotate(b.p, s), r = rotate(c.p, s);
    float2 pa = raw(p, s), pb = raw(q, s), pc = raw(r, s);
    float da = depth(p, s), db = depth(q, s), dc = depth(r, s);
    // Clamp the perspective-correct barycentrics for near-edge roundoff.
    float sign = copysignf(1.f, edge(pa, pb, pc));
    float x = fmaxf(0.f, sign * edge(pb, pc, uv)) / (1.f + s.invD * da);
    float y = fmaxf(0.f, sign * edge(pc, pa, uv)) / (1.f + s.invD * db);
    float z = fmaxf(0.f, sign * edge(pa, pb, uv)) / (1.f + s.invD * dc);
    float inv = 1.f / fmaxf(1.e-20f, x + y + z);
    x *= inv;
    y *= inv;
    z *= inv;
    float3 rgb = mix3(a.color, b.color, c.color, x, y, z);
    float3 n = mix3(a.normal, b.normal, c.normal, x, y, z);
    n = yaw({n.x / (1.f + s.stretchX), n.y / (1.f + s.stretchY), n.z / (1.f + s.stretchZ)}, s);
    float nx = n.x, ny = n.y * s.sinEl + n.z * s.cosEl, nz = -n.y * s.cosEl + n.z * s.sinEl;
    float k = rsqrtf(fmaxf(1.e-12f, nx * nx + ny * ny + nz * nz));
    if (nz - (uv.x * nx - uv.y * ny) * s.invD < 0)
        k = -k;
    buf[0] += 1.f;
    buf[1] += rgb.x;
    buf[2] += rgb.y;
    buf[3] += rgb.z;
    buf[4] += x * p.z + y * q.z + z * r.z;
    buf[5] += x * da + y * db + z * dc;
    buf[6] += nx * k;
    buf[7] += ny * k;
    buf[8] += nz * k;
}
template <int aa, bool extra>
__global__ void resolve(const Vertex *vert, const int3 *faces, const Scene *scenes, const Key *hit,
                        const U *foot, const U *limits, const uint2 *mask, float *out, int n, int side) {
    int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    int dim = n / aa;
    if (i >= dim * dim)
        return;
    int x = i % dim, y = i / dim;
    Scene s = scenes[j];
    constexpr int channels = extra ? C + 2 : C;
    float buf[channels] = {};
#pragma unroll
    for (int a = 0; a < aa * aa; a++) {
        int ix = x * aa + a % aa, iy = y * aa + a / aa;
        int k = (j * n + iy) * n + ix;
        float2 pv = {((ix + .5f) / n - s.u) / s.scale, ((iy + .5f) / n - s.v) / s.scale};
        Key key = hit[k];
        // Mode 4 repurposes the surface channels for the five directional
        // moments of the blocked sky. Never combine it with a photograph.
        if (s.ambient <= 3.5f && key != ~Key(0)) {
            shade(vert, faces[(U)key], s, pv, buf);
            if constexpr (extra) {
                buf[C] += __uint_as_float(~limits[k * 2]);
                buf[C + 1] += __uint_as_float(limits[k * 2 + 1]);
            }
        }
        if (s.ambient > 2.5f) {
            // 3 nested distance queries, at most 16 paired rays per pixel.
            uint2 m = mask[k];
            float w = 1.f / (side * side);
            buf[9] += __popc(m.x & 65535u) * w;
            buf[10] += __popc(m.x >> 16) * w;
            buf[11] += __popc(m.y & 65535u) * w;
            if (s.ambient > 3.5f) {
                U bits = m.x & 65535u;
                while (bits) {
                    int l = __ffs(bits) - 1;
                    bits &= bits - 1;
                    // The projected incident direction uses the same sign
                    // as the horizontal cast slope in the control vector.
                    float2 d = slope(s, l, side);
                    float inv = rsqrtf(1.f + d.x * d.x + d.y * d.y);
                    float a = d.x * inv, b = d.y * inv;
                    buf[1] += w * a;
                    buf[2] += w * b;
                    buf[3] += w * a * a;
                    buf[4] += w * a * b;
                    buf[5] += w * b * b;
                }
            }
            continue;
        }
        buf[9] += visibility(mask[k], pv, s, side);
        if (foot[k] != ~0u) {
            buf[10] += 1.f;
            buf[11] += __uint_as_float(foot[k]) <= .025f;
        }
    }
#pragma unroll
    for (int a = 0; a < channels; a++)
        out[(j * dim * dim + i) * channels + a] = buf[a] / (aa * aa);
}
// Scratch per sample point: hit (8), bitset (8), footprint (4),
// optional vertical interval (8). Shared
// work queue is fixed size. No host synchronization or allocator here.
extern "C" int studio_v2(const Vertex *vert, const int3 *faces, const int4 *ranges, Scene *scenes,
                         int batch, int maxFaces, int dim, int aa, int side, int extra, void *scratch,
                         Large *queue, U *count, float *out, cudaStream_t stream) {
    int n = dim * aa;
    if (batch < 1 || dim < 1 || n > 4096 || side < 1 || side > 8 || (aa != 1 && aa != 2))
        return -1;
    size_t size = size_t(n) * n * batch;
    Key *hit = (Key *)scratch;
    U *mask = (U *)(hit + size), *foot = mask + 2 * size;
    U *limits = foot + size;
    if (extra)
        cudaMemsetAsync(limits, 0, size * 8, stream);
    cudaMemsetAsync(hit, 255, size * 8, stream);
    cudaMemsetAsync(mask, 0, size * 8, stream);
    cudaMemsetAsync(foot, 255, size * 4, stream);
    cudaMemsetAsync(count, 0, 4, stream);
    fit<<<batch, 256, 0, stream>>>(vert, ranges, scenes);
    int blocks = (maxFaces + 127) / 128;
    if (extra)
        object<true><<<dim3(blocks, batch, 2), 128, 0, stream>>>(vert, faces, ranges, scenes, hit, foot,
                                                                 limits, n);
    else
        object<false><<<dim3(blocks, batch, 2), 128, 0, stream>>>(vert, faces, ranges, scenes, hit, foot,
                                                                  limits, n);
    shadows<<<dim3(blocks, side * side, batch), 128, 0, stream>>>(vert, faces, ranges, scenes, mask,
                                                                  queue, count, n, side);
    complete<<<1024, 128, 0, stream>>>(queue, count, mask, n);
    dim3 grid((dim * dim + 127) / 128, batch);
    if (extra) {
        if (aa == 2)
            resolve<2, true><<<grid, 128, 0, stream>>>(vert, faces, scenes, hit, foot, limits,
                                                       (uint2 *)mask, out, n, side);
        else
            resolve<1, true><<<grid, 128, 0, stream>>>(vert, faces, scenes, hit, foot, limits,
                                                       (uint2 *)mask, out, n, side);
    } else {
        if (aa == 2)
            resolve<2, false><<<grid, 128, 0, stream>>>(vert, faces, scenes, hit, foot, limits,
                                                        (uint2 *)mask, out, n, side);
        else
            resolve<1, false><<<grid, 128, 0, stream>>>(vert, faces, scenes, hit, foot, limits,
                                                        (uint2 *)mask, out, n, side);
    }
    return cudaGetLastError();
}

// Independent training target for the central ray of a finite source.
// Store the altitude of the first and last intersection on the ray from
// the receiver toward the lamp. All four homogeneous coordinates must
// be interpolated when clipping to the valid perspective half-space.
D float4 blockerPoint(float3 p, const Scene &s) {
    float3 h = shadowCoord(p, s, {s.dx, s.dy});
    return {h.x, h.y, h.z, p.z};
}
D float2 blockerScreen(float4 p, const Scene &s, int n) {
    return screen({p.x / p.z, p.y / p.z}, s, n);
}
D void blockerTriangle(float4 a, float4 b, float4 c, const Scene &s, int n, U *limits) {
    float2 A = blockerScreen(a, s, n);
    float2 B = blockerScreen(b, s, n);
    float2 C2 = blockerScreen(c, s, n);
    float det = edge(A, B, C2);
    if (fabsf(det) < 1.e-9f)
        return;
    int4 bb = box(A, B, C2, n);
    for (int y = bb.y; y <= bb.w; ++y)
        for (int x = bb.x; x <= bb.z; ++x) {
            float2 p = {float(x), float(y)};
            float u = edge(B, C2, p) / det, v = edge(C2, A, p) / det, w = edge(A, B, p) / det;
            if (u >= 0 && v >= 0 && w >= 0) {
                u /= a.z;
                v /= b.z;
                w /= c.z;
                float z = fmaxf(0.f, (u * a.w + v * b.w + w * c.w) / (u + v + w));
                int offset = 2 * (y * n + x);
                atomicMax(limits + offset, ~__float_as_uint(z));
                atomicMax(limits + offset + 1, __float_as_uint(z));
            }
        }
}
__device__ __noinline__ void clippedBlocker(float4 a, float4 b, float4 c, const Scene &s, int n, U *limits) {
    constexpr float near = .015f;
    float4 src[4] = {a, b, c, a};
    float4 dst[4];
    int size = 0;
    for (int i = 0; i < 3; ++i) {
        float4 v = src[i], w = src[i + 1];
        if (v.z >= near)
            dst[size++] = v;
        if ((v.z >= near) != (w.z >= near)) {
            float t = (near - v.z) / (w.z - v.z);
            dst[size++] = {v.x + t * (w.x - v.x), v.y + t * (w.y - v.y), near,
                           v.w + t * (w.w - v.w)};
        }
    }
    for (int i = 2; i < size; ++i)
        blockerTriangle(dst[0], dst[i - 1], dst[i], s, n, limits);
}
__global__ void blockerRaster(const Vertex *vert, const int3 *faces, const int4 *ranges,
                              const Scene *scenes, int n, U *limits) {
    int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    int4 r = ranges[j];
    if (i >= r.w)
        return;
    Scene s = scenes[j];
    int3 f = faces[r.z + i];
    float4 a = blockerPoint(rotate(vert[f.x].p, s), s);
    float4 b = blockerPoint(rotate(vert[f.y].p, s), s);
    float4 c = blockerPoint(rotate(vert[f.z].p, s), s);
    limits += 2 * j * n * n;
    if (fminf(a.z, fminf(b.z, c.z)) < .015f)
        clippedBlocker(a, b, c, s, n, limits);
    else
        blockerTriangle(a, b, c, s, n, limits);
}
__global__ void blockerResolve(const uint2 *limits, float *out, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    uint2 z = limits[k];
    out[3 * k] = z.x ? 1.f : 0.f;
    out[3 * k + 1] = z.x ? __uint_as_float(~z.x) : 0.f;
    out[3 * k + 2] = __uint_as_float(z.y);
}
// Requires already fitted scenes, just like the second pass of studio_v2.
extern "C" int studio_blocker22(const Vertex *vert, const int3 *faces, const int4 *ranges,
                                const Scene *scenes, int batch, int maxFaces, int dim, U *scratch,
                                float *out, cudaStream_t stream) {
    if (batch < 1 || dim < 1 || dim > 4096 || size_t(batch) * dim * dim >= (1u << 28))
        return -1;
    int count = dim * dim * batch;
    cudaMemsetAsync(scratch, 0, size_t(count) * 8, stream);
    blockerRaster<<<dim3((maxFaces + 127) / 128, batch), 128, 0, stream>>>(
        vert, faces, ranges, scenes, dim, scratch);
    blockerResolve<<<(count + 127) / 128, 128, 0, stream>>>((uint2 *)scratch, out, count);
    return cudaGetLastError();
}

// Combine direct-light samples across launches. Normalize only after adding
// all contributions at each subpixel, since shifted grids have unequal power.
__global__ void lampAdd(const Scene *scenes, const uint2 *mask, float2 *sum, int n, int side) {
    int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    Scene s = scenes[j];
    int idx = j * n * n + i;
    uint2 bits = mask[idx];
    float2 pv = {((i % n + .5f) / n - s.u) / s.scale, ((i / n + .5f) / n - s.v) / s.scale};
    float y = (s.center * s.cosEl - pv.y * (1.f + s.invD * s.sinEl * s.center)) /
              fmaxf(1.e-7f, s.sinEl + pv.y * s.invD * s.cosEl);
    float x = pv.x * (1.f + s.invD * (s.cosEl * y + s.sinEl * s.center));
    float a = 0.f, b = 0.f;
    for (int k = 0; k < side * side; k++) {
        float2 d = slope(s, k, side);
        float u = d.x + x * s.invH, v = d.y + y * s.invH;
        float r2 = 1.f + u * u + v * v, w = 1.f / (r2 * r2);
        b += w;
        a += w * (((k < 32 ? bits.x : bits.y) >> (k & 31)) & 1);
    }
    sum[idx].x += a;
    sum[idx].y += b;
}
// Read the mask immediately after studio_v2 and before scratch reuse.
extern "C" int studio_lamp22(const Scene *scenes, const uint2 *scratch, float2 *sum,
                             int batch, int n, int side, cudaStream_t stream) {
    if (batch < 1 || n < 1 || n > 4096 || side < 1 || side > 8 ||
        size_t(batch) * n * n >= (1u << 28))
        return -1;
    lampAdd<<<dim3((n * n + 127) / 128, batch), 128, 0, stream>>>(
        scenes, scratch + batch * n * n, sum, n, side);
    return cudaGetLastError();
}
