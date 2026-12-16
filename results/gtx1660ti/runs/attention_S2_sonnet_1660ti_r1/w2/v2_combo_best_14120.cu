// w2 v2: d=64, row-per-thread FA. 128 thr/block, BQ=128, BK=32 tiles, Q row + O row in registers,
// K/V tiles in smem read as warp-broadcast float4. Chunks of 8 keys, warp-level chunk skipping.
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float4 ld4(const float* p, bool valid, bool vec) {
    float4 r;
    if (!valid) { r.x = 0.f; r.y = 0.f; r.z = 0.f; r.w = 0.f; return r; }
    if (vec) { r = *reinterpret_cast<const float4*>(p); }
    else { r.x = p[0]; r.y = p[1]; r.z = p[2]; r.w = p[3]; }
    return r;
}

template <bool VEC>
__device__ __forceinline__ void attn64r_body(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2,
    long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2,
    long long os0, long long os1, long long os2)
{
    __shared__ float4 sK4[512];
    __shared__ float4 sV4[512];

    const int t = threadIdx.x;
    const int w = t >> 5;
    const int qb = (int)gridDim.x - 1 - (int)blockIdx.x;   // heavy blocks first
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh - b * H;
    const float* Qp = Q + b * qs0 + h * qs1;
    const float* Kp = K + b * ks0 + h * ks1;
    const float* Vp = V + b * vs0 + h * vs1;
    float* Op = O + b * os0 + h * os1;
    const int q0 = qb * 128;
    const int qrow = q0 + t;
    const float cc = scale * 1.4426950408889634f;

    float q[64];
    {
        const bool valid = qrow < Nq;
        const float* src = Qp + (long long)qrow * qs2;
#pragma unroll
        for (int d4 = 0; d4 < 16; ++d4) {
            float4 v = ld4(src + d4 * 4, valid, VEC);
            q[d4 * 4 + 0] = v.x * cc; q[d4 * 4 + 1] = v.y * cc;
            q[d4 * 4 + 2] = v.z * cc; q[d4 * 4 + 3] = v.w * cc;
        }
    }
    float o[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i] = 0.f;
    float m = NEG_INF, l = 0.f;

    const int Nk1 = Nk - 1;
    const int lim = min(qrow, Nk1);
    const int wmin = q0 + 32 * w;
    const int wlimmax = min(wmin + 31, Nk1);
    const int wlimmin = min(wmin, Nk1);
    const int kmax = min(q0 + 127, Nk1);
    const int nkt = kmax / 32 + 1;

    float4 kr[4], vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = t + 128 * i;
        const int key = idx >> 4, d4 = idx & 15;
        const bool valid = key < Nk;
        kr[i] = ld4(Kp + (long long)key * ks2 + d4 * 4, valid, VEC);
        vr[i] = ld4(Vp + (long long)key * vs2 + d4 * 4, valid, VEC);
    }

    for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sK4[t + 128 * i] = kr[i];
            sV4[t + 128 * i] = vr[i];
        }
        __syncthreads();

        if (kt + 1 < nkt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = t + 128 * i;
                const int key = (kt + 1) * 32 + (idx >> 4), d4 = idx & 15;
                const bool valid = key < Nk;
                kr[i] = ld4(Kp + (long long)key * ks2 + d4 * 4, valid, VEC);
                vr[i] = ld4(Vp + (long long)key * vs2 + d4 * 4, valid, VEC);
            }
        }

#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) {
            const int c0 = kt * 32 + ch * 8;
            if (c0 <= wlimmax) {
                float s[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) s[j] = 0.f;
#pragma unroll
                for (int d4 = 0; d4 < 16; ++d4) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 kv = sK4[(ch * 8 + j) * 16 + d4];
                        s[j] = fmaf(q[d4 * 4 + 0], kv.x, s[j]);
                        s[j] = fmaf(q[d4 * 4 + 1], kv.y, s[j]);
                        s[j] = fmaf(q[d4 * 4 + 2], kv.z, s[j]);
                        s[j] = fmaf(q[d4 * 4 + 3], kv.w, s[j]);
                    }
                }
                if (c0 + 7 > wlimmin) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        if (c0 + j > lim) s[j] = NEG_INF;
                }
                float mx = fmaxf(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])),
                                 fmaxf(fmaxf(s[4], s[5]), fmaxf(s[6], s[7])));
                const float mnew = fmaxf(m, mx);
                if (__any_sync(0xffffffffu, mnew > m)) {
                    const float alpha = exp2f(m - mnew);
                    l *= alpha;
#pragma unroll
                    for (int i = 0; i < 64; ++i) o[i] *= alpha;
                }
                m = mnew;
                float p[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    p[j] = exp2f(s[j] - mnew);
                    l += p[j];
                }
#pragma unroll
                for (int d4 = 0; d4 < 16; ++d4) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 vv = sV4[(ch * 8 + j) * 16 + d4];
                        o[d4 * 4 + 0] = fmaf(p[j], vv.x, o[d4 * 4 + 0]);
                        o[d4 * 4 + 1] = fmaf(p[j], vv.y, o[d4 * 4 + 1]);
                        o[d4 * 4 + 2] = fmaf(p[j], vv.z, o[d4 * 4 + 2]);
                        o[d4 * 4 + 3] = fmaf(p[j], vv.w, o[d4 * 4 + 3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (qrow < Nq) {
        const float inv = 1.0f / l;
        float* dst = Op + (long long)qrow * os2;
#pragma unroll
        for (int d4 = 0; d4 < 16; ++d4) {
            float4 r;
            r.x = o[d4 * 4 + 0] * inv; r.y = o[d4 * 4 + 1] * inv;
            r.z = o[d4 * 4 + 2] * inv; r.w = o[d4 * 4 + 3] * inv;
            if (VEC) {
                *reinterpret_cast<float4*>(dst + d4 * 4) = r;
            } else {
                dst[d4 * 4 + 0] = r.x; dst[d4 * 4 + 1] = r.y; dst[d4 * 4 + 2] = r.z; dst[d4 * 4 + 3] = r.w;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) attn64r_vec(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64r_body<true>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}

extern "C" __global__ void __launch_bounds__(128, 2) attn64r_sca(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2)
{
    attn64r_body<false>(Q, K, V, O, H, Nq, Nk, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2);
}

// ===== w1 generic fallback (verbatim) =====
#define LOG2E 1.4426950408889634f
#define NEG_BIG (-1e30f)

template <int DP, int BK>
__device__ __forceinline__ void attn_impl(
    float* smem,
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d, int nqb, float scale,
    long long sq0, long long sq1, long long sq2,
    long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2,
    long long so0, long long so1, long long so2)
{
    constexpr int BQ = 64, NT = 256;
    constexpr int TX = BK / 4, TY = NT / TX, RT = BQ / TY, NC = DP / (4 * TX);
    constexpr int QS = BQ + 4, KS = BK + 4, PS = BQ + 4;
    float* Qs = smem;
    float* Ks = Qs + DP * QS;
    float* Ps = Ks + DP * KS;
    float* Vs = Ks;  // aliases Ks (K tile is dead once S is computed)

    const int tid = threadIdx.x;
    const int tx = tid & (TX - 1), ty = tid / TX;
    const int kl = tid & 7, rl = tid >> 3;

    const int BH = gridDim.x / nqb;
    const int idx = blockIdx.x;
    const int bh = idx % BH;
    const int qb = nqb - 1 - idx / BH;  // heaviest query blocks first
    const int b = bh / H, h = bh - b * H;
    const int q0 = qb * BQ;

    const float* Qp = Q + (long long)b * sq0 + (long long)h * sq1;
    const float* Kp = K + (long long)b * sk0 + (long long)h * sk1;
    const float* Vp = V + (long long)b * sv0 + (long long)h * sv1;
    float* Op = O + (long long)b * so0 + (long long)h * so1;

    int kmax = q0 + BQ - 1;
    if (kmax > Nk - 1) kmax = Nk - 1;
    const int nt = (kmax + BK) / BK;  // ceil((kmax+1)/BK)
    const int dk = (d + 3) & ~3;

    // load Q tile (transposed into smem: Qs[k][r])
#pragma unroll
    for (int kb = 0; kb < DP / 8; ++kb) {
#pragma unroll
        for (int rb = 0; rb < BQ / 32; ++rb) {
            const int k = kb * 8 + kl, r = rb * 32 + rl;
            const int qi = q0 + r;
            float v = 0.f;
            if (qi < Nq && k < d) v = __ldg(Qp + (long long)qi * sq2 + k);
            Qs[k * QS + r] = v;
        }
    }

    float acc[NC][RT][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[c][i][j] = 0.f;
    float m[RT], l[RT];
#pragma unroll
    for (int i = 0; i < RT; ++i) { m[i] = NEG_BIG; l[i] = 0.f; }
    const float sc = scale * LOG2E;

    for (int kt = 0; kt < nt; ++kt) {
        const int k0 = kt * BK;
        __syncthreads();
        // load K tile transposed: Ks[k][r]
#pragma unroll
        for (int kb = 0; kb < DP / 8; ++kb) {
#pragma unroll
            for (int rb = 0; rb < BK / 32; ++rb) {
                const int k = kb * 8 + kl, r = rb * 32 + rl;
                const int kj = k0 + r;
                float v = 0.f;
                if (kj < Nk && k < d) v = __ldg(Kp + (long long)kj * sk2 + k);
                Ks[k * KS + r] = v;
            }
        }
        __syncthreads();

        float s[RT][4];
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.f;
        for (int k = 0; k < dk; k += 4) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float qv[RT];
                if (RT == 4) {
                    float4 t = *reinterpret_cast<const float4*>(&Qs[(k + kk) * QS + ty * RT]);
                    qv[0] = t.x; qv[RT > 1 ? 1 : 0] = t.y; qv[RT > 2 ? 2 : 0] = t.z; qv[RT > 3 ? 3 : 0] = t.w;
                } else {
                    float2 t = *reinterpret_cast<const float2*>(&Qs[(k + kk) * QS + ty * RT]);
                    qv[0] = t.x; qv[RT > 1 ? 1 : 0] = t.y;
                }
                const float4 kv = *reinterpret_cast<const float4*>(&Ks[(k + kk) * KS + tx * 4]);
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    s[i][0] = fmaf(qv[i], kv.x, s[i][0]);
                    s[i][1] = fmaf(qv[i], kv.y, s[i][1]);
                    s[i][2] = fmaf(qv[i], kv.z, s[i][2]);
                    s[i][3] = fmaf(qv[i], kv.w, s[i][3]);
                }
            }
        }

        // mask, scale, online softmax
        const bool need_mask = (k0 + BK - 1 > q0) || (k0 + BK > Nk);
#pragma unroll
        for (int i = 0; i < RT; ++i) {
            const int qi = q0 + ty * RT + i;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kj = k0 + tx * 4 + j;
                float v = s[i][j] * sc;
                if (need_mask && !(kj <= qi && kj < Nk)) v = NEG_BIG;
                s[i][j] = v;
            }
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
#pragma unroll
            for (int off = TX / 2; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mn = fmaxf(m[i], mx);
            const float alpha = exp2f(m[i] - mn);
            m[i] = mn;
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = exp2f(s[i][j] - mn);
                ps += p;
                Ps[(tx * 4 + j) * PS + ty * RT + i] = p;
            }
            l[i] = l[i] * alpha + ps;
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[c][i][j] *= alpha;
        }
        __syncthreads();

        // load V tile: Vs[r][k]
        for (int e = tid; e < BK * DP; e += NT) {
            const int r = e / DP, k = e & (DP - 1);
            const int kj = k0 + r;
            float v = 0.f;
            if (kj < Nk && k < d) v = __ldg(Vp + (long long)kj * sv2 + k);
            Vs[e] = v;
        }
        __syncthreads();

        for (int kk = 0; kk < BK; ++kk) {
            float pv[RT];
            if (RT == 4) {
                float4 t = *reinterpret_cast<const float4*>(&Ps[kk * PS + ty * RT]);
                pv[0] = t.x; pv[RT > 1 ? 1 : 0] = t.y; pv[RT > 2 ? 2 : 0] = t.z; pv[RT > 3 ? 3 : 0] = t.w;
            } else {
                float2 t = *reinterpret_cast<const float2*>(&Ps[kk * PS + ty * RT]);
                pv[0] = t.x; pv[RT > 1 ? 1 : 0] = t.y;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 vv = *reinterpret_cast<const float4*>(&Vs[kk * DP + c * 4 * TX + tx * 4]);
#pragma unroll
                for (int i = 0; i < RT; ++i) {
                    acc[c][i][0] = fmaf(pv[i], vv.x, acc[c][i][0]);
                    acc[c][i][1] = fmaf(pv[i], vv.y, acc[c][i][1]);
                    acc[c][i][2] = fmaf(pv[i], vv.z, acc[c][i][2]);
                    acc[c][i][3] = fmaf(pv[i], vv.w, acc[c][i][3]);
                }
            }
        }
    }

    // finalize
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        float lt = l[i];
#pragma unroll
        for (int off = TX / 2; off >= 1; off >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, off);
        const float inv = 1.0f / lt;
        const int qi = q0 + ty * RT + i;
        if (qi < Nq) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c * 4 * TX + tx * 4 + j;
                    if (col < d) Op[(long long)qi * so2 + col] = acc[c][i][j] * inv;
                }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) attn64(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d, int nqb, float scale,
    long long sq0, long long sq1, long long sq2,
    long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2,
    long long so0, long long so1, long long so2)
{
    extern __shared__ __align__(16) float smem_dyn[];
    attn_impl<64, 64>(smem_dyn, Q, K, V, O, H, Nq, Nk, d, nqb, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2);
}

extern "C" __global__ void __launch_bounds__(256) attn128(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d, int nqb, float scale,
    long long sq0, long long sq1, long long sq2,
    long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2,
    long long so0, long long so1, long long so2)
{
    extern __shared__ __align__(16) float smem_dyn[];
    attn_impl<128, 32>(smem_dyn, Q, K, V, O, H, Nq, Nk, d, nqb, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2);
}
