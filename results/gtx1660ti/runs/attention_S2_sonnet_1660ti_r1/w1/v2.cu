#define LOG2E 1.4426950408889634f
#define NEG_BIG (-1e30f)

// BQ=48 queries per block, BK=32 keys per tile, 192 threads (TX=8 col groups of 4 keys, TY=24 row groups of 2 queries).
template <int DP>
__device__ __forceinline__ void attn_impl(
    float* smem,
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d, int nqb, float scale,
    long long sq0, long long sq1, long long sq2,
    long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2,
    long long so0, long long so1, long long so2)
{
    constexpr int BQ = 48, BK = 32, NT = 192;
    constexpr int TX = 8, RT = 2, NC = DP / 32;
    constexpr int QS = 52, KS = 36, PS = 50;
    constexpr int NIT = (BK * DP + NT - 1) / NT;
    float* Qs = smem;
    float* Ks = Qs + DP * QS;
    float* Ps = Ks + DP * KS;
    float* Vs = Ks;  // aliases Ks

    const int tid = threadIdx.x;
    const int tx = tid & 7, ty = tid >> 3;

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

    // Q tile -> Qs[k][r]
    for (int e = tid; e < BQ * DP; e += NT) {
        const int kl = e & 7, rest = e >> 3;
        const int r = rest % BQ, k = (rest / BQ) * 8 + kl;
        const int qi = q0 + r;
        float v = 0.f;
        if (qi < Nq && k < d) v = __ldg(Qp + (long long)qi * sq2 + k);
        Qs[k * QS + r] = v;
    }

    float kreg[NIT], vreg[NIT];
    // prefetch K tile 0 and store
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const int e = it * NT + tid;
        float v = 0.f;
        if (e < BK * DP) {
            const int kl = e & 7, rest = e >> 3;
            const int r = rest % BK, k = (rest / BK) * 8 + kl;
            if (r < Nk && k < d) v = __ldg(Kp + (long long)r * sk2 + k);
        }
        kreg[it] = v;
    }
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const int e = it * NT + tid;
        if (e < BK * DP) {
            const int kl = e & 7, rest = e >> 3;
            const int r = rest % BK, k = (rest / BK) * 8 + kl;
            Ks[k * KS + r] = kreg[it];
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
        __syncthreads();  // Ks (K_kt) and Qs visible; previous PV finished

        // issue global loads of V_kt
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int e = it * NT + tid;
            float v = 0.f;
            if (e < BK * DP) {
                const int r = e / DP, k = e - r * DP;
                const int kj = k0 + r;
                if (kj < Nk && k < d) v = __ldg(Vp + (long long)kj * sv2 + k);
            }
            vreg[it] = v;
        }

        float s[RT][4];
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.f;
#pragma unroll 4
        for (int k = 0; k < dk; ++k) {
            const float2 qv2 = *reinterpret_cast<const float2*>(&Qs[k * QS + ty * 2]);
            const float4 kv = *reinterpret_cast<const float4*>(&Ks[k * KS + tx * 4]);
            s[0][0] = fmaf(qv2.x, kv.x, s[0][0]);
            s[0][1] = fmaf(qv2.x, kv.y, s[0][1]);
            s[0][2] = fmaf(qv2.x, kv.z, s[0][2]);
            s[0][3] = fmaf(qv2.x, kv.w, s[0][3]);
            s[1][0] = fmaf(qv2.y, kv.x, s[1][0]);
            s[1][1] = fmaf(qv2.y, kv.y, s[1][1]);
            s[1][2] = fmaf(qv2.y, kv.z, s[1][2]);
            s[1][3] = fmaf(qv2.y, kv.w, s[1][3]);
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
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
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
        __syncthreads();  // Ps ready, Ks free

        // store V_kt (prefetched) into Vs, then issue global loads of K_{kt+1}
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int e = it * NT + tid;
            if (e < BK * DP) Vs[e] = vreg[it];
        }
        if (kt + 1 < nt) {
            const int k1 = k0 + BK;
#pragma unroll
            for (int it = 0; it < NIT; ++it) {
                const int e = it * NT + tid;
                float v = 0.f;
                if (e < BK * DP) {
                    const int kl = e & 7, rest = e >> 3;
                    const int r = rest % BK, k = (rest / BK) * 8 + kl;
                    const int kj = k1 + r;
                    if (kj < Nk && k < d) v = __ldg(Kp + (long long)kj * sk2 + k);
                }
                kreg[it] = v;
            }
        }
        __syncthreads();  // Vs visible

#pragma unroll 4
        for (int kk = 0; kk < BK; ++kk) {
            const float2 pv = *reinterpret_cast<const float2*>(&Ps[kk * PS + ty * 2]);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 vv = *reinterpret_cast<const float4*>(&Vs[kk * DP + c * 32 + tx * 4]);
                acc[c][0][0] = fmaf(pv.x, vv.x, acc[c][0][0]);
                acc[c][0][1] = fmaf(pv.x, vv.y, acc[c][0][1]);
                acc[c][0][2] = fmaf(pv.x, vv.z, acc[c][0][2]);
                acc[c][0][3] = fmaf(pv.x, vv.w, acc[c][0][3]);
                acc[c][1][0] = fmaf(pv.y, vv.x, acc[c][1][0]);
                acc[c][1][1] = fmaf(pv.y, vv.y, acc[c][1][1]);
                acc[c][1][2] = fmaf(pv.y, vv.z, acc[c][1][2]);
                acc[c][1][3] = fmaf(pv.y, vv.w, acc[c][1][3]);
            }
        }
        __syncthreads();  // Vs free

        if (kt + 1 < nt) {
#pragma unroll
            for (int it = 0; it < NIT; ++it) {
                const int e = it * NT + tid;
                if (e < BK * DP) {
                    const int kl = e & 7, rest = e >> 3;
                    const int r = rest % BK, k = (rest / BK) * 8 + kl;
                    Ks[k * KS + r] = kreg[it];
                }
            }
        }
    }

    // finalize
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        float lt = l[i];
        lt += __shfl_xor_sync(0xffffffffu, lt, 4);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        const float inv = 1.0f / lt;
        const int qi = q0 + ty * RT + i;
        if (qi < Nq) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c * 32 + tx * 4 + j;
                    if (col < d) Op[(long long)qi * so2 + col] = acc[c][i][j] * inv;
                }
        }
    }
}

#define ATTN_ARGS \
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O, \
    int H, int Nq, int Nk, int d, int nqb, float scale, \
    long long sq0, long long sq1, long long sq2, \
    long long sk0, long long sk1, long long sk2, \
    long long sv0, long long sv1, long long sv2, \
    long long so0, long long so1, long long so2
#define ATTN_CALL(DPV) attn_impl<DPV>(smem_dyn, Q, K, V, O, H, Nq, Nk, d, nqb, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2)

extern "C" __global__ void __launch_bounds__(192, 2) attn32(ATTN_ARGS)
{
    extern __shared__ __align__(16) float smem_dyn[];
    ATTN_CALL(32);
}
extern "C" __global__ void __launch_bounds__(192, 2) attn64(ATTN_ARGS)
{
    extern __shared__ __align__(16) float smem_dyn[];
    ATTN_CALL(64);
}
extern "C" __global__ void __launch_bounds__(192, 1) attn96(ATTN_ARGS)
{
    extern __shared__ __align__(16) float smem_dyn[];
    ATTN_CALL(96);
}
extern "C" __global__ void __launch_bounds__(192, 1) attn128(ATTN_ARGS)
{
    extern __shared__ __align__(16) float smem_dyn[];
    ATTN_CALL(128);
}
