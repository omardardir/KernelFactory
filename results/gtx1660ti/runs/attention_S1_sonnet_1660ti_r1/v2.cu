#define NINF __int_as_float(0xff800000)
template<int DT, int BK, int DF>
__device__ __forceinline__ void attn_body(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
    int H, int Nq, int Nk, int d_in, float scale,
    long long sq0, long long sq1, long long sq2, long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2, long long so0, long long so1, long long so2,
    float* smem)
{
    constexpr int TX = BK / 4;
    constexpr int NT = TX * 16;
    constexpr int LDQ = 68;
    constexpr int LDK = BK + 4;
    constexpr int LDP = BK + 4;
    constexpr int BUF = (DT * LDK > BK * DT) ? DT * LDK : BK * DT;
    constexpr int NG = DT / (4 * TX);
    constexpr int CI = DT / 8;
    constexpr int CIV = DT / 32;
    constexpr int RQ = 64 / (NT / 8);
    constexpr int RV = BK / (NT / 32);
    float* Qt = smem;
    float* Kb = Qt + DT * LDQ;
    float* Ps = Kb + BUF;

    const int d = DF ? DF : d_in;
    const int tid = threadIdx.x;
    const int tx = tid % TX, ty = tid / TX;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int q0 = (gridDim.x - 1 - blockIdx.x) * 64;
    const float* Qp = Q + b * sq0 + h * sq1;
    const float* Kp = K + b * sk0 + h * sk1;
    const float* Vp = V + b * sv0 + h * sv1;
    float* Op = O + b * so0 + h * so1;
    const float sl2 = scale * 1.4426950408889634f;

    const int l8 = tid & 7, rr = (tid >> 3) & 3, g = tid >> 5;
    const int lane = tid & 31;

    // load Q tile transposed
    #pragma unroll
    for (int t = 0; t < RQ; t++) {
        int r = g * 4 + t * (NT / 8) + rr;
        int row = q0 + r;
        #pragma unroll
        for (int ci = 0; ci < CI; ci++) {
            int c = ci * 8 + l8;
            if (c < d) {
                Qt[c * LDQ + r] = (row < Nq) ? Qp[row * sq2 + c] : 0.f;
            }
        }
    }

    float o[NG][4][4];
    #pragma unroll
    for (int m = 0; m < NG; m++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) o[m][i][j] = 0.f;
    float mrow[4], lrow[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) { mrow[i] = NINF; lrow[i] = 0.f; }

    const int qlast = min(q0 + 63, Nq - 1);
    const int nkt = min((Nk + BK - 1) / BK, qlast / BK + 1);

    float kreg[2][CI];
    float vreg[RV][CIV];

    // prefetch K tile 0
    #pragma unroll
    for (int t = 0; t < 2; t++) {
        int r = g * 4 + t * (NT / 8) + rr;
        #pragma unroll
        for (int ci = 0; ci < CI; ci++) {
            int c = ci * 8 + l8;
            kreg[t][ci] = (r < Nk && c < d) ? Kp[r * sk2 + c] : 0.f;
        }
    }

    for (int tile = 0; tile < nkt; tile++) {
        const int k0 = tile * BK;
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            int r = g * 4 + t * (NT / 8) + rr;
            #pragma unroll
            for (int ci = 0; ci < CI; ci++) {
                int c = ci * 8 + l8;
                if (c < d) Kb[c * LDK + r] = kreg[t][ci];
            }
        }
        __syncthreads();
        // issue V loads
        #pragma unroll
        for (int t = 0; t < RV; t++) {
            int j = g + t * (NT / 32);
            int row = k0 + j;
            #pragma unroll
            for (int u = 0; u < CIV; u++) {
                int c = lane + 32 * u;
                vreg[t][u] = (row < Nk && c < d) ? Vp[row * sv2 + c] : 0.f;
            }
        }
        // S = Q K^T
        float s[4][4];
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) s[i][j] = 0.f;
        #pragma unroll 8
        for (int kd = 0; kd < d; kd++) {
            float4 qv = *reinterpret_cast<const float4*>(&Qt[kd * LDQ + ty * 4]);
            float4 kv = *reinterpret_cast<const float4*>(&Kb[kd * LDK + tx * 4]);
            float qa[4] = {qv.x, qv.y, qv.z, qv.w};
            float ka[4] = {kv.x, kv.y, kv.z, kv.w};
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) s[i][j] = fmaf(qa[i], ka[j], s[i][j]);
        }
        const bool full = (k0 + BK - 1 <= q0) && (k0 + BK <= Nk);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int qi = q0 + ty * 4 + i;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int kj = k0 + tx * 4 + j;
                float v = s[i][j] * sl2;
                if (!full && (kj > qi || kj >= Nk)) v = NINF;
                s[i][j] = v;
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
            #pragma unroll
            for (int off = 1; off < TX; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            float mn = fmaxf(mrow[i], mx);
            float mu = (mn == NINF) ? 0.f : mn;
            float alpha = exp2f(mrow[i] - mu);
            mrow[i] = mn;
            float p0 = exp2f(s[i][0] - mu), p1 = exp2f(s[i][1] - mu), p2 = exp2f(s[i][2] - mu), p3 = exp2f(s[i][3] - mu);
            lrow[i] = lrow[i] * alpha + ((p0 + p1) + (p2 + p3));
            #pragma unroll
            for (int m = 0; m < NG; m++)
                #pragma unroll
                for (int j = 0; j < 4; j++) o[m][i][j] *= alpha;
            *reinterpret_cast<float4*>(&Ps[(ty * 4 + i) * LDP + tx * 4]) = make_float4(p0, p1, p2, p3);
        }
        __syncthreads();
        // store V into buffer
        #pragma unroll
        for (int t = 0; t < RV; t++) {
            int j = g + t * (NT / 32);
            #pragma unroll
            for (int u = 0; u < CIV; u++) Kb[j * DT + lane + 32 * u] = vreg[t][u];
        }
        if (tile + 1 < nkt) {
            const int kn = k0 + BK;
            #pragma unroll
            for (int t = 0; t < 2; t++) {
                int r = kn + g * 4 + t * (NT / 8) + rr;
                #pragma unroll
                for (int ci = 0; ci < CI; ci++) {
                    int c = ci * 8 + l8;
                    kreg[t][ci] = (r < Nk && c < d) ? Kp[r * sk2 + c] : 0.f;
                }
            }
        }
        __syncthreads();
        // O += P V
        #pragma unroll 4
        for (int j4 = 0; j4 < BK / 4; j4++) {
            float4 pr[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) pr[i] = *reinterpret_cast<const float4*>(&Ps[(ty * 4 + i) * LDP + j4 * 4]);
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                int j = j4 * 4 + jj;
                float pa[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    float4 pv = pr[i];
                    pa[i] = (jj == 0) ? pv.x : (jj == 1) ? pv.y : (jj == 2) ? pv.z : pv.w;
                }
                #pragma unroll
                for (int m = 0; m < NG; m++) {
                    float4 vv = *reinterpret_cast<const float4*>(&Kb[j * DT + m * 4 * TX + tx * 4]);
                    float va[4] = {vv.x, vv.y, vv.z, vv.w};
                    #pragma unroll
                    for (int i = 0; i < 4; i++)
                        #pragma unroll
                        for (int c = 0; c < 4; c++) o[m][i][c] = fmaf(pa[i], va[c], o[m][i][c]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float ls = lrow[i];
        #pragma unroll
        for (int off = 1; off < TX; off <<= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
        float inv = 1.f / ls;
        int row = q0 + ty * 4 + i;
        if (row < Nq) {
            #pragma unroll
            for (int m = 0; m < NG; m++)
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    int col = m * 4 * TX + tx * 4 + c;
                    if (col < d) Op[row * so2 + col] = o[m][i][c] * inv;
                }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) attn64(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, int d, float scale,
    long long sq0, long long sq1, long long sq2, long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2, long long so0, long long so1, long long so2)
{
    extern __shared__ float sm[];
    attn_body<64, 64, 0>(Q, K, V, O, H, Nq, Nk, d, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2, sm);
}

extern "C" __global__ void __launch_bounds__(128, 1) attn128(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, int d, float scale,
    long long sq0, long long sq1, long long sq2, long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2, long long so0, long long so1, long long so2)
{
    extern __shared__ float sm[];
    attn_body<128, 32, 0>(Q, K, V, O, H, Nq, Nk, d, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2, sm);
}

extern "C" __global__ void __launch_bounds__(256, 1) attn64f(
    const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, int d, float scale,
    long long sq0, long long sq1, long long sq2, long long sk0, long long sk1, long long sk2,
    long long sv0, long long sv1, long long sv2, long long so0, long long so1, long long so2)
{
    extern __shared__ float sm[];
    attn_body<64, 64, 64>(Q, K, V, O, H, Nq, Nk, d, scale, sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2, so0, so1, so2, sm);
}
